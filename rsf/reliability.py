"""
Güvenilirlik tabanlı, gecikme ve zaman farkındalıklı sensör füzyonu — çekirdek (F7a–F7f).

Mimari (dosyalar)
-----------------
  reliability.py          ReliabilityFusion: paket alma döngüsü (receive), filtrelerin kurulması,
                          run_reliability_fusion (toplu çalıştırma) ve hipotez alt çözümleri
  reliability_params.py   ReliabilityParams (tüm eşikler) + sensör durumu
  reliability_trust.py    TrustMixin    — öz/çapraz tutarlılık, ayrışma olayları, suçlama payı,
                                          gürültü kuralı, toparlanma, R = R0 / c, son çare
  reliability_arbiter.py  ArbiterMixin  — hız sensörü C: hakem (F7b), ana füzyon + FDE (F7d)
  reliability_timing.py   TimingMixin   — gecikme imzası, saat onarımı, saat/ağ ayrımı (F7c, F7e)
  fusion_api.py           ReliableFusion — canlı akış arayüzü + çevrimiçi koruma seviyesi

Filtreler
---------
  İz-A, İz-B     : her konum sensörünün YALNIZ kendi ölçümleriyle çalışan CV-KF (OOSM)
  Ana filtre     : hepsini birleştiren OOSM füzyonu; sensör s için R_etkin = R0 / max(c_s, ε)
  (F7d) aided[s] : s ve C (bütünlük alt çözümü "diğer sensör arızalı");  main_noC: C'siz çözüm

Karar mantığı: ayrışma olayı (episode) tabanlı tek suçlama, histerezisli toparlanma; ayrıntılar
ilgili mixin dosyalarında ve docs/OGRENME_NOTLARI.md'de.
"""
from collections import deque

import numpy as np

from rsf.delay_handling import DelayedFusion
from rsf.reliability_arbiter import ArbiterMixin
from rsf.reliability_params import (NORMAL, RECOVERING, SUSPECT,  # noqa: F401 (dışa aktarım)
                                    ReliabilityParams, _SensorState)
from rsf.reliability_timing import TimingMixin
from rsf.reliability_trust import TrustMixin


class ReliabilityFusion(TrustMixin, ArbiterMixin, TimingMixin):
    """Güvenilirlik tabanlı adaptif füzyon motoru. Paketleri varış sırasıyla receive() ile alır."""

    def __init__(self, sensor_ids, sigma_a, buffer_len=1.5, params=ReliabilityParams(),
                 arbiter_id=None):
        self.p = params
        self.ids = list(sensor_ids)                # konum sensörleri
        self.arbiter_id = arbiter_id if params.use_arbiter else None
        self.arb_ok = True                         # hakem sağlıklı mı
        self.arb_quiet_since = None
        self.c_log = deque()                       # hakem ölçümleri (t_meas, z)
        self.c_R = None
        self.track_log = {s: deque() for s in sensor_ids}   # (t, p, P) — o anda bilinen
        self.arb_log = {s: deque() for s in sensor_ids}     # (t, D_s)
        self.state = {s: _SensorState(params.window) for s in self.ids}
        for st in self.state.values():
            st.ref_nis = deque(maxlen=params.ref_window)
        self.tracks = {s: DelayedFusion("oosm", sigma_a, buffer_len) for s in self.ids}
        self.main = DelayedFusion("oosm", sigma_a, buffer_len, r_scale_fn=self._r_scale)
        self.fuse_vel = params.fuse_velocity and arbiter_id is not None and params.use_arbiter
        self.hyp_test = self.fuse_vel if params.timing_hyp_test is None else bool(params.timing_hyp_test)
        if self.fuse_vel:
            # bütünlük alt çözümleri (her biri bir sensörü dışlar)
            # alt çözümler C'ye ANA ile aynı güveni verir → iç içe (nested) yapı korunur
            r_fn = self._r_scale if params.nested_trust else self._r_scale_vel
            self.aided = {s: DelayedFusion("oosm", sigma_a, buffer_len, r_scale_fn=r_fn)
                          for s in self.ids}
            self.main_noC = DelayedFusion("oosm", sigma_a, buffer_len, r_scale_fn=self._r_scale)
            self.vel_excluded = False
            self.vel_nis = deque(maxlen=params.vel_fde_window)
            self.vel_bad_since = None
            self.vel_quiet_since = None
        self.now = 0.0                # son işlenen paketin varış anı
        self.clock_decision_log = []  # (sensör, karar anı) — saat hatası kararları (kuram deneyi)
        self.decisions = {}           # paket → işlendiği andaki güven ≥ 0.5 mi
        self.log = []                 # (t, sensor, c, mode, öz-ort, d)
        self.stats = {"suspect_events": 0, "ambiguous": 0, "episodes": 0,
                      "arbiter_decisions": 0, "arbiter_faults": 0,
                      "impossible_packets": 0, "timing_events": 0,
                      "vel_exclusions": 0, "clock_decisions": 0}
        # ayrışma olayı (episode) durumu
        self.above_since = None
        self.below_since = None
        self.episode = False
        self.onset = None
        self.decided = False

    def receive(self, m):
        if self.arbiter_id is not None and m.sensor_id == self.arbiter_id:
            self._receive_arbiter(m)
            return
        if m.sensor_id not in self.state:
            return                                 # hakem kapalıyken hız paketleri yok sayılır
        now, sid = m.t_arrival, m.sensor_id
        st = self.state[sid]
        self.now = now
        st.last_arrival = now
        # 0) zaman alanı: imkânsız paketler hiçbir filtreye girmez
        if self.p.use_timing:
            fixed, timing_changed = self._timing_check(m)
            if fixed is None:
                self.decisions[(sid, m.packet_id)] = False
                self._ramp(now)
                if timing_changed:
                    self.main.refresh()
                    if self.fuse_vel and self.p.nested_trust:
                        self.main_noC.refresh()
                        self._refresh_aided()
                self.log.append((now, sid, st.c, st.mode, None, None))
                return
            m = fixed                          # (gerekirse) zaman damgası düzeltilmiş paket
        else:
            timing_changed = False
        # 1) öz-tutarlılık: ölçüm kendi izine eklenmeden ÖNCE değerlendirilir
        nis = self._self_nis(m)
        if nis is not None:
            st.nis_window.append(nis)
            st.nis_log.append((now, nis))
        self.tracks[sid].receive(m)
        mean = None
        if len(st.nis_window) == st.nis_window.maxlen:
            mean = float(np.mean(st.nis_window))
            if mean > self.p.t_self:
                st.anomalies.append((now, mean))
        horizon = now - 4 * self.p.t_memory - 5.0
        while st.anomalies and st.anomalies[0][0] < horizon:
            st.anomalies.popleft()
        while st.nis_log and st.nis_log[0][0] < horizon:
            st.nis_log.popleft()
        # 1b) (F7j) mutlak tutarlılık: sensörü içermeyen referansa (diğer sensör + C) göre NIS
        if self.fuse_vel and self.p.ref_gate:
            r = self._ref_nis(m)
            if r is not None:
                st.ref_nis.append(r)
        # 2) çapraz tutarlılık (izler şimdiki ana göre)
        d = self._cross_distance(now)
        self._record_tracks(now)
        # 3) karar
        if self.p.use_cross:
            refresh = self._decide_cross(now, d)
            if self.p.use_self and self.p.use_noise_rule:
                refresh |= self._decide_noise(now)
        elif self.p.use_self:
            refresh = self._decide_self_only(sid, now, mean)
        else:
            refresh = False
        if self.fuse_vel and self.p.ref_gate:
            self._decide_ref(now)
        self._ramp(now)
        if refresh or timing_changed:
            self.main.refresh()               # tampondaki şüpheli paketleri geri al
            if self.fuse_vel:
                self.main_noC.refresh()
                if self.p.nested_trust:
                    self._refresh_aided()     # alt çözümler aynı güvenlerle (iç içe yapı)
        # 4) ana füzyon (+ F7d alt çözümleri)
        self.decisions[(sid, m.packet_id)] = st.c >= 0.5
        self.main.receive(m)
        if self.fuse_vel:
            self.aided[sid].receive(m)
            self.main_noC.receive(m)
        self.log.append((now, sid, st.c, st.mode, mean, d))

    def estimate_at(self, t):
        return self.main.estimate_at(t)

    # ------------------------------------------------------------- bütünlük alt çözümleri
    def hypothesis_engines(self):
        """
        Her arıza hipotezi için o sensörü İÇERMEYEN çözüm (çözüm ayrımı alt çözümleri):
          F7d (C füzyonda) : "A arızalı" → B + C,  "B arızalı" → A + C,  "C arızalı" → A + B
          aksi hâlde       : "A arızalı" → yalnız B'nin izi,  "B arızalı" → yalnız A'nın izi
        Not: hipotez başına tek alt çözüm, yani tam olarak 2 konum sensörü varsayılır.
        """
        if self.fuse_vel:
            engines = {f"{s} arızalı": self.aided[o] for s in self.ids for o in self.ids if o != s}
            engines[f"{self.arbiter_id} arızalı"] = self.main_noC
        else:
            engines = {f"{s} arızalı": self.tracks[o] for s in self.ids for o in self.ids if o != s}
        return engines

    def subsolutions_at(self, t):
        """Alt çözümler, ana çözümle AYNI ana (t) taşınmış olarak: {hipotez: (x, P)}.
        Zaman hizalaması hem konum hem kovaryans için gerekir (bkz. F7g, K1)."""
        out = {}
        for h, e in self.hypothesis_engines().items():
            if e.kf is not None:
                out[h] = e.kf.predicted_at(max(t, e.kf.t))
        return out


def run_reliability_fusion(measurements, sigma_a, output_times, buffer_len=1.5,
                           params=ReliabilityParams(), record_tracks=False):
    """
    run_delayed_fusion ile aynı arayüz: gerçek zamanlı çıktılar + kararlar.
    record_tracks=True → her çıkış anında konum izlerinin (alt çözümlerin) tahminleri de
    kaydedilir (bütünlük izleme için):
      tracks[s]       : ŞİMDİKİ ana ilerletilmiş (x, P)       — gecikme farkındalıklı
      tracks_naive[s] : izin son güncellendiği andaki (x, P)  — gecikme yok sayılmış
    """
    ms = sorted(measurements, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))
    ids = sorted({m.sensor_id for m in ms if m.kind == "position"})
    vel_ids = sorted({m.sensor_id for m in ms if m.kind == "velocity"})
    arbiter = vel_ids[0] if vel_ids else None
    eng = ReliabilityFusion(ids, sigma_a, buffer_len, params, arbiter_id=arbiter)
    output_times = np.asarray(output_times, dtype=float)
    x_out = np.full((len(output_times), 4), np.nan)
    P_out = np.full((len(output_times), 4, 4), np.nan)
    c_out = {s: np.ones(len(output_times)) for s in ids}
    n_out = len(output_times)
    tracks = {s: (np.full((n_out, 4), np.nan), np.full((n_out, 4, 4), np.nan)) for s in ids}
    tracks_naive = {s: (np.full((n_out, 4), np.nan), np.full((n_out, 4, 4), np.nan)) for s in ids}
    hyp_names = ([f"{s} arızalı" for s in ids] + [f"{arbiter} arızalı"]) if eng.fuse_vel else []
    subsol = {h: (np.full((n_out, 4), np.nan), np.full((n_out, 4, 4), np.nan)) for h in hyp_names}
    i = 0
    for j, t in enumerate(output_times):
        while i < len(ms) and ms[i].t_arrival <= t + 1e-12:
            eng.receive(ms[i])
            i += 1
        est = eng.estimate_at(t)
        if est is not None:
            x_out[j], P_out[j] = est
        for s in ids:
            c_out[s][j] = eng.state[s].c
            if record_tracks and eng.tracks[s].kf is not None:
                kf = eng.tracks[s].kf
                xs, Ps = kf.predicted_at(max(t, kf.t))
                tracks[s][0][j], tracks[s][1][j] = xs, Ps
                tracks_naive[s][0][j], tracks_naive[s][1][j] = kf.x, kf.P
        if record_tracks and eng.fuse_vel:
            for h, (xs, Ps) in eng.subsolutions_at(t).items():
                subsol[h][0][j], subsol[h][1][j] = xs, Ps
    while i < len(ms):
        eng.receive(ms[i])
        i += 1
    out = {"t_out": output_times, "x": x_out, "P": P_out, "c": c_out,
           "decisions": dict(eng.decisions), "stats": dict(eng.stats), "engine": eng}
    if record_tracks:
        out["tracks"], out["tracks_naive"] = tracks, tracks_naive
        if eng.fuse_vel:
            out["subsolutions"] = subsol
    return out
