"""
Güvenilirlik tabanlı adaptif füzyon (F7a — iki konum sensörü).

Mimari
------
  İz-A, İz-B : her sensörün YALNIZ kendi ölçümleriyle çalışan CV-KF (OOSM, aynı σa)
  Ana filtre : tüm sensörleri birleştiren OOSM füzyonu; sensör s'nin ölçümü
               R_adaptif = R0 / max(c_s, ε) ile kullanılır

Özellikler (hepsi nedensel: yalnız o ana kadar ULAŞMIŞ paketler)
  öz-tutarlılık  : yeni ölçümün KENDİ izine göre NIS'i; son W paketin ortalaması
                   (sensör kendi geçmişinden aniden saptı mı?)
  çapraz tutarlılık : İz-A ile İz-B konumlarının Mahalanobis uzaklığı
                   d = Δpᵀ (P_A + P_B)⁻¹ Δp      (Δp = p_A − p_B, 2 serbestlik derecesi)
                   (iki sensör aynı yeri mi gösteriyor?)

Karar: AYRIŞMA OLAYI (episode) tabanlı
  Olay başlangıcı : d > T_çapraz en az T_süreklilik s boyunca (tek tük sıçramalar elenir)
  Suç ataması     : başlangıçtan T_hafıza s sonra BİR KEZ yapılır. [başlangıç − T_hafıza, şimdi]
                    aralığındaki paketlerin ORTALAMA öz-NIS'i (birikimli kanıt; H0 altında ≈ 2)
                    en büyük ve > T_suç olan sensör → ŞÜPHELİ, c = c_min (kilitli).
                    Aday yoksa olay "belirsiz" sayılır; olay bitene kadar yeni suç atanmaz.
                    (Neden? Arızanın başında arızalı sensörün kendi izi sıçrar; ayrışma ise bir
                    süre sonra büyür. Uzun bir olay sırasında sağlam sensördeki rastgele küçük
                    anomaliler yanlış suçlamaya yol açmasın.)
  Manevra         : iki iz birlikte saparken birbiriyle tutarlıysa d küçük kalır → olay yok.
  Gürültü kuralı  : bir sensörde son 2 s'de ≥ 8 öz-anomali, diğerinde hiç yok → o sensör
                    şüpheli (gürültü artışı izleri kalıcı ayrıştırmaz); anomaliler 1 s kesilince biter.
  Olay sonu       : d < T_düşük (histerezis) kesintisiz T_toparlanma s → şüpheli sensör
                    TOPARLANMA'ya geçer, c kademeli artar:
              c(t) = c_min + (1 − c_min)(1 − e^{−(t−t0)/τ}); c ≥ 0.95 → NORMAL
              Toparlanırken yeniden tetiklenirse → ŞÜPHELİ
  Şüpheli ilan edilince ana filtre tamponu güncel c ile yeniden işlenir (refresh).

İki sensörün temel sınırı: d büyük ama hiçbir sensörün öz-tutarlılığı bozulmamışsa
(yavaş kayma), suç atanamaz. Bu durum "tutarsız" olarak sayılır, ceza verilmez.
F7b'de hız sensörü (hakem) bu belirsizliği çözmek için eklenecek.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.delay_handling import DelayedFusion

NORMAL, SUSPECT, RECOVERING = "normal", "şüpheli", "toparlanma"


@dataclass(frozen=True)
class ReliabilityParams:
    window: int = 5               # öz-tutarlılık penceresi [paket]
    t_self: float = 4.64          # öz-anomali eşiği (ort. NIS): χ²(10)/5 %99 ≈ 23.21/5
    t_blame: float = 3.0          # suç için pencere içi ortalama öz-NIS en az bu olmalı (H0: ≈2)
    t_cross: float = 9.210        # ayrışma eşiği: χ²(2) %99
    t_cross_low: float = 3.0      # ayrışma bitiş eşiği (histerezis)
    t_persist: float = 0.3        # ayrışma bu kadar sürmeli ki olay başlasın [s]
    t_memory: float = 1.0         # suç penceresi: başlangıcın ±t_memory s çevresi
    t_recover: float = 1.0        # d < t_cross_low bu kadar sürerse olay biter [s]
    tau: float = 1.0              # toparlanma zaman sabiti [s]
    c_min: float = 0.02           # şüpheli sensörün güveni (R × 50)
    noise_window: float = 2.0     # sürekli öz-anomali penceresi [s]
    noise_count: int = 8          # pencerede en az bu kadar anomali → gürültü şüphesi
    use_noise_rule: bool = True
    use_self: bool = True         # ablasyon anahtarları
    use_cross: bool = True
    use_latch: bool = True


class _SensorState:
    def __init__(self, window):
        self.mode = NORMAL
        self.c = 1.0
        self.nis_window = deque(maxlen=window)
        self.anomalies = deque()      # (zaman, öz-NIS ortalaması) — eşik üstü olanlar
        self.nis_log = deque()        # (zaman, tek paket öz-NIS) — birikimli kanıt için
        self.recover_start = None
        self.reason = None            # "ayrışma" veya "gürültü"
        self.quiet_since = None


class ReliabilityFusion:
    """F7a: iki konum sensörü için güvenilirlik tabanlı adaptif füzyon (olay tabanlı karar)."""

    def __init__(self, sensor_ids, sigma_a, buffer_len=1.5, params=ReliabilityParams()):
        self.p = params
        self.ids = list(sensor_ids)
        self.state = {s: _SensorState(params.window) for s in self.ids}
        self.tracks = {s: DelayedFusion("oosm", sigma_a, buffer_len) for s in self.ids}
        self.main = DelayedFusion("oosm", sigma_a, buffer_len, r_scale_fn=self._r_scale)
        self.decisions = {}           # paket → işlendiği andaki güven ≥ 0.5 mi
        self.log = []                 # (t, sensor, c, mode, öz-ort, d)
        self.stats = {"suspect_events": 0, "ambiguous": 0, "episodes": 0}
        # ayrışma olayı (episode) durumu
        self.above_since = None
        self.below_since = None
        self.episode = False
        self.onset = None
        self.decided = False

    # ------------------------------------------------------------- özellikler
    def _r_scale(self, m):
        return 1.0 / max(self.state[m.sensor_id].c, 1e-6)

    def _self_nis(self, m):
        st = self.tracks[m.sensor_id].state_at(m.t_meas)
        if st is None:
            return None
        x, P = st
        r = m.z - x[:2]
        S = P[:2, :2] + m.R
        return float(r @ np.linalg.solve(S, r))

    def _cross_distance(self, t):
        if len(self.ids) < 2:
            return None
        a, b = self.ids[0], self.ids[1]
        sa, sb = self.tracks[a].state_at(t), self.tracks[b].state_at(t)
        if sa is None or sb is None:
            return None
        dp = sa[0][:2] - sb[0][:2]
        S = sa[1][:2, :2] + sb[1][:2, :2]
        return float(dp @ np.linalg.solve(S, dp))

    def _evidence(self, s, t0, t1):
        """[t0, t1] içindeki paketlerin ortalama öz-NIS'i (H0 altında ≈ 2). Birikimli kanıt."""
        vals = [v for (t, v) in self.state[s].nis_log if t0 <= t <= t1]
        return float(np.mean(vals)) if len(vals) >= 3 else 0.0

    # ------------------------------------------------------------- güven
    def _set_suspect(self, s, reason="ayrışma"):
        st = self.state[s]
        changed = st.mode != SUSPECT
        if changed:
            self.stats["suspect_events"] += 1
        if changed or reason == "ayrışma":       # ayrışma kararı gürültü kararından güçlüdür
            st.reason = reason
        st.mode, st.c, st.recover_start = SUSPECT, self.p.c_min, None
        return changed

    def _count(self, s, now):
        return sum(1 for (t, _) in self.state[s].anomalies if t >= now - self.p.noise_window)

    def _decide_noise(self, now):
        """
        Sürekli öz-anomali kuralı: bir sensörde anomaliler sık tekrarlanıyor, diğer(ler)inde
        hiç yoksa → o sensörün gürültüsü artmış. (Manevra iki sensörü birlikte etkiler.)
        """
        p, changed = self.p, False
        counts = {s: self._count(s, now) for s in self.ids}
        for s in self.ids:
            others_quiet = all(counts[o] == 0 for o in self.ids if o != s)
            st = self.state[s]
            if counts[s] >= p.noise_count and others_quiet:
                changed |= self._set_suspect(s, "gürültü")
                st.quiet_since = None
            elif st.mode == SUSPECT and st.reason == "gürültü":
                if counts[s] == 0:
                    st.quiet_since = st.quiet_since or now
                    if now - st.quiet_since >= p.t_recover:
                        self._release(s, now)
                else:
                    st.quiet_since = None
        return changed

    def _release(self, s, now):
        st = self.state[s]
        if st.mode == SUSPECT:
            if self.p.use_latch:
                st.mode, st.recover_start = RECOVERING, now
            else:
                st.mode, st.c = NORMAL, 1.0

    def _ramp(self, now):
        p = self.p
        for st in self.state.values():
            if st.mode == RECOVERING:
                st.c = p.c_min + (1 - p.c_min) * (1 - np.exp(-(now - st.recover_start) / p.tau))
                if st.c >= 0.95:
                    st.mode, st.c = NORMAL, 1.0

    # ------------------------------------------------------------- karar
    def _decide_cross(self, now, d):
        """Ayrışma olaylarını yönetir. Döndürür: yeni şüpheli ilan edildi mi."""
        p = self.p
        changed = False
        above = d is not None and d > p.t_cross
        below = d is not None and d < p.t_cross_low
        self.above_since = (self.above_since or now) if above else None
        self.below_since = (self.below_since or now) if below else None

        if not self.episode and above and now - self.above_since >= p.t_persist:
            self.episode, self.onset, self.decided = True, self.above_since, False
            self.stats["episodes"] += 1

        if self.episode and not self.decided and now >= self.onset + p.t_memory:
            self.decided = True
            if p.use_self:
                window = (self.onset - p.t_memory, now)
                score = {s: self._evidence(s, *window) for s in self.ids}
                cand = [s for s in self.ids if score[s] > p.t_blame]
                if cand:
                    changed |= self._set_suspect(max(cand, key=score.get))
                else:
                    self.stats["ambiguous"] += 1     # ayrışma var, suçlu belirsiz
            else:
                for s in self.ids:                   # yalnız çapraz: kimi suçlayacağını bilemez
                    changed |= self._set_suspect(s)

        ended = (self.episode and self.below_since is not None
                 and now - self.below_since >= (p.t_recover if p.use_latch else 0.0))
        if not p.use_latch and self.episode and not above:
            ended = True
        if ended:
            self.episode = False
            for s in self.ids:
                if self.state[s].reason != "gürültü":
                    self._release(s, now)
        return changed

    def _decide_self_only(self, sid, now, mean):
        """Ablasyon: yalnız öz-tutarlılık (manevrayı arızadan ayıramaz)."""
        if mean is not None and mean > self.p.t_self:
            return self._set_suspect(sid)
        st = self.state[sid]
        if st.mode == SUSPECT:
            self._release(sid, now)
        return False

    # ------------------------------------------------------------- ana döngü
    def receive(self, m):
        now, sid = m.t_arrival, m.sensor_id
        st = self.state[sid]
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
        # 2) çapraz tutarlılık (izler şimdiki ana göre)
        d = self._cross_distance(now)
        # 3) karar
        if self.p.use_cross:
            refresh = self._decide_cross(now, d)
            if self.p.use_self and self.p.use_noise_rule:
                refresh |= self._decide_noise(now)
        elif self.p.use_self:
            refresh = self._decide_self_only(sid, now, mean)
        else:
            refresh = False
        self._ramp(now)
        if refresh:
            self.main.refresh()               # tampondaki şüpheli paketleri geri al
        # 4) ana füzyon
        self.decisions[(sid, m.packet_id)] = st.c >= 0.5
        self.main.receive(m)
        self.log.append((now, sid, st.c, st.mode, mean, d))

    def estimate_at(self, t):
        return self.main.estimate_at(t)


def run_reliability_fusion(measurements, sigma_a, output_times, buffer_len=1.5,
                           params=ReliabilityParams()):
    """run_delayed_fusion ile aynı arayüz: gerçek zamanlı çıktılar + kararlar."""
    ms = sorted(measurements, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))
    ids = sorted({m.sensor_id for m in ms})
    eng = ReliabilityFusion(ids, sigma_a, buffer_len, params)
    output_times = np.asarray(output_times, dtype=float)
    x_out = np.full((len(output_times), 4), np.nan)
    P_out = np.full((len(output_times), 4, 4), np.nan)
    c_out = {s: np.ones(len(output_times)) for s in ids}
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
    while i < len(ms):
        eng.receive(ms[i])
        i += 1
    return {"t_out": output_times, "x": x_out, "P": P_out, "c": c_out,
            "decisions": dict(eng.decisions), "stats": dict(eng.stats), "engine": eng}
