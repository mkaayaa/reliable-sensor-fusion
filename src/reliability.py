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
from dataclasses import dataclass, replace

import numpy as np

from src.delay_handling import DelayedFusion

NORMAL, SUSPECT, RECOVERING = "normal", "şüpheli", "toparlanma"


@dataclass(frozen=True)
class ReliabilityParams:
    window: int = 5               # öz-tutarlılık penceresi [paket]
    t_self: float = 4.64          # öz-anomali eşiği (ort. NIS): χ²(10)/5 %99 ≈ 23.21/5
    t_blame: float = 3.0
    c_last_resort: float = 0.1    # diğer tüm konum sensörleri sustuysa şüpheliye verilen asgari güven
    t_stale: float = 0.5          # bu süredir paket gelmeyen sensör "sustu" sayılır [s]
    t_blame_ratio: float = 1.3    # suçlu, ikinci adayın kanıtının en az bu katı olmalı; değilse belirsiz
                                  # (manevra + arıza çakışınca sağlam sensör de geçici tutarsızlaşır)          # suç için pencere içi ortalama öz-NIS en az bu olmalı (H0: ≈2)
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
    # --- F7b: hız sensörü hakem (C) ---
    arb_window: float = 5.0       # yer değiştirme karşılaştırma penceresi W [s]
    arb_lag: float = 1.0          # karşılaştırma bu kadar geçmişte yapılır [s] (gecikmeli
                                  # konum paketleri gelmiş olsun; iz belirsizliği küçük kalsın)
    t_arb: float = 7.0            # hakem tutarsızlık eşiği (ayar tohumlarında seçildi)
    t_arb_low: float = 3.0        # hakem tutarlılık eşiği
    arb_rule_window: float = 2.0  # hakem kuralı için kayan ortalama penceresi [s]
    use_arbiter: bool = True
    # --- F7c: zaman alanı izleme (gecikme imzası) ---
    timing_warmup: float = 3.0    # sensörün olağan gecikme aralığı bu süre boyunca öğrenilir [s]
    timing_margin: float = 0.1    # öğrenilen aralığa eklenen pay [s]
    timing_window: int = 10       # son kaç paket
    timing_frac: float = 0.5      # bu oranın üstü aralık dışındaysa → zaman şüphesi
    use_timing: bool = True
    # --- F7d: hız sensörü ana füzyona ve bütünlük alt çözümlerine dahil ---
    fuse_velocity: bool = False   # True: C ana füzyona girer; SS için 3 hipotez alt çözümü kurulur
                                  #   A arızalı → B+C, B arızalı → A+C, C arızalı → A+B
    vel_fde: bool = True          # (fuse_velocity) C'yi C'siz çözüme (A+B) karşı sına; tutarsızsa ana
                                  # füzyondan dışla (arıza tespiti ve dışlama, FDE)
    vel_fde_window: int = 10      # ayrım istatistiği penceresi (C paketi sayısı, 20 Hz → 0.5 s)
    t_vel_fde: float = 4.61       # pencere ort. bunu aşarsa dışla (χ²(2) %90 düzeyi; örnekler ilişkili
                                  # olduğundan olasılık anlamı yalnız nominaldir; ayar tohumlarıyla seçildi)
    vel_fde_d_max: float = 1.0    # A–B çapraz mesafesi bunun altındaysa (A,B uyumlu) C suçlanabilir
    t_vel_fde_low: float = 2.0    # altına inince (t_recover boyunca) C geri alınır
    vel_r_inflation: float = 1.0  # C ana füzyonda R × bu katsayı ile kullanılır (temkinli füzyon)
    timing_repair: bool = True    # True: saat hatasını kestir ve zaman damgasını DÜZELT
                                  # False: sensörü şüpheli say ve dışla (ablasyon)
    repair_window: int = 10       # saat ofseti kestirimi için son kaç paket
    timing_hyp_test: object = None  # zaman olayında saat hatası / ağ tıkanıklığı ayrımı.
                                    # None = otomatik: yalnız fuse_velocity açıkken (güçlü referans
                                    # B+C var). C'siz referans (B izi, σ = 3 m) ayrım için zayıf:
                                    # ayar tohumlarında saat kaymasını 0.84 → 0.92 m'ye kötüleştirdi.
    llr_window: int = 40          # LLR penceresi (paket)
    t_llr: float = 3.0            # Σ ½(NIS_etiket − NIS_düzeltilmiş) > t_llr → saat hatası
    c_repair: float = 0.5         # düzeltilmiş paketlerin güveni (düzeltme belirsizliği için)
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
        self.delay_seen = []          # ısınma süresinde görülen gecikmeler
        self.delay_range = None       # öğrenilen olağan gecikme aralığı (min, max)
        self.first_arrival = None
        self.delay_flags = deque(maxlen=10)
        self.delay_nominal = None     # ısınmada öğrenilen ortalama gecikme
        self.recent_delays = deque(maxlen=10)
        self.repairing = False        # zaman damgası onarım modu
        self.clock_offset_est = 0.0
        self.clock_hyp = False        # zaman olayında "saat hatası" hipotezi kabul edildi mi
        self.impossible_seen = False  # olay içinde imkânsız paket görüldü mü (→ kesin saat hatası)
        self.timing_llr = deque()     # (saat vs ağ) log-olabilirlik oranı katkıları
        self.recover_start = None
        self.last_arrival = None      # son paket varış anı (son çare kuralı için)
        self.reason = None            # "ayrışma", "gürültü" veya "hakem"
        self.released_at = None       # son serbest bırakılma anı (hakem bekleme süresi için)
        self.quiet_since = None


class ReliabilityFusion:
    """F7a: iki konum sensörü için güvenilirlik tabanlı adaptif füzyon (olay tabanlı karar)."""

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
        self.tracks = {s: DelayedFusion("oosm", sigma_a, buffer_len) for s in self.ids}
        self.main = DelayedFusion("oosm", sigma_a, buffer_len, r_scale_fn=self._r_scale)
        self.fuse_vel = params.fuse_velocity and arbiter_id is not None and params.use_arbiter
        self.hyp_test = self.fuse_vel if params.timing_hyp_test is None else bool(params.timing_hyp_test)
        if self.fuse_vel:
            # bütünlük alt çözümleri (her biri bir sensörü dışlar)
            # alt çözümler C'ye ANA ile aynı güveni verir → iç içe (nested) yapı korunur
            self.aided = {s: DelayedFusion("oosm", sigma_a, buffer_len, r_scale_fn=self._r_scale_vel)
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

    # ------------------------------------------------------------- özellikler
    def _r_scale_vel(self, m):
        return self._r_scale(m) if m.kind == "velocity" else 1.0

    def _refresh_aided(self):
        for e in self.aided.values():
            e.refresh()

    def _r_scale(self, m):
        if m.kind == "velocity":                   # hakem sağlıksızsa hız ölçümüne güvenme
            base = self.p.vel_r_inflation
            ok = self.arb_ok and not (self.fuse_vel and self.vel_excluded)
            return base if ok else base / self.p.c_min
        st = self.state[m.sensor_id]
        c = st.c * (self.p.c_repair if st.repairing and st.clock_hyp else 1.0)
        if c < self.p.c_last_resort and self._others_silent(m.sensor_id):
            c = self.p.c_last_resort               # son çare: gürültülü veri, hiç veriden iyidir
        return 1.0 / max(c, 1e-6)

    def _others_silent(self, sid):
        """Diğer konum sensörlerinin HEPSİ t_stale'dir paket göndermediyse True (ör. kesinti)."""
        for o in self.ids:
            if o == sid:
                continue
            last = self.state[o].last_arrival
            if last is not None and self.now - last <= self.p.t_stale:
                return False
        return True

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

    # ------------------------------------------------------------- hakem (F7b)
    def _record_tracks(self, now):
        for s in self.ids:
            st = self.tracks[s].state_at(now)
            if st is not None:
                self.track_log[s].append((now, st[0][:2].copy(), st[1][:2, :2].copy()))

    def _track_at_log(self, s, t):
        """Kayıtlı iz geçmişinde t'den önceki en yakın kayıt (o anda bilinen tahmin)."""
        best = None
        for rec in self.track_log[s]:
            if rec[0] <= t:
                best = rec
            else:
                break
        return best

    def _arbiter_scores(self):
        """
        Her konum izi için hakem tutarsızlığı:
          Δp_s = p_s(t1) − p_s(t0)            iz yer değiştirmesi
          Δp_C = Σ v_C,k · Δt_k                hız sensörünün integrali (ölü hesap)
          D_s  = (Δp_s − Δp_C)ᵀ Σ⁻¹ (Δp_s − Δp_C),  Σ = P_s(t1) + P_s(t0) + R_C·Σ Δt_k²
        t1 = son hız ölçümü anı − gecikme payı, t0 = t1 − W.
        """
        if len(self.c_log) < 3:
            return None
        t1 = self.c_log[-1][0] - self.p.arb_lag
        t0 = t1 - self.p.arb_window
        samples = [(t, z) for (t, z) in self.c_log if t0 < t <= t1]
        if len(samples) < 3 or self.c_log[0][0] > t0:
            return None
        disp, var_c, prev = np.zeros(2), 0.0, t0
        for t, z in samples:
            dt = t - prev
            disp += z * dt
            var_c += dt * dt
            prev = t
        scores = {}
        for s in self.ids:
            rec0 = self._track_at_log(s, t0)
            st1 = self.tracks[s].state_at(t1)
            if rec0 is None or st1 is None:
                return None
            dps = st1[0][:2] - rec0[1]
            Sig = st1[1][:2, :2] + rec0[2] + self.c_R * var_c
            e = dps - disp
            scores[s] = float(e @ np.linalg.solve(Sig, e))
        return scores

    def _arb_mean(self, s, t0, t1):
        vals = [v for (t, v) in self.arb_log[s] if t0 <= t <= t1]
        return float(np.mean(vals)) if len(vals) >= 3 else None

    def _decide_arbiter(self, now, d):
        """
        Hakem kuralları:
          • Hakem sağlığı: tüm konum izleri hakemle tutarsız AMA birbirleriyle tutarlıysa (d küçük)
            → sorun hakemde (ör. tekerlek kayması/ölçek hatası) → hakem devre dışı.
          • Kayma kuralı: bir iz hakemle sürekli tutarsız, diğer(ler)i tutarlı → o sensör şüpheli
            (iki sensörle atanamayan yavaş kaymayı yakalamak için).
        """
        p, changed = self.p, False
        w0 = now - p.arb_rule_window
        means = {s: self._arb_mean(s, w0, now) for s in self.ids}
        if any(v is None for v in means.values()):
            self._release_arbiter_suspects(now)    # hakem karar veremiyor → kararı bırak
            return False
        all_bad = all(v > p.t_arb for v in means.values())
        all_good = all(v < p.t_arb_low for v in means.values())
        any_cooling = any(self._cooling(s, now) for s in self.ids)
        if self.arb_ok and all_bad and not any_cooling and (d is None or d < p.t_cross):
            self.arb_ok = False
            self.arb_quiet_since = None
            self.stats["arbiter_faults"] += 1
        elif not self.arb_ok:
            if all_good:
                self.arb_quiet_since = self.arb_quiet_since or now
                if now - self.arb_quiet_since >= p.t_recover:
                    self.arb_ok = True
            else:
                self.arb_quiet_since = None
        if not self.arb_ok:
            self._release_arbiter_suspects(now)
            return False
        for s in self.ids:
            others_ok = all(means[o] < p.t_arb_low for o in self.ids if o != s)
            st = self.state[s]
            if means[s] > p.t_arb and others_ok and not self._cooling(s, now):
                changed |= self._set_suspect(s, "hakem")
                st.quiet_since = None
            elif st.mode == SUSPECT and st.reason == "hakem":
                if means[s] < p.t_arb_low:
                    st.quiet_since = st.quiet_since or now
                    if now - st.quiet_since >= p.t_recover:
                        self._release(s, now)
                else:
                    st.quiet_since = None
        return changed

    def _cooling(self, s, now):
        """Sensör yakın zamanda serbest bırakıldı/toparlanıyor: hakem penceresi eski sıçramayı
        hâlâ içeriyor olabilir → hakem bu sensör hakkında güvenilir değil."""
        st, p = self.state[s], self.p
        recent = st.released_at is not None and now - st.released_at < p.arb_window + p.arb_lag
        return recent or st.mode == RECOVERING

    def _release_arbiter_suspects(self, now):
        """Hakem verisi yok / hakem sağlıksız: hakem kararıyla şüpheli olanları t_recover sonra bırak."""
        for s in self.ids:
            st = self.state[s]
            if st.mode == SUSPECT and st.reason == "hakem":
                st.quiet_since = st.quiet_since or now
                if now - st.quiet_since >= self.p.t_recover:
                    self._release(s, now)

    # ------------------------------------------------------------- zaman alanı (F7c)
    def _timing_check(self, m):
        """
        Gecikme imzası izleme (zaman alanı). Döndürür: (işlenecek paket veya None, şüphe değişti mi).

        Algılama (ölçülen değerden bağımsız):
          • İmkânsız paket: t_meas > t_arrival → sensörün saati ileri gitmiş.
          • Olağan dışı gecikme: ısınmada öğrenilen [min, max] (± pay) dışına düşen paket oranı
            son W pakette ≥ eşik → saat kaymış olabilir.
        Tepki:
          • timing_repair=True (önerilen): değer doğru, yalnız zaman etiketi yanlış. Saat hatası
            görünen gecikmenin olağan ortalamadan sapmasından kestirilir ve düzeltilir:
                ê = ort(son gecikmeler) − μ_olağan,     t_düzeltilmiş = t_meas + ê
            Düzeltilmiş paket hafifçe azaltılmış güvenle (c_repair) kullanılır.
          • timing_repair=False (ablasyon): sensör şüpheli ilan edilir, imkânsız paketler atılır.
        Varsayım/sınır: olağan gecikme dağılımı durağandır. Ağ tıkanıklığı gibi gerçek gecikme
        değişimleri de saat hatası sanılabilir.
        """
        p, st = self.p, self.state[m.sensor_id]
        now, delay = m.t_arrival, m.t_arrival - m.t_meas
        if st.first_arrival is None:
            st.first_arrival = now

        if st.delay_range is None:                       # ısınma: olağan gecikmeyi öğren
            if delay < -1e-6:
                self.stats["impossible_packets"] += 1
                return None, False
            st.delay_seen.append(delay)
            if now - st.first_arrival >= p.timing_warmup and len(st.delay_seen) >= 5:
                st.delay_range = (min(st.delay_seen), max(st.delay_seen))
                st.delay_nominal = float(np.mean(st.delay_seen))
                st.delay_flags = deque(maxlen=p.timing_window)
                st.recent_delays = deque(maxlen=p.repair_window)
            return m, False

        lo, hi = st.delay_range
        impossible = delay < -1e-6
        if impossible:
            self.stats["impossible_packets"] += 1
        st.delay_flags.append(impossible or not (lo - p.timing_margin <= delay <= hi + p.timing_margin))
        st.recent_delays.append(delay)
        frac = np.mean(st.delay_flags) if len(st.delay_flags) == st.delay_flags.maxlen else 0.0
        fault = impossible or frac >= p.timing_frac

        if not p.timing_repair:                          # ablasyon: dışla
            changed = False
            if fault:
                if st.mode != SUSPECT:
                    self.stats["timing_events"] += 1
                changed = self._set_suspect(m.sensor_id, "zaman")
                st.quiet_since = None
            elif st.mode == SUSPECT and st.reason == "zaman":
                if frac == 0.0:
                    st.quiet_since = st.quiet_since or now
                    if now - st.quiet_since >= p.t_recover:
                        self._release(m.sensor_id, now)
                else:
                    st.quiet_since = None
            return (None if impossible else m), changed

        # önerilen: zaman damgasını onar
        if fault and not st.repairing:
            st.repairing = True
            st.clock_hyp = not self.hyp_test
            st.impossible_seen = False
            st.timing_llr = deque(maxlen=p.llr_window)
            self.stats["timing_events"] += 1
        if st.repairing:
            st.clock_offset_est = float(np.mean(st.recent_delays)) - st.delay_nominal
            if frac == 0.0 and abs(st.clock_offset_est) < p.timing_margin / 2:
                st.quiet_since = st.quiet_since or now
                if now - st.quiet_since >= p.t_recover:
                    st.repairing, st.clock_offset_est = False, 0.0
                    st.clock_hyp = False
            else:
                st.quiet_since = None
        if not st.repairing:
            return (None if impossible else m), False
        t_fixed = min(m.t_meas + st.clock_offset_est, m.t_arrival)
        if self.hyp_test and not st.clock_hyp:
            st.impossible_seen |= impossible
            llr = self._timing_llr(m, t_fixed)
            if llr is not None:
                st.timing_llr.append(llr)
            if st.impossible_seen or sum(st.timing_llr) > p.t_llr:
                st.clock_hyp = True              # kanıt saat hatasını gösteriyor → onarıma geç
                self.stats["clock_decisions"] += 1
                self.clock_decision_log.append((m.sensor_id, now))
                return replace(m, t_meas=t_fixed), True
            return m, False                      # (şimdilik) ağ gecikmesi: etiket doğru, OOSM halleder
        return replace(m, t_meas=t_fixed), False

    def _timing_llr(self, m, t_fixed):
        """
        Saat hatası (H_s) mı, ağ tıkanıklığı (H_a) mı? Değer zamanı ele verir:
        paket, bu sensörü İÇERMEYEN bir referans çözümle iki zaman etiketinde karşılaştırılır.
            H_a: z, etiketteki t_meas ile tutarlı     NIS_a = ν(t_meas)ᵀ S⁻¹ ν(t_meas)
            H_s: z, düzeltilmiş t_fixed ile tutarlı   NIS_s = ν(t_fixed)ᵀ S⁻¹ ν(t_fixed)
            log-olabilirlik oranı ≈ ½ (NIS_a − NIS_s)   (Gauss; det farkı ihmal)
        Hareket yokken iki hipotez ayırt edilemez — ama o zaman zaman hatası da zararsızdır.
        Referans: F7d'de diğer sensör + C (aided), yoksa diğer sensörün izi.
        """
        others = [o for o in self.ids if o != m.sensor_id]
        if not others:
            return None
        ref = self.aided[others[0]] if self.fuse_vel else self.tracks[others[0]]
        a, b = ref.state_at(m.t_meas), ref.state_at(t_fixed)
        if a is None or b is None:
            return None
        nis = []
        for x, P in (a, b):
            nu = m.z - x[:2]
            nis.append(float(nu @ np.linalg.solve(P[:2, :2] + m.R, nu)))
        return 0.5 * (nis[0] - nis[1])

    # ------------------------------------------------------------- güven
    def _set_suspect(self, s, reason="ayrışma"):
        st = self.state[s]
        changed = st.mode != SUSPECT
        if changed:
            self.stats["suspect_events"] += 1
        if changed or reason in ("ayrışma", "zaman"):   # bu kararlar gürültü kararından güçlüdür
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
            st.released_at = now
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
            arb_choice = None
            if self.arbiter_id is not None and self.arb_ok:
                means = {s: self._arb_mean(s, self.onset - p.t_memory, now) for s in self.ids}
                if all(v is not None for v in means.values()):
                    bad = [s for s in self.ids if means[s] > p.t_arb]
                    if len(bad) == 1 and not self._cooling(bad[0], now):
                        arb_choice = bad[0]
            if arb_choice is not None:
                self.stats["arbiter_decisions"] += 1
                changed |= self._set_suspect(arb_choice)
            elif p.use_self:
                window = (self.onset - p.t_memory, now)
                score = {s: self._evidence(s, *window) for s in self.ids}
                cand = [s for s in self.ids if score[s] > p.t_blame]
                ranked = sorted(score.values(), reverse=True)
                clear = len(ranked) < 2 or ranked[0] >= p.t_blame_ratio * ranked[1]
                if cand and clear:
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
                if self.state[s].reason not in ("gürültü", "hakem", "zaman"):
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
        self._ramp(now)
        if refresh or timing_changed:
            self.main.refresh()               # tampondaki şüpheli paketleri geri al
            if self.fuse_vel:
                self.main_noC.refresh()
        # 4) ana füzyon (+ F7d alt çözümleri)
        self.decisions[(sid, m.packet_id)] = st.c >= 0.5
        self.main.receive(m)
        if self.fuse_vel:
            self.aided[sid].receive(m)
            self.main_noC.receive(m)
        self.log.append((now, sid, st.c, st.mode, mean, d))

    def _receive_arbiter(self, m):
        now = m.t_arrival
        self.c_R = m.R
        self.c_log.append((m.t_meas, m.z.copy()))
        horizon = now - 3 * self.p.arb_window - 5.0
        while self.c_log and self.c_log[0][0] < horizon:
            self.c_log.popleft()
        for s in self.ids:
            while self.track_log[s] and self.track_log[s][0][0] < horizon:
                self.track_log[s].popleft()
            while self.arb_log[s] and self.arb_log[s][0][0] < horizon:
                self.arb_log[s].popleft()
        scores = self._arbiter_scores()
        if scores is not None:
            for s, v in scores.items():
                self.arb_log[s].append((now, v))
        d = self._cross_distance(now)
        was_ok = self.arb_ok
        refresh = self._decide_arbiter(now, d) if scores is not None else False
        self._ramp(now)
        if self.fuse_vel and was_ok and not self.arb_ok:
            refresh = True                     # hakem bozuldu: tampondaki hız ölçümlerini geri al
        if refresh:
            self.main.refresh()
            if self.fuse_vel:
                self.main_noC.refresh()
                if not self.arb_ok or was_ok != self.arb_ok:
                    self._refresh_aided()
        self.decisions[(m.sensor_id, m.packet_id)] = self.arb_ok
        if self.fuse_vel:
            if self.p.vel_fde and self._vel_fde(m, d):
                self.main.refresh()            # tampondaki C ölçümlerini yeni güvenle yeniden işle
                self._refresh_aided()
            self.main.receive(m)
            for s in self.ids:
                self.aided[s].receive(m)

    def _vel_fde(self, m, d):
        """
        F7d: füzyona giren hız sensörünün arıza tespiti ve dışlanması (FDE).
        "C arızalı" hipotezinin çözüm ayrımı testi (RAIM'deki FDE mantığı), konum alanında:
            Δx = x̂_ana − x̂_C'siz ,  ΔP = P_C'siz − P_ana ,  T = Δxᵀ ΔP⁻¹ Δx   (≈ χ²(2))
        Pencere ortalaması t_vel_fde'yi aşarsa VE A ile B birbiriyle uyumluysa (d < vel_fde_d_max:
        bozuk olan konum sensörlerinden biri değil) C ana füzyondan dışlanır.
        Neden hız alanında değil? C'siz çözümün hız belirsizliği (P_vv) büyük olduğundan %20'lik
        ölçek hatası anlık hız NIS'inde görünmez (denendi: NIS ort. < 4); hata konumda BİRİKİR.
        Neden ana çözüme karşı C-NIS değil? C ana çözümü kendine çeker (kendini doğrulama).
        """
        now = m.t_arrival
        a_, b_ = self.main.state_at(now), self.main_noC.state_at(now)
        if a_ is None or b_ is None:
            return False
        dx = a_[0][:2] - b_[0][:2]                       # çözüm ayrımı (solution separation)
        dP = b_[1][:2, :2] - a_[1][:2, :2]               # ayrımın kovaryansı (iç içe çözümler)
        w, V = np.linalg.eigh(0.5 * (dP + dP.T))
        w = np.maximum(w, 1e-6)
        self.vel_nis.append(float(dx @ (V @ np.diag(1 / w) @ V.T) @ dx))
        if len(self.vel_nis) < self.vel_nis.maxlen:
            return False
        p = self.p
        mean = float(np.mean(self.vel_nis))
        consistent = d is None or d < p.vel_fde_d_max
        if not self.vel_excluded:
            if mean > p.t_vel_fde and consistent:
                self.vel_bad_since = self.vel_bad_since or now
                if now - self.vel_bad_since >= p.t_persist:
                    self.vel_excluded, self.vel_quiet_since = True, None
                    self.stats["vel_exclusions"] += 1
                    return True
            else:
                self.vel_bad_since = None
        else:
            if mean < p.t_vel_fde_low:
                self.vel_quiet_since = self.vel_quiet_since or now
                if now - self.vel_quiet_since >= p.t_recover:
                    self.vel_excluded, self.vel_bad_since = False, None
                    return True
            else:
                self.vel_quiet_since = None
        return False

    def estimate_at(self, t):
        return self.main.estimate_at(t)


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
            engines = {f"{s} arızalı": eng.aided[o] for s in ids for o in ids if o != s}
            engines[f"{arbiter} arızalı"] = eng.main_noC
            for h, e in engines.items():
                if e.kf is not None:
                    xs, Ps = e.kf.predicted_at(max(t, e.kf.t))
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
