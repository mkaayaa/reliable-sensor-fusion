"""
ReliabilityFusion parametreleri ve sensör durumu.

Parametre grupları (ayrıntı alan yorumlarında; varsayılanlar ayar tohumları 100–109'da seçildi)
------------------------------------------------------------------------------------------------
  Güven / suçlama (F7a, F7f) : window, t_self*, t_blame, t_blame_ratio, t_cross, t_cross_low,
                               t_persist, t_memory, t_recover, tau, c_min, noise_*, c_last_resort,
                               t_stale
  Hakem (F7b)                : arb_window, arb_lag, t_arb, t_arb_low, arb_rule_window, use_arbiter
  Zaman izleme (F7c, F7e)    : timing_warmup, timing_margin, timing_window, timing_frac, use_timing,
                               timing_repair, repair_window, c_repair, timing_hyp_test,
                               llr_window, t_llr
  Hız füzyonu + FDE (F7d)    : fuse_velocity, vel_fde, vel_fde_window, t_vel_fde, vel_fde_d_max,
                               t_vel_fde_low, vel_r_inflation
  Ablasyon anahtarları       : use_self, use_cross, use_latch, use_noise_rule

  * Duyarlılık analizi (F7h, R3): 9 ana eşikten 8'i ±%50 değişimde RMSE'yi en fazla ±%5 oynatır.
    Tek kritik eşik t_self'tir (×0.5 → RMSE +%30). HMI hiçbir ayarda 0'dan çıkmadı.
  Hazır profiller için rsf/fusion_api.py: PROFILES ("F7d" önerilen, "F7c", "katmansız").
"""
from collections import deque
from dataclasses import dataclass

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
    vel_r_inflation: float = 1.0
    # --- F7j: mutlak tutarlılık kapısı (yalnız fuse_velocity) ---
    ref_gate: bool = True         # hakem kararlarını, sensörü İÇERMEYEN mutlak referansa (diğer konum
                                  # sensörü + C) karşı sına: hakem yalnız DEĞİŞİMİ (yer değiştirme)
                                  # görür; sabit bias pencereden çıkınca kör kalır, arıza bitişindeki
                                  # geri sıçramayı da yeni arıza sanabilir
    ref_window: int = 10          # referans NIS penceresi [paket]
    t_ref: float = 6.0            # hakem suçlaması için referans NIS ortalaması en az bu olmalı
    t_ref_low: float = 3.0
    nested_trust: bool = True     # (F7j) alt çözümler KONUM sensörlerine de ana çözümle aynı güveni
                                  # verir: "B arızalı" = ana − B (A'nın güveni dahil). Aksi hâlde A
                                  # şüpheliyken A+C alt çözümü ana çözümden "daha bilgili" görünür,
                                  # ΔP pozitif tanımlı olmaktan çıkar ve yanlış alarm üretir        # hakem şüphesinin kalkması için referans NIS ortalaması bunun altında  # C ana füzyonda R × bu katsayı ile kullanılır (temkinli füzyon)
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
        self.ref_nis = deque(maxlen=10)   # (F7j) mutlak referansa göre NIS (pencere ReliabilityFusion'da)
        self.last_arrival = None      # son paket varış anı (son çare kuralı için)
        self.reason = None            # "ayrışma", "gürültü" veya "hakem"
        self.released_at = None       # son serbest bırakılma anı (hakem bekleme süresi için)
        self.quiet_since = None
