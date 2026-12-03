"""
ReliableFusion — sistemi kullanmak için tek giriş noktası (canlı akış arayüzü).

    from src.fusion_api import ReliableFusion
    fusion = ReliableFusion(profile="F7d")            # 2 konum sensörü (A, B) + hız sensörü (C)
    for paket in akış:                                # paketler VARIŞ sırasıyla
        fusion.receive(paket)
        out = fusion.output(t_şimdi)                  # her istendiğinde
        out.position, out.pl, out.alarm, out.trust    # konum, koruma seviyesi, alarm, güvenler

Profiller
---------
  "F7d"       (önerilen) C ana füzyonda; çözüm ayrımı 3 hipotezle (A / B / C arızalı);
              C için arıza tespiti ve dışlama; saat hatası onarımı + saat/ağ ayrımı
  "F7c"       C yalnız hakem (füzyona girmez); çözüm ayrımı 2 hipotezle (A / B arızalı)
  "katmansız" taban çizgisi: yalnız gecikme yönetimi (OOSM), koruma seviyesi kovaryanstan.
              DİKKAT: arıza altında yanıltır (deneylerde HMI ≈ %33); karşılaştırma içindir.

Koruma seviyesi (PL) her output() çağrısında çevrimiçi hesaplanır: ana çözüm ve alt çözümler
aynı ana taşınır (gecikme farkındalığı), sonra integrity.protection_levels uygulanır. Deneylerde
toplu olarak hesaplanan PL ile birebir aynıdır (tests/test_fusion_api.py).

Sınırlar: 2B, sabit hız modeli; tam olarak 2 konum sensörü (+ isteğe bağlı 1 hız sensörü);
eşikler simülasyondaki sensörlere göre ayarlı (gerçek sensörde R ve gecikme aralığı girilmeli).
"""
from dataclasses import dataclass, field, replace

import numpy as np

from src.delay_handling import DelayedFusion
from src.integrity import k_from_prob, protection_levels
from src.reliability import ReliabilityFusion, ReliabilityParams
from src.sensor_simulator import Measurement

PROFILES = {
    "F7d": ReliabilityParams(fuse_velocity=True),
    "F7c": ReliabilityParams(),
    "katmansız": None,
}


@dataclass
class FusionOutput:
    t: float                       # çıktı anı [s]
    position: np.ndarray           # [px, py] [m]
    velocity: np.ndarray           # [vx, vy] [m/s]
    P: np.ndarray                  # 4×4 durum kovaryansı
    pl: float                      # yatay koruma seviyesi [m]: "hatam büyük olasılıkla bundan küçük"
    alarm: bool                    # True: alt çözümler ana çözümle tutarsız → bu çıktıya güvenme
    available: bool                # PL < alert_limit ve alarm yok (alert_limit verildiyse)
    trust: dict = field(default_factory=dict)       # sensör → güven c ∈ [c_min, 1]
    modes: dict = field(default_factory=dict)       # sensör → "normal" / "şüpheli" / "toparlanma"
    velocity_excluded: bool = False                 # (F7d) hız sensörü ana füzyondan dışlandı mı
    clock_repair: dict = field(default_factory=dict)  # sensör → kestirilen saat ofseti [s] (onarımda)


class ReliableFusion:
    def __init__(self, position_sensors=("A", "B"), velocity_sensor="C", profile="F7d",
                 sigma_a=2.0, buffer_len=1.5, p_fa=1e-3, p_md=1e-3, p_int=1e-3,
                 alert_limit=None, **overrides):
        """
        position_sensors : konum sensörlerinin kimlikleri (tam olarak 2)
        velocity_sensor  : hız sensörünün kimliği (yoksa None → F7d yerine F7c davranışı)
        profile          : "F7d" (önerilen), "F7c" veya "katmansız"
        sigma_a          : sabit hız modelinin ivme belirsizliği [m/s²]
        p_fa, p_md, p_int: yanlış alarm, kaçırma ve bütünlük olasılıkları (PL için)
        alert_limit      : uyarı sınırı AL [m]; verilirse output().available hesaplanır
        **overrides      : ReliabilityParams alanlarını değiştirir (ör. t_llr=6.0)
        """
        if profile not in PROFILES:
            raise ValueError(f"Bilinmeyen profil {profile!r}; seçenekler: {list(PROFILES)}")
        if len(position_sensors) != 2:
            raise ValueError("Şu an tam olarak 2 konum sensörü desteklenir "
                             "(hipotez başına tek alt çözüm).")
        self.profile = profile
        self.pos_ids = list(position_sensors)
        self.vel_id = velocity_sensor
        self.p_fa, self.p_md, self.p_int = p_fa, p_md, p_int
        self.alert_limit = alert_limit
        if profile == "katmansız":
            if overrides:
                raise ValueError("'katmansız' profil parametre almaz.")
            self.engine = DelayedFusion("oosm", sigma_a, buffer_len)
            self.params = None
        else:
            params = replace(PROFILES[profile], **overrides) if overrides else PROFILES[profile]
            self.params = params
            self.engine = ReliabilityFusion(self.pos_ids, sigma_a, buffer_len, params,
                                            arbiter_id=velocity_sensor)
        self._last_arrival = -np.inf

    # ----------------------------------------------------------------- giriş
    def receive(self, m: Measurement):
        """Bir paketi işle. Paketler VARIŞ sırasıyla verilmelidir (t_arrival artan)."""
        if m.t_arrival < self._last_arrival - 1e-12:
            raise ValueError("Paketler varış sırasıyla verilmeli (t_arrival geriye gitti).")
        known = set(self.pos_ids) | ({self.vel_id} if self.vel_id else set())
        if m.sensor_id not in known:
            raise ValueError(f"Tanımsız sensör {m.sensor_id!r}; tanımlılar: {sorted(known)}")
        self._last_arrival = m.t_arrival
        self.engine.receive(m)

    # ----------------------------------------------------------------- çıkış
    def output(self, t):
        """t anındaki tahmin ve bütünlük. Henüz filtre başlamadıysa None."""
        est = self.engine.estimate_at(t)
        if est is None:
            return None
        x, P = est
        x0, P0 = x[:2][None], P[:2, :2][None]
        if self.profile == "katmansız":
            pl = float(k_from_prob(self.p_int) * np.sqrt(np.max(np.linalg.eigvalsh(P[:2, :2]))))
            alarm = False
            extra = {}
        else:
            subs = [(xs[:2][None], Ps[:2, :2][None])
                    for xs, Ps in self.engine.subsolutions_at(t).values()]
            PL, al, _ = protection_levels(x0, P0, subs, self.p_fa, self.p_md, self.p_int)
            pl, alarm = float(PL[0]), bool(al[0])
            eng = self.engine
            extra = {
                "trust": {s: eng.state[s].c for s in self.pos_ids},
                "modes": {s: eng.state[s].mode for s in self.pos_ids},
                "velocity_excluded": bool(eng.fuse_vel and eng.vel_excluded),
                "clock_repair": {s: eng.state[s].clock_offset_est for s in self.pos_ids
                                 if eng.state[s].repairing},
            }
        available = (not alarm and pl < self.alert_limit) if self.alert_limit else not alarm
        return FusionOutput(t=float(t), position=x[:2].copy(), velocity=x[2:].copy(), P=P.copy(),
                            pl=pl, alarm=alarm, available=available, **extra)

    # ----------------------------------------------------------------- kolaylık
    def run(self, measurements, output_times):
        """Bir paket listesini varış sırasıyla işler; her çıktı anında output() döndürür."""
        ms = sorted(measurements, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))
        outs, i = [], 0
        for t in np.asarray(output_times, dtype=float):
            while i < len(ms) and ms[i].t_arrival <= t + 1e-12:
                self.receive(ms[i])
                i += 1
            outs.append(self.output(t))
        return outs


def read_measurements_csv(path):
    """
    CSV'den paket okur. Başlık satırı zorunlu, sütunlar:
        sensor_id, t_meas, t_arrival, z1, z2, sigma, kind
      kind  : "position" (z = [x, y] m, sigma m) veya "velocity" (z = [vx, vy] m/s, sigma m/s)
      sigma : ölçüm standart sapması; R = sigma² · I
    t_meas: sensörün kendi zaman damgası (yanlış olabilir — sistem bunu izler)
    t_arrival: paketin alıcıya ulaştığı an (alıcının saati, doğru kabul edilir)
    """
    import csv
    out, counters = [], {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["sensor_id"].strip()
            kind = row.get("kind", "position").strip() or "position"
            if kind not in ("position", "velocity"):
                raise ValueError(f"Bilinmeyen tür {kind!r} (position / velocity)")
            sig = float(row["sigma"])
            k = counters.get(sid, 0)
            counters[sid] = k + 1
            out.append(Measurement(sid, k, float(row["t_meas"]), float(row["t_arrival"]),
                                   np.array([float(row["z1"]), float(row["z2"])]),
                                   np.eye(2) * sig ** 2, kind=kind))
    return out
