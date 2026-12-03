"""
Sensör arızası enjeksiyonu (F6).

Arızalar, simülatörün ürettiği ölçüm paketlerine SONRADAN uygulanır. Sensör arızalı
olduğunu bilmez: paketteki nominal R DEĞİŞMEZ. Arıza etiketleri pakete konmaz; ayrı
bir sözlükte döner ve yalnızca değerlendirmede (ve ileride ML eğitiminde etiket olarak)
kullanılır — filtre/güvenilirlik modülü bu etiketleri asla görmez.

Arıza türleri (aktif aralık: t_start ≤ t_meas < t_end):
  bias   : sabit konum sapması          z ← z + b               b [m], (2,)
  drift  : zamanla büyüyen sapma        z ← z + ḃ·(t − t_start) ḃ [m/s], (2,)
  noise  : ek Gauss gürültüsü           z ← z + n, n ~ N(0, σ_ek² I)   σ_ek [m]
  outage : veri kesintisi               paket hiç ulaşmaz
  scale  : ölçek hatası (ör. odometride tekerlek çapı / kayma)   z ← (1 + k)·z
  clock  : zaman damgası arızası (saat ofseti / kayması). Ölçülen DEĞER doğrudur ama yanlış
           zamana etiketlenir:  t_meas ← t_meas + Δt₀ + ṙ·(t_meas − t_start)
           Δt₀ [s] sabit ofset, ṙ [s/s] saat hızı hatası (ör. −0.05 → saat %5 geri kalır).
           Varış zamanı (alıcının saati) doğrudur. Konum hatası ≈ hız × zaman hatası.
  congestion : ağ tıkanıklığı. Değer VE zaman damgası doğrudur; yalnız paket geç ulaşır:
           t_arrival ← t_arrival + d_ek + U[0, jitter]     d_ek [s]
           Saat arızasından farkı: gecikme imzası değişir ama ölçüm kendi etiketiyle tutarlıdır.
"""
from dataclasses import dataclass, replace

import numpy as np

FAULT_KINDS = ("bias", "drift", "noise", "outage", "scale", "clock", "congestion")


@dataclass(frozen=True)
class Fault:
    sensor_id: str
    kind: str
    t_start: float
    t_end: float
    vector: tuple = (0.0, 0.0)    # bias [m] veya drift hızı [m/s]
    extra_std: float = 0.0        # noise için ek gürültü std [m]
    scale: float = 0.0            # scale için k (0.2 → %20 fazla)
    clock_offset: float = 0.0     # clock için sabit zaman ofseti [s]
    clock_rate: float = 0.0       # clock için saat hızı hatası [s/s]
    extra_delay: float = 0.0      # congestion için ek gecikme [s]
    delay_jitter: float = 0.0     # congestion için ek gecikmenin rastgele kısmı U[0, jitter] [s]

    def __post_init__(self):
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"Bilinmeyen arıza türü: {self.kind}")
        if self.t_end <= self.t_start:
            raise ValueError("t_end > t_start olmalı")

    def active(self, m):
        return m.sensor_id == self.sensor_id and self.t_start <= m.t_meas < self.t_end


def apply_faults(measurements, faults, seed=0):
    """
    Döndürür: (arızalı paket listesi, etiketler)
      etiketler: {(sensor_id, packet_id): arıza türü veya None}
      — kesintiye uğrayan paketler listede yoktur, etikette "outage" olarak kalır.
    Gürültü arızası kendi rastgele üretecini kullanır (seed); temel gürültü değişmez.
    """
    rng = np.random.default_rng(seed)
    out, labels = [], {}
    for m in sorted(measurements, key=lambda m: (m.sensor_id, m.packet_id)):
        key = (m.sensor_id, m.packet_id)
        z = m.z.copy()
        t_meas = m.t_meas
        t_arrival = m.t_arrival
        kind = None
        dropped = False
        for f in faults:
            if not f.active(m):
                continue
            kind = f.kind if kind is None else f"{kind}+{f.kind}"
            if f.kind == "bias":
                z = z + np.asarray(f.vector, dtype=float)
            elif f.kind == "drift":
                z = z + np.asarray(f.vector, dtype=float) * (m.t_meas - f.t_start)
            elif f.kind == "noise":
                z = z + rng.normal(0.0, f.extra_std, size=2)
            elif f.kind == "scale":
                z = z * (1.0 + f.scale)
            elif f.kind == "clock":
                t_meas = t_meas + f.clock_offset + f.clock_rate * (m.t_meas - f.t_start)
            elif f.kind == "congestion":
                t_arrival = t_arrival + f.extra_delay + rng.uniform(0.0, f.delay_jitter)
            elif f.kind == "outage":
                dropped = True
        labels[key] = kind
        if not dropped:
            out.append(replace(m, z=z, t_meas=t_meas, t_arrival=t_arrival) if kind is not None else m)
    out.sort(key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))
    return out, labels


# ---------------------------------------------------------------------------
# Senaryo kütüphanesi (yörünge: 10 s düz, 10–15 s dönüş, 15–25 s düz)
# Arıza aralıkları bilerek dönüşle çakıştırıldı: manevra ile arıza ayırt edilebilmeli.
# ---------------------------------------------------------------------------

SCENARIOS = {
    "normal": [],
    "A bias": [Fault("A", "bias", 6.0, 16.0, vector=(4.0, 0.0))],
    "B bias": [Fault("B", "bias", 6.0, 16.0, vector=(0.0, 8.0))],
    "A drift": [Fault("A", "drift", 5.0, 20.0, vector=(0.4, 0.0))],     # 15 s'de 6 m
    "B gürültü": [Fault("B", "noise", 8.0, 18.0, extra_std=9.0)],
    "A kesinti": [Fault("A", "outage", 5.0, 15.0)],
    "birleşik": [
        Fault("A", "bias", 4.0, 9.0, vector=(0.0, -4.0)),
        Fault("B", "noise", 11.0, 19.0, extra_std=9.0),
        Fault("A", "outage", 17.0, 21.0),
    ],
}


def fault_window_mask(times, faults):
    """Herhangi bir arızanın aktif olduğu çıkış anları (değerlendirme maskesi)."""
    times = np.asarray(times)
    mask = np.zeros(len(times), dtype=bool)
    for f in faults:
        mask |= (times >= f.t_start) & (times < f.t_end)
    return mask
