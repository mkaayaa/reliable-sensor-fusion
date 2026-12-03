"""
Sanal konum sensörleri.

Her sensör, gerçek yörüngeyi kendi örnekleme zamanlarında ölçer; ölçüme Gauss
gürültüsü ekler, her pakete rastgele bir iletim gecikmesi verir ve bazı paketleri
kaybeder. Gerçek konum ölçüm paketine KONULMAZ (veri sızıntısını önlemek için);
yalnızca gürültülü ölçüm z ve sensörün beyan ettiği nominal kovaryans R taşınır.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SensorConfig:
    """Bir sanal konum sensörünün parametreleri."""

    sensor_id: str
    rate_hz: float          # örnekleme frekansı [Hz]
    noise_std: float        # her eksende ölçüm gürültüsü std [m]
    delay_min: float        # en küçük iletim gecikmesi [s]
    delay_max: float        # en büyük iletim gecikmesi [s]
    dropout_prob: float = 0.0   # paket kaybı olasılığı [0, 1]
    time_offset: float = 0.0    # ilk örneğin zamanı [s] (sensörler aynı anda örneklemesin)
    kind: str = "position"      # "position" (konum [m]) veya "velocity" (hız [m/s], ör. odometri)

    @property
    def nominal_R(self):
        """Sensörün beyan ettiği ölçüm kovaryansı (konumda m², hızda (m/s)²), boyut (2, 2)."""
        return np.eye(2) * self.noise_std**2


@dataclass(frozen=True)
class Measurement:
    """Filtreye ulaşan tek bir ölçüm paketi."""

    sensor_id: str
    packet_id: int          # sensör içinde sıra numarası (kayıplar boşluk bırakır)
    t_meas: float           # ölçümün alındığı an [s]
    t_arrival: float        # paketin filtreye ulaştığı an [s]
    z: np.ndarray           # ölçülen değer, boyut (2,): konum [m] veya hız [m/s]
    R: np.ndarray           # nominal ölçüm kovaryansı, boyut (2, 2)
    kind: str = "position"  # ölçüm türü: "position" veya "velocity"

    @property
    def delay(self):
        return self.t_arrival - self.t_meas


def sample_times(config, t_end):
    """Sensörün t_end'e kadar (dahil) örnekleme anları [s]."""
    period = 1.0 / config.rate_hz
    n = int(np.floor((t_end - config.time_offset) / period + 1e-9)) + 1
    return config.time_offset + np.arange(n) * period


def simulate_sensor(config, t_truth, pos_truth, rng, vel_truth=None):
    """
    Tek bir sensörün ölçüm paketlerini üretir.

    t_truth   : gerçek yörüngenin zamanları [s], boyut (N,)
    pos_truth : gerçek konumlar [m], boyut (N, 2)
    rng       : np.random.Generator (tekrar üretilebilirlik için dışarıdan verilir)

    Döndürür: Measurement listesi (ölçüm zamanına göre sıralı, kayıplar çıkarılmış)
    """
    t_meas = sample_times(config, t_truth[-1])
    n = len(t_meas)

    # Gerçek değeri (konum ya da hız) örnekleme anlarına doğrusal ara değerleme ile taşı
    if config.kind == "velocity":
        if vel_truth is None:
            raise ValueError("Hız sensörü için vel_truth gerekli")
        source = vel_truth
    else:
        source = pos_truth
    true_at_meas = np.column_stack((
        np.interp(t_meas, t_truth, source[:, 0]),
        np.interp(t_meas, t_truth, source[:, 1]),
    ))

    # Rastgele sayılar sabit sırayla ve tüm örnekler için çekilir: böylece
    # örneğin dropout_prob değişse bile gürültü ve gecikme değerleri değişmez.
    noise = rng.normal(0.0, config.noise_std, size=(n, 2))
    delays = rng.uniform(config.delay_min, config.delay_max, size=n)
    dropped = rng.random(n) < config.dropout_prob

    z = true_at_meas + noise
    R = config.nominal_R

    measurements = []
    for k in range(n):
        if dropped[k]:
            continue
        measurements.append(Measurement(
            sensor_id=config.sensor_id,
            packet_id=k,
            t_meas=float(t_meas[k]),
            t_arrival=float(t_meas[k] + delays[k]),
            z=z[k],
            R=R,
            kind=config.kind,
        ))
    return measurements


def simulate_sensors(configs, t_truth, pos_truth, seed, vel_truth=None):
    """
    Birden çok sensörü simüle eder ve paketleri VARIŞ sırasına göre birleştirir.

    Her sensör, aynı ana tohumdan türetilen bağımsız bir rastgele sayı üretecini
    kullanır; bir sensör eklemek diğerlerinin gürültüsünü değiştirmez.
    """
    child_seeds = np.random.SeedSequence(seed).spawn(len(configs))
    all_measurements = []
    for config, child in zip(configs, child_seeds):
        rng = np.random.default_rng(child)
        all_measurements.extend(simulate_sensor(config, t_truth, pos_truth, rng, vel_truth))

    # Filtre paketleri geliş sırasıyla görür; eşitlikte ölçüm zamanı belirleyici
    all_measurements.sort(key=lambda m: (m.t_arrival, m.t_meas))
    return all_measurements
