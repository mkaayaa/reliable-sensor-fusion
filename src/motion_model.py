import numpy as np


def generate_constant_velocity(p0, v, duration, dt):
    """
    Sabit hızlı 2B hareket için gerçek yörünge üretir.

    p0       : başlangıç konumu [m], boyut (2,)
    v        : sabit hız [m/s], boyut (2,)
    duration : toplam süre [s]
    dt       : zaman adımı [s]

    Döndürür:
    t   : zaman dizisi, boyut (N,)
    pos : konumlar, boyut (N, 2)
    vel : hızlar, boyut (N, 2)
    """
    # 1) p0 ve v'yi NumPy dizisine çevir (float olarak)
    p0 = np.asarray(p0, dtype=float)
    v = np.asarray(v, dtype=float)

    # 2) Örnek sayısı: t=0 ve t=duration dahil
    N = int(round(duration / dt)) + 1

    # 3) Zaman dizisi: 0, dt, 2dt, ..., duration
    t = np.arange(N) * dt

    # 4) Konumlar: p(t) = p0 + v * t
    pos = p0 + t[:, None] * v

    # 5) Hızlar: her satırı v olan (N, 2) dizi
    vel = np.tile(v, (N, 1))

    return t, pos, vel