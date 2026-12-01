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


def generate_constant_turn(p0, speed, heading0, omega, duration, dt):
    """
    Sabit süratle dairesel dönüş için gerçek yörünge üretir (analitik çözüm).

    p0       : başlangıç konumu [m], boyut (2,)
    speed    : sürat [m/s]
    heading0 : başlangıç yönü [rad], +x ekseninden saat yönünün tersine
    omega    : dönüş hızı [rad/s], pozitif = sola dönüş, 0 = düz gidiş
    duration : toplam süre [s]
    dt       : zaman adımı [s]

    Döndürür: t (N,), pos (N, 2), vel (N, 2)

    Matematik:
        θ(t)  = θ0 + ω t
        v(t)  = s [cos θ, sin θ]
        px(t) = px0 + (s/ω) [sin θ(t) − sin θ0]
        py(t) = py0 + (s/ω) [cos θ0 − cos θ(t)]
    """
    p0 = np.asarray(p0, dtype=float)
    N = int(round(duration / dt)) + 1
    t = np.arange(N) * dt

    heading = heading0 + omega * t
    vel = speed * np.column_stack((np.cos(heading), np.sin(heading)))

    if abs(omega) < 1e-12:
        # Dönüş yok: düz hareket (s/ω ifadesinde sıfıra bölmeyi önler)
        pos = p0 + t[:, None] * vel[0]
    else:
        r = speed / omega
        pos = np.empty((N, 2))
        pos[:, 0] = p0[0] + r * (np.sin(heading) - np.sin(heading0))
        pos[:, 1] = p0[1] + r * (np.cos(heading0) - np.cos(heading))

    return t, pos, vel


def generate_piecewise_trajectory(p0, speed, heading0, segments, dt):
    """
    Düz gidiş ve dönüş bölümlerini uç uca ekleyerek sürekli bir yörünge üretir.

    p0       : başlangıç konumu [m], boyut (2,)
    speed    : sürat [m/s], tüm bölümlerde sabit
    heading0 : başlangıç yönü [rad]
    segments : [(süre [s], omega [rad/s]), ...] listesi; omega=0 → düz gidiş
    dt       : zaman adımı [s]

    Her bölüm, bir öncekinin bittiği konum ve yönden başlar; böylece konum,
    hız ve yön bölüm geçişlerinde sıçrama yapmaz.

    Döndürür: t (N,), pos (N, 2), vel (N, 2)
    """
    p_start = np.asarray(p0, dtype=float)
    heading = float(heading0)
    t_offset = 0.0

    t_parts, pos_parts, vel_parts = [], [], []

    for i, (duration, omega) in enumerate(segments):
        t_seg, pos_seg, vel_seg = generate_constant_turn(
            p_start, speed, heading, omega, duration, dt
        )

        # İlk bölüm hariç, ilk örnek bir önceki bölümün son örneğiyle aynı
        # anı temsil eder; tekrarlamamak için atlanır.
        start = 0 if i == 0 else 1
        t_parts.append(t_seg[start:] + t_offset)
        pos_parts.append(pos_seg[start:])
        vel_parts.append(vel_seg[start:])

        # Bir sonraki bölümün başlangıç durumu
        actual_duration = t_seg[-1]          # yuvarlanmış gerçek süre
        p_start = pos_seg[-1]
        heading = heading + omega * actual_duration
        t_offset = t_offset + actual_duration

    t = np.concatenate(t_parts)
    pos = np.concatenate(pos_parts)
    vel = np.concatenate(vel_parts)
    return t, pos, vel
