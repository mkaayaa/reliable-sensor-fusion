"""
Çok sensörlü olay tabanlı füzyon (F4: gecikme YOK varsayımı).

Bu aşamada her ölçüm, alındığı anda (t_meas) filtreye ulaşmış kabul edilir. Bu,
gecikmenin olmadığı "ideal" durumdur ve F5'teki gecikme yöntemleri için üst sınır
(referans) görevi görür.

Çıkış ızgarası: filtre ölçüm anlarında güncellenir; ayrıca sabit aralıklı çıkış
anlarında (ör. 100 Hz) o ana kadar MEVCUT olan ölçümlerle tahmin üretir. Bir çıkış
anının tahmini hiçbir zaman gelecekteki ölçümü kullanmaz (nedensellik).
"""
import numpy as np

from src.kalman_filter import KalmanFilterCV


def run_fusion_ideal(measurements, sigma_a, output_times, vel_std=5.0):
    """
    measurements : Measurement listesi (bir veya birden çok sensör, sıra önemsiz)
    sigma_a      : süreç gürültüsü [m/s²]
    output_times : tahmin istenen anlar [s], artan sırada, boyut (M,)

    Döndürür: sözlük
        t_out : çıkış anları (M,)
        x     : çıkış tahminleri (M, 4); ilk ölçümden önceki anlar NaN
        P     : çıkış kovaryansları (M, 4, 4); ilk ölçümden önce NaN
        log   : her güncelleme için (sensor_id, t_meas, nis) listesi
    """
    ms = sorted(measurements, key=lambda m: (m.t_meas, m.sensor_id))
    output_times = np.asarray(output_times, dtype=float)
    n_out = len(output_times)
    x_out = np.full((n_out, 4), np.nan)
    P_out = np.full((n_out, 4, 4), np.nan)
    log = []

    kf = None
    i_meas = 0
    for j, t in enumerate(output_times):
        # t anına kadar (dahil) alınmış tüm ölçümleri işle
        while i_meas < len(ms) and ms[i_meas].t_meas <= t + 1e-12:
            m = ms[i_meas]
            if kf is None:
                kf = KalmanFilterCV.from_first_measurement(m.z, m.R, m.t_meas,
                                                           sigma_a, vel_std)
                log.append((m.sensor_id, m.t_meas, np.nan))
            else:
                kf.predict_to(m.t_meas)
                _, _, nis = kf.update(m.z, m.R)
                log.append((m.sensor_id, m.t_meas, nis))
            i_meas += 1

        if kf is not None:
            x_out[j], P_out[j] = kf.predicted_at(t)

    return {"t_out": output_times, "x": x_out, "P": P_out, "log": log}
