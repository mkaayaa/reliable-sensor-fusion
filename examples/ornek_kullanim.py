"""
Sistemi kullanmanın en kısa yolu (F7d profili).

  python -m examples.ornek_kullanim

1) Simülasyonla bir paket akışı üretir (A'da 6–16 s arası 4 m bias arızası) ve CSV'ye yazar.
   Kendi verin varsa bu adımı atla; aynı sütunlarla bir CSV hazırla.
2) CSV'yi okur, paketleri VARIŞ sırasıyla ReliableFusion'a verir.
3) Her saniye konumu, koruma seviyesini (PL), alarmı ve sensör güvenlerini yazdırır.
"""
from pathlib import Path

import numpy as np

from rsf.fault_injection import Fault, apply_faults
from rsf.fusion_api import ReliableFusion, read_measurements_csv
from rsf.motion_model import generate_piecewise_trajectory
from rsf.sensor_simulator import SensorConfig, simulate_sensors

CSV = Path("results") / "ornek_paketler.csv"


def make_demo_csv():
    t, pos, vel = generate_piecewise_trajectory([0, 0], 2.0, 0.0,
                                                [(10, 0.0), (5, np.pi / 10), (10, 0.0)], 0.01)
    sensors = [SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
               SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
               SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025,
                            kind="velocity")]
    ms, _ = apply_faults(simulate_sensors(sensors, t, pos, seed=0, vel_truth=vel),
                         [Fault("A", "bias", 6.0, 16.0, vector=(4.0, 0.0))], seed=1000)
    CSV.parent.mkdir(exist_ok=True)
    with open(CSV, "w", encoding="utf-8") as f:
        f.write("sensor_id,t_meas,t_arrival,z1,z2,sigma,kind\n")
        for m in ms:
            f.write(f"{m.sensor_id},{m.t_meas:.4f},{m.t_arrival:.4f},{m.z[0]:.4f},{m.z[1]:.4f},"
                    f"{float(np.sqrt(m.R[0, 0])):.3f},{m.kind}\n")
    return pos, t


def main():
    pos, t = make_demo_csv()
    packets = read_measurements_csv(CSV)
    fusion = ReliableFusion(profile="F7d", alert_limit=10.0)
    print(f"{len(packets)} paket okundu ({CSV}). A sensöründe 6–16 s arası 4 m bias var.\n")
    print(f"{'t [s]':>5} | {'konum [m]':>16} | {'hata [m]':>8} | {'PL [m]':>6} | alarm | "
          f"{'güven A':>7} | {'güven B':>7} | durum A")
    for out in fusion.run(packets, np.arange(1.0, 25.0001, 1.0)):
        if out is None:
            continue
        true = pos[np.searchsorted(t, out.t)]
        err = np.linalg.norm(out.position - true)       # gerçek hata yalnız simülasyonda bilinir
        print(f"{out.t:5.1f} | ({out.position[0]:6.2f}, {out.position[1]:6.2f}) | {err:8.2f} | "
              f"{out.pl:6.2f} | {'EVET ' if out.alarm else 'hayır'} | {out.trust['A']:7.2f} | "
              f"{out.trust['B']:7.2f} | {out.modes['A']}")


if __name__ == "__main__":
    main()
