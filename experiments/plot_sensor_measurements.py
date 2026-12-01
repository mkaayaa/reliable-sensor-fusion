from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.motion_model import generate_piecewise_trajectory
from src.sensor_simulator import SensorConfig, simulate_sensors

# Gerçek yörünge: 10 s düz → 5 s'de 90° sola dönüş → 10 s düz
SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]
DT = 0.01
SEED = 42

# K10: A hassas ama gecikmeli, B gürültülü ama hızlı ulaşan
SENSORS = [
    SensorConfig("A", rate_hz=10, noise_std=1.0, delay_min=0.3, delay_max=1.0,
                 dropout_prob=0.1),
    SensorConfig("B", rate_hz=10, noise_std=3.0, delay_min=0.0, delay_max=0.1,
                 dropout_prob=0.1, time_offset=0.05),
]
COLORS = {"A": "tab:blue", "B": "tab:orange"}


def main():
    t, pos, _ = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    measurements = simulate_sensors(SENSORS, t, pos, seed=SEED)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1) Gerçek yörünge ve ölçümler
    axes[0].plot(pos[:, 0], pos[:, 1], "k-", lw=2, label="gerçek yörünge")
    for sid in ("A", "B"):
        z = np.array([m.z for m in measurements if m.sensor_id == sid])
        marker = "o" if sid == "A" else "x"
        axes[0].plot(z[:, 0], z[:, 1], marker, ms=3, alpha=0.6,
                     color=COLORS[sid], label=f"sensör {sid}")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Ölçümler (gürültülü)")
    axes[0].axis("equal")
    axes[0].legend()
    axes[0].grid(True)

    # 2) Her paketin gecikmesi
    for sid in ("A", "B"):
        ms = [m for m in measurements if m.sensor_id == sid]
        axes[1].plot([m.t_meas for m in ms], [m.delay * 1000 for m in ms], ".",
                     color=COLORS[sid], label=f"sensör {sid}")
    axes[1].set_xlabel("ölçüm zamanı t_meas [s]")
    axes[1].set_ylabel("gecikme [ms]")
    axes[1].set_title("Paket gecikmeleri")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f2_sensor_measurements.png", dpi=150)

    # Kısa özet
    for sid in ("A", "B"):
        n = sum(m.sensor_id == sid for m in measurements)
        print(f"Sensör {sid}: {n} paket ulaştı")
    t_meas_arrival_order = np.array([m.t_meas for m in measurements])
    print("Sıra dışı gelen paket sayısı:", int(np.sum(np.diff(t_meas_arrival_order) < 0)))

    plt.show()


if __name__ == "__main__":
    main()
