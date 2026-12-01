"""
F3 deneyi: tek sensör (A), gecikme YOK, paket kaybı YOK.
Amaç: standart KF'nin düz gidişte ve dönüşte nasıl davrandığını ve σa (süreç
gürültüsü) seçiminin etkisini görmek. Gerçek yörünge yalnızca hata hesabında kullanılır.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.kalman_filter import run_single_sensor
from src.motion_model import generate_piecewise_trajectory
from src.sensor_simulator import SensorConfig, simulate_sensor

SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]   # dönüş: 10–15 s
DT = 0.01
SEED = 42
SIGMA_A_VALUES = [0.1, 0.5, 2.0]                    # m/s²
SENSOR = SensorConfig("A", rate_hz=10, noise_std=1.0, delay_min=0.0, delay_max=0.0)
SKIP = 10                                            # ilk 1 s: başlangıç geçici rejimi
CHI2_2_95 = 5.991                                    # χ²(2) %95 eşiği


def rmse(err):
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))


def main():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    ms = simulate_sensor(SENSOR, t, pos, np.random.default_rng(SEED))
    raw = np.array([m.z for m in ms])
    t_m = np.array([m.t_meas for m in ms])
    true_p = np.column_stack((np.interp(t_m, t, pos[:, 0]), np.interp(t_m, t, pos[:, 1])))
    true_v = np.column_stack((np.interp(t_m, t, vel[:, 0]), np.interp(t_m, t, vel[:, 1])))
    turn = (t_m >= 10) & (t_m <= 15)
    keep = np.arange(len(t_m)) >= SKIP

    print(f"Ham ölçüm konum RMSE: {rmse((raw - true_p)[keep]):.3f} m\n")
    print(f"{'σa':>5} | {'konum RMSE':>10} | {'düz':>6} | {'dönüş':>6} | "
          f"{'hız RMSE':>8} | {'NIS>%95 oranı':>13}")
    print("-" * 66)

    results = {}
    for sa in SIGMA_A_VALUES:
        out = run_single_sensor(ms, sigma_a=sa)
        ep = out["x"][:, :2] - true_p
        ev = out["x"][:, 2:] - true_v
        nis = out["nis"]
        exceed = np.mean(nis[keep] > CHI2_2_95)
        print(f"{sa:5.1f} | {rmse(ep[keep]):10.3f} | {rmse(ep[keep & ~turn]):6.3f} | "
              f"{rmse(ep[keep & turn]):6.3f} | {rmse(ev[keep]):8.3f} | {exceed:13.1%}")
        results[sa] = (out, ep)

    # ---- Grafikler (σa = 0.5 ayrıntılı, diğerleri karşılaştırma) ----
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    out, ep = results[0.5]

    ax[0, 0].plot(pos[:, 0], pos[:, 1], "k-", lw=2, label="gerçek")
    ax[0, 0].plot(raw[:, 0], raw[:, 1], ".", ms=3, alpha=0.4, label="ölçüm A")
    ax[0, 0].plot(out["x"][:, 0], out["x"][:, 1], "r-", lw=1.2, label="KF (σa=0.5)")
    ax[0, 0].set(xlabel="x [m]", ylabel="y [m]", title="Yörünge")
    ax[0, 0].axis("equal")
    ax[0, 0].legend()
    ax[0, 0].grid(True)

    sigma_px = np.sqrt(out["P"][:, 0, 0])
    ax[0, 1].plot(t_m, ep[:, 0], "r-", label="px hatası")
    ax[0, 1].fill_between(t_m, -2 * sigma_px, 2 * sigma_px, alpha=0.2, label="±2σ (P'den)")
    ax[0, 1].axvspan(10, 15, color="grey", alpha=0.15, label="dönüş")
    ax[0, 1].set(xlabel="t [s]", ylabel="hata [m]", title="x konum hatası ve belirsizlik (σa=0.5)",
                 ylim=(-3, 3))
    ax[0, 1].legend()
    ax[0, 1].grid(True)

    for sa in SIGMA_A_VALUES:
        o, e = results[sa]
        ax[1, 0].plot(t_m, np.linalg.norm(e, axis=1), lw=1, label=f"σa={sa}")
    ax[1, 0].axvspan(10, 15, color="grey", alpha=0.15)
    ax[1, 0].set(xlabel="t [s]", ylabel="|konum hatası| [m]", title="σa karşılaştırması",
                 ylim=(0, 3))
    ax[1, 0].legend()
    ax[1, 0].grid(True)

    ax[1, 1].plot(t_m, out["nis"], ".", ms=3, label="NIS (σa=0.5)")
    ax[1, 1].axhline(CHI2_2_95, color="r", ls="--", label="χ²(2) %95 = 5.991")
    ax[1, 1].axvspan(10, 15, color="grey", alpha=0.15)
    ax[1, 1].set(xlabel="t [s]", ylabel="NIS", title="İnovasyon tutarlılığı")
    ax[1, 1].legend()
    ax[1, 1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f3_single_sensor_kf.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
