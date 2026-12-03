"""
F4 deneyi: tek sensör vs iki sensör füzyonu, GECİKME YOK (ideal) varsayımıyla.

Gecikmeler simülatörde üretilse de bu deneyde yok sayılır: her ölçüm t_meas anında
ulaşmış kabul edilir. Bu, F5'teki gecikme yöntemleri için ulaşılabilir üst sınırdır.
30 bağımsız tohum, aynı tohumlar tüm yöntemlerde ortak (adil karşılaştırma).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rsf.fusion import run_fusion_ideal
from rsf.metrics import nees, rmse_2d, truth_at
from rsf.motion_model import generate_piecewise_trajectory
from rsf.sensor_simulator import SensorConfig, simulate_sensors

SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]     # dönüş 10–15 s
DT = 0.01
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]
SEEDS = range(30)
SIGMA_A_VALUES = [0.5, 2.0]
OUT_DT = 0.01                     # çıkış ızgarası: 100 Hz
T_START = 1.0                     # ilk 1 s geçici rejim, değerlendirmeye girmez
CONFIGS = {"yalnız A": {"A"}, "yalnız B": {"B"}, "A + B": {"A", "B"}}


def main():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    t_out = np.arange(0, t[-1] + 1e-9, OUT_DT)
    p_true = truth_at(t_out, t, pos)
    v_true = truth_at(t_out, t, vel)
    x_true = np.hstack((p_true, v_true))
    eval_mask = t_out >= T_START
    turn_mask = eval_mask & (t_out >= 10) & (t_out <= 15)

    table = {}          # (σa, config) → dict of lists
    example = {}
    for sa in SIGMA_A_VALUES:
        for name, ids in CONFIGS.items():
            rows = {"pos": [], "turn": [], "vel": [], "anees": []}
            for seed in SEEDS:
                ms_all = simulate_sensors(SENSORS, t, pos, seed=seed)
                ms = [m for m in ms_all if m.sensor_id in ids]
                out = run_fusion_ideal(ms, sa, t_out)
                rows["pos"].append(rmse_2d(out["x"][:, :2], p_true, eval_mask))
                rows["turn"].append(rmse_2d(out["x"][:, :2], p_true, turn_mask))
                rows["vel"].append(rmse_2d(out["x"][:, 2:], v_true, eval_mask))
                rows["anees"].append(np.mean(nees(out["x"][eval_mask],
                                                  out["P"][eval_mask],
                                                  x_true[eval_mask])))
                if seed == 0:
                    example[(sa, name)] = out
            table[(sa, name)] = rows

    print(f"30 tohum, ortalama ± std. Değerlendirme: t ≥ {T_START} s, 100 Hz çıkış.\n")
    print(f"{'σa':>4} | {'yapılandırma':<10} | {'konum RMSE [m]':>15} | {'dönüş [m]':>12} | "
          f"{'hız RMSE [m/s]':>14} | {'ANEES (ideal 4)':>15}")
    print("-" * 90)
    for (sa, name), r in table.items():
        f = lambda k: f"{np.mean(r[k]):.3f} ± {np.std(r[k]):.3f}"
        print(f"{sa:4.1f} | {name:<10} | {f('pos'):>15} | {f('turn'):>12} | "
              f"{f('vel'):>14} | {np.mean(r['anees']):15.2f}")

    # ---- Grafikler ----
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))

    names = list(CONFIGS)
    width = 0.35
    xs = np.arange(len(names))
    for i, sa in enumerate(SIGMA_A_VALUES):
        means = [np.mean(table[(sa, n)]["pos"]) for n in names]
        stds = [np.std(table[(sa, n)]["pos"]) for n in names]
        ax[0].bar(xs + (i - 0.5) * width, means, width, yerr=stds, capsize=4,
                  label=f"σa = {sa}")
    ax[0].set_xticks(xs, names)
    ax[0].set(ylabel="konum RMSE [m]", title="30 tohum ortalaması (gecikme yok)")
    ax[0].legend()
    ax[0].grid(True, axis="y")

    for name in names:
        o = example[(0.5, name)]
        err = np.linalg.norm(o["x"][:, :2] - p_true, axis=1)
        ax[1].plot(t_out, err, lw=1, label=name)
    ax[1].axvspan(10, 15, color="grey", alpha=0.15, label="dönüş")
    ax[1].set(xlabel="t [s]", ylabel="|konum hatası| [m]",
              title="Örnek koşu (seed=0, σa=0.5)", ylim=(0, 4))
    ax[1].legend()
    ax[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f4_fusion_ideal.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
