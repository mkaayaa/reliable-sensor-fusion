"""
F5 deneyi: gecikmeli paketlerde üç yöntemin karşılaştırılması (30 tohum).

Referanslar:
  ideal      : gecikme yokmuş gibi (ulaşılamaz üst sınır, F4)
  yalnız B   : yalnızca hızlı ama gürültülü sensörü kullanmak
Yöntemler:
  naive      : ölçümü varış anında alınmış sanmak
  reject     : sıra dışı geleni atmak
  oosm 0.5 s : kısa tamponla geri sar / yeniden oynat
  oosm 1.5 s : en büyük gecikmeden (1.0 s) uzun tamponla geri sar / yeniden oynat
Tüm yöntemlerde aynı tohumlar ve aynı paketler kullanılır. Tahminler gerçek zamanlıdır.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rsf.delay_handling import run_delayed_fusion
from rsf.fusion import run_fusion_ideal
from rsf.metrics import nees, rmse_2d, truth_at
from rsf.motion_model import generate_piecewise_trajectory
from rsf.sensor_simulator import SensorConfig, simulate_sensors

SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]
DT = 0.01
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]
SEEDS = range(30)
SIGMA_A = 2.0                      # F4'te füzyonun tutarlı çalıştığı değer
OUT_DT = 0.01
T_START = 1.0


def run_method(name, ms, t_out):
    if name == "ideal":
        return run_fusion_ideal(ms, SIGMA_A, t_out), None
    if name == "yalnız B":
        b = [m for m in ms if m.sensor_id == "B"]
        return run_delayed_fusion(b, "oosm", SIGMA_A, t_out, buffer_len=1.5), "B"
    if name == "naive":
        return run_delayed_fusion(ms, "naive", SIGMA_A, t_out), None
    if name == "reject":
        return run_delayed_fusion(ms, "reject", SIGMA_A, t_out), None
    if name == "oosm 0.5 s":
        return run_delayed_fusion(ms, "oosm", SIGMA_A, t_out, buffer_len=0.5), None
    if name == "oosm 1.5 s":
        return run_delayed_fusion(ms, "oosm", SIGMA_A, t_out, buffer_len=1.5), None
    raise ValueError(name)


METHOD_NAMES = ["ideal", "yalnız B", "naive", "reject", "oosm 0.5 s", "oosm 1.5 s"]


def main():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    t_out = np.arange(0, t[-1] + 1e-9, OUT_DT)
    p_true, v_true = truth_at(t_out, t, pos), truth_at(t_out, t, vel)
    x_true = np.hstack((p_true, v_true))
    ev = t_out >= T_START
    turn = ev & (t_out >= 10) & (t_out <= 15)

    res = {n: {"pos": [], "turn": [], "vel": [], "anees": [], "used": [], "rej": [],
               "time": []} for n in METHOD_NAMES}
    example = {}
    for seed in SEEDS:
        ms = simulate_sensors(SENSORS, t, pos, seed=seed)
        for name in METHOD_NAMES:
            t0 = time.perf_counter()
            out, only = run_method(name, ms, t_out)
            elapsed = time.perf_counter() - t0
            r = res[name]
            r["pos"].append(rmse_2d(out["x"][:, :2], p_true, ev))
            r["turn"].append(rmse_2d(out["x"][:, :2], p_true, turn))
            r["vel"].append(rmse_2d(out["x"][:, 2:], v_true, ev))
            r["anees"].append(np.mean(nees(out["x"][ev], out["P"][ev], x_true[ev])))
            n_avail = len(ms) if only is None else sum(m.sensor_id == only for m in ms)
            st = out.get("stats", {"used": n_avail, "rejected": 0})
            r["used"].append(st["used"] / n_avail)
            r["rej"].append(st["rejected"] / n_avail)
            r["time"].append(elapsed)
            if seed == 0:
                example[name] = out

    print(f"30 tohum, σa = {SIGMA_A}, ortalama ± std, gerçek zamanlı tahmin, t ≥ {T_START} s\n")
    hdr = (f"{'yöntem':<11} | {'konum RMSE [m]':>15} | {'dönüş [m]':>13} | "
           f"{'hız RMSE':>13} | {'ANEES':>6} | {'kullanılan':>10} | {'reddedilen':>10} | "
           f"{'süre [ms]':>9}")
    print(hdr)
    print("-" * len(hdr))
    for name in METHOD_NAMES:
        r = res[name]
        f = lambda k: f"{np.mean(r[k]):.3f} ± {np.std(r[k]):.3f}"
        print(f"{name:<11} | {f('pos'):>15} | {f('turn'):>13} | {f('vel'):>13} | "
              f"{np.mean(r['anees']):6.2f} | {np.mean(r['used']):10.1%} | "
              f"{np.mean(r['rej']):10.1%} | {1000 * np.mean(r['time']):9.1f}")

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    means = [np.mean(res[n]["pos"]) for n in METHOD_NAMES]
    stds = [np.std(res[n]["pos"]) for n in METHOD_NAMES]
    colors = ["grey", "tab:orange", "tab:red", "tab:purple", "tab:cyan", "tab:green"]
    ax[0].bar(METHOD_NAMES, means, yerr=stds, capsize=4, color=colors)
    ax[0].set(ylabel="konum RMSE [m]", title=f"Gecikme yöntemleri (30 tohum, σa={SIGMA_A})")
    ax[0].grid(True, axis="y")
    ax[0].tick_params(axis="x", rotation=20)

    for name, c in zip(METHOD_NAMES, colors):
        if name in ("yalnız B",):
            continue
        err = np.linalg.norm(example[name]["x"][:, :2] - p_true, axis=1)
        ax[1].plot(t_out, err, lw=1, color=c, label=name)
    ax[1].axvspan(10, 15, color="grey", alpha=0.15, label="dönüş")
    ax[1].set(xlabel="t [s]", ylabel="|konum hatası| [m]", title="Örnek koşu (seed=0)",
              ylim=(0, 3))
    ax[1].legend(ncol=2)
    ax[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f5_delay_methods.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
