"""
F6 deneyi: arıza senaryolarında temel çizgiler (baseline), 30 tohum.

Tümü OOSM (1.5 s tampon) ile gecikme yönetimi yapar; fark yalnızca ölçüm kabulündedir:
  sabit R      : her ölçüm nominal R ile kullanılır (arıza farkındalığı yok)
  NIS kapı %99 : NIS > 9.210 olan ölçüm atlanır  (χ²(2), %99)
  NIS kapı %95 : NIS > 5.991 olan ölçüm atlanır  (χ²(2), %95)

Arıza etiketleri yalnızca değerlendirmede kullanılır.
Bu tablo, F7'de geliştireceğimiz güvenilirlik tabanlı yöntemin geçmesi gereken çıtadır.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.delay_handling import run_delayed_fusion
from src.detection_metrics import detection_scores
from src.fault_injection import SCENARIOS, apply_faults, fault_window_mask
from src.metrics import nees, rmse_2d, truth_at
from src.motion_model import generate_piecewise_trajectory
from src.sensor_simulator import SensorConfig, simulate_sensors

SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]
DT = 0.01
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]
SEEDS = range(30)
SIGMA_A = 2.0
BUFFER = 1.5
OUT_DT = 0.01
T_START = 1.0
METHODS = {"sabit R": None, "NIS kapı %99": 9.210, "NIS kapı %95": 5.991}


def main():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    t_out = np.arange(0, t[-1] + 1e-9, OUT_DT)
    p_true, v_true = truth_at(t_out, t, pos), truth_at(t_out, t, vel)
    x_true = np.hstack((p_true, v_true))
    ev = t_out >= T_START

    results = {}
    example = {}
    t0 = time.perf_counter()
    for sc_name, faults in SCENARIOS.items():
        fw = ev & fault_window_mask(t_out, faults) if faults else None
        for m_name, gate in METHODS.items():
            r = {"pos": [], "fault": [], "anees": [], "prec": [], "rec": [], "far": []}
            for seed in SEEDS:
                ms_clean = simulate_sensors(SENSORS, t, pos, seed=seed)
                ms, labels = apply_faults(ms_clean, faults, seed=1000 + seed)
                out = run_delayed_fusion(ms, "oosm", SIGMA_A, t_out, BUFFER, gate)
                r["pos"].append(rmse_2d(out["x"][:, :2], p_true, ev))
                if fw is not None:
                    r["fault"].append(rmse_2d(out["x"][:, :2], p_true, fw))
                r["anees"].append(np.mean(nees(out["x"][ev], out["P"][ev], x_true[ev])))
                d = detection_scores(out["decisions"], labels)
                r["prec"].append(d["precision"])
                r["rec"].append(d["recall"])
                r["far"].append(d["false_alarm_rate"])
                if seed == 0:
                    example[(sc_name, m_name)] = out
            results[(sc_name, m_name)] = r
        print(f"  {sc_name:<10} tamam ({time.perf_counter() - t0:.0f} s)")

    print(f"\n30 tohum, σa={SIGMA_A}, OOSM tampon={BUFFER} s, ortalama değerler (± std konumda)\n")
    hdr = (f"{'senaryo':<10} | {'yöntem':<13} | {'konum RMSE [m]':>15} | {'arıza aralığı':>13} | "
           f"{'ANEES':>6} | {'kesinlik':>8} | {'duyarlılık':>10} | {'yanlış alarm':>12}")
    print(hdr)
    print("-" * len(hdr))
    for (sc, mn), r in results.items():
        pos_s = f"{np.mean(r['pos']):.3f} ± {np.std(r['pos']):.3f}"
        fault_s = f"{np.mean(r['fault']):.3f}" if r["fault"] else "—"
        prec = np.nanmean(r["prec"]) if not np.all(np.isnan(r["prec"])) else float("nan")
        rec = np.nanmean(r["rec"]) if not np.all(np.isnan(r["rec"])) else float("nan")
        fmt = lambda v: "—" if np.isnan(v) else f"{v:.1%}"
        print(f"{sc:<10} | {mn:<13} | {pos_s:>15} | {fault_s:>13} | {np.mean(r['anees']):6.2f} | "
              f"{fmt(prec):>8} | {fmt(rec):>10} | {fmt(np.nanmean(r['far'])):>12}")
        if mn == list(METHODS)[-1]:
            print()

    # ---- Grafikler ----
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    scen = list(SCENARIOS)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    width = 0.27
    xs = np.arange(len(scen))
    for i, mn in enumerate(METHODS):
        means = [np.mean(results[(s, mn)]["pos"]) for s in scen]
        stds = [np.std(results[(s, mn)]["pos"]) for s in scen]
        ax[0].bar(xs + (i - 1) * width, means, width, yerr=stds, capsize=3, label=mn)
    ax[0].set_xticks(xs, scen, rotation=20)
    ax[0].set(ylabel="konum RMSE [m]", title="Arıza senaryolarında temel çizgiler (30 tohum)")
    ax[0].legend()
    ax[0].grid(True, axis="y")

    sc = "B bias"
    for mn in METHODS:
        err = np.linalg.norm(example[(sc, mn)]["x"][:, :2] - p_true, axis=1)
        ax[1].plot(t_out, err, lw=1, label=mn)
    for f in SCENARIOS[sc]:
        ax[1].axvspan(f.t_start, f.t_end, color="red", alpha=0.08, label="arıza")
    ax[1].axvspan(10, 15, color="grey", alpha=0.15, label="dönüş")
    ax[1].set(xlabel="t [s]", ylabel="|konum hatası| [m]", title=f"Örnek: {sc} (seed=0)",
              ylim=(0, 4))
    ax[1].legend()
    ax[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f6_fault_baselines.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
