"""
F7b deneyi: hız sensörü hakem (C) eklenince güvenilirlik katmanı ne kazanıyor?

Sensörler: A, B (konum) + C (hız, odometri benzeri: 20 Hz, σ = 0.1 m/s, 0–20 ms gecikme).
C ana füzyona GİRMEZ; yalnızca hakemlik yapar (sıcak yedek).
Senaryolar: F6 kütüphanesi + C'nin kendisinin arızalandığı iki senaryo.

Tohumlar: ayar 100–109, sağlamlık 200–219, raporlanan test 0–29.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rsf.delay_handling import run_delayed_fusion
from rsf.detection_metrics import detection_scores
from rsf.fault_injection import SCENARIOS, Fault, apply_faults, fault_window_mask
from rsf.metrics import nees, rmse_2d, truth_at
from rsf.motion_model import generate_piecewise_trajectory
from rsf.reliability import ReliabilityParams, run_reliability_fusion
from rsf.sensor_simulator import SensorConfig, simulate_sensors

SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]
DT = 0.01
POS_SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]
ARBITER = SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025,
                       kind="velocity")
TEST_SEEDS = range(30)
SIGMA_A = 2.0
BUFFER = 1.5
OUT_DT = 0.01
T_START = 1.0

SCEN = dict(SCENARIOS)
SCEN["C ölçek"] = [Fault("C", "scale", 6.0, 16.0, scale=0.2)]
SCEN["A drift + C ölçek"] = [Fault("A", "drift", 5.0, 20.0, vector=(0.4, 0.0)),
                             Fault("C", "scale", 12.0, 22.0, scale=0.2)]

METHODS = ["sabit R", "NIS kapı %95", "F7a (A+B)", "F7b (A+B+C hakem)"]


def _truth():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    return t, pos, vel, np.arange(0, t[-1] + 1e-9, OUT_DT)


def run_one(args):
    sc, seed = args
    t, pos, vel, t_out = _truth()
    p_true, v_true = truth_at(t_out, t, pos), truth_at(t_out, t, vel)
    x_true = np.hstack((p_true, v_true))
    ev = t_out >= T_START
    faults = SCEN[sc]
    pos_faults = [f for f in faults if f.sensor_id != "C"]
    fw = ev & fault_window_mask(t_out, pos_faults) if pos_faults else None
    ms, labels = apply_faults(
        simulate_sensors(POS_SENSORS + [ARBITER], t, pos, seed=seed, vel_truth=vel),
        faults, seed=1000 + seed)
    pos_ms = [m for m in ms if m.kind == "position"]
    pos_labels = {k: v for k, v in labels.items() if k[0] != "C"}
    rows = {}
    for name in METHODS:
        if name == "sabit R":
            out = run_delayed_fusion(pos_ms, "oosm", SIGMA_A, t_out, BUFFER)
        elif name == "NIS kapı %95":
            out = run_delayed_fusion(pos_ms, "oosm", SIGMA_A, t_out, BUFFER, gate_threshold=5.991)
        elif name == "F7a (A+B)":
            out = run_reliability_fusion(pos_ms, SIGMA_A, t_out, BUFFER)
        else:
            out = run_reliability_fusion(ms, SIGMA_A, t_out, BUFFER)
        dec = {k: v for k, v in out["decisions"].items() if k[0] != "C"}
        d = detection_scores(dec, pos_labels)
        rows[name] = {
            "pos": rmse_2d(out["x"][:, :2], p_true, ev),
            "fault": rmse_2d(out["x"][:, :2], p_true, fw) if fw is not None else np.nan,
            "anees": float(np.mean(nees(out["x"][ev], out["P"][ev], x_true[ev]))),
            "rec": d["recall"], "far": d["false_alarm_rate"],
        }
        if seed == 0 and name in ("sabit R", "F7a (A+B)", "F7b (A+B+C hakem)"):
            rows[name]["example"] = (out["x"], out.get("c"))
    return sc, seed, rows


def main():
    jobs = [(sc, s) for sc in SCEN for s in TEST_SEEDS]
    keys = ("pos", "fault", "anees", "rec", "far")
    res = {(sc, m): {k: [] for k in keys} for sc in SCEN for m in METHODS}
    examples = {}
    workers = max(1, (os.cpu_count() or 2) - 1)
    t0 = time.perf_counter()
    print(f"{len(jobs)} iş, {workers} paralel işçi...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, (sc, seed, rows) in enumerate(pool.map(run_one, jobs, chunksize=4), 1):
            for m, r in rows.items():
                for key in keys:
                    res[(sc, m)][key].append(r[key])
                if "example" in r:
                    examples[(sc, m)] = r["example"]
            if k % 45 == 0:
                print(f"  {k}/{len(jobs)} ({time.perf_counter() - t0:.0f} s)")

    nanm = lambda a: np.nan if np.all(np.isnan(a)) else np.nanmean(a)
    pct = lambda v: "—" if np.isnan(v) else f"{v:.1%}"
    print(f"\nTest tohumları 0–29. Konum RMSE ort ± std [m]\n")
    hdr = (f"{'senaryo':<18} | {'yöntem':<18} | {'konum RMSE':>15} | {'arıza ar.':>9} | "
           f"{'ANEES':>6} | {'duyarlılık':>10} | {'yanlış al.':>10}")
    print(hdr)
    print("-" * len(hdr))
    for sc in SCEN:
        for m in METHODS:
            r = res[(sc, m)]
            fs = "—" if np.all(np.isnan(r["fault"])) else f"{nanm(r['fault']):.3f}"
            print(f"{sc:<18} | {m:<18} | {np.mean(r['pos']):.3f} ± {np.std(r['pos']):.3f} | "
                  f"{fs:>9} | {np.mean(r['anees']):6.2f} | {pct(nanm(r['rec'])):>10} | "
                  f"{pct(nanm(r['far'])):>10}")
        print()
    print("Sabit R'ye göre ortalama konum RMSE değişimi (tüm senaryolar):")
    for m in METHODS:
        ratio = np.mean([np.mean(res[(sc, m)]["pos"]) / np.mean(res[(sc, "sabit R")]["pos"])
                         for sc in SCEN])
        print(f"  {m:<18} {100 * (ratio - 1):+6.1f} %")

    # ---- Grafikler ----
    t, pos, _, t_out = _truth()
    p_true = truth_at(t_out, t, pos)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(16, 9))
    names = list(SCEN)
    width = 0.2
    xs = np.arange(len(names))
    for i, m in enumerate(METHODS):
        means = [np.mean(res[(s, m)]["pos"]) for s in names]
        stds = [np.std(res[(s, m)]["pos"]) for s in names]
        ax[0].bar(xs + (i - 1.5) * width, means, width, yerr=stds, capsize=2, label=m)
    ax[0].set_xticks(xs, names, rotation=12)
    ax[0].set(ylabel="konum RMSE [m]", title="F7b: hız sensörü hakem etkisi (test tohumları 0–29)")
    ax[0].legend(ncol=4)
    ax[0].grid(True, axis="y")

    sc = "A drift"
    for m, col in (("sabit R", "tab:blue"), ("F7a (A+B)", "tab:green"),
                   ("F7b (A+B+C hakem)", "tab:red")):
        x, _ = examples[(sc, m)]
        ax[1].plot(t_out, np.linalg.norm(x[:, :2] - p_true, axis=1), lw=1, color=col, label=m)
    _, c7b = examples[(sc, "F7b (A+B+C hakem)")]
    ax2 = ax[1].twinx()
    ax2.plot(t_out, c7b["A"], "k--", lw=1.2, label="F7b güven c_A")
    ax2.set(ylabel="güven c", ylim=(-0.05, 1.05))
    for f in SCEN[sc]:
        ax[1].axvspan(f.t_start, f.t_end, color="red", alpha=0.08)
    ax[1].set(xlabel="t [s]", ylabel="|konum hatası| [m]", ylim=(0, 6),
              title="Örnek: A sensöründe yavaş kayma (seed=0) — iki sensörle atanamıyordu")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper left")
    ax[1].grid(True)
    fig.tight_layout()
    fig.savefig(out_dir / "f7b_arbiter.png", dpi=150)
    print(f"\nToplam süre: {time.perf_counter() - t0:.0f} s")
    plt.show()


if __name__ == "__main__":
    main()
