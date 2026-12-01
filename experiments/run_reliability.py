"""
F7a deneyi: güvenilirlik tabanlı adaptif füzyon vs temel çizgiler + ablasyon.

Tohum ayrımı (veri sızıntısını önlemek için):
  ayar      : 100–109  (parametre seçimi; bu betikte KULLANILMAZ)
  sağlamlık : 200–219  (tek tek koşularda felaket var mı kontrolü)
  test      : 0–29     (bu tablodaki sonuçlar)
Paralel çalışır (işlemci çekirdeği sayısı kadar).
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.delay_handling import run_delayed_fusion
from src.detection_metrics import detection_scores
from src.fault_injection import SCENARIOS, apply_faults, fault_window_mask
from src.metrics import nees, rmse_2d, truth_at
from src.motion_model import generate_piecewise_trajectory
from src.reliability import ReliabilityParams, run_reliability_fusion
from src.sensor_simulator import SensorConfig, simulate_sensors

SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]
DT = 0.01
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]
TEST_SEEDS = range(30)
SIGMA_A = 2.0
BUFFER = 1.5
OUT_DT = 0.01
T_START = 1.0

METHODS = {
    "sabit R":            ("base", None),
    "NIS kapı %95":       ("base", 5.991),
    "F7a (tam)":          ("rel", ReliabilityParams()),
    "– çapraz yok":       ("rel", ReliabilityParams(use_cross=False)),
    "– öz yok":           ("rel", ReliabilityParams(use_self=False)),
    "– kilit yok":        ("rel", ReliabilityParams(use_latch=False)),
    "– gürültü kuralı yok": ("rel", ReliabilityParams(use_noise_rule=False)),
}


def _truth():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    t_out = np.arange(0, t[-1] + 1e-9, OUT_DT)
    return t, pos, vel, t_out


def run_one(args):
    """Tek (senaryo, tohum) için tüm yöntemleri çalıştırır. Paralel işçi fonksiyonu."""
    sc_name, seed = args
    t, pos, vel, t_out = _truth()
    p_true, v_true = truth_at(t_out, t, pos), truth_at(t_out, t, vel)
    x_true = np.hstack((p_true, v_true))
    ev = t_out >= T_START
    faults = SCENARIOS[sc_name]
    fw = ev & fault_window_mask(t_out, faults) if faults else None
    ms, labels = apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed), faults,
                              seed=1000 + seed)
    rows = {}
    for name, (kind, arg) in METHODS.items():
        if kind == "base":
            out = run_delayed_fusion(ms, "oosm", SIGMA_A, t_out, BUFFER, gate_threshold=arg)
        else:
            out = run_reliability_fusion(ms, SIGMA_A, t_out, BUFFER, params=arg)
        d = detection_scores(out["decisions"], labels)
        rows[name] = {
            "pos": rmse_2d(out["x"][:, :2], p_true, ev),
            "fault": rmse_2d(out["x"][:, :2], p_true, fw) if fw is not None else np.nan,
            "anees": float(np.mean(nees(out["x"][ev], out["P"][ev], x_true[ev]))),
            "rec": d["recall"], "far": d["false_alarm_rate"],
        }
        if seed == 0 and name == "F7a (tam)":
            rows[name]["example"] = (out["x"], out["c"])
        if seed == 0 and name == "sabit R":
            rows[name]["example"] = (out["x"], None)
    return sc_name, seed, rows


def main():
    jobs = [(sc, s) for sc in SCENARIOS for s in TEST_SEEDS]
    t0 = time.perf_counter()
    results = {(sc, m): {k: [] for k in ("pos", "fault", "anees", "rec", "far")}
               for sc in SCENARIOS for m in METHODS}
    examples = {}
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(jobs)} iş, {workers} paralel işçi...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, (sc, seed, rows) in enumerate(pool.map(run_one, jobs, chunksize=4), 1):
            for m, r in rows.items():
                for key in ("pos", "fault", "anees", "rec", "far"):
                    results[(sc, m)][key].append(r[key])
                if "example" in r:
                    examples[(sc, m)] = r["example"]
            if k % 30 == 0:
                print(f"  {k}/{len(jobs)} ({time.perf_counter() - t0:.0f} s)")

    print(f"\nTest tohumları 0–29, σa={SIGMA_A}, OOSM {BUFFER} s. Konum RMSE ort ± std [m]\n")
    hdr = (f"{'senaryo':<10} | {'yöntem':<21} | {'konum RMSE':>15} | {'arıza ar.':>9} | "
           f"{'ANEES':>6} | {'duyarlılık':>10} | {'yanlış al.':>10}")
    print(hdr)
    print("-" * len(hdr))
    fmt = lambda v: "—" if np.isnan(v) else f"{v:.1%}"
    for sc in SCENARIOS:
        for m in METHODS:
            r = results[(sc, m)]
            nanm = lambda a: np.nan if np.all(np.isnan(a)) else np.nanmean(a)
            fault_s = "—" if np.all(np.isnan(r["fault"])) else f"{nanm(r['fault']):.3f}"
            print(f"{sc:<10} | {m:<21} | {np.mean(r['pos']):.3f} ± {np.std(r['pos']):.3f} | "
                  f"{fault_s:>9} | "
                  f"{np.mean(r['anees']):6.2f} | {fmt(nanm(r['rec'])):>10} | {fmt(nanm(r['far'])):>10}")
        print()

    # Özet: sabit R'ye göre ortalama iyileşme
    print("Sabit R'ye göre ortalama konum RMSE değişimi (tüm senaryolar):")
    for m in METHODS:
        ratio = np.mean([np.mean(results[(sc, m)]["pos"]) / np.mean(results[(sc, "sabit R")]["pos"])
                         for sc in SCENARIOS])
        print(f"  {m:<21} {100 * (ratio - 1):+6.1f} %")

    # ---- Grafikler ----
    t, pos, _, t_out = _truth()
    p_true = truth_at(t_out, t, pos)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(15, 9))
    scen = list(SCENARIOS)
    shown = ["sabit R", "NIS kapı %95", "F7a (tam)"]
    width = 0.27
    xs = np.arange(len(scen))
    for i, m in enumerate(shown):
        means = [np.mean(results[(s, m)]["pos"]) for s in scen]
        stds = [np.std(results[(s, m)]["pos"]) for s in scen]
        ax[0].bar(xs + (i - 1) * width, means, width, yerr=stds, capsize=3, label=m)
    ax[0].set_xticks(xs, scen)
    ax[0].set(ylabel="konum RMSE [m]", title="F7a vs temel çizgiler (test tohumları 0–29)")
    ax[0].legend()
    ax[0].grid(True, axis="y")

    sc = "birleşik"
    x_fix, _ = examples[(sc, "sabit R")]
    x_rel, c_rel = examples[(sc, "F7a (tam)")]
    ax[1].plot(t_out, np.linalg.norm(x_fix[:, :2] - p_true, axis=1), lw=1, label="sabit R hata")
    ax[1].plot(t_out, np.linalg.norm(x_rel[:, :2] - p_true, axis=1), lw=1, label="F7a hata")
    ax2 = ax[1].twinx()
    for sid, ls in (("A", "--"), ("B", ":")):
        ax2.plot(t_out, c_rel[sid], ls, color="k", lw=1.2, label=f"güven c_{sid}")
    ax2.set_ylabel("güven c")
    ax2.set_ylim(-0.05, 1.05)
    for f in SCENARIOS[sc]:
        ax[1].axvspan(f.t_start, f.t_end, color="red", alpha=0.08)
        ax[1].text((f.t_start + f.t_end) / 2, 3.7, f"{f.sensor_id} {f.kind}", ha="center")
    ax[1].set(xlabel="t [s]", ylabel="|konum hatası| [m]", ylim=(0, 4),
              title="Örnek: birleşik senaryo (seed=0) — hata ve sensör güvenleri")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper left")
    ax[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f7a_reliability.png", dpi=150)
    print(f"\nToplam süre: {time.perf_counter() - t0:.0f} s")
    plt.show()


if __name__ == "__main__":
    main()
