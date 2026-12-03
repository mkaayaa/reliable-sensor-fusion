"""
F7h — Titizlik deneyleri (bir hakemin soracakları)

  R1  Arıza büyüklüğü taraması (standart yörünge, test tohumları 0–9):
      A bias büyüklüğü, A drift hızı, C ölçek hatası. Tespit olasılığı, tespit gecikmesi,
      RMSE (sabit R + C vs F7d) ve F7d bütünlüğü (HMI, AL = 10 m).
  R2  Ayarda HİÇ görülmemiş rastgele senaryo ailesi (tohum 500–549): rastgele dur-kalk/dönüşlü
      yörünge + 1–2 rastgele arıza (tür, sensör, başlangıç, süre, büyüklük rastgele).
      Yöntemler: sabit R, sabit R + C (katmansız), F7c, F7d.
  R3  Eşik duyarlılığı: F7d'nin 9 ana eşiği tek tek ×0.5 ve ×1.5 (R2 ailesinin ilk 20 tohumu).
  R4  Çalışma süresi: simüle edilen saniye başına hesap süresi.

Not: R2 ve R3'ün tohumları (500+) hiçbir eşik seçiminde kullanılmadı.
Çalıştırma: python -m experiments.run_rigor
"""
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dc_replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.run_integrity import SENSORS, SIGMA_A, OUT_DT, T_START, _truth, _ss
from rsf.delay_handling import run_delayed_fusion
from rsf.fault_injection import Fault, apply_faults
from rsf.integrity import integrity_metrics, k_from_prob, protection_levels
from rsf.metrics import rmse_2d, truth_at
from rsf.motion_model import generate_speed_profile_trajectory
from rsf.reliability import ReliabilityParams, run_reliability_fusion
from rsf.sensor_simulator import simulate_sensors

AL = 10.0
K = k_from_prob(1e-3)
F7D = ReliabilityParams(fuse_velocity=True)
METHODS = ["sabit R", "sabit R + C", "F7c", "F7d"]


# --------------------------------------------------------------------------- ortak
def evaluate(ms, t, pos, t_out, methods=METHODS, f7d_params=F7D):
    """Her yöntem için RMSE ve bütünlük ölçütleri (AL = 10 m, 5 m)."""
    p_true = truth_at(t_out, t, pos)
    ev = t_out >= T_START
    res, outs = {}, {}
    for m in methods:
        if m == "sabit R":
            o = run_delayed_fusion([x for x in ms if x.kind == "position"], "oosm", SIGMA_A, t_out)
        elif m == "sabit R + C":
            o = run_delayed_fusion(ms, "oosm", SIGMA_A, t_out)
        elif m == "F7c":
            o = run_reliability_fusion(ms, SIGMA_A, t_out, record_tracks=True)
        else:
            o = run_reliability_fusion(ms, SIGMA_A, t_out, record_tracks=True, params=f7d_params)
        err = np.linalg.norm(o["x"][:, :2] - p_true, axis=1)
        if m.startswith("sabit"):
            pl = K * np.sqrt(np.max(np.linalg.eigvalsh(o["P"][:, :2, :2]), axis=1))
            al = np.zeros(len(t_out), dtype=bool)
        elif m == "F7c":
            pl, al, _ = _ss(o, "tracks")
        else:
            subs = [(x[:, :2], P[:, :2, :2]) for x, P in o["subsolutions"].values()]
            pl, al, _ = protection_levels(o["x"][:, :2], o["P"][:, :2, :2], subs)
        i10 = integrity_metrics(err, pl, al, AL, ev)
        i5 = integrity_metrics(err, pl, al, 5.0, ev)
        res[m] = {"rmse": rmse_2d(o["x"][:, :2], p_true, ev), "HMI": i10["HMI"],
                  "alarm": i10["alarm"], "avail10": i10["availability"],
                  "avail5": i5["availability"]}
        outs[m] = o
    return res, outs


def _run(fn, jobs):
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(fn, jobs, chunksize=2))
    out = {}
    for k, v in res:
        out.setdefault(k, []).append(v)
    return out


# --------------------------------------------------------------------------- R1
R1_SWEEPS = {
    "A bias [m]": [0.5, 1.0, 2.0, 4.0, 8.0],
    "A drift [m/s]": [0.05, 0.1, 0.2, 0.4, 0.8],
    "C ölçek k": [0.02, 0.05, 0.1, 0.2, 0.4],
}


def _r1_fault(kind, mag):
    if kind == "A bias [m]":
        return Fault("A", "bias", 6.0, 16.0, vector=(mag, 0.0))
    if kind == "A drift [m/s]":
        return Fault("A", "drift", 5.0, 20.0, vector=(mag, 0.0))
    return Fault("C", "scale", 6.0, 16.0, scale=mag)


def r1_job(args):
    kind, mag, seed = args
    t, pos, vel, t_out = _truth("standart")
    f = _r1_fault(kind, mag)
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed, vel_truth=vel), [f],
                         seed=1000 + seed)
    res, outs = evaluate(ms, t, pos, t_out, methods=["sabit R + C", "F7d"])
    o = outs["F7d"]
    if f.sensor_id == "A":
        win = (t_out >= f.t_start) & (t_out < f.t_end)
        susp = win & (o["c"]["A"] < 0.5)
        det = bool(np.any(susp))
        lat = float(t_out[np.argmax(susp)] - f.t_start) if det else np.nan
    else:
        det = o["stats"]["vel_exclusions"] > 0
        lat = np.nan
    return (kind, mag), {"rmse_c": res["sabit R + C"]["rmse"], "rmse_d": res["F7d"]["rmse"],
                         "HMI_c": res["sabit R + C"]["HMI"], "HMI_d": res["F7d"]["HMI"],
                         "tespit": det, "gecikme": lat}


# --------------------------------------------------------------------------- R2
def random_scenario(seed):
    """Ayarda görülmemiş rastgele senaryo: yörünge + 1–2 arıza (her şey tohumdan)."""
    rng = np.random.default_rng(10_000 + seed)
    segs, v = [], float(rng.uniform(0.5, 3.0))
    for _ in range(5):                              # 5 × 5 s = 25 s
        if rng.random() < 0.4:                      # sabit süratli dönüş
            segs.append((5.0, float(rng.uniform(-0.3, 0.3)), v, v))
        else:                                       # düzde hızlanma / yavaşlama / duruş
            v_new = 0.0 if rng.random() < 0.15 else float(rng.uniform(0.3, 3.0))
            segs.append((5.0, 0.0, v, v_new))
            v = v_new
    faults = []
    for _ in range(int(rng.integers(1, 3))):
        kind = str(rng.choice(["bias", "drift", "noise", "outage", "clock", "congestion",
                               "scale"]))
        sid = "C" if kind == "scale" else str(rng.choice(["A", "B"]))
        t0 = float(rng.uniform(4.0, 14.0))
        t1 = t0 + float(rng.uniform(3.0, 10.0))
        ang = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(ang), np.sin(ang)])
        if kind == "bias":
            f = Fault(sid, kind, t0, t1, vector=tuple(rng.uniform(2.0, 8.0) * u))
        elif kind == "drift":
            f = Fault(sid, kind, t0, t1, vector=tuple(rng.uniform(0.1, 0.6) * u))
        elif kind == "noise":
            f = Fault(sid, kind, t0, t1, extra_std=float(rng.uniform(3.0, 10.0)))
        elif kind == "outage":
            f = Fault(sid, kind, t0, t1)
        elif kind == "clock":
            if rng.random() < 0.5:
                off = float(rng.choice([-1, 1]) * rng.uniform(0.1, 0.4))
                f = Fault(sid, kind, t0, t1, clock_offset=off)
            else:
                f = Fault(sid, kind, t0, t1, clock_rate=float(rng.uniform(-0.08, -0.02)))
        elif kind == "congestion":
            f = Fault(sid, kind, t0, t1, extra_delay=float(rng.uniform(0.2, 0.6)),
                      delay_jitter=float(rng.uniform(0.0, 0.3)))
        else:
            f = Fault(sid, kind, t0, t1, scale=float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.4)))
        faults.append(f)
    return segs, faults


def _r2_packets(seed):
    segs, faults = random_scenario(seed)
    t, pos, vel = generate_speed_profile_trajectory([0, 0], 0.0, segs, 0.01)
    t_out = np.arange(0, t[-1] + 1e-9, OUT_DT)
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed, vel_truth=vel), faults,
                         seed=1000 + seed)
    return t, pos, t_out, ms, faults


def r2_job(seed):
    t, pos, t_out, ms, faults = _r2_packets(seed)
    res, _ = evaluate(ms, t, pos, t_out)
    kinds = "+".join(sorted({f"{f.sensor_id}-{f.kind}" for f in faults}))
    return "R2", {"tohum": seed, "arızalar": kinds, **{m: res[m] for m in METHODS}}


# --------------------------------------------------------------------------- R3
R3_PARAMS = ["t_self", "t_cross", "t_blame", "t_blame_ratio", "t_vel_fde", "t_llr",
             "c_last_resort", "c_min", "timing_frac"]
R3_SEEDS = range(500, 520)


def _scaled(name, factor):
    base = getattr(F7D, name)
    if name == "t_blame_ratio":                     # 1'in üstündeki pay ölçeklenir
        return 1.0 + (base - 1.0) * factor
    if name == "timing_frac":
        return min(0.95, base * factor)
    return base * factor


def r3_job(args):
    name, factor, seed = args
    t, pos, t_out, ms, _ = _r2_packets(seed)
    prm = F7D if name == "taban" else dc_replace(F7D, **{name: _scaled(name, factor)})
    res, _ = evaluate(ms, t, pos, t_out, methods=["F7d"], f7d_params=prm)
    return (name, factor), res["F7d"]


# --------------------------------------------------------------------------- R4
def r4_runtime():
    t, pos, vel, t_out = _truth("standart")
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=0, vel_truth=vel), [], seed=1000)
    sim_s = t[-1]
    out = {}
    for m, fn in (("sabit R + C (OOSM)", lambda: run_delayed_fusion(ms, "oosm", SIGMA_A, t_out)),
                  ("F7c", lambda: run_reliability_fusion(ms, SIGMA_A, t_out, record_tracks=True)),
                  ("F7d", lambda: run_reliability_fusion(ms, SIGMA_A, t_out, record_tracks=True,
                                                         params=F7D))):
        t0 = time.perf_counter()
        for _ in range(3):
            fn()
        out[m] = (time.perf_counter() - t0) / 3 / sim_s
    return out, len(ms) / sim_s


# --------------------------------------------------------------------------- main
def main():
    t_all = time.perf_counter()
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    # R1
    R1 = _run(r1_job, [(k, m, s) for k, mags in R1_SWEEPS.items() for m in mags
                       for s in range(10)])
    print("=== R1) Arıza büyüklüğü taraması (standart yörünge, tohum 0–9) ===")
    print(f"{'arıza':<14} {'büyüklük':>8} | {'tespit':>6} | {'gecikme [s]':>11} | "
          f"{'RMSE R+C':>8} | {'RMSE F7d':>8} | {'HMI R+C':>7} | {'HMI F7d':>7}")
    for kind, mags in R1_SWEEPS.items():
        for mag in mags:
            rs = R1[(kind, mag)]
            g = [r["gecikme"] for r in rs if r["tespit"] and not np.isnan(r["gecikme"])]
            print(f"{kind:<14} {mag:8.2f} | {np.mean([r['tespit'] for r in rs]):6.0%} | "
                  f"{(np.median(g) if g else np.nan):11.2f} | "
                  f"{np.mean([r['rmse_c'] for r in rs]):8.3f} | "
                  f"{np.mean([r['rmse_d'] for r in rs]):8.3f} | "
                  f"{np.mean([r['HMI_c'] for r in rs]):7.1%} | {np.mean([r['HMI_d'] for r in rs]):7.1%}")

    # R2
    R2 = _run(r2_job, list(range(500, 550)))["R2"]
    print("\n=== R2) Görülmemiş rastgele senaryo ailesi (tohum 500–549, 50 senaryo) ===")
    print(f"{'yöntem':<12} | {'RMSE ort':>8} | {'RMSE medyan':>11} | {'HMI':>6} | "
          f"{'alarm':>6} | {'kull. AL10':>10} | {'kull. AL5':>9}")
    for m in METHODS:
        print(f"{m:<12} | {np.mean([r[m]['rmse'] for r in R2]):8.3f} | "
              f"{np.median([r[m]['rmse'] for r in R2]):11.3f} | "
              f"{np.mean([r[m]['HMI'] for r in R2]):6.2%} | {np.mean([r[m]['alarm'] for r in R2]):6.1%} | "
              f"{np.mean([r[m]['avail10'] for r in R2]):10.1%} | {np.mean([r[m]['avail5'] for r in R2]):9.1%}")
    worse = [r for r in R2 if r["F7d"]["rmse"] > 1.05 * r["sabit R + C"]["rmse"]]
    hmi = [r for r in R2 if r["F7d"]["HMI"] > 0]
    print(f"  F7d, sabit R + C'den > %5 kötü: {len(worse)}/50 senaryo"
          + ("" if not worse else "  → " + ", ".join(f"{r['tohum']}({r['arızalar']}: "
             f"{r['F7d']['rmse']:.2f} vs {r['sabit R + C']['rmse']:.2f})" for r in worse)))
    print(f"  F7d HMI > 0: {len(hmi)}/50 senaryo"
          + ("" if not hmi else "  → " + ", ".join(f"{r['tohum']}({r['arızalar']}: "
             f"{r['F7d']['HMI']:.2%})" for r in hmi)))

    # R3
    jobs = [("taban", 1.0, s) for s in R3_SEEDS]
    jobs += [(p, f, s) for p in R3_PARAMS for f in (0.5, 1.5) for s in R3_SEEDS]
    R3 = _run(r3_job, jobs)
    base = {k: np.mean([r[k] for r in R3[("taban", 1.0)]]) for k in ("rmse", "HMI", "avail10")}
    print(f"\n=== R3) Eşik duyarlılığı (F7d, tohum 500–519; taban RMSE {base['rmse']:.3f} m, "
          f"HMI {base['HMI']:.2%}, kullanılabilirlik {base['avail10']:.1%}) ===")
    print(f"{'eşik':<15} {'taban':>7} | {'×0.5: ΔRMSE':>11} {'HMI':>6} {'kull.':>6} | "
          f"{'×1.5: ΔRMSE':>11} {'HMI':>6} {'kull.':>6}")
    for p in R3_PARAMS:
        cells = []
        for f in (0.5, 1.5):
            rs = R3[(p, f)]
            cells.append(f"{np.mean([r['rmse'] for r in rs]) / base['rmse'] - 1:+10.1%} "
                         f"{np.mean([r['HMI'] for r in rs]):6.2%} "
                         f"{np.mean([r['avail10'] for r in rs]):6.1%}")
        print(f"{p:<15} {getattr(F7D, p):7.3g} | " + " | ".join(cells))

    # R4
    rt, pk = r4_runtime()
    print(f"\n=== R4) Çalışma süresi (bu makinede, saf Python; {pk:.0f} paket/s) ===")
    for m, v in rt.items():
        print(f"  {m:<20} {v * 1000:7.1f} ms hesap / 1 s simülasyon  (gerçek zamandan "
              f"{1 / v:5.0f}× hızlı)")

    # Şekil: R1 tespit ve RMSE eğrileri
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for a, (kind, mags) in zip(ax, R1_SWEEPS.items()):
        det = [np.mean([r["tespit"] for r in R1[(kind, m)]]) for m in mags]
        rc = [np.mean([r["rmse_c"] for r in R1[(kind, m)]]) for m in mags]
        rd = [np.mean([r["rmse_d"] for r in R1[(kind, m)]]) for m in mags]
        a.plot(mags, rc, "o-", label="RMSE sabit R + C (katmansız)")
        a.plot(mags, rd, "s-", label="RMSE F7d")
        a.set(xscale="log", xlabel=kind, ylabel="konum RMSE [m]", title=f"R1: {kind}")
        a.grid(True, which="both")
        b = a.twinx()
        b.plot(mags, det, "k^--", label="F7d tespit olasılığı")
        b.set(ylim=(-0.02, 1.02), ylabel="tespit olasılığı")
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = b.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "f7h_rigor.png", dpi=150)
    print(f"\nToplam süre: {time.perf_counter() - t_all:.0f} s")
    plt.show()


if __name__ == "__main__":
    main()
