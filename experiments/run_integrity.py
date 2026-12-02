"""
F7c deneyi: gecikme farkındalıklı bütünlük izleme + zaman damgası arızaları.

Soru 1 (konum doğruluğu): zaman damgası onarımı ne kazandırıyor?
Soru 2 (bütünlük): koruma seviyesi (PL) gerçek hatayı ne sıklıkla, alarm vermeden aşıyor?
  HMI (tehlikeli yanıltıcı bilgi) = hata > PL ve alarm yok  → düşük olmalı (güvenlik)
  kullanılabilirlik(AL)          = PL < AL ve alarm yok      → yüksek olmalı (işe yararlık)

Konum yöntemleri : sabit R | F7b (zaman izleme yok) | F7c (zaman onarımı) | F7d (C ana füzyonda)
                   | F7d, saat/ağ ayrımı yok (ablasyon: her gecikme sapmasını saat hatası sayar)
Ağ tıkanıklığı senaryoları: değer ve zaman damgası doğru, paket geç ulaşır (dürüst sınama).
Bütünlük (F7c üzerinde):
  kovaryans PL                 : K·√λmax(P)      (yaygın "3σ" benzeri yaklaşım)
  SS, gecikmeyi yok sayan      : alt çözümler son güncellendikleri andaki hâliyle
  SS, gecikme farkındalıklı    : alt çözümler şimdiki ana ilerletilir (önerilen)
  + karşılaştırma için sabit R'nin kovaryans PL'si
  SS F7d (3 hipotez)           : C ana füzyonda; alt çözümler A arızalı → B+C, B → A+C, C → A+B
Tohumlar: ayar 100–109, test 0–29 (raporlanan).

Yörünge seçimi:  python -m experiments.run_integrity               → standart (sabit 2 m/s)
                 python -m experiments.run_integrity --traj dur-kalk → dur-kalk (0–3 m/s, 3 s duruş)
"""
import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.delay_handling import run_delayed_fusion
from src.fault_injection import SCENARIOS, Fault, apply_faults
from src.integrity import integrity_metrics, k_from_prob, protection_levels
from src.metrics import rmse_2d, truth_at
from src.motion_model import (STOP_AND_GO_SEGMENTS, generate_piecewise_trajectory,
                              generate_speed_profile_trajectory)
from src.reliability import ReliabilityParams, run_reliability_fusion
from src.sensor_simulator import SensorConfig, simulate_sensors

SPEED = 2.0
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]
DT = 0.01
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
    SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025,
                 kind="velocity"),
]
TEST_SEEDS = range(30)
SIGMA_A = 2.0
OUT_DT = 0.01
T_START = 1.0
ALERT_LIMITS = [3.0, 5.0, 7.5, 10.0, 15.0]     # [m] — uygulamaya göre değişir, eğri raporlanır

SCEN = dict(SCENARIOS)
SCEN["C ölçek"] = [Fault("C", "scale", 6.0, 16.0, scale=0.2)]
SCEN["A saat kayması"] = [Fault("A", "clock", 5.0, 25.1, clock_rate=-0.05)]
SCEN["B saat ofseti"] = [Fault("B", "clock", 8.0, 18.0, clock_offset=0.3)]
SCEN["A tıkanıklık"] = [Fault("A", "congestion", 8.0, 18.0, extra_delay=0.4, delay_jitter=0.2)]
SCEN["B tıkanıklık"] = [Fault("B", "congestion", 8.0, 18.0, extra_delay=0.5, delay_jitter=0.3)]

POS_METHODS = ["sabit R", "sabit R + C (katmansız)", "F7b (zaman izleme yok)", "F7c (zaman onarımı)", "F7d (C füzyonda)",
               "F7d, saat/ağ ayrımı yok"]
INT_METHODS = ["kov. PL (sabit R)", "kov. PL (sabit R + C)", "kov. PL (F7c)", "SS gecikme-yok-sayan", "SS gecikme-farkında",
               "SS F7d (3 hipotez)"]


TRAJECTORIES = ("standart", "dur-kalk")


def _truth(traj="standart"):
    if traj == "dur-kalk":
        t, pos, vel = generate_speed_profile_trajectory([0, 0], 0.0, STOP_AND_GO_SEGMENTS, DT)
    else:
        t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    return t, pos, vel, np.arange(0, t[-1] + 1e-9, OUT_DT)


def _ss(out, key):
    x0, P0 = out["x"][:, :2], out["P"][:, :2, :2]
    ids = list(out["tracks"])
    subs = [(out[key][o][0][:, :2], out[key][o][1][:, :2, :2])
            for s in ids for o in ids if o != s]
    return protection_levels(x0, P0, subs)


def run_one(args):
    sc, seed, traj = args
    t, pos, vel, t_out = _truth(traj)
    p_true = truth_at(t_out, t, pos)
    ev = t_out >= T_START
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed, vel_truth=vel),
                         SCEN[sc], seed=1000 + seed)
    pos_ms = [m for m in ms if m.kind == "position"]

    fixed = run_delayed_fusion(pos_ms, "oosm", SIGMA_A, t_out)
    # Taban çizgisi: aynı üç sensör (C dahil), güvenilirlik/bütünlük katmanı YOK.
    # F7d'nin kazancının ne kadarının C'den, ne kadarının katmandan geldiğini ayırır.
    fixed_c = run_delayed_fusion(ms, "oosm", SIGMA_A, t_out)
    f7b = run_reliability_fusion(ms, SIGMA_A, t_out, params=ReliabilityParams(use_timing=False))
    f7c = run_reliability_fusion(ms, SIGMA_A, t_out, record_tracks=True)
    f7d = run_reliability_fusion(ms, SIGMA_A, t_out, record_tracks=True,
                                 params=ReliabilityParams(fuse_velocity=True))
    f7d_nt = run_reliability_fusion(ms, SIGMA_A, t_out, params=ReliabilityParams(
        fuse_velocity=True, timing_hyp_test=False))
    rmse = {"sabit R": rmse_2d(fixed["x"][:, :2], p_true, ev),
            "sabit R + C (katmansız)": rmse_2d(fixed_c["x"][:, :2], p_true, ev),
            "F7b (zaman izleme yok)": rmse_2d(f7b["x"][:, :2], p_true, ev),
            "F7c (zaman onarımı)": rmse_2d(f7c["x"][:, :2], p_true, ev),
            "F7d (C füzyonda)": rmse_2d(f7d["x"][:, :2], p_true, ev),
            "F7d, saat/ağ ayrımı yok": rmse_2d(f7d_nt["x"][:, :2], p_true, ev)}

    k = k_from_prob(1e-3)
    no_alarm = np.zeros(len(t_out), dtype=bool)
    err_fixed = np.linalg.norm(fixed["x"][:, :2] - p_true, axis=1)
    err_f7c = np.linalg.norm(f7c["x"][:, :2] - p_true, axis=1)
    pl_fixed = k * np.sqrt(np.max(np.linalg.eigvalsh(fixed["P"][:, :2, :2]), axis=1))
    err_fixed_c = np.linalg.norm(fixed_c["x"][:, :2] - p_true, axis=1)
    pl_fixed_c = k * np.sqrt(np.max(np.linalg.eigvalsh(fixed_c["P"][:, :2, :2]), axis=1))
    PL_aw, al_aw, PL0 = _ss(f7c, "tracks")
    PL_nv, al_nv, _ = _ss(f7c, "tracks_naive")
    subs_d = [(x[:, :2], P[:, :2, :2]) for x, P in f7d["subsolutions"].values()]
    PL_d, al_d, _ = protection_levels(f7d["x"][:, :2], f7d["P"][:, :2, :2], subs_d)
    err_f7d = np.linalg.norm(f7d["x"][:, :2] - p_true, axis=1)
    sets = {"kov. PL (sabit R)": (err_fixed, pl_fixed, no_alarm),
            "kov. PL (sabit R + C)": (err_fixed_c, pl_fixed_c, no_alarm),
            "kov. PL (F7c)": (err_f7c, PL0, no_alarm),
            "SS gecikme-yok-sayan": (err_f7c, PL_nv, al_nv),
            "SS gecikme-farkında": (err_f7c, PL_aw, al_aw),
            "SS F7d (3 hipotez)": (err_f7d, PL_d, al_d)}
    integ = {}
    for name, (e, pl, al) in sets.items():
        integ[name] = {AL: integrity_metrics(e, pl, al, AL, ev) for AL in ALERT_LIMITS}
    example = None
    if seed == 0:
        example = {name: (e, pl, al) for name, (e, pl, al) in sets.items()}
    return sc, seed, rmse, integ, example


def main():
    traj = sys.argv[sys.argv.index("--traj") + 1] if "--traj" in sys.argv else "standart"
    if traj not in TRAJECTORIES:
        raise SystemExit(f"Bilinmeyen yörünge: {traj} (seçenekler: {TRAJECTORIES})")
    print(f"Yörünge: {traj}")
    jobs = [(sc, s, traj) for sc in SCEN for s in TEST_SEEDS]
    workers = max(1, (os.cpu_count() or 2) - 1)
    t0 = time.perf_counter()
    print(f"{len(jobs)} iş, {workers} paralel işçi...")
    R = {(sc, m): [] for sc in SCEN for m in POS_METHODS}
    I = {(sc, m): [] for sc in SCEN for m in INT_METHODS}
    examples = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, (sc, seed, rmse, integ, ex) in enumerate(pool.map(run_one, jobs, chunksize=4), 1):
            for m, v in rmse.items():
                R[(sc, m)].append(v)
            for m, v in integ.items():
                I[(sc, m)].append(v)
            if ex is not None:
                examples[sc] = ex
            if k % 60 == 0:
                print(f"  {k}/{len(jobs)} ({time.perf_counter() - t0:.0f} s)")

    print("\n=== 1) Konum RMSE [m], test tohumları 0–29 (ort ± std) ===\n")
    print(f"{'senaryo':<16} | " + " | ".join(f"{m:>23}" for m in POS_METHODS))
    for sc in SCEN:
        print(f"{sc:<16} | " + " | ".join(
            f"{np.mean(R[(sc, m)]):.3f} ± {np.std(R[(sc, m)]):.3f}".rjust(23) for m in POS_METHODS))
    for m in POS_METHODS:
        ratio = np.mean([np.mean(R[(sc, m)]) / np.mean(R[(sc, 'sabit R')]) for sc in SCEN])
        print(f"  ort. değişim {m:<24} {100 * (ratio - 1):+6.1f} %")

    def avg(sc, m, AL, key):
        return np.mean([d[AL][key] for d in I[(sc, m)]])

    print("\n=== 2) Bütünlük: HMI oranı (hata > PL ve alarm yok) — düşük olmalı ===\n")
    print(f"{'senaryo':<16} | " + " | ".join(f"{m:>21}" for m in INT_METHODS))
    for sc in SCEN:
        print(f"{sc:<16} | " + " | ".join(f"{avg(sc, m, 10.0, 'HMI'):21.4f}" for m in INT_METHODS))
    print(f"{'TÜMÜ (ort.)':<16} | " + " | ".join(
        f"{np.mean([avg(sc, m, 10.0, 'HMI') for sc in SCEN]):21.4f}" for m in INT_METHODS))

    print("\n=== 3) Alarm oranı ve medyan PL [m] (tüm senaryolar ort.) ===\n")
    for m in INT_METHODS:
        a = np.mean([avg(sc, m, 10.0, 'alarm') for sc in SCEN])
        a_norm = avg("normal", m, 10.0, "alarm")
        pl = np.mean([avg(sc, m, 10.0, 'PL_median') for sc in SCEN])
        print(f"  {m:<22} alarm {a:6.1%} (normal senaryoda {a_norm:6.1%})   medyan PL {pl:5.2f} m")

    print("\n=== 4) Kullanılabilirlik (PL < AL ve alarm yok), tüm senaryolar ort. ===\n")
    print(f"{'yöntem':<22} | " + " | ".join(f"AL={AL:>4} m" for AL in ALERT_LIMITS))
    for m in INT_METHODS:
        print(f"{m:<22} | " + " | ".join(
            f"{np.mean([avg(sc, m, AL, 'availability') for sc in SCEN]):9.1%}" for AL in ALERT_LIMITS))

    # ---- Grafikler ----
    t, pos, _, t_out = _truth(traj)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))

    # (a) Örnek: A bias'ta hata ve koruma seviyeleri
    sc = "A bias"
    e, pl_cov, _ = examples[sc]["kov. PL (F7c)"]
    _, pl_ss, al_ss = examples[sc]["SS gecikme-farkında"]
    ef, pl_f, _ = examples[sc]["kov. PL (sabit R)"]
    ax[0].plot(t_out, ef, color="tab:blue", lw=1, label="hata (sabit R)")
    ax[0].plot(t_out, pl_f, "--", color="tab:blue", lw=1, label="kov. PL (sabit R)")
    ax[0].plot(t_out, e, color="tab:red", lw=1, label="hata (F7c)")
    ax[0].plot(t_out, pl_ss, "--", color="tab:red", lw=1, label="SS PL, gecikme-farkında")
    ax[0].fill_between(t_out, 0, 12, where=al_ss, color="orange", alpha=0.15, label="alarm")
    for f in SCEN[sc]:
        ax[0].axvspan(f.t_start, f.t_end, color="red", alpha=0.06)
    ax[0].set(xlabel="t [s]", ylabel="[m]", ylim=(0, 12), title=f"Örnek: {sc} (seed=0)")
    ax[0].legend(fontsize=8)
    ax[0].grid(True)

    # (b) Stanford tipi diyagram: hata vs PL (tüm senaryolar, seed=0)
    for name, col in (("kov. PL (sabit R)", "tab:blue"), ("SS gecikme-farkında", "tab:red"),
                      ("SS F7d (3 hipotez)", "tab:green")):
        E = np.concatenate([examples[s][name][0][t_out >= T_START] for s in SCEN])
        P = np.concatenate([examples[s][name][1][t_out >= T_START] for s in SCEN])
        ax[1].scatter(P, E, s=1, alpha=0.25, color=col, label=name)
    lim = 14
    ax[1].plot([0, lim], [0, lim], "k-", lw=1)
    ax[1].text(lim * 0.55, lim * 0.85, "hata > PL\n(yanıltıcı)", ha="center")
    ax[1].set(xlabel="koruma seviyesi PL [m]", ylabel="gerçek hata [m]", xlim=(0, lim),
              ylim=(0, lim), title="Hata – PL diyagramı (tüm senaryolar, seed=0)")
    ax[1].legend(markerscale=8)
    ax[1].grid(True)

    # (c) Kullanılabilirlik – AL eğrisi
    for m in INT_METHODS:
        ax[2].plot(ALERT_LIMITS, [np.mean([avg(sc, m, AL, 'availability') for sc in SCEN])
                                  for AL in ALERT_LIMITS], "o-", label=m)
    ax[2].set(xlabel="uyarı sınırı AL [m]", ylabel="kullanılabilirlik",
              title="Kullanılabilirlik (yüksek iyi) — HMI ile birlikte okunmalı", ylim=(0, 1.02))
    ax[2].legend(fontsize=8)
    ax[2].grid(True)

    fig.tight_layout()
    suffix = "" if traj == "standart" else "_dur_kalk"
    fig.savefig(out_dir / f"f7c_integrity{suffix}.png", dpi=150)
    print(f"\nToplam süre: {time.perf_counter() - t0:.0f} s")
    plt.show()


if __name__ == "__main__":
    main()
