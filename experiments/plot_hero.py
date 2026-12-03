"""
README özet şekli: aynı arıza senaryosunda katmansız füzyon ile F7d.

    python -m experiments.plot_hero      → docs/hero.png

Senaryo: standart yörünge (dönüşlü), tohum 0, A sensöründe 6–16 s arası 4 m bias.
Üst panel: katmansız füzyon (yalnız OOSM) — gerçek hata ve kovaryans tabanlı koruma seviyesi.
Alt panel: F7d — gerçek hata, çözüm ayrımı koruma seviyesi, alarm ve A'nın şüpheli olduğu aralık.
Gerçek hata koruma seviyesinin ÜSTÜNDE ve alarm yoksa: tehlikeli yanıltıcı bilgi (HMI).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rsf import ReliableFusion
from rsf.fault_injection import Fault, apply_faults
from rsf.motion_model import generate_piecewise_trajectory
from rsf.sensor_simulator import SensorConfig, simulate_sensors

T_OUT = np.arange(0.5, 25.0001, 0.02)
FAULT = (6.0, 16.0)


def main():
    t, pos, vel = generate_piecewise_trajectory([0, 0], 2.0, 0.0,
                                                [(10, 0.0), (5, np.pi / 10), (10, 0.0)], 0.01)
    sensors = [SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
               SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
               SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025,
                            kind="velocity")]
    ms, _ = apply_faults(simulate_sensors(sensors, t, pos, seed=0, vel_truth=vel),
                         [Fault("A", "bias", *FAULT, vector=(4.0, 0.0))], seed=1000)
    truth = np.column_stack([np.interp(T_OUT, t, pos[:, 0]), np.interp(T_OUT, t, pos[:, 1])])

    res = {}
    for prof in ("katmansız", "F7d"):
        outs = ReliableFusion(profile=prof).run(ms, T_OUT)
        ok = np.array([o is not None for o in outs])
        tt = T_OUT[ok]
        o = [x for x in outs if x is not None]
        err = np.linalg.norm(np.array([x.position for x in o]) - truth[ok], axis=1)
        res[prof] = dict(t=tt, err=err, pl=np.array([x.pl for x in o]),
                         alarm=np.array([x.alarm for x in o]),
                         susp=np.array([x.trust.get("A", 1.0) < 0.5 for x in o]))

    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    titles = {"katmansız": "Layerless fusion (plain OOSM, same sensors): tight claimed bound, "
                           "but the true error exceeds it without any alarm",
              "F7d": "This repository (F7d): fault isolated, error bounded, alarm while uncertain"}
    for a, prof in zip(ax, ("katmansız", "F7d")):
        r = res[prof]
        a.axvspan(*FAULT, color="0.92", label="sensor A biased by 4 m")
        hmi = (r["err"] > r["pl"]) & ~r["alarm"]
        a.plot(r["t"], r["pl"], color="tab:blue", lw=1.6, label="protection level (claimed bound)")
        a.plot(r["t"], r["err"], color="black", lw=1.2, label="true error")
        if hmi.any():
            a.fill_between(r["t"], 0, r["err"].max() * 1.05, where=hmi, color="tab:red",
                           alpha=0.25, lw=0, label=f"misleading: error > bound, no alarm "
                                                   f"({hmi.mean():.0%} of time)")
        if r["alarm"].any():
            a.fill_between(r["t"], 0, 0.35, where=r["alarm"], color="tab:orange", alpha=0.8,
                           lw=0, transform=a.get_xaxis_transform(), label="alarm")
        if prof == "F7d" and r["susp"].any():
            a.fill_between(r["t"], 0.0, 0.06, where=r["susp"], color="tab:purple", alpha=0.8,
                           lw=0, transform=a.get_xaxis_transform(), label="A isolated (suspect)")
        a.set(ylabel="metres", title=titles[prof], ylim=(0, 11.5))
        a.title.set_fontsize(10)
        a.grid(alpha=0.3)
        a.legend(fontsize=7.5, loc="upper right", ncol=3, framealpha=0.95)
    ax[1].set_xlabel("time [s]")
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "docs" / "hero.png"
    fig.savefig(out, dpi=140)
    print(f"kaydedildi: {out}")
    for prof, r in res.items():
        hmi = (r["err"] > r["pl"]) & ~r["alarm"]
        print(f"  {prof:<10} maks hata {r['err'].max():.2f} m | yanıltıcı (HMI) {hmi.mean():.1%} | "
              f"alarm {r['alarm'].mean():.1%}")


if __name__ == "__main__":
    main()
