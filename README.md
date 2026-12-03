# rsf — Reliable Sensor Fusion

**Delay‑aware, timing‑aware Kalman fusion of delayed and possibly faulty sensors, with online
integrity monitoring.** Every estimate comes with a *protection level* ("my error is very likely
below X m") and an *alarm* ("don't trust me right now"). The goal is not only accuracy: the
system must **never silently mislead**.

![tests](https://github.com/mkaayaa/reliable-sensor-fusion/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue) ![license](https://img.shields.io/badge/license-MIT-green)

![Layerless fusion vs this repository under a 4 m sensor bias](docs/hero.png)

*Same sensors, same fault (sensor A biased by 4 m between 6 and 16 s). Top: a plain fusion filter
claims a 0.5 m bound while its true error grows to 2.7 m — misleading 73 % of the time, never
alarming. Bottom: this repository raises an alarm, isolates A within ~1.4 s, keeps the error
around 1 m and its protection level above the error. Reproduce: `python -m experiments.plot_hero`.*

> Simulation study (2‑D, constant‑velocity model). All numbers below come from the experiments
> in this repository on **test seeds that were never used for tuning**. Code comments and the
> learning notes (`docs/`) are in Turkish; this README and the public API are in English.

---

## The problem

Two position sensors (A: accurate but slow, 0.3–1.0 s delay; B: noisy but fast) and a precise
velocity sensor (C, e.g. wheel odometry) report to a fusion filter over a network. Packets arrive
late and **out of order**; any sensor may fail (bias, drift, noise, outage, scale error); a
sensor's **clock** may be wrong; the **network** may become congested.

A standard Kalman filter that simply fuses everything is accurate on average, but it is
**confidently wrong** under faults: its covariance shrinks, so its error bound no longer covers
the true error.

## What this repository adds

| | |
|---|---|
| **Delay handling** | Out‑of‑sequence measurements via buffer → rewind → replay (standard, [Bar‑Shalom 2002](https://doi.org/10.1109/taes.2002.1039398)) |
| **Per‑sensor trust** | Dedicated per‑sensor filters, self/cross consistency, episode‑based attribution with a blame margin, hysteresis recovery, last‑resort rule; trust `c` scales `R = R0 / c` |
| **Velocity sensor as arbiter and as sensor** | Breaks 2‑sensor ties; fused into the main filter, with its own fault detection & exclusion |
| **Delay‑aware solution separation** | Integrity subsolutions are **time‑aligned** with the main solution (both mean *and* covariance) and fully **nested** (same weights minus one sensor) |
| **Absolute consistency gate** | Arbiter decisions are confirmed against an independent reference that excludes the sensor |
| **Timing faults** | Learns each sensor's delay signature, repairs clock offset/drift, and **distinguishes a wrong clock from a congested network** using the *value* of the measurement (log‑likelihood ratio) |
| **ż·δ theory** | A timestamp error δ produces an error ≈ ż·δ. Detectability and harm both scale with v·δ ⇒ *an undetectable timing fault is a harmless one*; validated by experiment |

To the best of our knowledge (see [Related work](#related-work)), the time‑alignment of
solution‑separation subsolutions, timing faults as a fault hypothesis, and clock‑vs‑network
discrimination from measurement content have not been treated together before. This is a
simulation study, not a claim of novelty for each building block — those are well known.

## Key results

Monte‑Carlo on **held‑out test seeds 0–29** (thresholds were tuned only on seeds 100–109), standard
trajectory, 12 scenarios (nominal, sensor bias/drift/noise/outage, velocity‑sensor scale error, clock
skew/offset, network congestion). Full tables: `python -m experiments.run_all` → `results/`.

| Metric (mean over 12 scenarios) | Plain fusion, same sensors ("layerless") | This repository (F7d) |
|---|---|---|
| Position RMSE change vs. fixed‑R two‑sensor baseline | −55.0 % | **−71.9 %** |
| Hazardously misleading information (error > bound, no alarm) | 33.5 % of time | **0.0 %** |
| Alarm rate (nominal scenario) | 0 % (never alarms) | 7.7 % (0.1 %) |
| Availability (bound < 10 m and no alarm) | 100 %* | 89.5 % |

\* available but not trustworthy: its bound is violated a third of the time.

Selected scenarios, RMSE [m]: sensor A biased 4 m — layerless 1.57, **F7d 0.40**; combined faults —
1.14 vs **0.52**; velocity‑sensor scale error — 1.41 vs **0.79**. Where nothing is wrong F7d costs a little:
nominal 0.211 vs 0.202 m, network congestion on A 0.231 vs 0.203 m.

On 50 **unseen** scenario variants (seeds 500–549, never used for tuning): RMSE 0.40 m vs 0.53 m,
misleading information 0 % of time (no run above 0) vs 24 %; F7d is >5 % worse than layerless in 6 of 50
variants (worst: 0.33 vs 0.14 m). On a stop‑and‑go trajectory (same seeds): F7d −74.6 % vs layerless
−61.5 %, misleading information 0 % vs 33.1 %, alarm 10.4 %, availability 86.9 %.

## Install

```bash
git clone https://github.com/mkaayaa/reliable-sensor-fusion.git
cd reliable-sensor-fusion
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux / macOS:          source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q                  # all tests should pass
python -m examples.ornek_kullanim    # 25‑second demo, prints the system's state each second
```

The library itself only needs **numpy**; `matplotlib` and `pytest` are for experiments and tests.
Tested automatically on Windows, Linux and macOS with Python 3.10–3.13.

## Use it

```python
import numpy as np
from rsf import ReliableFusion, read_measurements_csv

fusion = ReliableFusion(profile="F7d", alert_limit=10.0)     # A, B (position) + C (velocity)
packets = read_measurements_csv("packets.csv")
for out in fusion.run(packets, output_times=np.arange(0, 25, 0.1)):
    if out is None:                  # filter not initialised yet
        continue
    print(out.position, out.pl, out.alarm, out.trust, out.modes)
```

Streaming use: call `fusion.receive(packet)` for every packet **in arrival order**, and
`fusion.output(t)` whenever you need an estimate. `output` returns:

| field | meaning |
|---|---|
| `position`, `velocity`, `P` | state estimate and covariance |
| `pl` | protection level [m] — "error very likely below this" |
| `alarm` | subsolutions disagree → do not trust this output |
| `available` | `pl < alert_limit` and no alarm |
| `trust`, `modes` | per‑sensor trust `c ∈ [0.02, 1]` and state (`normal` / `şüpheli` = suspect / `toparlanma` = recovering) |
| `velocity_excluded`, `clock_repair` | velocity sensor excluded? sensors under clock repair |

**CSV format** (header required): `sensor_id,t_meas,t_arrival,z1,z2,sigma,kind`
— `t_meas` is the sensor's own timestamp (may be wrong), `t_arrival` the receiver's clock,
`kind` is `position` (m) or `velocity` (m/s), `R = sigma²·I`.

**Profiles**: `"F7d"` (recommended), `"F7c"` (velocity sensor only as arbiter),
`"katmansız"` (= layerless baseline, plain OOSM; for comparison only — it misleads under faults).
Any parameter can be overridden: `ReliableFusion(t_llr=6.0)`.

## Reproduce

```bash
python -m experiments.run_all          # every experiment, ~10–15 min; summary in results/summary.md
python -m experiments.run_all --list   # list of experiments
```

## Architecture

```mermaid
flowchart LR
    A[Sensor A<br/>position] --> TM[Timing monitor<br/>clock repair · clock vs network LLR]
    B[Sensor B<br/>position] --> TM
    C[Sensor C<br/>velocity] --> ARB
    TM --> TA[Track A] & TB[Track B]
    TA & TB --> TR[Trust & attribution<br/>self/cross consistency · episodes]
    ARB[Arbiter + FDE for C] --> TR
    TR -->|R = R0 / c| MAIN[Main OOSM filter]
    C --> MAIN
    MAIN --> SS[Delay-aware solution separation<br/>A faulty: B+C · B faulty: A+C · C faulty: A+B]
    SS --> OUT[estimate · PL · alarm]
```

| file | role |
|---|---|
| `rsf/fusion_api.py` | `ReliableFusion` — public streaming API, profiles, CSV reader |
| `rsf/reliability.py` | engine: packet loop, filters, hypothesis subsolutions |
| `rsf/reliability_trust.py` | trust, attribution, recovery, last resort, reference gate |
| `rsf/reliability_arbiter.py` | velocity arbiter and its fault detection & exclusion |
| `rsf/reliability_timing.py` | delay signature, clock repair, clock‑vs‑network test |
| `rsf/reliability_params.py` | all thresholds (grouped, documented) |
| `rsf/delay_handling.py` | OOSM rewind/replay |
| `rsf/integrity.py` | protection levels, integrity metrics |
| `rsf/timing_theory.py` | closed‑form ż·δ results |
| `rsf/sensor_simulator.py`, `fault_injection.py`, `motion_model.py` | simulation |

## Limitations (honest list)

- **Simulation only**, 2‑D, constant‑velocity model, exactly 2 position sensors + 1 velocity sensor.
- Thresholds were tuned on simulated sensors; with real sensors measure `sigma` and delay ranges first.
- Without the velocity sensor (`F7c`) the system is fragile under manoeuvres (stop‑and‑go).
- **Open problem:** a slow position drift and a velocity scale error can look identical; the
  velocity sensor may then be wrongly excluded (small‑drift case worse than the layerless baseline).
- The clock‑vs‑network test needs motion (v·ê ≳ 0.4 m) and an accurate reference; it still makes
  10–25 % wrong "clock" decisions under congestion (theory predicts fewer — open question).
- `HMI = 0` is an empirical observation on the tested scenarios, **not** a certified integrity risk.

## Related work

Verified DOIs. Building blocks used here:

- **Out‑of‑sequence measurements:** Y. Bar‑Shalom, "Update with out‑of‑sequence measurements in tracking: exact solution," *IEEE TAES*, 2002. [doi:10.1109/taes.2002.1039398](https://doi.org/10.1109/taes.2002.1039398) · T. D. Larsen et al., "Incorporation of time delayed measurements in a discrete‑time Kalman filter," *IEEE CDC*, 1998. [doi:10.1109/cdc.1998.761918](https://doi.org/10.1109/cdc.1998.761918)
- **Kalman‑filter integrity / solution separation:** R. G. Brenner, "Integrated GPS/inertial fault detection availability," *NAVIGATION*, 1996. [doi:10.1002/j.2161-4296.1996.tb01920.x](https://doi.org/10.1002/j.2161-4296.1996.tb01920.x) · J. Blanch, T. Walter, P. Enge et al., "Baseline advanced RAIM user algorithm and possible improvements," *IEEE TAES*, 2015. [doi:10.1109/taes.2014.130739](https://doi.org/10.1109/taes.2014.130739) · M. Joerger, B. Pervan, "Kalman filter‑based integrity monitoring against sensor faults," *JGCD*, 2013. [doi:10.2514/1.59480](https://doi.org/10.2514/1.59480) · G. D. Arana, M. Joerger, M. Spenko, "Efficient integrity monitoring for KF‑based localization," *ICRA*, 2019. [doi:10.1109/icra.2019.8794362](https://doi.org/10.1109/icra.2019.8794362)
- **Multi‑sensor solution separation and readmission:** Q. Meng, L.-T. Hsu, "Integrity monitoring for all‑source navigation enhanced by Kalman filter‑based solution separation," *IEEE Sensors J.*, 2021. [doi:10.1109/jsen.2020.3026081](https://doi.org/10.1109/jsen.2020.3026081) · B. Kujur et al., "Multi‑sensor fault detection, exclusion and readmission," *ION GNSS+*, 2022. [doi:10.33012/2022.18474](https://doi.org/10.33012/2022.18474)
- **Timestamp uncertainty and temporal calibration:** M. Li, A. I. Mourikis, "Online temporal calibration for camera–IMU systems," *IJRR*, 2014. [doi:10.1177/0278364913515286](https://doi.org/10.1177/0278364913515286) · C. Veibäck, G. Hendeby, F. Gustafsson, "Uncertain timestamps in linear state estimation," *IEEE TAES*, 2019. [doi:10.1109/taes.2018.2869648](https://doi.org/10.1109/taes.2018.2869648) · T. Wodtko, A. Scheible, M. Buchholz, "Self‑assessment and correction of sensor synchronization," *IEEE ITSC*, 2024. [doi:10.1109/itsc58415.2024.10919878](https://doi.org/10.1109/itsc58415.2024.10919878)
- **Clock offset vs. network delay:** S. B. Moon, P. Skelly, D. Towsley, "Estimation and removal of clock skew from network delay measurements," *IEEE INFOCOM*, 1999. [doi:10.1109/infcom.1999.749287](https://doi.org/10.1109/infcom.1999.749287) — from timing data alone, a constant clock offset cannot be separated from a constant delay; this is why our test uses the measured value instead.
- **Closest system we found:** S. Kondratyev et al., "Risk‑aware fault‑tolerant multisensor fusion …," *Sensors*, 2026. [doi:10.3390/s26185702](https://doi.org/10.3390/s26185702) — combines timestamp correction, buffered OOSM, trust‑scaled R and protection levels; its protection level is covariance‑based (no solution separation) and it does not separate clock errors from network delay.

The literature search (Crossref + web, Dec 2026) is summarised in `docs/`; it is not exhaustive.

## Acknowledgements

Developed by Muhammed Kaya with the assistance of an AI pair programmer (Claude, Anthropic).
Design decisions, experiments and their interpretation are documented step by step in
`PROGRESS.md` and `docs/OGRENME_NOTLARI.md`.

## License

MIT — see [LICENSE](LICENSE).
