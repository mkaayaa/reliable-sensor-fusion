"""Dur-kalk yörüngesinin ortaya çıkardığı iki kural: suçlama payı ve son çare (F7f)."""
import numpy as np

from src.delay_handling import run_delayed_fusion
from src.fault_injection import SCENARIOS, Fault, apply_faults
from src.metrics import rmse_2d, truth_at
from src.motion_model import STOP_AND_GO_SEGMENTS, generate_speed_profile_trajectory
from src.reliability import ReliabilityParams, run_reliability_fusion
from src.sensor_simulator import SensorConfig, simulate_sensors

SIGMA_A = 2.0
T_OUT = np.arange(0, 25.0001, 0.01)
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]
NO_C = dict(use_arbiter=False, use_timing=False)


def run(seed, faults, **kw):
    t, pos, vel = generate_speed_profile_trajectory([0, 0], 0.0, STOP_AND_GO_SEGMENTS, 0.01)
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed, vel_truth=vel),
                         faults, seed=1000 + seed)
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(**NO_C, **kw))
    fixed = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT)
    return (rmse_2d(out["x"][:, :2], p_true, ev), rmse_2d(fixed["x"][:, :2], p_true, ev), out)


def test_blame_ratio_switch():
    """Çok büyük pay → hiç kimse suçlanmaz (belirsiz); varsayılan → bias'lı A suçlanır."""
    _, _, strict = run(200, SCENARIOS["A bias"], t_blame_ratio=100.0)
    assert strict["stats"]["suspect_events"] == 0 and strict["stats"]["ambiguous"] >= 1
    _, _, default = run(200, SCENARIOS["A bias"])
    assert default["stats"]["suspect_events"] >= 1
    assert default["engine"].state["A"].reason is not None or default["c"]["A"].min() < 0.5


def test_reliability_not_worse_than_fixed_on_stop_and_go():
    """Manevra + arıza çakışmasında güvenilirlik katmanı ortalamada sabit R'den kötü olmamalı."""
    for sc in ("A bias", "B bias", "birleşik"):
        ours, fixed = [], []
        for seed in (200, 201, 202, 203):
            e, f, _ = run(seed, SCENARIOS[sc])
            ours.append(e)
            fixed.append(f)
        assert np.mean(ours) <= 1.02 * np.mean(fixed), sc


def test_last_resort_uses_suspect_when_others_silent():
    """B şüpheliyken A kesintiye girerse B tamamen yok sayılmamalı (araç yavaşlarken kör tahmin)."""
    faults = [Fault("B", "noise", 11.0, 19.0, extra_std=9.0), Fault("A", "outage", 16.0, 21.0)]
    on, off = [], []
    for seed in (200, 201, 202):
        on.append(run(seed, faults)[0])
        off.append(run(seed, faults, c_last_resort=0.0)[0])
    assert np.mean(on) < np.mean(off)


def test_last_resort_inactive_when_other_sensor_alive():
    _, _, out = run(204, SCENARIOS["B gürültü"])
    eng = out["engine"]
    eng.now = eng.state["A"].last_arrival          # A az önce paket gönderdi
    assert not eng._others_silent("B")
    eng.now = eng.state["A"].last_arrival + 1.0    # A 1 s'dir sessiz
    assert eng._others_silent("B")
