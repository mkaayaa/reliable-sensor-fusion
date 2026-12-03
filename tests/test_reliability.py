import numpy as np

from rsf.delay_handling import DelayedFusion, run_delayed_fusion
from rsf.detection_metrics import detection_scores
from rsf.fault_injection import Fault, apply_faults
from rsf.metrics import rmse_2d, truth_at
from rsf.motion_model import generate_piecewise_trajectory
from rsf.reliability import (
    NORMAL,
    SUSPECT,
    ReliabilityParams,
    run_reliability_fusion,
)
from rsf.sensor_simulator import SensorConfig, simulate_sensors

DT = 0.01
SIGMA_A = 2.0
T_OUT = np.arange(0, 25.0001, 0.01)
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]


def truth():
    return generate_piecewise_trajectory(
        [0, 0], 2.0, 0.0, [(10, 0.0), (5, np.pi / 10), (10, 0.0)], DT)


def packets(seed, faults=()):
    t, pos, _ = truth()
    return apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed), list(faults),
                        seed=1000 + seed)


# ---------------------------------------------------------------------------
# Motor kancaları (F7 için eklenenler)
# ---------------------------------------------------------------------------

def test_r_scale_of_one_equals_plain_oosm():
    ms, _ = packets(0)
    a = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT)
    eng = DelayedFusion("oosm", SIGMA_A, r_scale_fn=lambda m: 1.0)
    for m in sorted(ms, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id)):
        eng.receive(m)
    assert np.allclose(eng.kf.x, a["engine"].kf.x)


def test_refresh_without_scale_change_keeps_state():
    ms, _ = packets(1)
    eng = DelayedFusion("oosm", SIGMA_A)
    for m in sorted(ms, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))[:150]:
        eng.receive(m)
    x0, P0 = eng.kf.x.copy(), eng.kf.P.copy()
    eng.refresh()
    assert np.allclose(eng.kf.x, x0) and np.allclose(eng.kf.P, P0)


def test_state_at_past_time_uses_history():
    ms, _ = packets(2)
    eng = DelayedFusion("oosm", SIGMA_A)
    for m in sorted(ms, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))[:120]:
        eng.receive(m)
    h = eng.history[len(eng.history) // 2]
    x, P = eng.state_at(h.t)
    assert np.allclose(x, h.x) and np.allclose(P, h.P)


# ---------------------------------------------------------------------------
# Güvenilirlik katmanı
# ---------------------------------------------------------------------------

def test_no_fault_scenario_raises_no_suspicion():
    for seed in range(3):
        ms, _ = packets(seed)
        out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
        assert out["stats"]["suspect_events"] == 0
        assert all(np.all(c == 1.0) for c in out["c"].values())


def test_no_fault_matches_plain_oosm_exactly():
    ms, _ = packets(3)
    a = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT)
    b = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    assert np.allclose(a["x"], b["x"], equal_nan=True)


def test_large_bias_on_A_is_attributed_to_A_not_B():
    ms, labels = packets(4, [Fault("A", "bias", 6.0, 16.0, vector=(6.0, 0.0))])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    c = out["c"]
    window = (T_OUT > 9.0) & (T_OUT < 15.0)
    assert np.mean(c["A"][window] < 0.5) > 0.8      # A çoğunlukla güvensiz
    assert np.mean(c["B"][window] == 1.0) > 0.9     # B'ye dokunulmadı


def test_recovers_after_fault_ends():
    ms, _ = packets(5, [Fault("B", "bias", 6.0, 12.0, vector=(0.0, 10.0))])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    late = T_OUT > 20.0
    assert np.all(out["c"]["B"][late] == 1.0)
    assert out["engine"].state["B"].mode == NORMAL


def test_trust_is_causal():
    ms, _ = packets(6, [Fault("B", "bias", 6.0, 16.0, vector=(0.0, 8.0))])
    T = 11.0
    full = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    cut = run_reliability_fusion([m for m in ms if m.t_arrival <= T], SIGMA_A, T_OUT)
    early = T_OUT <= T
    assert np.allclose(full["x"][early], cut["x"][early], equal_nan=True)
    assert np.array_equal(full["c"]["B"][early], cut["c"]["B"][early])


def test_bias_on_B_improves_over_fixed_R_on_average():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    fixed, rel = [], []
    for seed in range(200, 205):                      # ayrı tohumlar
        ms, _ = packets(seed, [Fault("B", "bias", 6.0, 16.0, vector=(0.0, 8.0))])
        fixed.append(rmse_2d(run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT)["x"][:, :2],
                             p_true, ev))
        rel.append(rmse_2d(run_reliability_fusion(ms, SIGMA_A, T_OUT)["x"][:, :2],
                           p_true, ev))
    assert np.mean(rel) < np.mean(fixed)


def test_ablation_switches_change_behaviour():
    ms, labels = packets(7, [Fault("B", "bias", 6.0, 16.0, vector=(0.0, 8.0))])
    full = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    no_cross = run_reliability_fusion(ms, SIGMA_A, T_OUT,
                                      params=ReliabilityParams(use_cross=False))
    assert not np.allclose(full["x"], no_cross["x"], equal_nan=True)


def test_suspect_sensor_gets_inflated_R():
    ms, _ = packets(8, [Fault("A", "bias", 6.0, 16.0, vector=(6.0, 0.0))])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    eng = out["engine"]
    st = eng.state["A"]
    if st.mode == SUSPECT:
        a_packet = next(m for m in ms if m.sensor_id == "A")
        assert np.isclose(eng._r_scale(a_packet), 1 / eng.p.c_min)
