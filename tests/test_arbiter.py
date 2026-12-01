import numpy as np
import pytest

from src.delay_handling import run_delayed_fusion
from src.fault_injection import Fault, apply_faults
from src.metrics import rmse_2d, truth_at
from src.motion_model import generate_piecewise_trajectory
from src.reliability import ReliabilityParams, run_reliability_fusion
from src.sensor_simulator import SensorConfig, simulate_sensor, simulate_sensors

DT = 0.01
SIGMA_A = 2.0
T_OUT = np.arange(0, 25.0001, 0.01)
POS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]
C = SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025,
                 kind="velocity")


def truth():
    return generate_piecewise_trajectory(
        [0, 0], 2.0, 0.0, [(10, 0.0), (5, np.pi / 10), (10, 0.0)], DT)


def packets(seed, faults=(), with_c=True):
    t, pos, vel = truth()
    cfgs = POS + ([C] if with_c else [])
    return apply_faults(simulate_sensors(cfgs, t, pos, seed=seed, vel_truth=vel),
                        list(faults), seed=1000 + seed)


# ---------------------------------------------------------------------------
# Hız sensörü ve ölçek arızası
# ---------------------------------------------------------------------------

def test_velocity_sensor_measures_velocity():
    t, pos, vel = truth()
    cfg = SensorConfig("C", 20, 0.0, 0.0, 0.0, kind="velocity")
    ms = simulate_sensor(cfg, t, pos, np.random.default_rng(0), vel_truth=vel)
    for m in ms:
        true_v = [np.interp(m.t_meas, t, vel[:, 0]), np.interp(m.t_meas, t, vel[:, 1])]
        assert np.allclose(m.z, true_v)
        assert m.kind == "velocity"


def test_velocity_sensor_requires_velocity_truth():
    t, pos, _ = truth()
    with pytest.raises(ValueError):
        simulate_sensor(C, t, pos, np.random.default_rng(0))


def test_scale_fault_multiplies_measurement():
    ms_clean, _ = packets(0)
    ms, _ = apply_faults(ms_clean, [Fault("C", "scale", 6.0, 16.0, scale=0.2)])
    ref = {(m.sensor_id, m.packet_id): m for m in ms_clean}
    for m in ms:
        if m.sensor_id == "C" and 6.0 <= m.t_meas < 16.0:
            assert np.allclose(m.z, 1.2 * ref[("C", m.packet_id)].z)


# ---------------------------------------------------------------------------
# Hakem davranışı
# ---------------------------------------------------------------------------

def test_arbiter_off_equals_f7a_without_c():
    ms_with_c, _ = packets(1)
    ms_no_c, _ = packets(1, with_c=False)
    a = run_reliability_fusion(ms_with_c, SIGMA_A, T_OUT,
                               params=ReliabilityParams(use_arbiter=False))
    b = run_reliability_fusion(ms_no_c, SIGMA_A, T_OUT,
                               params=ReliabilityParams(use_arbiter=False))
    assert np.allclose(a["x"], b["x"], equal_nan=True)


def test_velocity_packets_never_enter_main_filter():
    ms, _ = packets(2)
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    main_ids = {h.m.sensor_id for h in out["engine"].main.history}
    assert "C" not in main_ids


def test_no_fault_rarely_suspects_and_does_not_hurt():
    # Hakem kuralı arızasız koşularda nadiren kısa yanlış alarm verebilir (bilinen davranış,
    # ör. tohum 2'de B için). Ölçüt: alarm seyrek ve konum hatasına etkisi ihmal edilebilir.
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    events, ratios = 0, []
    for seed in range(10):
        ms, _ = packets(seed)
        out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
        events += out["stats"]["suspect_events"]
        assert out["engine"].arb_ok
        base = run_delayed_fusion([m for m in ms if m.kind == "position"], "oosm",
                                  SIGMA_A, T_OUT)
        ratios.append(rmse_2d(out["x"][:, :2], p_true, ev) /
                      rmse_2d(base["x"][:, :2], p_true, ev))
    assert events <= 2
    assert max(ratios) < 1.05


def test_drift_on_A_is_attributed_to_A_with_arbiter():
    ms, _ = packets(3, [Fault("A", "drift", 5.0, 20.0, vector=(0.4, 0.0))])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    late = (T_OUT > 14.0) & (T_OUT < 20.0)
    assert np.mean(out["c"]["A"][late] < 0.5) > 0.7
    assert np.mean(out["c"]["B"][late] == 1.0) > 0.9


def test_arbiter_improves_drift_over_f7a_on_average():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    f7a, f7b = [], []
    for seed in range(300, 305):                        # ayrı tohumlar
        ms, _ = packets(seed, [Fault("A", "drift", 5.0, 20.0, vector=(0.4, 0.0))])
        f7a.append(rmse_2d(run_reliability_fusion(
            ms, SIGMA_A, T_OUT, params=ReliabilityParams(use_arbiter=False))["x"][:, :2],
            p_true, ev))
        f7b.append(rmse_2d(run_reliability_fusion(ms, SIGMA_A, T_OUT)["x"][:, :2], p_true, ev))
    assert np.mean(f7b) < 0.85 * np.mean(f7a)


def test_faulty_arbiter_does_not_hurt_much_on_average():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    fixed, f7b = [], []
    for seed in range(300, 305):
        ms, _ = packets(seed, [Fault("C", "scale", 6.0, 16.0, scale=0.2)])
        pos_only = [m for m in ms if m.kind == "position"]
        fixed.append(rmse_2d(run_delayed_fusion(pos_only, "oosm", SIGMA_A, T_OUT)["x"][:, :2],
                             p_true, ev))
        f7b.append(rmse_2d(run_reliability_fusion(ms, SIGMA_A, T_OUT)["x"][:, :2], p_true, ev))
    assert np.mean(f7b) < 1.10 * np.mean(fixed)


def test_arbiter_is_causal():
    ms, _ = packets(4, [Fault("A", "drift", 5.0, 20.0, vector=(0.4, 0.0))])
    T = 13.0
    full = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    cut = run_reliability_fusion([m for m in ms if m.t_arrival <= T], SIGMA_A, T_OUT)
    early = T_OUT <= T
    assert np.allclose(full["x"][early], cut["x"][early], equal_nan=True)
    assert np.array_equal(full["c"]["A"][early], cut["c"]["A"][early])
