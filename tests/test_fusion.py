import numpy as np

from src.fusion import run_fusion_ideal
from src.kalman_filter import KalmanFilterCV, run_single_sensor
from src.metrics import nees, rmse_2d, truth_at
from src.motion_model import generate_constant_velocity, generate_piecewise_trajectory
from src.sensor_simulator import SensorConfig, simulate_sensor, simulate_sensors

DT = 0.01
SIGMA_A = 0.5


def scenario(seed=0):
    t, pos, vel = generate_piecewise_trajectory(
        [0, 0], 2.0, 0.0, [(10, 0.0), (5, np.pi / 10), (10, 0.0)], DT)
    cfgs = [
        SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
        SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
    ]
    return t, pos, vel, simulate_sensors(cfgs, t, pos, seed=seed)


# ---------------------------------------------------------------------------
# predicted_at
# ---------------------------------------------------------------------------

def test_predicted_at_does_not_modify_filter():
    kf = KalmanFilterCV([0, 0, 2, 1], np.eye(4), t0=0.0, sigma_a=0.5)
    x, P = kf.predicted_at(3.0)
    assert np.allclose(x, [6, 3, 2, 1])
    assert np.allclose(kf.x, [0, 0, 2, 1]) and kf.t == 0.0


def test_predicted_at_matches_predict_to():
    kf1 = KalmanFilterCV([1, 2, 3, 4], np.eye(4), t0=0.0, sigma_a=0.7)
    kf2 = KalmanFilterCV([1, 2, 3, 4], np.eye(4), t0=0.0, sigma_a=0.7)
    x, P = kf1.predicted_at(0.37)
    kf2.predict_to(0.37)
    assert np.allclose(x, kf2.x) and np.allclose(P, kf2.P)


# ---------------------------------------------------------------------------
# Füzyon çalıştırıcı
# ---------------------------------------------------------------------------

def test_output_shape_and_nan_before_first_measurement():
    t, pos, _, ms = scenario()
    t_out = np.arange(0, 25.0001, 0.01)
    out = run_fusion_ideal(ms, SIGMA_A, t_out)
    assert out["x"].shape == (len(t_out), 4)
    first = min(m.t_meas for m in ms)
    assert np.all(np.isnan(out["x"][t_out < first - 1e-9]))
    assert not np.any(np.isnan(out["x"][t_out >= first]))


def test_input_order_does_not_matter():
    t, pos, _, ms = scenario()
    t_out = np.arange(0, 25.0001, 0.05)
    shuffled = list(ms)
    np.random.default_rng(1).shuffle(shuffled)
    a = run_fusion_ideal(ms, SIGMA_A, t_out)
    b = run_fusion_ideal(shuffled, SIGMA_A, t_out)
    assert np.allclose(a["x"], b["x"], equal_nan=True)


def test_estimates_are_causal():
    # T anına kadarki çıkışlar, T'den sonraki ölçümler silinince DEĞİŞMEMELİ
    t, pos, _, ms = scenario()
    t_out = np.arange(0, 25.0001, 0.01)
    T = 12.0
    full = run_fusion_ideal(ms, SIGMA_A, t_out)
    cut = run_fusion_ideal([m for m in ms if m.t_meas <= T], SIGMA_A, t_out)
    early = t_out <= T
    assert np.allclose(full["x"][early], cut["x"][early], equal_nan=True)


def test_single_sensor_matches_run_single_sensor():
    t, pos, _ = generate_constant_velocity([0, 0], [2, 1], 20, DT)
    ms = simulate_sensor(SensorConfig("A", 10, 1.0, 0.0, 0.0), t, pos,
                         np.random.default_rng(3))
    ref = run_single_sensor(ms, SIGMA_A)
    out = run_fusion_ideal(ms, SIGMA_A, ref["t"])    # çıkışlar = ölçüm anları
    assert np.allclose(out["x"], ref["x"])
    assert np.allclose(out["P"], ref["P"])


def test_two_sensors_give_lower_uncertainty_than_one():
    t, pos, _, ms = scenario()
    t_out = np.arange(5, 25.0001, 0.1)
    only_a = run_fusion_ideal([m for m in ms if m.sensor_id == "A"], SIGMA_A, t_out)
    both = run_fusion_ideal(ms, SIGMA_A, t_out)
    tr_a = np.trace(only_a["P"][:, :2, :2], axis1=1, axis2=2).mean()
    tr_ab = np.trace(both["P"][:, :2, :2], axis1=1, axis2=2).mean()
    assert tr_ab < tr_a


def test_update_log_contains_every_measurement_once():
    t, pos, _, ms = scenario()
    out = run_fusion_ideal(ms, SIGMA_A, np.arange(0, 25.0001, 0.01))
    assert len(out["log"]) == len(ms)
    assert {s for s, _, _ in out["log"]} == {"A", "B"}


# ---------------------------------------------------------------------------
# Ölçütler
# ---------------------------------------------------------------------------

def test_rmse_2d_known_value_and_nan_handling():
    est = np.array([[3.0, 4.0], [0.0, 0.0], [np.nan, np.nan]])
    true = np.zeros((3, 2))
    # hatalar: 5 m ve 0 m → sqrt((25 + 0) / 2)
    assert np.isclose(rmse_2d(est, true), np.sqrt(12.5))
    assert np.isclose(rmse_2d(est, true, mask=np.array([True, False, True])), 5.0)


def test_truth_at_interpolates():
    t = np.array([0.0, 1.0])
    v = np.array([[0.0, 0.0], [2.0, 4.0]])
    assert np.allclose(truth_at([0.5], t, v), [[1.0, 2.0]])


def test_nees_known_value():
    x = np.zeros((1, 2))
    P = np.array([np.diag([4.0, 1.0])])
    true = np.array([[2.0, 1.0]])
    assert np.allclose(nees(x, P, true), [2.0])     # 2²/4 + 1²/1
