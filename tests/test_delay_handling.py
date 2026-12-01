import math

import numpy as np
import pytest

from src.delay_handling import DelayedFusion, run_delayed_fusion
from src.fusion import run_fusion_ideal
from src.kalman_filter import KalmanFilterCV
from src.motion_model import generate_piecewise_trajectory
from src.sensor_simulator import Measurement, SensorConfig, simulate_sensors

DT = 0.01
SIGMA_A = 2.0
T_OUT = np.arange(0, 25.0001, 0.01)


def truth():
    return generate_piecewise_trajectory(
        [0, 0], 2.0, 0.0, [(10, 0.0), (5, np.pi / 10), (10, 0.0)], DT)


def sensors(delay_a=(0.3, 1.0), delay_b=(0.0, 0.1), drop=0.1):
    return [
        SensorConfig("A", 10, 1.0, *delay_a, dropout_prob=drop),
        SensorConfig("B", 10, 3.0, *delay_b, dropout_prob=drop, time_offset=0.05),
    ]


def measurements(seed=0, **kw):
    t, pos, _ = truth()
    return simulate_sensors(sensors(**kw), t, pos, seed=seed)


def ideal_final_state(ms, sigma_a):
    """Tüm ölçümler ölçüm zamanı sırasıyla işlenince ulaşılan son durum (referans)."""
    ordered = sorted(ms, key=lambda m: m.t_meas)
    kf = KalmanFilterCV.from_first_measurement(ordered[0].z, ordered[0].R,
                                               ordered[0].t_meas, sigma_a)
    for m in ordered[1:]:
        kf.predict_to(m.t_meas)
        kf.update(m.z, m.R)
    return kf


# ---------------------------------------------------------------------------
# Gecikme yokken üç yöntem de ideal ile aynı olmalı
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["naive", "reject", "oosm"])
def test_all_methods_equal_ideal_when_there_is_no_delay(method):
    ms = measurements(delay_a=(0.0, 0.0), delay_b=(0.0, 0.0))
    ideal = run_fusion_ideal(ms, SIGMA_A, T_OUT)
    out = run_delayed_fusion(ms, method, SIGMA_A, T_OUT)
    assert np.allclose(out["x"], ideal["x"], equal_nan=True)
    assert out["stats"]["rejected"] == 0


# ---------------------------------------------------------------------------
# OOSM: tampon yeterince büyükse sonuç, ideal sıralı işlemeyle BİREBİR aynı
# ---------------------------------------------------------------------------

def test_oosm_with_unbounded_buffer_reproduces_ideal_final_state():
    ms = measurements(seed=3)
    out = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT, buffer_len=math.inf)
    ref = ideal_final_state(ms, SIGMA_A)
    eng = out["engine"]
    assert out["stats"]["rejected"] == 0
    assert out["stats"]["used"] == len(ms)
    assert eng.kf.t == ref.t
    assert np.allclose(eng.kf.x, ref.x)
    assert np.allclose(eng.kf.P, ref.P)


def test_oosm_buffer_larger_than_max_delay_rejects_nothing():
    ms = measurements(seed=4)                     # en büyük gecikme 1.0 s
    out = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT, buffer_len=1.5)
    assert out["stats"]["rejected"] == 0
    ref = ideal_final_state(ms, SIGMA_A)
    assert np.allclose(out["engine"].kf.x, ref.x)


def test_oosm_short_buffer_rejects_old_measurements():
    ms = measurements(seed=5)
    out = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT, buffer_len=0.2)
    assert out["stats"]["rejected"] > 0
    assert out["stats"]["used"] + out["stats"]["rejected"] == len(ms)


def test_oosm_reinitializes_when_older_measurement_arrives_before_any_pruning():
    # B (t=0.05) önce gelir; A (t=0.0) daha geç ulaşır ama daha eskidir
    R = np.eye(2)
    b = Measurement("B", 0, 0.05, 0.06, np.array([0.1, 0.0]), R)
    a = Measurement("A", 0, 0.00, 0.50, np.array([0.0, 0.0]), R)
    eng = DelayedFusion("oosm", SIGMA_A, buffer_len=math.inf)
    eng.receive(b)
    eng.receive(a)
    assert eng.stats["reinitialized"] == 1
    assert [h.t for h in eng.history] == [0.0, 0.05]


def test_oosm_history_stays_sorted_and_bounded():
    ms = measurements(seed=6)
    out = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT, buffer_len=1.5)
    h = out["engine"].history
    times = [e.t for e in h]
    assert times == sorted(times)
    # taban kaydı hariç tüm kayıtlar tampon penceresinde
    assert times[1] >= out["engine"].kf.t - 1.5 - 1e-9


# ---------------------------------------------------------------------------
# Reject ve naive
# ---------------------------------------------------------------------------

def test_reject_drops_out_of_sequence_packets():
    ms = measurements(seed=7)
    out = run_delayed_fusion(ms, "reject", SIGMA_A, T_OUT)
    s = out["stats"]
    assert s["rejected"] > 0
    assert s["used"] + s["rejected"] == len(ms)


def test_naive_uses_every_packet():
    ms = measurements(seed=8)
    out = run_delayed_fusion(ms, "naive", SIGMA_A, T_OUT)
    assert out["stats"]["used"] == len(ms)
    assert out["stats"]["rejected"] == 0


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        DelayedFusion("magic", SIGMA_A)


# ---------------------------------------------------------------------------
# Gerçek zamanlılık / nedensellik
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["naive", "reject", "oosm"])
def test_outputs_use_only_packets_that_had_arrived(method):
    # T'den sonra ULAŞAN paketler silinince, T'ye kadarki çıkışlar değişmemeli
    ms = measurements(seed=9)
    T = 12.0
    full = run_delayed_fusion(ms, method, SIGMA_A, T_OUT)
    cut = run_delayed_fusion([m for m in ms if m.t_arrival <= T], method, SIGMA_A, T_OUT)
    early = T_OUT <= T
    assert np.allclose(full["x"][early], cut["x"][early], equal_nan=True)
