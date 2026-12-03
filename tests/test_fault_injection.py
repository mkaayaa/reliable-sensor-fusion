import math

import numpy as np
import pytest

from rsf.delay_handling import run_delayed_fusion
from rsf.detection_metrics import detection_scores
from rsf.fault_injection import SCENARIOS, Fault, apply_faults, fault_window_mask
from rsf.motion_model import generate_piecewise_trajectory
from rsf.sensor_simulator import SensorConfig, simulate_sensors

DT = 0.01
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
]


def clean(seed=0):
    t, pos, _ = generate_piecewise_trajectory(
        [0, 0], 2.0, 0.0, [(10, 0.0), (5, np.pi / 10), (10, 0.0)], DT)
    return simulate_sensors(SENSORS, t, pos, seed=seed)


def by_key(ms):
    return {(m.sensor_id, m.packet_id): m for m in ms}


# ---------------------------------------------------------------------------
# Enjeksiyon
# ---------------------------------------------------------------------------

def test_no_faults_leaves_packets_unchanged():
    ms = clean()
    out, labels = apply_faults(ms, [])
    assert len(out) == len(ms)
    ref = by_key(ms)
    for m in out:
        assert np.array_equal(m.z, ref[(m.sensor_id, m.packet_id)].z)
    assert all(v is None for v in labels.values())


def test_bias_only_inside_window_and_only_target_sensor():
    ms = clean()
    f = Fault("A", "bias", 6.0, 16.0, vector=(4.0, -1.0))
    out, labels = apply_faults(ms, [f])
    ref = by_key(ms)
    for m in out:
        diff = m.z - ref[(m.sensor_id, m.packet_id)].z
        if m.sensor_id == "A" and 6.0 <= m.t_meas < 16.0:
            assert np.allclose(diff, [4.0, -1.0])
            assert labels[(m.sensor_id, m.packet_id)] == "bias"
        else:
            assert np.allclose(diff, 0.0)
            assert labels[(m.sensor_id, m.packet_id)] is None


def test_drift_grows_linearly():
    ms = clean()
    f = Fault("A", "drift", 5.0, 20.0, vector=(0.4, 0.0))
    out, _ = apply_faults(ms, [f])
    ref = by_key(ms)
    for m in out:
        if m.sensor_id == "A" and 5.0 <= m.t_meas < 20.0:
            diff = m.z - ref[(m.sensor_id, m.packet_id)].z
            assert np.allclose(diff, [0.4 * (m.t_meas - 5.0), 0.0])


def test_noise_fault_increases_spread_and_keeps_nominal_R():
    ms = clean()
    f = Fault("B", "noise", 0.0, 25.1, extra_std=9.0)
    out, _ = apply_faults(ms, [f], seed=1)
    ref = by_key(ms)
    diffs = np.array([m.z - ref[(m.sensor_id, m.packet_id)].z for m in out if m.sensor_id == "B"])
    assert np.allclose(diffs.std(axis=0), 9.0, rtol=0.15)
    assert all(np.allclose(m.R, ref[(m.sensor_id, m.packet_id)].R) for m in out)


def test_outage_removes_packets_but_keeps_label():
    ms = clean()
    f = Fault("A", "outage", 5.0, 15.0)
    out, labels = apply_faults(ms, [f])
    assert not any(m.sensor_id == "A" and 5.0 <= m.t_meas < 15.0 for m in out)
    n_out = sum(1 for v in labels.values() if v == "outage")
    assert n_out > 0 and len(out) == len(ms) - n_out


def test_measurement_has_no_fault_information():
    # Etiket paketin içine sızmamalı
    out, _ = apply_faults(clean(), SCENARIOS["birleşik"])
    fields = set(out[0].__dataclass_fields__)
    assert fields == {"sensor_id", "packet_id", "t_meas", "t_arrival", "z", "R", "kind"}


def test_output_sorted_by_arrival_and_original_not_modified():
    ms = clean()
    z_before = [m.z.copy() for m in ms]
    out, _ = apply_faults(ms, SCENARIOS["A bias"])
    assert [m.t_arrival for m in out] == sorted(m.t_arrival for m in out)
    assert all(np.array_equal(a, m.z) for a, m in zip(z_before, ms))


def test_invalid_fault_raises():
    with pytest.raises(ValueError):
        Fault("A", "explode", 0, 1)
    with pytest.raises(ValueError):
        Fault("A", "bias", 5, 5)


def test_fault_window_mask():
    t = np.array([0.0, 5.0, 9.99, 10.0])
    mask = fault_window_mask(t, [Fault("A", "bias", 5.0, 10.0)])
    assert mask.tolist() == [False, True, True, False]


# ---------------------------------------------------------------------------
# Kapılama ve tespit ölçütleri
# ---------------------------------------------------------------------------

def test_detection_scores_known_values():
    decisions = {("A", 0): False, ("A", 1): False, ("A", 2): True, ("A", 3): True}
    labels = {("A", 0): "bias", ("A", 1): None, ("A", 2): "bias", ("A", 3): None}
    s = detection_scores(decisions, labels)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["false_alarm_rate"] == 0.5


def test_no_gate_accepts_everything():
    out = run_delayed_fusion(clean(), "oosm", 2.0, np.arange(0, 25.0001, 0.05))
    assert all(out["decisions"].values())
    assert out["stats"]["gated"] == 0


def test_gate_rejects_large_bias_packets():
    ms, labels = apply_faults(clean(), [Fault("B", "bias", 6.0, 16.0, vector=(0.0, 20.0))])
    out = run_delayed_fusion(ms, "oosm", 2.0, np.arange(0, 25.0001, 0.05),
                             gate_threshold=9.210)
    s = detection_scores(out["decisions"], labels)
    assert s["recall"] > 0.8               # 20 m sapma (≈7σ) kolayca yakalanmalı


def test_gate_with_infinite_threshold_equals_no_gate():
    ms = clean()
    t_out = np.arange(0, 25.0001, 0.05)
    a = run_delayed_fusion(ms, "oosm", 2.0, t_out)
    b = run_delayed_fusion(ms, "oosm", 2.0, t_out, gate_threshold=math.inf)
    assert np.allclose(a["x"], b["x"], equal_nan=True)


def test_congestion_delays_arrival_only():
    from rsf.fault_injection import apply_faults, Fault
    from rsf.sensor_simulator import SensorConfig, simulate_sensors
    from rsf.motion_model import generate_constant_velocity
    t, pos, vel = generate_constant_velocity((0.0, 0.0), (1.0, 0.0), 10.0, 0.01)
    ms = simulate_sensors([SensorConfig("A", 10, 1.0, 0.1, 0.2)], t, pos, seed=1)
    out, labels = apply_faults(ms, [Fault("A", "congestion", 3.0, 6.0, extra_delay=0.5,
                                          delay_jitter=0.2)])
    orig = {m.packet_id: m for m in ms}
    for m in out:
        o = orig[m.packet_id]
        assert np.allclose(m.z, o.z) and m.t_meas == o.t_meas
        extra = m.t_arrival - o.t_arrival
        if 3.0 <= o.t_meas < 6.0:
            assert 0.5 - 1e-12 <= extra <= 0.7 + 1e-12
            assert labels[("A", m.packet_id)] == "congestion"
        else:
            assert extra == 0.0
