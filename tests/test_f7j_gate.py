"""F7j: mutlak tutarlılık kapısı + tam iç içe alt çözümler (yalnız F7d)."""
import numpy as np

from rsf.fault_injection import Fault, apply_faults
from rsf.integrity import protection_levels
from rsf.motion_model import generate_piecewise_trajectory
from rsf.reliability import ReliabilityParams, run_reliability_fusion
from rsf.sensor_simulator import SensorConfig, simulate_sensors

SIGMA_A = 2.0
T_OUT = np.arange(0, 25.0001, 0.05)
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
    SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025, kind="velocity"),
]
OLD = dict(fuse_velocity=True, ref_gate=False, nested_trust=False)
NEW = dict(fuse_velocity=True)
BIAS = [Fault("A", "bias", 6.0, 16.0, vector=(4.0, 0.0))]


def run(seed, faults, kw):
    t, pos, vel = generate_piecewise_trajectory([0, 0], 2.0, 0.0,
                                                [(10, 0.0), (5, np.pi / 10), (10, 0.0)], 0.01)
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed, vel_truth=vel),
                         faults, seed=1000 + seed)
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True,
                                 params=ReliabilityParams(**kw))
    subs = [(x[:, :2], P[:, :2, :2]) for x, P in out["subsolutions"].values()]
    _, alarm, _ = protection_levels(out["x"][:, :2], out["P"][:, :2, :2], subs)
    p_true = np.column_stack([np.interp(T_OUT, t, pos[:, 0]), np.interp(T_OUT, t, pos[:, 1])])
    err = np.linalg.norm(out["x"][:, :2] - p_true, axis=1)
    return out, alarm, err


def test_biased_sensor_held_until_fault_ends_and_not_reblamed():
    """Örnek senaryo (tohum 0): A arıza sürerken bırakılmaz, arıza bitince yeniden suçlanmaz."""
    out, _, err = run(0, BIAS, NEW)
    cA = out["c"]["A"]
    during = (T_OUT >= 9.0) & (T_OUT < 16.0)
    after = T_OUT >= 23.0
    assert np.all(cA[during] < 0.5)
    assert np.all(cA[after] > 0.9)
    assert np.max(err[(T_OUT >= 9.0) & (T_OUT < 20.0)]) < 1.5


def test_nested_subsolutions_remove_spurious_alarms():
    """Tam iç içe alt çözümler: arıza yalıtıldıktan sonra yanlış alarm ortadan kalkar."""
    rates_old, rates_new = [], []
    for seed in (200, 201, 202):
        _, a_old, _ = run(seed, BIAS, OLD)
        _, a_new, _ = run(seed, BIAS, NEW)
        isolated = (T_OUT >= 10.0) & (T_OUT < 16.0)
        rates_old.append(a_old[isolated].mean())
        rates_new.append(a_new[isolated].mean())
    assert np.mean(rates_new) < 0.2 < np.mean(rates_old)


def test_gate_inactive_without_velocity_fusion():
    """Kapı yalnız F7d'de çalışır: C'siz yapılandırmada parametre sonucu değiştirmez."""
    t, pos, vel = generate_piecewise_trajectory([0, 0], 2.0, 0.0, [(25, 0.0)], 0.01)
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=203, vel_truth=vel), BIAS,
                         seed=1203)
    a = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(ref_gate=True))
    b = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(ref_gate=False,
                                                                           nested_trust=False))
    assert np.array_equal(a["x"], b["x"], equal_nan=True)
