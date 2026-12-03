import numpy as np

from rsf.delay_handling import run_delayed_fusion
from rsf.fault_injection import Fault, apply_faults
from rsf.integrity import integrity_metrics, k_from_prob, protection_levels
from rsf.metrics import rmse_2d, truth_at
from rsf.motion_model import generate_piecewise_trajectory
from rsf.reliability import ReliabilityParams, run_reliability_fusion
from rsf.sensor_simulator import SensorConfig, simulate_sensors

DT = 0.01
SIGMA_A = 2.0
T_OUT = np.arange(0, 25.0001, 0.01)
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
    SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025,
                 kind="velocity"),
]
A_SKEW = Fault("A", "clock", 5.0, 25.1, clock_rate=-0.05)
B_OFFSET = Fault("B", "clock", 8.0, 18.0, clock_offset=0.3)


def truth():
    return generate_piecewise_trajectory(
        [0, 0], 2.0, 0.0, [(10, 0.0), (5, np.pi / 10), (10, 0.0)], DT)


def packets(seed, faults=()):
    t, pos, vel = truth()
    return apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed, vel_truth=vel),
                        list(faults), seed=1000 + seed)


# ---------------------------------------------------------------------------
# Zaman damgası arızası
# ---------------------------------------------------------------------------

def test_clock_fault_changes_only_timestamp():
    clean, _ = packets(0)
    faulty, _ = packets(0, [A_SKEW])
    ref = {(m.sensor_id, m.packet_id): m for m in clean}
    for m in faulty:
        r = ref[(m.sensor_id, m.packet_id)]
        assert np.array_equal(m.z, r.z) and m.t_arrival == r.t_arrival
        if m.sensor_id == "A" and r.t_meas >= 5.0:
            assert np.isclose(m.t_meas, r.t_meas - 0.05 * (r.t_meas - 5.0))
        else:
            assert m.t_meas == r.t_meas


def test_positive_clock_offset_creates_impossible_packets():
    faulty, _ = packets(1, [B_OFFSET])
    assert any(m.t_meas > m.t_arrival for m in faulty if m.sensor_id == "B")


def test_timing_monitor_quiet_without_faults():
    for seed in range(5):
        ms, _ = packets(seed)
        out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
        assert out["stats"]["timing_events"] == 0
        assert out["stats"]["impossible_packets"] == 0


def test_timing_monitor_detects_both_clock_faults():
    for fault in (A_SKEW, B_OFFSET):
        ms, _ = packets(2, [fault])
        out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
        assert out["stats"]["timing_events"] >= 1


def test_repair_beats_fixed_R_and_exclusion_under_clock_skew():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    fixed, repair, exclude = [], [], []
    for seed in range(300, 305):                          # ayrı tohumlar
        ms, _ = packets(seed, [A_SKEW])
        pos_only = [m for m in ms if m.kind == "position"]
        fixed.append(rmse_2d(run_delayed_fusion(pos_only, "oosm", SIGMA_A, T_OUT)["x"][:, :2],
                             p_true, ev))
        repair.append(rmse_2d(run_reliability_fusion(ms, SIGMA_A, T_OUT)["x"][:, :2],
                              p_true, ev))
        exclude.append(rmse_2d(run_reliability_fusion(
            ms, SIGMA_A, T_OUT, params=ReliabilityParams(timing_repair=False))["x"][:, :2],
            p_true, ev))
    assert np.mean(repair) < np.mean(fixed)
    assert np.mean(repair) < np.mean(exclude)


def test_timing_monitor_is_causal():
    ms, _ = packets(3, [A_SKEW])
    T = 14.0
    full = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    cut = run_reliability_fusion([m for m in ms if m.t_arrival <= T], SIGMA_A, T_OUT)
    early = T_OUT <= T
    assert np.allclose(full["x"][early], cut["x"][early], equal_nan=True)


# ---------------------------------------------------------------------------
# Bütünlük izleme
# ---------------------------------------------------------------------------

def test_k_from_prob():
    assert np.isclose(k_from_prob(1e-3), np.sqrt(-2 * np.log(1e-3)))
    assert np.isclose(k_from_prob(np.exp(-2)), 2.0)


def test_protection_levels_known_case():
    x0 = np.zeros((2, 2))
    P0 = np.array([np.eye(2), np.eye(2)])
    xs = np.array([[0.0, 0.0], [10.0, 0.0]])          # 2. örnekte büyük ayrım
    Ps = np.array([2 * np.eye(2), 2 * np.eye(2)])
    PL, alarm, PL0 = protection_levels(x0, P0, [(xs, Ps)], p_fa=1e-3, p_md=1e-3, p_int=1e-3)
    k = k_from_prob(1e-3)
    assert np.allclose(PL0, k)
    assert np.allclose(PL, k * 1.0 + k * np.sqrt(2.0))  # K_FA·√λ(ΣΔ=I) + K_MD·√λ(Ps=2I)
    assert alarm.tolist() == [False, True]


def test_integrity_metrics_known_values():
    err = np.array([1.0, 3.0, 3.0, 0.5])
    PL = np.array([2.0, 2.0, 2.0, 2.0])
    alarm = np.array([False, False, True, False])
    m = integrity_metrics(err, PL, alarm, alert_limit=2.5)
    assert np.isclose(m["MI"], 0.5) and np.isclose(m["HMI"], 0.25)
    assert np.isclose(m["alarm"], 0.25) and np.isclose(m["availability"], 0.75)


def _pls(out, key):
    x0, P0 = out["x"][:, :2], out["P"][:, :2, :2]
    ids = list(out["tracks"])
    subs = [(out[key][o][0][:, :2], out[key][o][1][:, :2, :2])
            for s in ids for o in ids if o != s]
    return protection_levels(x0, P0, subs)


def test_delay_aware_ss_bounds_error_where_covariance_pl_fails():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    ms, _ = packets(4, [Fault("A", "bias", 6.0, 16.0, vector=(4.0, 0.0))])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True)
    err = np.linalg.norm(out["x"][:, :2] - p_true, axis=1)
    PL, alarm, PL0 = _pls(out, "tracks")
    ss = integrity_metrics(err, PL, alarm, 10.0, ev)
    cov = integrity_metrics(err, PL0, np.zeros_like(alarm), 10.0, ev)
    assert ss["HMI"] <= cov["HMI"]
    assert ss["HMI"] < 0.01


def test_delay_naive_ss_raises_more_false_alarms_than_delay_aware():
    ms, _ = packets(5)
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True)
    _, alarm_aware, _ = _pls(out, "tracks")
    _, alarm_naive, _ = _pls(out, "tracks_naive")
    ev = T_OUT >= 1.0
    assert np.mean(alarm_naive[ev]) > np.mean(alarm_aware[ev])


# ---------------------------------------------------------------------------
# F7d: hız sensörü ana füzyonda + 3 hipotezli çözüm ayrımı
# ---------------------------------------------------------------------------

def test_velocity_update_corrects_velocity_state():
    from rsf.kalman_filter import H_VEL, KalmanFilterCV
    kf = KalmanFilterCV([0, 0, 0, 0], np.eye(4) * 10, t0=0.0, sigma_a=1.0)
    kf.update([2.0, 1.0], np.eye(2) * 1e-6, H_VEL)
    assert np.allclose(kf.x[2:], [2.0, 1.0], atol=1e-4)
    assert np.allclose(kf.x[:2], [0.0, 0.0], atol=1e-6)   # konum değişmez (başlangıçta ilişkisiz)


def test_velocity_packet_cannot_initialize_filter():
    from rsf.delay_handling import DelayedFusion
    ms, _ = packets(6)
    first_c = next(m for m in ms if m.kind == "velocity")
    eng = DelayedFusion("oosm", SIGMA_A)
    eng.receive(first_c)
    assert eng.kf is None


def test_fuse_velocity_off_by_default_and_on_improves_accuracy():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    ms, _ = packets(7)
    off = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    on = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(fuse_velocity=True))
    assert "C" not in {h.m.sensor_id for h in off["engine"].main.history}
    assert "C" in {h.m.sensor_id for h in on["engine"].main.history}
    assert rmse_2d(on["x"][:, :2], p_true, ev) < 0.5 * rmse_2d(off["x"][:, :2], p_true, ev)


def test_hypothesis_subsolutions_exclude_their_sensor():
    ms, _ = packets(8)
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True,
                                 params=ReliabilityParams(fuse_velocity=True))
    assert set(out["subsolutions"]) == {"A arızalı", "B arızalı", "C arızalı"}
    eng = out["engine"]
    assert "A" not in {h.m.sensor_id for h in eng.aided["B"].history}
    assert "B" not in {h.m.sensor_id for h in eng.aided["A"].history}
    assert "C" not in {h.m.sensor_id for h in eng.main_noC.history}


def test_f7d_integrity_bounds_error_under_bias():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    ms, _ = packets(9, [Fault("A", "bias", 6.0, 16.0, vector=(4.0, 0.0))])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True,
                                 params=ReliabilityParams(fuse_velocity=True))
    subs = [(x[:, :2], P[:, :2, :2]) for x, P in out["subsolutions"].values()]
    PL, alarm, _ = protection_levels(out["x"][:, :2], out["P"][:, :2, :2], subs)
    err = np.linalg.norm(out["x"][:, :2] - p_true, axis=1)
    assert integrity_metrics(err, PL, alarm, 10.0, ev)["HMI"] < 0.01


def test_velocity_fde_excludes_scaled_velocity_sensor():
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    errs = {True: [], False: []}
    for seed in (200, 201, 202):
        ms, _ = packets(seed, [Fault("C", "scale", 6.0, 16.0, scale=0.2)])
        for fde in (True, False):
            out = run_reliability_fusion(ms, SIGMA_A, T_OUT,
                                         params=ReliabilityParams(fuse_velocity=True, vel_fde=fde))
            errs[fde].append(rmse_2d(out["x"][:, :2], p_true, ev))
            if fde:
                assert out["stats"]["vel_exclusions"] >= 1
    assert np.mean(errs[True]) < 0.8 * np.mean(errs[False])


def test_clock_vs_congestion_hypothesis_test():
    """F7d: gerçek gecikme artışı (saat doğru) saat hatası sanılıp 'onarılmamalı';
    gerçek saat hataları ise yine onarılmalı."""
    t, pos, _ = truth()
    p_true = truth_at(T_OUT, t, pos)
    ev = T_OUT >= 1.0
    cong = [Fault("A", "congestion", 8.0, 18.0, extra_delay=0.4, delay_jitter=0.2)]
    e_new, e_old, decisions = [], [], 0
    for seed in (200, 201, 202):
        ms, _ = packets(seed, cong)
        new = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(fuse_velocity=True))
        old = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(
            fuse_velocity=True, timing_hyp_test=False))
        e_new.append(rmse_2d(new["x"][:, :2], p_true, ev))
        e_old.append(rmse_2d(old["x"][:, :2], p_true, ev))
        decisions += new["stats"]["clock_decisions"]
    assert np.mean(e_new) < 0.8 * np.mean(e_old)
    assert decisions <= 1
    ms, _ = packets(203, [Fault("B", "clock", 8.0, 18.0, clock_offset=0.3)])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(fuse_velocity=True))
    assert out["stats"]["clock_decisions"] >= 1      # imkânsız paket → kesin saat hatası


def test_hypothesis_test_off_by_default_without_velocity_fusion():
    ms, _ = packets(204, [Fault("A", "congestion", 8.0, 18.0, extra_delay=0.4)])
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT)
    assert out["engine"].hyp_test is False and out["stats"]["clock_decisions"] == 0
