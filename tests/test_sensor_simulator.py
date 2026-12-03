import numpy as np

from rsf.motion_model import generate_constant_velocity, generate_piecewise_trajectory
from rsf.sensor_simulator import (
    SensorConfig,
    sample_times,
    simulate_sensor,
    simulate_sensors,
)

DT = 0.01


def straight_truth(duration=60):
    return generate_constant_velocity([0, 0], [2, 1], duration, DT)


def config(**overrides):
    base = dict(sensor_id="A", rate_hz=10, noise_std=1.0,
                delay_min=0.3, delay_max=1.0, dropout_prob=0.0)
    base.update(overrides)
    return SensorConfig(**base)


# ---------------------------------------------------------------------------
# Örnekleme zamanları
# ---------------------------------------------------------------------------

def test_sample_times_count_and_spacing():
    times = sample_times(config(rate_hz=10), t_end=25.0)
    assert len(times) == 251                      # 0.0, 0.1, ..., 25.0
    assert np.allclose(np.diff(times), 0.1)


def test_sample_times_with_offset_stay_inside_trajectory():
    times = sample_times(config(rate_hz=10, time_offset=0.05), t_end=25.0)
    assert np.isclose(times[0], 0.05)
    assert times[-1] <= 25.0
    assert len(times) == 250


# ---------------------------------------------------------------------------
# Gürültü
# ---------------------------------------------------------------------------

def test_zero_noise_measures_truth_exactly():
    t, pos, _ = generate_piecewise_trajectory(
        [0, 0], 2.0, 0.0, [(10, 0.0), (5, np.pi / 10), (10, 0.0)], DT)
    ms = simulate_sensor(config(noise_std=0.0), t, pos, np.random.default_rng(0))
    for m in ms:
        true = [np.interp(m.t_meas, t, pos[:, 0]), np.interp(m.t_meas, t, pos[:, 1])]
        assert np.allclose(m.z, true)


def test_noise_statistics_match_config():
    t, pos, _ = straight_truth(60)
    sigma = 2.0
    cfg = config(rate_hz=100, noise_std=sigma)    # 6001 örnek → güvenilir istatistik
    ms = simulate_sensor(cfg, t, pos, np.random.default_rng(1))
    errors = np.array([m.z - [np.interp(m.t_meas, t, pos[:, 0]),
                              np.interp(m.t_meas, t, pos[:, 1])] for m in ms])
    n = len(errors)
    assert np.all(np.abs(errors.mean(axis=0)) < 4 * sigma / np.sqrt(n))   # ortalama ≈ 0
    assert np.allclose(errors.std(axis=0), sigma, rtol=0.05)              # std ≈ σ


def test_nominal_R_is_variance_on_diagonal():
    m = simulate_sensor(config(noise_std=3.0), *straight_truth(1)[:2],
                        np.random.default_rng(0))[0]
    assert np.allclose(m.R, np.diag([9.0, 9.0]))


# ---------------------------------------------------------------------------
# Gecikme ve kayıp
# ---------------------------------------------------------------------------

def test_delays_within_bounds_and_arrival_after_measurement():
    t, pos, _ = straight_truth()
    ms = simulate_sensor(config(delay_min=0.3, delay_max=1.0), t, pos,
                         np.random.default_rng(2))
    delays = np.array([m.delay for m in ms])
    assert np.all(delays >= 0.3) and np.all(delays <= 1.0)
    assert all(m.t_arrival >= m.t_meas for m in ms)


def test_no_dropout_keeps_every_packet():
    t, pos, _ = straight_truth()
    ms = simulate_sensor(config(dropout_prob=0.0), t, pos, np.random.default_rng(3))
    assert [m.packet_id for m in ms] == list(range(601))


def test_dropout_rate_matches_probability():
    t, pos, _ = straight_truth()
    p = 0.2
    cfg = config(rate_hz=100, dropout_prob=p)
    ms = simulate_sensor(cfg, t, pos, np.random.default_rng(4))
    n_total = len(sample_times(cfg, t[-1]))
    observed_loss = 1 - len(ms) / n_total
    tolerance = 4 * np.sqrt(p * (1 - p) / n_total)   # binom dağılımı, ~4σ
    assert abs(observed_loss - p) < tolerance


def test_dropout_does_not_change_noise_of_kept_packets():
    t, pos, _ = straight_truth()
    full = simulate_sensor(config(dropout_prob=0.0), t, pos, np.random.default_rng(5))
    lossy = simulate_sensor(config(dropout_prob=0.3), t, pos, np.random.default_rng(5))
    by_id = {m.packet_id: m for m in full}
    for m in lossy:
        assert np.allclose(m.z, by_id[m.packet_id].z)
        assert np.isclose(m.t_arrival, by_id[m.packet_id].t_arrival)


# ---------------------------------------------------------------------------
# Çoklu sensör ve tekrar üretilebilirlik
# ---------------------------------------------------------------------------

TWO_SENSORS = [
    config(sensor_id="A", noise_std=1.0, delay_min=0.3, delay_max=1.0, dropout_prob=0.1),
    config(sensor_id="B", noise_std=3.0, delay_min=0.0, delay_max=0.1,
           dropout_prob=0.1, time_offset=0.05),
]


def test_merged_stream_is_sorted_by_arrival():
    t, pos, _ = straight_truth()
    ms = simulate_sensors(TWO_SENSORS, t, pos, seed=42)
    arrivals = [m.t_arrival for m in ms]
    assert arrivals == sorted(arrivals)
    assert {m.sensor_id for m in ms} == {"A", "B"}


def test_arrival_order_differs_from_measurement_order():
    # Gecikmeler farklı olduğundan bazı paketler sıra dışı gelmeli (OOSM durumu)
    t, pos, _ = straight_truth()
    ms = simulate_sensors(TWO_SENSORS, t, pos, seed=42)
    t_meas_in_arrival_order = np.array([m.t_meas for m in ms])
    assert np.any(np.diff(t_meas_in_arrival_order) < 0)


def test_same_seed_same_output_different_seed_different_output():
    t, pos, _ = straight_truth()
    a = simulate_sensors(TWO_SENSORS, t, pos, seed=7)
    b = simulate_sensors(TWO_SENSORS, t, pos, seed=7)
    c = simulate_sensors(TWO_SENSORS, t, pos, seed=8)
    assert len(a) == len(b)
    assert all(np.allclose(x.z, y.z) and x.t_arrival == y.t_arrival for x, y in zip(a, b))
    assert not all(np.allclose(x.z, y.z) for x, y in zip(a, c))
