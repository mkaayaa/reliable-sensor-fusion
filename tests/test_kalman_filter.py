import numpy as np
import pytest

from rsf.kalman_filter import (
    H,
    KalmanFilterCV,
    cv_process_noise,
    cv_transition,
    run_single_sensor,
)
from rsf.motion_model import generate_constant_velocity
from rsf.sensor_simulator import SensorConfig, simulate_sensor


def is_psd(M, tol=1e-10):
    return np.all(np.linalg.eigvalsh(0.5 * (M + M.T)) >= -tol)


# ---------------------------------------------------------------------------
# Model matrisleri
# ---------------------------------------------------------------------------

def test_matrix_shapes():
    assert cv_transition(0.1).shape == (4, 4)
    assert cv_process_noise(0.1, 0.5).shape == (4, 4)
    assert H.shape == (2, 4)


def test_zero_time_step_is_identity_and_no_noise():
    assert np.allclose(cv_transition(0.0), np.eye(4))
    assert np.allclose(cv_process_noise(0.0, 0.5), 0.0)


def test_Q_is_symmetric_psd_and_matches_closed_form():
    dt, sa = 0.2, 0.7
    Q = cv_process_noise(dt, sa)
    assert np.allclose(Q, Q.T)
    assert is_psd(Q)
    # x ekseni için kapalı form: [[dt⁴/4, dt³/2], [dt³/2, dt²]] σa²
    assert np.isclose(Q[0, 0], dt**4 / 4 * sa**2)
    assert np.isclose(Q[0, 2], dt**3 / 2 * sa**2)
    assert np.isclose(Q[2, 2], dt**2 * sa**2)
    assert np.isclose(Q[0, 1], 0.0)          # eksenler bağımsız


def test_two_half_steps_equal_one_full_step_for_F():
    assert np.allclose(cv_transition(0.5) @ cv_transition(0.5), cv_transition(1.0))


# ---------------------------------------------------------------------------
# Tahmin ve güncelleme
# ---------------------------------------------------------------------------

def test_predict_propagates_constant_velocity_exactly():
    kf = KalmanFilterCV([0, 0, 2, 1], np.eye(4), t0=0.0, sigma_a=0.0)
    kf.predict_to(3.0)
    assert np.allclose(kf.x, [6, 3, 2, 1])
    assert kf.t == 3.0


def test_predict_backwards_raises():
    kf = KalmanFilterCV([0, 0, 0, 0], np.eye(4), t0=5.0, sigma_a=1.0)
    with pytest.raises(ValueError):
        kf.predict_to(4.0)


def test_predict_increases_uncertainty():
    kf = KalmanFilterCV([0, 0, 0, 0], np.eye(4), t0=0.0, sigma_a=1.0)
    tr0 = np.trace(kf.P)
    kf.predict_to(1.0)
    assert np.trace(kf.P) > tr0


def test_update_matches_textbook_formula():
    # Bağımsız referans: ters matrisle yazılmış klasik form
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    P = A @ A.T + np.eye(4)
    x = rng.normal(size=4)
    z = rng.normal(size=2)
    R = np.diag([0.5, 2.0])

    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    x_ref = x + K @ (z - H @ x)
    P_ref = (np.eye(4) - K @ H) @ P

    kf = KalmanFilterCV(x, P, t0=0.0, sigma_a=1.0)
    kf.update(z, R)
    assert np.allclose(kf.x, x_ref)
    assert np.allclose(kf.P, P_ref)          # optimal K'de Joseph = klasik form


def test_update_reduces_uncertainty_and_keeps_P_valid():
    kf = KalmanFilterCV([0, 0, 0, 0], np.eye(4) * 10, t0=0.0, sigma_a=1.0)
    tr0 = np.trace(kf.P)
    kf.update([1.0, 2.0], np.eye(2))
    assert np.trace(kf.P) < tr0
    assert np.allclose(kf.P, kf.P.T)
    assert is_psd(kf.P)


def test_measurement_weighting_extremes():
    # Çok güvenilmez ölçüm (R büyük) → durum neredeyse değişmez
    kf = KalmanFilterCV([0, 0, 0, 0], np.eye(4), t0=0.0, sigma_a=1.0)
    kf.update([10.0, 10.0], np.eye(2) * 1e9)
    assert np.allclose(kf.x[:2], [0, 0], atol=1e-6)
    # Çok güvenilir ölçüm (R küçük) → konum ölçüme gider
    kf = KalmanFilterCV([0, 0, 0, 0], np.eye(4), t0=0.0, sigma_a=1.0)
    kf.update([10.0, 10.0], np.eye(2) * 1e-9)
    assert np.allclose(kf.x[:2], [10, 10], atol=1e-6)


def test_init_from_measurement_does_not_use_truth():
    kf = KalmanFilterCV.from_first_measurement([3.0, 4.0], np.eye(2) * 2.0,
                                               t0=1.0, sigma_a=0.5, vel_std=5.0)
    assert np.allclose(kf.x, [3, 4, 0, 0])
    assert np.allclose(np.diag(kf.P), [2, 2, 25, 25])
    assert kf.t == 1.0


# ---------------------------------------------------------------------------
# Tutarlılık (consistency): model ile gerçek UYUMLUYKEN NEES ≈ 4, NIS ≈ 2
# ---------------------------------------------------------------------------

def simulate_matched_truth(rng, n_steps, dt, sigma_a):
    """
    Gerçeği filtrenin KENDİ modeliyle üretir (x = F x + w, w ~ N(0,Q)).
    Bu bilinçli bir 'ters suç'tur: amaç filtreyi değil, uygulamanın matematiksel
    doğruluğunu sınamak. Gerçek deneylerde analitik yörünge kullanılır.
    """
    F, Q = cv_transition(dt), cv_process_noise(dt, sigma_a)
    L = np.linalg.cholesky(Q + 1e-15 * np.eye(4))
    x = np.array([0.0, 0.0, 1.0, 0.5])
    xs = []
    for _ in range(n_steps):
        x = F @ x + L @ rng.normal(size=4)
        xs.append(x)
    return np.array(xs)


def test_filter_is_consistent_in_matched_case():
    dt, sigma_a, sigma_z = 0.1, 0.5, 1.0
    R = np.eye(2) * sigma_z**2
    n_runs, n_steps, burn_in = 50, 300, 50
    rng = np.random.default_rng(123)

    nees_all, nis_all = [], []
    for _ in range(n_runs):
        truth = simulate_matched_truth(rng, n_steps, dt, sigma_a)
        zs = truth[:, :2] + rng.normal(0, sigma_z, size=(n_steps, 2))
        # Başlangıç: gerçek dağılımdan tutarlı biçimde örneklenmiş tahmin
        P0 = np.diag([1.0, 1.0, 1.0, 1.0])
        x0 = truth[0] + rng.multivariate_normal(np.zeros(4), P0)
        kf = KalmanFilterCV(x0, P0, t0=0.0, sigma_a=sigma_a)
        for k in range(1, n_steps):
            kf.predict_to(k * dt)
            _, _, nis = kf.update(zs[k], R)
            if k >= burn_in:
                e = truth[k] - kf.x
                nees_all.append(e @ np.linalg.solve(kf.P, e))
                nis_all.append(nis)

    anees, anis = np.mean(nees_all), np.mean(nis_all)
    assert 3.6 < anees < 4.4, anees      # beklenen: durum boyutu = 4
    assert 1.8 < anis < 2.2, anis        # beklenen: ölçüm boyutu = 2


# ---------------------------------------------------------------------------
# Uçtan uca: tek sensör, gecikmesiz, düz yörünge
# ---------------------------------------------------------------------------

def test_single_sensor_run_beats_raw_measurements_on_straight_line():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, 0.01)
    cfg = SensorConfig("A", rate_hz=10, noise_std=1.0, delay_min=0.0, delay_max=0.0)
    ms = simulate_sensor(cfg, t, pos, np.random.default_rng(9))
    out = run_single_sensor(ms, sigma_a=0.1)

    true_pos = np.column_stack((np.interp(out["t"], t, pos[:, 0]),
                                np.interp(out["t"], t, pos[:, 1])))
    raw = np.array([m.z for m in sorted(ms, key=lambda m: m.t_meas)])
    skip = 20                                     # başlangıç geçici rejimi
    rmse_kf = np.sqrt(np.mean(np.sum((out["x"][skip:, :2] - true_pos[skip:])**2, axis=1)))
    rmse_raw = np.sqrt(np.mean(np.sum((raw[skip:] - true_pos[skip:])**2, axis=1)))
    assert rmse_kf < rmse_raw
    # Hız ölçülmediği hâlde kestirilebilmeli
    assert np.allclose(out["x"][-1, 2:], [2, 1], atol=0.3)
