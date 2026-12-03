"""F7g: ż·δ kuramı (rsf/timing_theory.py) — kapalı formların doğruluğu ve yönleri."""
import numpy as np

from rsf.timing_theory import (chi2_sf_even, detection_limit, llr_false_decision_prob,
                               llr_mean_increment, llr_noncentrality, llr_packets_to_decide,
                               naive_ss_alarm_prob, ncx2_sf_2dof, undetected_harm)

THR = -2.0 * np.log(1e-3)


def test_central_chi2_tail_closed_form():
    # χ²(2) kuyruğu e^{-T/2}; çift dof için bilinen değerler (tablolardan)
    assert np.isclose(chi2_sf_even(THR, 2), 1e-3, rtol=1e-9)
    assert np.isclose(chi2_sf_even(9.21, 2), np.exp(-9.21 / 2))
    assert np.isclose(chi2_sf_even(9.488, 4), 0.05, atol=2e-4)


def test_noncentral_reduces_to_central_and_matches_monte_carlo():
    assert np.isclose(ncx2_sf_2dof(0.0, THR), 1e-3, rtol=1e-6)
    rng = np.random.default_rng(0)
    for lam in (2.0, 8.0, 20.0):
        x = rng.normal(size=(200_000, 2)) + np.array([np.sqrt(lam), 0.0])
        mc = np.mean(np.sum(x ** 2, axis=1) > THR)
        assert abs(ncx2_sf_2dof(lam, THR) - mc) < 4e-3


def test_noncentral_tail_increases_with_bias():
    p = [ncx2_sf_2dof(lam, THR) for lam in (0, 1, 5, 20, 80)]
    assert all(a < b for a, b in zip(p, p[1:]))
    assert p[-1] > 0.999


def test_naive_alarm_zero_bias_is_false_alarm_rate_and_grows_with_speed():
    S = np.eye(2) * 0.2
    p0 = naive_ss_alarm_prob([np.zeros(2)], [S], THR)
    assert np.isclose(p0, 1e-3, rtol=1e-6)
    tau = 0.5
    ps = [naive_ss_alarm_prob([np.array([v * tau, 0.0])], [S], THR) for v in (0.5, 1, 2, 4)]
    assert all(a < b for a, b in zip(ps, ps[1:]))


def test_llr_speed_scaling():
    s2, e = 1.0, 0.3
    assert llr_noncentrality(0.0, e, s2) == 0.0
    # λ ∝ v² → karar için gereken paket sayısı ∝ 1/v²
    n1, n2 = llr_packets_to_decide(1.0, e, s2, 3.0), llr_packets_to_decide(2.0, e, s2, 3.0)
    assert np.isclose(n1 / n2, 4.0)
    assert llr_packets_to_decide(0.0, e, s2, 3.0) == np.inf
    assert np.isclose(llr_false_decision_prob(3.0), np.exp(-3.0))


def test_llr_mean_sign_and_reference_bias():
    v, e, s2 = 2.0, 0.3, 1.0
    b = v * e
    # ε = 0: saat doğruysa +λ/2, ağ doğruysa −λ/2
    assert np.isclose(llr_mean_increment(v, e, s2, 0.0, True), b * b / 2)
    assert np.isclose(llr_mean_increment(v, e, s2, 0.0, False), -b * b / 2)
    # ε = b/2: saat hatası testi kör (beklenen kanıt 0)
    assert np.isclose(llr_mean_increment(v, e, s2, b / 2, True), 0.0)
    # ε < −b/2: ağ gecikmesi yanlışlıkla saat sayılma eğiliminde (pozitif kanıt)
    assert llr_mean_increment(v, e, s2, -0.8 * b, False) > 0


def test_detection_limit_independent_of_speed():
    s, a, W = 1.0, 3.0, 40
    b_min = detection_limit(s, a, W)
    assert np.isclose(b_min, np.sqrt(2 * a / W))
    # sınırdaki δ hızla ters orantılı, konum farkı (zarar ölçeği) sabit
    for v in (0.5, 1.0, 4.0):
        delta_min = b_min / v
        assert np.isclose(v * delta_min, b_min)
        # tam sınırda pencere kanıtı eşiğe eşit
        assert np.isclose(W * llr_mean_increment(v, delta_min, s * s, 0.0, True), a)
    assert np.isclose(undetected_harm(s, W, 2 * a), b_min)


def test_stale_covariance_alone_breaks_solution_separation_even_at_rest():
    """K1'in deneysel bulgusu: araç dururken (v = 0) konum sapması yoktur, ama eski kovaryans
    tek başına ΔP'yi bozar ve alarm üretir; hizalı alt çözümler alarm üretmez."""
    from rsf.integrity import protection_levels
    from rsf.motion_model import generate_constant_velocity
    from rsf.reliability import run_reliability_fusion
    from rsf.sensor_simulator import SensorConfig, simulate_sensors
    t_out = np.arange(0, 15.0001, 0.01)
    t, pos, vel = generate_constant_velocity([0, 0], [0.0, 0.0], 15.0, 0.01)
    sens = [SensorConfig("A", 10, 1.0, 0.35, 0.45, dropout_prob=0.1),
            SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05)]
    ms = simulate_sensors(sens, t, pos, seed=300, vel_truth=vel)
    out = run_reliability_fusion(ms, 2.0, t_out, record_tracks=True)
    x0, P0 = out["x"][:, :2], out["P"][:, :2, :2]
    ev = t_out >= 3.0
    al = {}
    for name, xk, Pk in (("hizalı", "tracks", "tracks"), ("eski_kov", "tracks", "tracks_naive")):
        subs = [(out[xk][o][0][:, :2], out[Pk][o][1][:, :2, :2]) for o in out["tracks"]]
        al[name] = protection_levels(x0, P0, subs)[1][ev].mean()
    assert al["hizalı"] < 0.01
    assert al["eski_kov"] > 0.5
