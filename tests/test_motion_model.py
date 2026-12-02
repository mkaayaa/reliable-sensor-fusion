import numpy as np
import pytest

from src.motion_model import (
    generate_constant_turn,
    generate_constant_velocity,
    generate_piecewise_trajectory,
)

DT = 0.01


# ---------------------------------------------------------------------------
# Sabit hız
# ---------------------------------------------------------------------------

def test_shapes():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, DT)
    assert t.shape == (6001,)
    assert pos.shape == (6001, 2)
    assert vel.shape == (6001, 2)


def test_start_and_end_position():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, DT)
    assert np.allclose(pos[0], [0, 0])       # t = 0 s → başlangıç p0
    assert np.allclose(pos[-1], [120, 60])   # t = 60 s → (2·60, 1·60)


def test_velocity_is_constant():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, DT)
    assert np.allclose(vel, [2, 1])          # her satır v'ye eşit


# ---------------------------------------------------------------------------
# Sabit dönüş
# ---------------------------------------------------------------------------

SPEED = 2.0                    # m/s
OMEGA = 2 * np.pi / 20         # rad/s → tam tur 20 s sürer


def test_turn_speed_is_constant():
    t, pos, vel = generate_constant_turn([0, 0], SPEED, 0.0, OMEGA, 20, DT)
    speeds = np.linalg.norm(vel, axis=1)
    assert np.allclose(speeds, SPEED)


def test_turn_full_circle_returns_to_start():
    t, pos, vel = generate_constant_turn([0, 0], SPEED, 0.0, OMEGA, 20, DT)
    assert np.allclose(pos[-1], pos[0])


def test_turn_radius():
    t, pos, vel = generate_constant_turn([0, 0], SPEED, 0.0, OMEGA, 20, DT)
    R = SPEED / OMEGA                         # ≈ 6.366 m
    center = np.array([0.0, R])               # θ0=0, sola dönüş → merkez yukarıda
    distances = np.linalg.norm(pos - center, axis=1)
    assert np.allclose(distances, R)


def test_turn_with_zero_omega_matches_constant_velocity():
    _, pos_turn, vel_turn = generate_constant_turn([1, 2], SPEED, 0.0, 0.0, 10, DT)
    _, pos_cv, vel_cv = generate_constant_velocity([1, 2], [SPEED, 0.0], 10, DT)
    assert np.allclose(pos_turn, pos_cv)
    assert np.allclose(vel_turn, vel_cv)


def test_turn_velocity_is_derivative_of_position():
    # Hız, konumun zamana göre türevi olmalı (merkezi fark ile sayısal kontrol)
    t, pos, vel = generate_constant_turn([0, 0], SPEED, 0.3, OMEGA, 20, DT)
    numerical_vel = np.gradient(pos, DT, axis=0)
    assert np.allclose(numerical_vel[1:-1], vel[1:-1], atol=1e-3)


# ---------------------------------------------------------------------------
# Parçalı yörünge (düz → dönüş → düz)
# ---------------------------------------------------------------------------

SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]   # 5 s'de 90° sola dönüş


def test_piecewise_sample_count_and_uniform_time():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    total = sum(d for d, _ in SEGMENTS)               # 25 s
    assert t.shape == (int(round(total / DT)) + 1,)   # tekrar eden örnek yok
    assert np.allclose(np.diff(t), DT)                # zaman ızgarası düzgün
    assert np.isclose(t[-1], total)


def test_piecewise_is_continuous():
    # Ardışık iki örnek arası mesafe, bir adımda gidilebilecek yolu aşmamalı
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    assert np.all(steps <= SPEED * DT * (1 + 1e-9))


def test_piecewise_final_heading_and_position():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)
    # Son bölümde robot +y yönünde (90°) gitmeli
    assert np.allclose(vel[-1], [0.0, SPEED])
    # Analitik son konum: 20 m düz + çeyrek daire (R) + 20 m yukarı
    R = SPEED / (np.pi / 10)
    expected = np.array([20.0 + R, R + 20.0])
    assert np.allclose(pos[-1], expected)


def test_speed_profile_matches_kinematics():
    from src.motion_model import STOP_AND_GO_SEGMENTS, generate_speed_profile_trajectory
    dt = 0.01
    t, pos, vel = generate_speed_profile_trajectory([0, 0], 0.0, STOP_AND_GO_SEGMENTS, dt)
    assert np.allclose(np.diff(t), dt) and np.isclose(t[-1], 25.0)
    speed = np.linalg.norm(vel, axis=1)
    stop = (t > 6.0 + 1e-9) & (t < 9.0 - 1e-9)
    assert np.all(speed[stop] < 1e-9)                         # duruşta hız sıfır
    assert np.allclose(np.ptp(pos[stop], axis=0), 0.0)        # ve konum sabit
    # hız, konumun türevi (merkezi fark)
    dpos = (pos[2:] - pos[:-2]) / (2 * dt)
    assert np.max(np.abs(dpos - vel[1:-1])) < 0.02
    # 0–6 s yol: 2·4 + ½·(2+0)·2 = 10 m
    assert np.isclose(pos[np.searchsorted(t, 6.0), 0], 10.0, atol=1e-6)
    assert np.max(np.linalg.norm(np.diff(pos, axis=0), axis=1)) < 3.0 * dt + 1e-9   # süreklilik


def test_speed_profile_rejects_accelerating_turn():
    from src.motion_model import generate_speed_profile_trajectory
    with pytest.raises(ValueError):
        generate_speed_profile_trajectory([0, 0], 0.0, [(2.0, 0.1, 1.0, 2.0)], 0.01)
