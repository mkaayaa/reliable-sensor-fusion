import numpy as np
from src.motion_model import generate_constant_velocity


def test_shapes():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, 0.01)
    assert t.shape == (6001,)
    assert pos.shape == (6001, 2)
    assert vel.shape == (6001, 2)


def test_start_and_end_position():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, 0.01)
    assert np.allclose(pos[0], [0, 0])       # t = 0 s → başlangıç p0
    assert np.allclose(pos[-1], [120, 60])   # t = 60 s → (2·60, 1·60)


def test_velocity_is_constant():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, 0.01)
    assert np.allclose(vel, [2, 1])          # her satır v'ye eşit