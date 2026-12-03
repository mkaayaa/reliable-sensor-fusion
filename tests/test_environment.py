import numpy as np


def test_identity_multiplication():
    A = np.array([[1, 2],
                  [3, 4]])
    I = np.eye(2)

    result = A @ I

    assert np.allclose(result, A)
    assert result.shape == (2, 2)
