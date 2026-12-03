"""
Değerlendirme ölçütleri. Gerçek yörünge YALNIZCA burada (çevrimdışı) kullanılır.
"""
import numpy as np


def truth_at(times, t_truth, values):
    """Gerçek değeri (konum veya hız, boyut (N, 2)) istenen anlara ara değerle."""
    return np.column_stack((np.interp(times, t_truth, values[:, 0]),
                            np.interp(times, t_truth, values[:, 1])))


def rmse_2d(est, true, mask=None):
    """
    2B RMSE = sqrt( mean( (ex² + ey²) ) )   [birim: girdinin birimi]
    est, true : (N, 2).  mask : (N,) bool, hangi örneklerin dahil edileceği.
    NaN içeren satırlar (ör. filtre henüz başlamamış) dışarıda bırakılır.
    """
    err = np.asarray(est) - np.asarray(true)
    valid = ~np.any(np.isnan(err), axis=1)
    if mask is not None:
        valid &= mask
    return float(np.sqrt(np.mean(np.sum(err[valid] ** 2, axis=1))))


def nees(est_x, est_P, true_x):
    """Her örnek için NEES = eᵀ P⁻¹ e. est_x, true_x: (N, n), est_P: (N, n, n)."""
    e = np.asarray(true_x) - np.asarray(est_x)
    return np.array([ei @ np.linalg.solve(Pi, ei) for ei, Pi in zip(e, est_P)])
