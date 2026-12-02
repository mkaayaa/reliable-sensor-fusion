"""
Sabit hız (constant velocity, CV) modelli doğrusal Kalman filtresi.

Durum   x = [px, py, vx, vy]ᵀ          birimler: m, m, m/s, m/s    boyut (4,)
Ölçüm   z = [px, py]ᵀ + v,  v ~ N(0, R)  birim: m                  boyut (2,)
Model   x_k = F(Δt) x_{k-1} + w,  w ~ N(0, Q(Δt))

Zaman adımı Δt sabit değildir: filtre her ölçümün zamanına kadar ilerletilir
(olay tabanlı). Gerçek konum/hız bu modüle hiçbir zaman girmez.
"""
import numpy as np

# Ölçüm matrisleri. Boyut (2, 4)
H = np.array([[1.0, 0.0, 0.0, 0.0],      # konum sensörü: durumdan konumu seçer
              [0.0, 1.0, 0.0, 0.0]])
H_VEL = np.array([[0.0, 0.0, 1.0, 0.0],  # hız sensörü (F7d): durumdan hızı seçer
                  [0.0, 0.0, 0.0, 1.0]])


def cv_transition(dt):
    """Durum geçiş matrisi F(Δt), boyut (4, 4).  p ← p + v·Δt,  v ← v."""
    return np.array([[1.0, 0.0, dt, 0.0],
                     [0.0, 1.0, 0.0, dt],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]])


def cv_process_noise(dt, sigma_a):
    """
    Süreç gürültüsü kovaryansı Q(Δt) = G diag(σa², σa²) Gᵀ, boyut (4, 4).

    Varsayım: Δt boyunca sabit kalan, beyaz rastgele ivme (piecewise constant
    white acceleration). σa [m/s²]: modelin "ne kadar manevra beklediği".
    G = [[Δt²/2, 0], [0, Δt²/2], [Δt, 0], [0, Δt]]
    """
    G = np.array([[0.5 * dt**2, 0.0],
                  [0.0, 0.5 * dt**2],
                  [dt, 0.0],
                  [0.0, dt]])
    return G @ (np.eye(2) * sigma_a**2) @ G.T


class KalmanFilterCV:
    """Olay tabanlı CV Kalman filtresi."""

    def __init__(self, x0, P0, t0, sigma_a):
        self.x = np.asarray(x0, dtype=float).copy()     # (4,)
        self.P = np.asarray(P0, dtype=float).copy()     # (4, 4)
        self.t = float(t0)                              # durumun ait olduğu an [s]
        self.sigma_a = float(sigma_a)

    @classmethod
    def from_first_measurement(cls, z, R, t0, sigma_a, vel_std=5.0):
        """
        İlk ölçümle başlat: konum = z, hız = 0.
        Konum belirsizliği = R; hız bilinmediği için geniş belirsizlik (vel_std [m/s]).
        Gerçek başlangıç durumu KULLANILMAZ.
        """
        x0 = np.array([z[0], z[1], 0.0, 0.0])
        P0 = np.zeros((4, 4))
        P0[:2, :2] = R
        P0[2:, 2:] = np.eye(2) * vel_std**2
        return cls(x0, P0, t0, sigma_a)

    def predict_to(self, t):
        """Durumu t anına ilerlet (tahmin / predict adımı)."""
        dt = float(t) - self.t
        if dt < -1e-12:
            raise ValueError(f"Geriye doğru tahmin istenemez (Δt = {dt:.6f} s)")
        if dt <= 0.0:
            return
        F = cv_transition(dt)
        Q = cv_process_noise(dt, self.sigma_a)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)               # sayısal simetri
        self.t = float(t)

    def predicted_at(self, t):
        """
        Filtrenin durumunu DEĞİŞTİRMEDEN t anındaki tahmini (x, P) döndürür.
        Çıkış ızgarasında (ör. 100 Hz) tahmin üretmek için kullanılır.
        """
        dt = float(t) - self.t
        if dt < -1e-12:
            raise ValueError(f"Geriye doğru tahmin istenemez (Δt = {dt:.6f} s)")
        if dt <= 0.0:
            return self.x.copy(), self.P.copy()
        F = cv_transition(dt)
        P = F @ self.P @ F.T + cv_process_noise(dt, self.sigma_a)
        return F @ self.x, 0.5 * (P + P.T)

    def innovation(self, z, R, Hm=H):
        """Durumu DEĞİŞTİRMEDEN inovasyonu hesaplar: (r, S, NIS). Kapılama (gating) için."""
        z = np.asarray(z, dtype=float)
        r = z - Hm @ self.x
        S = Hm @ self.P @ Hm.T + np.asarray(R, dtype=float)
        return r, S, float(r @ np.linalg.solve(S, r))

    def update(self, z, R, Hm=H):
        """
        Ölçüm güncellemesi. Döndürür: (inovasyon r, inovasyon kovaryansı S, NIS).

        r   = z − H x⁻                         (2,)
        S   = H P⁻ Hᵀ + R                      (2, 2)
        K   = P⁻ Hᵀ S⁻¹                        (4, 2)   → np.linalg.solve ile
        x⁺  = x⁻ + K r
        P⁺  = (I − KH) P⁻ (I − KH)ᵀ + K R Kᵀ   (Joseph formu)
        NIS = rᵀ S⁻¹ r                         (ideal durumda ~ χ²(2))
        """
        z = np.asarray(z, dtype=float)
        R = np.asarray(R, dtype=float)

        r = z - Hm @ self.x
        S = Hm @ self.P @ Hm.T + R
        # K = P Hᵀ S⁻¹  ⇔  Kᵀ = S⁻¹ H P  (P ve S simetrik)  → ters matris almadan
        K = np.linalg.solve(S, Hm @ self.P).T

        self.x = self.x + K @ r
        I_KH = np.eye(4) - K @ Hm
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        nis = float(r @ np.linalg.solve(S, r))
        return r, S, nis


def run_single_sensor(measurements, sigma_a, vel_std=5.0):
    """
    Tek sensörlü, gecikmesiz çalıştırma: ölçümler ÖLÇÜM ZAMANINA göre işlenir.

    Döndürür: sözlük
        t    : güncelleme anları (N,)
        x    : güncelleme sonrası durumlar (N, 4)
        P    : güncelleme sonrası kovaryanslar (N, 4, 4)
        nis  : NIS değerleri (N,)  — ilk eleman NaN (ilk ölçüm başlatmada kullanıldı)
    """
    ms = sorted(measurements, key=lambda m: m.t_meas)
    first = ms[0]
    kf = KalmanFilterCV.from_first_measurement(first.z, first.R, first.t_meas,
                                               sigma_a, vel_std)
    ts, xs, Ps, nis = [first.t_meas], [kf.x.copy()], [kf.P.copy()], [np.nan]
    for m in ms[1:]:
        kf.predict_to(m.t_meas)
        _, _, n = kf.update(m.z, m.R)
        ts.append(m.t_meas)
        xs.append(kf.x.copy())
        Ps.append(kf.P.copy())
        nis.append(n)
    return {"t": np.array(ts), "x": np.array(xs), "P": np.array(Ps),
            "nis": np.array(nis)}
