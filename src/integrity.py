"""
Bütünlük izleme (integrity monitoring) — F7c.

Her gerçek zamanlı konum tahmininin yanında:
  PL    (koruma seviyesi, protection level) [m] : "gerçek konum hatası bu yarıçapı aşmaz"
                                                   iddiası (belirli bir risk düzeyinde)
  alarm                                         : sistem bu iddiayı veremiyor / tutarsızlık var

Yöntem: Kalman filtresi tabanlı ÇÖZÜM AYRIMI (solution separation, SS) — havacılık ve
GNSS bütünlüğünde bilinen bir yaklaşım; burada temel olarak kullanılır. Alt çözümler, F7'deki
sensör başına iz filtreleridir: "sensör s arızalı" hipotezinde s'yi dışlayan alt çözüm, diğer
sensörün izidir.

  Arızasız PL      : PL₀   = K_int · √λmax(P₀)
  Hipotez s        : Δ_s   = x₀ − x₍₋ₛ₎,   Σ_Δ = P₍₋ₛ₎ − P₀  (iç içe çözümlerde geçerli; PSD'ye kırpılır)
                     Alarm : Δ_sᵀ Σ_Δ⁻¹ Δ_s > χ²₂(1 − P_FA) = −2 ln P_FA
                     PL_s  = K_FA · √λmax(Σ_Δ) + K_MD · √λmax(P₍₋ₛ₎)
  PL               = max(PL₀, PL_s)
  K = √(−2 ln α): 2B izotropik Gauss için yarıçap katsayısı (λmax ile muhafazakâr).

Gecikme farkındalığı (bu projenin eklediği nokta):
  delay_aware=True  → alt çözümler ŞİMDİKİ ana kadar ilerletilir (state_at(t)); gecikmeli gelen
                      sensörün izinin belirsizliği zamanla büyür, PL buna göre genişler.
  delay_aware=False → alt çözümler son güncellendikleri andaki hâliyle kullanılır (gecikme
                      yok sayılır) — ablasyon için.
"""
import numpy as np


def k_from_prob(alpha):
    """2B izotropik Gauss: P(|e| > k·σ) = exp(−k²/2) = α  →  k = √(−2 ln α)."""
    return float(np.sqrt(-2.0 * np.log(alpha)))


def _psd(M, floor=1e-6):
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M)
    return (V * np.maximum(w, floor)) @ V.T


def _lmax(M):
    return float(np.max(np.linalg.eigvalsh(0.5 * (M + M.T))))


def protection_levels(x0, P0, subs, p_fa=1e-3, p_md=1e-3, p_int=1e-3):
    """
    x0 (N,2), P0 (N,2,2): ana çözüm konumu ve kovaryansı
    subs: [(x_sub (N,2), P_sub (N,2,2)), ...] — her arıza hipotezi için alt çözüm
    Döndürür: PL (N,), alarm (N,) bool, PL0 (N,)
    """
    k_int, k_fa, k_md = k_from_prob(p_int), k_from_prob(p_fa), k_from_prob(p_md)
    thr = -2.0 * np.log(p_fa)
    n = len(x0)
    PL = np.full(n, np.nan)
    PL0 = np.full(n, np.nan)
    alarm = np.zeros(n, dtype=bool)
    for i in range(n):
        if np.any(np.isnan(x0[i])):
            continue
        PL0[i] = k_int * np.sqrt(_lmax(P0[i]))
        pl = PL0[i]
        for xs, Ps in subs:
            if np.any(np.isnan(xs[i])):
                continue
            d = x0[i] - xs[i]
            S = _psd(Ps[i] - P0[i])
            if d @ np.linalg.solve(S, d) > thr:
                alarm[i] = True
            pl = max(pl, k_fa * np.sqrt(_lmax(S)) + k_md * np.sqrt(_lmax(Ps[i])))
        PL[i] = pl
    return PL, alarm, PL0


def integrity_metrics(err, PL, alarm, alert_limit, mask=None):
    """
    err   : gerçek konum hatası |x̂ − x| [m] (yalnız değerlendirmede bilinir)
    MI    : yanıltıcı bilgi      err > PL
    HMI   : tehlikeli yanıltıcı  err > PL VE alarm yok  → bütünlük riski
    avail : kullanılabilirlik    PL < AL VE alarm yok
    """
    valid = ~np.isnan(err) & ~np.isnan(PL)
    if mask is not None:
        valid &= mask
    e, pl, a = err[valid], PL[valid], alarm[valid]
    mi = e > pl
    hmi = mi & ~a
    return {
        "MI": float(np.mean(mi)),
        "HMI": float(np.mean(hmi)),
        "alarm": float(np.mean(a)),
        "availability": float(np.mean((pl < alert_limit) & ~a)),
        "PL_median": float(np.median(pl)),
    }
