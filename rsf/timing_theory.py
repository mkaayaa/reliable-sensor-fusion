"""
Zaman hatalarının kuramı: δz ≈ ż · δ  (F7g)

Bir ölçümün zaman damgası δ kadar yanlışsa, ölçüm başka bir anın değeridir:
    z(t + δ) ≈ z(t) + ż(t) · δ
Konum ölçümünde ż = araç hızı v, yani konum hatası ≈ v · δ  [m/s · s = m].

Bu modül üç sonucu kapalı formda verir (yalnız numpy; scipy gerekmez):

  K1) Gecikmeyi yok sayan çözüm ayrımı (solution separation) alarm olasılığı
      Alt çözüm τ s eski ise ayrımda v·τ kadar sapma (bias) vardır. Test istatistiği
      T = dᵀ S⁻¹ d  merkezi olmayan χ²(2, λ) dağılır,  λ = (v τ)ᵀ S⁻¹ (v τ).
      P(alarm) = P(χ²₂(λ) > eşik).

  K2) Saat hatası / ağ gecikmesi ayrımı (LLR testi)
      Paket başına artış  ℓ = ½ (NIS_ağ − NIS_saat).  b = v·ê (iki hipotez arasındaki konum farkı),
      ε = referans çözümün yavaş değişen kendi hatası (b yönünde), S = s² I:
        saat hatası doğruysa  E[ℓ] = + b (b/2 − ε) / s²
        ağ gecikmesi doğruysa E[ℓ] = − b (b/2 + ε) / s²        Var[ℓ] ≈ b² / s²
      Sonuçlar:
        • ε = 0 ise E[ℓ] = ±λ_c/2, λ_c = b²/s²; karar için N ≈ 2a/λ_c paket → süre ∝ 1/v²
        • Kanıt W paketlik kayan pencerede toplanır → karar ancak W·E[ℓ] > a ise:
              ε = 0'da  b > s √(2a/W)  — tespit sınırı HIZDAN BAĞIMSIZ bir konum farkıdır
        • Referans hatası ε, b/2'ye yaklaşırsa test kör olur (saat hatası kaçar); ε < −b/2 ise
          ağ gecikmesi yanlışlıkla saat hatası sayılır. Yani referansın doğruluğu, ayırt
          edilebilecek en küçük b'yi belirler: |ε| ≪ b/2 gerekir.
        • v = 0 ise b = 0, ℓ ≡ 0: test hiç karar vermez (ayrım imkânsız, ama zarar da yok).

  K3) Tespit edilemeyen zaman hatasının zararı hızdan bağımsızdır
      K2'nin pencere sınırından:  δ_min(v) ≈ (s / v) √(2a / W)
      → tespit sınırındaki konum farkı  v · δ_min ≈ s √(2a / W)   — v'ye bağlı değil.
      Yavaş araçta büyük bir zaman hatası gizlenebilir ama ürettiği konum farkı küçüktür;
      hızlı araçta küçük bir zaman hatası bile yakalanır. Gizli kalan zararın üst sınırı,
      sensörün füzyondaki ağırlığı w ile  ≈ w · s √(2a / W).

Varsayımlar: sabit hız (pencere boyunca), Gauss gürültü, doğrusal yaklaşım (ż·δ),
referans çözüm test edilen sensörden bağımsız. Bunlar deneyde sınanır, ispat değildir.
"""
import numpy as np


def _logfact(n):
    """log(i!) , i = 0..n−1"""
    return np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n)))])


def _poisson_pmf(kmax, mu):
    """Poisson(k; μ), k = 0..kmax−1 (log uzayında, taşma olmadan)."""
    k = np.arange(kmax)
    if mu <= 0:
        return (k == 0).astype(float)
    return np.exp(k * np.log(mu) - mu - _logfact(kmax))


def chi2_sf_even(T, dof):
    """Merkezi χ² (çift serbestlik derecesi) kuyruk olasılığı:
    P(χ²_{2m} > T) = e^{−T/2} Σ_{i<m} (T/2)^i / i!"""
    m = dof // 2
    if T <= 0:
        return 1.0
    i = np.arange(m)
    return float(np.sum(np.exp(i * np.log(T / 2.0) - T / 2.0 - _logfact(m))))


def ncx2_sf_2dof(lam, T, kmax=400):
    """
    Merkezi olmayan χ²(2, λ) kuyruğu: P(χ²₂(λ) > T)
    = Σ_j Poisson(j; λ/2) · P(χ²_{2+2j} > T)   (Poisson karışımı gösterimi)
    """
    lam = float(lam)
    if lam <= 0:
        return float(np.exp(-T / 2.0))
    w = _poisson_pmf(kmax, lam / 2.0)
    # P(χ²_{2+2j} > T) = e^{−T/2} Σ_{i≤j} (T/2)^i / i!  → birikimli toplam
    i = np.arange(kmax)
    terms = np.exp(i * np.log(T / 2.0) - T / 2.0 - _logfact(kmax))
    tails = np.cumsum(terms)
    return float(np.clip(np.sum(w * tails), 0.0, 1.0))


def naive_ss_alarm_prob(bias_vecs, S_mats, thr):
    """
    K1: Gecikmeyi yok sayan çözüm ayrımında bir zaman adımındaki alarm olasılığı.
    bias_vecs : her alt çözüm için beklenen ayrım sapması (≈ v·τ) [m]
    S_mats    : her alt çözüm için ayrım kovaryansı ΔP = P_alt − P_ana [m²]
    Alt çözüm testleri bağımsız varsayılır:  P = 1 − Π (1 − P_s)
    """
    p_ok = 1.0
    for b, S in zip(bias_vecs, S_mats):
        lam = float(b @ np.linalg.solve(S, b))
        p_ok *= 1.0 - ncx2_sf_2dof(lam, thr)
    return 1.0 - p_ok


def llr_mean_increment(v, e_hat, s2, eps=0.0, clock_true=True):
    """K2: paket başına beklenen LLR artışı (referans hatası ε dahil, b = v·ê yönünde)."""
    b = v * e_hat
    return b * (b / 2.0 - eps) / s2 if clock_true else -b * (b / 2.0 + eps) / s2


def detection_limit(s, threshold, window):
    """K2/K3: ε = 0'da tespit edilebilecek en küçük konum farkı b_min = s √(2a/W) [m]."""
    return s * np.sqrt(2.0 * threshold / window)


def llr_noncentrality(v, e_hat, s2):
    """K2: paket başına λ_c = v² ê² / s²  (birimsiz)."""
    return (v * e_hat) ** 2 / s2


def llr_packets_to_decide(v, e_hat, s2, threshold):
    """K2: doğru 'saat hatası' kararı için beklenen paket sayısı N ≈ 2a / λ_c (λ_c = 0 → ∞)."""
    lam = llr_noncentrality(v, e_hat, s2)
    return np.inf if lam <= 0 else 2.0 * threshold / lam


def llr_false_decision_prob(threshold):
    """K2: ağ gecikmesini yanlışlıkla 'saat hatası' sayma olasılığı ≈ e^(−a) (Wald; hızdan bağımsız)."""
    return float(np.exp(-threshold))


def undetected_harm(s, n_packets, c):
    """K3: tespit sınırındaki konum hatası ≈ s √(c/N)  [m] — hızdan bağımsız."""
    return s * np.sqrt(c / n_packets)
