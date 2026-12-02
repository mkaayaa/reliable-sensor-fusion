"""
F7g — ż·δ kuramının deneysel sınaması (src/timing_theory.py)

Düz yolda SABİT hızlı araç; hız v ve gecikme taranır. Kuram yalnız v, τ, ê ve kovaryanslardan
tahmin yapar; ölçülen değerlerle karşılaştırılır.

  D1 (K1): Gecikmeyi yok sayan çözüm ayrımının arızasız durumdaki alarm oranı
           — v × A gecikmesi ızgarası. Zaman uyumsuzluğu İKİ yoldan bozar, ayrı ölçülür:
             • ortalama: eski alt çözüm v·τ geride → kuram λ = (v τ)ᵀ S⁻¹ (v τ)
               (konum eski, kovaryans şimdiye taşınmış — yalnız ortalama etkisi)
             • kovaryans: eski P, süreç gürültüsünün τ boyunca büyümesini içermez →
               ΔP = P_alt − P_ana pozitif tanımlı olmaktan çıkar (v = 0'da bile alarm)
             • ikisi birden: tamamen gecikmeyi yok sayan sürüm (F7c'deki ablasyon)
  D2 (K2): Saat/ağ ayrımı (F7d). Her koşu için kuram, referans hatası ε'yu (ölçülür) kullanarak
           kararın verilip verilmeyeceğini öngörür: W·E[ℓ] > a. Öngörü ile gerçek karar
           koşu koşu karşılaştırılır (saat ofseti ve ağ tıkanıklığı, aynı ê).
  D3 (K3): Zarar ve tespit. A'da saat ofseti δ × hız v ızgarası; zaman izleme KAPALIYKEN
           arızanın zararı (RMSE artışı) ve izleme AÇIKKEN tespit edilip edilmediği.
           Kuram: tespit sınırı v·δ ≈ s√(2a/W) (hızdan bağımsız); altında kalan zarar küçük.

Tohumlar: 0–9 (test). Çalıştırma:  python -m experiments.run_timing_theory
"""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.fault_injection import Fault, apply_faults
from src.integrity import protection_levels
from src.metrics import rmse_2d, truth_at
from src.motion_model import generate_constant_velocity
from src.reliability import ReliabilityParams, run_reliability_fusion
from src.sensor_simulator import SensorConfig, simulate_sensors
from src.timing_theory import (detection_limit, llr_mean_increment, ncx2_sf_2dof,
                               naive_ss_alarm_prob)

DT = 0.01
DURATION = 25.0
SIGMA_A = 2.0
T_OUT = np.arange(0, DURATION + 1e-9, 0.01)
T_START = 3.0                     # ilk saniyeler (başlatma) değerlendirmeye girmez
SEEDS = range(10)
P_FA = 1e-3
THR = -2.0 * np.log(P_FA)         # χ²(2) eşiği (integrity.protection_levels ile aynı)

SPEEDS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
A_DELAYS = [0.15, 0.4, 0.8]       # A gecikmesinin ortası [s] (±0.05 s)
D2_SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]
D2_OFFSET = 0.3                   # A saat ofseti / ek ağ gecikmesi [s]
D3_SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]
D3_OFFSETS = [0.05, 0.1, 0.2, 0.4]
FAULT_T0, FAULT_T1 = 8.0, 18.0
D2_SEEDS = range(20)
D2_THRESHOLDS = [3.0, 6.0]        # varsayılan a = 3 ve kuramın önerdiği daha sıkı a = 6
F_EFF = 10 * 0.9                  # A'nın etkin paket hızı (10 Hz, %10 kayıp) [1/s]


# D2/D3: A gecikmesi dar (0.4 ± 0.05 s), böylece zaman izleyicisi ofseti hemen fark eder ve
# ölçülen süre yalnız LLR testinin süresi olur (izleyicinin kendi gecikmesi ~1 s, sabittir).
NARROW = dict(a_delay=0.4, a_jitter=0.05)


def sensors(a_delay=0.65, a_jitter=0.35):
    return [
        SensorConfig("A", 10, 1.0, a_delay - a_jitter, a_delay + a_jitter, dropout_prob=0.1),
        SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
        SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025,
                     kind="velocity"),
    ]


def truth(v):
    return generate_constant_velocity([0.0, 0.0], [v, 0.0], DURATION, DT)


def packets(v, seed, sens, faults=()):
    t, pos, vel = truth(v)
    ms, _ = apply_faults(simulate_sensors(sens, t, pos, seed=seed, vel_truth=vel),
                         list(faults), seed=1000 + seed)
    return t, pos, ms


def track_age(ms, sid, t_out):
    """Her çıkış anında, o ana kadar ULAŞMIŞ en yeni paketin yaşı τ = t − max t_meas [s]."""
    own = sorted((m.t_arrival, m.t_meas) for m in ms if m.sensor_id == sid)
    arr = np.array([a for a, _ in own])
    latest = np.maximum.accumulate(np.array([tm for _, tm in own]))
    idx = np.searchsorted(arr, t_out, side="right") - 1
    age = np.full(len(t_out), np.nan)
    ok = idx >= 0
    age[ok] = t_out[ok] - latest[idx[ok]]
    return age


# ----------------------------------------------------------------------------- D1
def d1_job(args):
    v, a_delay, seed = args
    _, _, ms = packets(v, seed, sensors(a_delay, 0.05))
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True)
    x0, P0 = out["x"][:, :2], out["P"][:, :2, :2]
    ids = list(out["tracks"])
    xa = {o: out["tracks"][o][0][:, :2] for o in ids}          # şimdiye taşınmış (doğru)
    Pa = {o: out["tracks"][o][1][:, :2, :2] for o in ids}
    xn = {o: out["tracks_naive"][o][0][:, :2] for o in ids}    # son güncellemedeki (eski)
    Pn = {o: out["tracks_naive"][o][1][:, :2, :2] for o in ids}
    alarms = {}
    for name, X, P in (("ikisi", xn, Pn), ("ortalama", xn, Pa), ("kovaryans", xa, Pn),
                       ("hizalı", xa, Pa)):
        alarms[name] = protection_levels(x0, P0, [(X[o], P[o]) for o in ids], p_fa=P_FA)[1]
    subs = [(xn[o], Pa[o]) for o in ids]                         # kuram: yalnız ortalama
    ages = {o: track_age(ms, o, T_OUT) for o in ids}
    # Ölçek düzeltmesi κ: HİZALI (gecikmesiz) alt çözümlerde ayrım istatistiğinin ortalaması
    # χ²(2) altında 2 olmalı; ölçülen/2 = κ, ΔP'nin gerçek ayrım gürültüsünü ne kadar abarttığı.
    # κ yalnız arızasız + hizalı veriden kestirilir (gecikmeyi yok sayan sonuçlar kullanılmaz).
    kappa = {}
    for o in ids:
        st = []
        for i in range(0, len(T_OUT), 5):
            if T_OUT[i] < T_START or np.isnan(x0[i, 0]) or np.isnan(xa[o][i, 0]):
                continue
            d = x0[i] - xa[o][i]
            S = 0.5 * (Pa[o][i] - P0[i] + (Pa[o][i] - P0[i]).T)
            w, V = np.linalg.eigh(S)
            st.append(d @ ((V / np.maximum(w, 1e-6)) @ V.T) @ d)
        kappa[o] = float(np.mean(st)) / 2.0 if st else 1.0
    pred = np.full(len(T_OUT), np.nan)
    pred_k = np.full(len(T_OUT), np.nan)
    for i in range(len(T_OUT)):
        if T_OUT[i] < T_START or np.any(np.isnan(x0[i])):
            continue
        biases, Ss = [], []
        for o, (xs, Ps) in zip(ids, subs):
            if np.isnan(xs[i, 0]) or np.isnan(ages[o][i]):
                continue
            biases.append(np.array([v * ages[o][i], 0.0]))     # ż·δ: sapma = v · τ
            S = 0.5 * (Ps[i] - P0[i] + (Ps[i] - P0[i]).T)
            w, V = np.linalg.eigh(S)
            Ss.append((V * np.maximum(w, 1e-6)) @ V.T)
        pred[i] = naive_ss_alarm_prob(biases, Ss, THR)
        # κ ile: T = κ · χ²₂(λ/κ)  →  P(T > eşik) = P(χ²₂(λ/κ) > eşik/κ)
        p_ok = 1.0
        for o, b, S in zip([o for o in ids if not np.isnan(xn[o][i, 0])
                            and not np.isnan(ages[o][i])], biases, Ss):
            lam = float(b @ np.linalg.solve(S, b))
            p_ok *= 1.0 - ncx2_sf_2dof(lam / kappa[o], THR / kappa[o])
        pred_k[i] = 1.0 - p_ok
    ev = (T_OUT >= T_START) & ~np.isnan(pred)
    return (v, a_delay), {**{k: float(np.mean(a[ev])) for k, a in alarms.items()},
                          "kuram": float(np.mean(pred[ev])),
                          "kuram_κ": float(np.mean(pred_k[ev])),
                          "κ": float(np.mean(list(kappa.values())))}


# ----------------------------------------------------------------------------- D2
def _ref_error(out, p_true, t0, t1):
    """'A arızalı' alt çözümü (B + C) — A'nın testinde kullanılan bağımsız referans.
    Döndürür: ε (b yönünde, +x, ortalama hata [m]) ve referansın konum varyansı [m²]."""
    xs, Ps = out["subsolutions"]["A arızalı"]
    w = (T_OUT >= t0) & (T_OUT < t1) & ~np.isnan(xs[:, 0])
    return float(np.mean(xs[w, 0] - p_true[w, 0])), float(np.mean(Ps[w, 0, 0]))


def _phi(x):
    """Standart normal dağılım fonksiyonu (erf ile, scipy gerekmez)."""
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def d2_job(args):
    v, kind, seed, a_thr = args
    if kind == "saat":
        f = Fault("A", "clock", FAULT_T0, FAULT_T1, clock_offset=-D2_OFFSET)
    else:
        f = Fault("A", "congestion", FAULT_T0, FAULT_T1, extra_delay=D2_OFFSET)
    t, pos, ms = packets(v, seed, sensors(**NARROW), [f])
    p_true = truth_at(T_OUT, t, pos)
    prm = ReliabilityParams(fuse_velocity=True, t_llr=a_thr)
    out = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True, params=prm)
    times = [tt for sid, tt in out["engine"].clock_decision_log if sid == "A"]
    eps, p_ref = _ref_error(out, p_true, FAULT_T0, FAULT_T0 + 5.0)
    s2 = 1.0 ** 2 + p_ref                                   # R_A + referans belirsizliği
    l_mean = llr_mean_increment(v, D2_OFFSET, s2, eps, clock_true=(kind == "saat"))
    W = prm.llr_window
    predicted = W * l_mean > a_thr                           # ortalama ölçütü (K2)
    t_pred = a_thr / l_mean / F_EFF if l_mean > 0 else np.inf
    # Olasılıksal ölçüt: pencere toplamı ~ N(W·μ, W·Var[ℓ]), Var[ℓ] ≈ b²/s².
    # Arıza süresince ≈ n_eff = (paket sayısı)/W bağımsız pencere → P(en az bir kez > a)
    var_l = (v * D2_OFFSET) ** 2 / s2
    if var_l > 0:
        p1 = 1.0 - _phi((a_thr - W * l_mean) / np.sqrt(W * var_l))
        n_eff = max(1.0, (FAULT_T1 - FAULT_T0) * F_EFF / W)
        p_any = 1.0 - (1.0 - p1) ** n_eff
    else:
        p_any = 0.0
    return (v, kind, a_thr), {"karar": bool(times),
                              "süre": times[0] - FAULT_T0 if times else np.nan,
                              "tahmin": bool(predicted), "olasılık": p_any,
                              "süre_tahmin": t_pred, "ε": eps, "s2": s2}


# ----------------------------------------------------------------------------- D3
def d3_job(args):
    v, off, seed = args
    t, pos, ms_clean = packets(v, seed, sensors(**NARROW))
    _, _, ms = packets(v, seed, sensors(**NARROW),
                       [Fault("A", "clock", FAULT_T0, FAULT_T1, clock_offset=-off)])
    p_true = truth_at(T_OUT, t, pos)
    win = (T_OUT >= FAULT_T0) & (T_OUT < FAULT_T1)
    no_t = ReliabilityParams(fuse_velocity=True, use_timing=False)
    clean = run_reliability_fusion(ms_clean, SIGMA_A, T_OUT, params=no_t)
    blind = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=no_t)
    watch = run_reliability_fusion(ms, SIGMA_A, T_OUT, params=ReliabilityParams(fuse_velocity=True))
    harm = rmse_2d(blind["x"][:, :2], p_true, win) - rmse_2d(clean["x"][:, :2], p_true, win)
    detected = any(sid == "A" for sid, _ in watch["engine"].clock_decision_log)
    return (v, off), {"zarar": harm, "tespit": detected}


def _run(fn, jobs):
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(fn, jobs, chunksize=2))
    out = {}
    for k, val in res:
        out.setdefault(k, []).append(val)
    return out


def main():
    t0 = time.perf_counter()
    prm = ReliabilityParams()
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    # ---- D1
    D1 = _run(d1_job, [(v, d, s) for v in SPEEDS for d in A_DELAYS for s in SEEDS])
    m1 = {k: {f: float(np.mean([r[f] for r in rs])) for f in rs[0]} for k, rs in D1.items()}
    print("=== D1) Gecikmeyi yok sayan çözüm ayrımı: arızasız alarm oranı ===")
    print("  'ikisi' = konum + kovaryans eski (F7c ablasyonu); 'kovaryans' = yalnız kovaryans eski;")
    print("  'ortalama' = yalnız konum eski → kuram (κ ölçek düzeltmeli) ile karşılaştırılır")
    for d in A_DELAYS:
        print(f"\n  A gecikmesi {d:.2f} s")
        print(f"  {'v [m/s]':>8} | {'ikisi':>7} | {'kovaryans':>9} | {'ortalama':>8} | "
              f"{'kuram':>7} | {'kuram κ':>7} | {'hizalı':>7} | κ")
        for v in SPEEDS:
            r = m1[(v, d)]
            print(f"  {v:8.2f} | {r['ikisi']:7.1%} | {r['kovaryans']:9.1%} | {r['ortalama']:8.1%} | "
                  f"{r['kuram']:7.1%} | {r['kuram_κ']:7.1%} | {r['hizalı']:7.1%} | {r['κ']:.2f}")

    # ---- D2
    D2 = _run(d2_job, [(v, k, s, a) for v in D2_SPEEDS for k in ("saat", "ağ")
                       for s in D2_SEEDS for a in D2_THRESHOLDS])
    b_min = detection_limit(np.sqrt(np.mean([r["s2"] for rs in D2.values() for r in rs])),
                            prm.t_llr, prm.llr_window)
    print(f"\n=== D2) Saat/ağ ayrımı (ê = {D2_OFFSET} s, W = {prm.llr_window}, {len(D2_SEEDS)} tohum; "
          f"a = {prm.t_llr} ve ε = 0 için tespit sınırı v·ê ≈ {b_min:.2f} m) ===")
    print("  'kuram %' = olasılıksal öngörü (pencere toplamı Gauss, arıza boyunca n_eff pencere)")
    for a_thr in D2_THRESHOLDS:
        print(f"\n  LLR eşiği a = {a_thr}   (Wald: tek fırsatta yanlış karar ≈ e^-a = {np.exp(-a_thr):.1%})")
        print(f"  {'v [m/s]':>8} | {'b=v·ê':>6} | {'saat: tespit ölç/kuram':>23} | "
              f"{'süre ölç/kuram [s]':>19} | {'ağ: yanlış ölç/kuram':>21} | ortalama ölçütü uyumu")
        agree_all = []
        for v in D2_SPEEDS:
            sa, ag = D2[(v, "saat", a_thr)], D2[(v, "ağ", a_thr)]
            agree = [r["karar"] == r["tahmin"] for r in sa + ag]
            agree_all += agree
            ms_ = [r["süre"] for r in sa if r["karar"]]
            ps_ = [r["süre_tahmin"] for r in sa if r["karar"] and np.isfinite(r["süre_tahmin"])]
            print(f"  {v:8.2f} | {v * D2_OFFSET:6.2f} | "
                  f"{np.mean([r['karar'] for r in sa]):10.0%} / {np.mean([r['olasılık'] for r in sa]):5.0%}"
                  f"      | {(np.median(ms_) if ms_ else np.nan):8.2f} / "
                  f"{(np.median(ps_) if ps_ else np.nan):6.2f} | "
                  f"{np.mean([r['karar'] for r in ag]):9.0%} / {np.mean([r['olasılık'] for r in ag]):5.0%}"
                  f"     | {np.mean(agree):6.0%}")
        print(f"  Ortalama ölçütü koşu başına {np.mean(agree_all):.0%} isabetli ({len(agree_all)} koşu).")
    print("  Ölçülen süre, zaman izleyicisinin kendi gecikmesini (~1 s) de içerir.")
    D2 = {(v, k): rs for (v, k, a), rs in D2.items() if a == prm.t_llr}   # şekil: varsayılan eşik

    # ---- D3
    D3 = _run(d3_job, [(v, o, s) for v in D3_SPEEDS for o in D3_OFFSETS for s in SEEDS])
    print(f"\n=== D3) Zarar ve tespit: saat ofseti δ × hız v (tespit sınırı b_min ≈ {b_min:.2f} m) ===")
    print(f"{'v [m/s]':>8} | {'δ [s]':>6} | {'v·δ [m]':>8} | {'tespit':>7} | "
          f"{'izlemesiz zarar [m]':>20}")
    rows = []
    for v in D3_SPEEDS:
        for o in D3_OFFSETS:
            rs = D3[(v, o)]
            det = float(np.mean([r["tespit"] for r in rs]))
            harm = float(np.mean([r["zarar"] for r in rs]))
            rows.append((v, o, v * o, det, harm))
            print(f"{v:8.2f} | {o:6.2f} | {v * o:8.3f} | {det:7.0%} | {harm:20.3f}")
    rows = np.array(rows)
    below = rows[rows[:, 2] < b_min]
    above = rows[rows[:, 2] >= b_min]
    print(f"  v·δ < b_min: tespit ort. {np.mean(below[:, 3]):.0%}, zarar en çok "
          f"{np.max(below[:, 4]):.3f} m | v·δ ≥ b_min: tespit ort. {np.mean(above[:, 3]):.0%}, "
          f"zarar en çok {np.max(above[:, 4]):.3f} m")

    # ---- Şekil (2 × 2)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    a0 = ax[0, 0]
    d = A_DELAYS[1]
    for f, st, lab in (("ikisi", "o-", "ikisi eski (F7c ablasyonu)"),
                       ("kovaryans", "s--", "yalnız kovaryans eski"),
                       ("ortalama", "^", "yalnız konum eski (ölçülen)"),
                       ("hizalı", "x-", "hizalı (bizim yöntem)")):
        a0.plot(SPEEDS, [m1[(v, d)][f] for v in SPEEDS], st, label=lab)
    a0.plot(SPEEDS, [m1[(v, d)]["kuram_κ"] for v in SPEEDS], "k-", alpha=0.6,
            label="kuram: P(χ²₂(λ) > eşik), λ = (vτ)ᵀS⁻¹(vτ)")
    a0.set_xscale("symlog", linthresh=0.1)
    a0.set(xlabel="hız v [m/s]", ylabel="arızasız alarm oranı",
           title=f"K1: zaman uyumsuzluğu çözüm ayrımını iki yoldan bozar (A gecikmesi {d} s)",
           ylim=(-0.02, 1.02))
    a0.legend(fontsize=7)
    a0.grid(True)

    a1 = ax[0, 1]
    for d, col in zip(A_DELAYS, ("tab:blue", "tab:orange", "tab:red")):
        a1.plot(SPEEDS, [m1[(v, d)]["ortalama"] for v in SPEEDS], "o", color=col,
                label=f"ölçülen, gecikme {d} s")
        a1.plot(SPEEDS, [m1[(v, d)]["kuram_κ"] for v in SPEEDS], "-", color=col, alpha=0.7,
                label=f"kuram, gecikme {d} s")
    a1.set_xscale("symlog", linthresh=0.1)
    a1.set(xlabel="hız v [m/s]", ylabel="alarm oranı",
           title="K1 (yalnız konum eski): kuram ile ölçüm", ylim=(-0.02, 1.02))
    a1.legend(fontsize=7)
    a1.grid(True)

    a2 = ax[1, 0]
    for v, mk in zip(D2_SPEEDS, ("o", "s", "^", "D", "v")):
        for kind, col in (("saat", "tab:blue"), ("ağ", "tab:red")):
            rs = D2[(v, kind)]
            b = v * D2_OFFSET
            xs = [b * (b / 2 - r["ε"] if kind == "saat" else -(b / 2 + r["ε"])) / r["s2"]
                  * prm.llr_window for r in rs]
            ys = [1.0 if r["karar"] else 0.0 for r in rs]
            a2.scatter(xs, np.array(ys) + np.random.default_rng(0).uniform(-0.04, 0.04, len(ys)),
                       marker=mk, color=col, s=18, alpha=0.6,
                       label=f"v = {v}" if kind == "saat" else None)
    a2.axvline(prm.t_llr, color="k", ls="--", label="kuram: karar sınırı W·E[ℓ] = a")
    a2.set_xscale("symlog", linthresh=1.0)
    a2.set(xlabel="kuramın öngördüğü pencere kanıtı  W·E[ℓ]",
           ylabel="ölçülen: saat kararı verildi mi (0/1)",
           title="K2: koşu başına kuram ↔ karar (mavi: saat hatası, kırmızı: ağ gecikmesi)")
    a2.legend(fontsize=7)
    a2.grid(True)

    a3 = ax[1, 1]
    sc = a3.scatter(rows[:, 2], rows[:, 4], c=rows[:, 3], cmap="coolwarm_r", vmin=0, vmax=1, s=45)
    a3.axvline(b_min, color="k", ls="--", label=f"kuram: tespit sınırı v·δ ≈ {b_min:.2f} m")
    fig.colorbar(sc, ax=a3, label="tespit oranı (izleme açık)")
    a3.set(xscale="log", xlabel="v · δ [m]", ylabel="izlemesiz zarar: RMSE artışı [m]",
           title="K3: gizli kalan zaman hatası küçük zararlıdır")
    a3.legend(fontsize=7)
    a3.grid(True, which="both")
    fig.tight_layout()
    fig.savefig(out_dir / "f7g_timing_theory.png", dpi=150)
    print(f"\nToplam süre: {time.perf_counter() - t0:.0f} s")
    plt.show()


if __name__ == "__main__":
    main()
