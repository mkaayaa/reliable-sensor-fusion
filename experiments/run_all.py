"""
Tüm deneyleri tek komutla çalıştırır ve çıktıları toplar.

    python -m experiments.run_all            # hepsi (hızlı bir bilgisayarda ~10–15 dk)
    python -m experiments.run_all --list     # yalnız listeyi göster
    python -m experiments.run_all run_rigor run_timing_theory   # seçilenler

Her deney ayrı bir süreçte, pencere açmadan (MPLBACKEND=Agg) çalışır.
  results/<deney>.txt  : deneyin tam çıktısı
  results/*.png        : şekiller
  results/summary.md   : hepsinin özeti (sıra, süre, durum, çıktının son satırları)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

EXPERIMENTS = [
    ("plot_cv_trajectory", [], "F1  sabit hızlı yörünge"),
    ("plot_piecewise_trajectory", [], "F1  parçalı yörünge"),
    ("plot_sensor_measurements", [], "F2  sensör ölçümleri"),
    ("run_single_sensor_kf", [], "F3  tek sensörlü Kalman"),
    ("run_fusion_ideal", [], "F4  ideal füzyon"),
    ("run_delay_methods", [], "F5  gecikme yöntemleri (naive / reddet / OOSM)"),
    ("run_fault_baselines", [], "F6  arıza taban çizgileri"),
    ("run_reliability", [], "F7a güvenilirlik katmanı"),
    ("run_arbiter", [], "F7b hız hakemi"),
    ("run_integrity", [], "F7c–F7j bütünlük, standart yörünge"),
    ("run_integrity", ["--traj", "dur-kalk"], "F7c–F7j bütünlük, dur-kalk yörüngesi"),
    ("run_timing_theory", [], "F7g ż·δ kuramının doğrulanması"),
    ("run_rigor", [], "F7h titizlik: büyüklük, görülmemiş senaryolar, duyarlılık, süre"),
    ("plot_hero", [], "README özet şekli (docs/hero.png)"),
]
TAIL = 12


def main():
    args = sys.argv[1:]
    if "--list" in args:
        for name, extra, desc in EXPERIMENTS:
            print(f"  {name:<28} {' '.join(extra):<16} {desc}")
        return
    chosen = [e for e in EXPERIMENTS if not args or e[0] in args]
    if not chosen:
        raise SystemExit(f"Bilinmeyen deney: {args}. Liste için --list")
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "results"
    out_dir.mkdir(exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    rows, t_all = [], time.perf_counter()
    for k, (name, extra, desc) in enumerate(chosen, 1):
        tag = name + ("_" + "_".join(a.strip("-") for a in extra) if extra else "")
        print(f"[{k}/{len(chosen)}] {desc} ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", f"experiments.{name}", *extra], cwd=root,
                              env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        dt = time.perf_counter() - t0
        (out_dir / f"{tag}.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        ok = proc.returncode == 0
        print(f"      {'tamam' if ok else 'HATA'} ({dt:.0f} s) → results/{tag}.txt", flush=True)
        rows.append((desc, tag, ok, dt, (proc.stdout if ok else proc.stderr).rstrip().splitlines()))
    lines = ["# Deney özeti", "", f"Toplam süre: {time.perf_counter() - t_all:.0f} s", "",
             "| deney | durum | süre [s] | tam çıktı |", "|---|---|---|---|"]
    lines += [f"| {d} | {'✅' if ok else '❌'} | {dt:.0f} | results/{tag}.txt |"
              for d, tag, ok, dt, _ in rows]
    for d, tag, ok, dt, out in rows:
        lines += ["", f"## {d}", "", "```", *out[-TAIL:], "```"]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad = sum(not r[2] for r in rows)
    print(f"\nÖzet: results/summary.md  ({len(rows) - n_bad}/{len(rows)} başarılı)")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
