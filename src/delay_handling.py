"""
Gecikmeli ölçümlerle füzyon (F5).

Paketler filtreye VARIŞ sırasıyla (t_arrival) ulaşır. Bir çıkış anı t'deki tahmin,
yalnızca t_arrival ≤ t olan paketlerle üretilir ve kaydedildikten sonra bir daha
değiştirilmez (gerçek zamanlı değerlendirme). Üç yöntem:

  naive  : Gecikmeyi yok say. Ölçümü VARIŞ anında alınmış gibi kullan.
           (Yanlış ama yaygın; eski konumu güncel sanır → sistematik gecikme hatası.)
  reject : Ölçümü kendi zamanında (t_meas) kullan; filtre o zamanı geçmişse REDDET.
  oosm   : Sıra dışı ölçüm (out-of-sequence measurement) için geri sar ve yeniden oynat:
           sınırlı bir geçmiş tamponunda ölçümün zamanına dön, ölçümü yerine koy,
           sonraki güncellemeleri tekrar uygula. Tampon dışındakileri reddet.
"""
import bisect
import math

import numpy as np

from src.kalman_filter import KalmanFilterCV

METHODS = ("naive", "reject", "oosm")


class _HistoryEntry:
    """OOSM geçmişi: bir güncellemenin ölçümü ve güncelleme sonrası durum."""

    __slots__ = ("t", "m", "x", "P")

    def __init__(self, t, m, x, P):
        self.t, self.m, self.x, self.P = t, m, x, P


class DelayedFusion:
    """Varış sırasına göre gelen paketleri seçilen yöntemle işleyen füzyon motoru."""

    def __init__(self, method, sigma_a, buffer_len=1.5, vel_std=5.0):
        if method not in METHODS:
            raise ValueError(f"Bilinmeyen yöntem: {method}")
        self.method = method
        self.sigma_a = sigma_a
        self.buffer_len = buffer_len          # OOSM tamponunun zaman uzunluğu [s]
        self.vel_std = vel_std
        self.kf = None
        self.history = []                     # OOSM: t_meas sıralı _HistoryEntry listesi
        self.history_complete = True          # başlatmadan beri hiçbir kayıt silinmedi mi
        self.stats = {"received": 0, "used": 0, "rejected": 0,
                      "replayed_updates": 0, "reinitialized": 0}

    # ------------------------------------------------------------------ ortak
    def _init(self, m, t0):
        self.kf = KalmanFilterCV.from_first_measurement(m.z, m.R, t0, self.sigma_a,
                                                        self.vel_std)

    def _snapshot(self, m):
        self.history.append(_HistoryEntry(self.kf.t, m, self.kf.x.copy(), self.kf.P.copy()))

    def receive(self, m):
        """Bir paket ulaştığında çağrılır (paketler t_arrival sırasıyla gelir)."""
        self.stats["received"] += 1
        getattr(self, f"_receive_{self.method}")(m)

    def estimate_at(self, t):
        """t anındaki gerçek zamanlı tahmin (x, P); filtre başlamadıysa None."""
        if self.kf is None:
            return None
        return self.kf.predicted_at(max(t, self.kf.t))

    # ------------------------------------------------------------------ naive
    def _receive_naive(self, m):
        if self.kf is None:
            self._init(m, m.t_arrival)
        else:
            self.kf.predict_to(m.t_arrival)
            self.kf.update(m.z, m.R)
        self.stats["used"] += 1

    # ------------------------------------------------------------------ reject
    def _receive_reject(self, m):
        if self.kf is None:
            self._init(m, m.t_meas)
            self.stats["used"] += 1
        elif m.t_meas >= self.kf.t:
            self.kf.predict_to(m.t_meas)
            self.kf.update(m.z, m.R)
            self.stats["used"] += 1
        else:
            self.stats["rejected"] += 1

    # ------------------------------------------------------------------ oosm
    def _receive_oosm(self, m):
        if self.kf is None:
            self._init(m, m.t_meas)
            self._snapshot(m)
            self.stats["used"] += 1
            return

        if m.t_meas >= self.kf.t:
            # Sırada gelen ölçüm: normal güncelleme
            self.kf.predict_to(m.t_meas)
            self.kf.update(m.z, m.R)
            self._snapshot(m)
            self.stats["used"] += 1
        else:
            self._insert_out_of_sequence(m)
        self._prune()

    def _insert_out_of_sequence(self, m):
        times = [h.t for h in self.history]
        i = bisect.bisect_right(times, m.t_meas)     # m, history[i]'den önce yer alır

        if i == 0:
            if self.history_complete:
                # Hiçbir kayıt silinmedi: m en eski ölçüm → m ile yeniden başlat
                self._replay(start_entries=[], new_first=m, tail=self.history)
                self.stats["reinitialized"] += 1
                self.stats["used"] += 1
            else:
                self.stats["rejected"] += 1           # tampon dışında kaldı
            return

        base = self.history[i - 1]
        tail = self.history[i:]
        self._replay(start_entries=self.history[:i], new_first=None, tail=[m] + [h.m for h in tail],
                     base=base)
        self.stats["used"] += 1

    def _replay(self, start_entries, new_first, tail, base=None):
        """
        Durumu geri sarar ve ölçümleri sırayla yeniden uygular.
        base verilirse o kayıttan devam edilir; new_first verilirse filtre onunla
        yeniden başlatılır ve tail'deki kayıtların ölçümleri tekrar oynatılır.
        """
        if new_first is not None:
            self._init(new_first, new_first.t_meas)
            self.history = []
            self._snapshot(new_first)
            measurements = [h.m for h in tail]
        else:
            self.kf.x, self.kf.P, self.kf.t = base.x.copy(), base.P.copy(), base.t
            self.history = list(start_entries)
            measurements = tail
        for mm in measurements:
            self.kf.predict_to(mm.t_meas)
            self.kf.update(mm.z, mm.R)
            self._snapshot(mm)
            self.stats["replayed_updates"] += 1

    def _prune(self):
        """Tampon uzunluğundan eski kayıtları sil; en az bir taban kaydı bırak."""
        if math.isinf(self.buffer_len) or not self.history:
            return
        limit = self.kf.t - self.buffer_len
        k = 0
        while k + 1 < len(self.history) and self.history[k + 1].t < limit:
            k += 1
        if k > 0:
            del self.history[:k]
            self.history_complete = False


def run_delayed_fusion(measurements, method, sigma_a, output_times, buffer_len=1.5):
    """
    Paketleri varış sırasıyla işler; her çıkış anında gerçek zamanlı tahmini kaydeder.

    Döndürür: sözlük t_out, x (M,4), P (M,4,4), stats, engine (son durum, analiz için)
    """
    ms = sorted(measurements, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))
    eng = DelayedFusion(method, sigma_a, buffer_len)
    output_times = np.asarray(output_times, dtype=float)
    x_out = np.full((len(output_times), 4), np.nan)
    P_out = np.full((len(output_times), 4, 4), np.nan)

    i = 0
    for j, t in enumerate(output_times):
        while i < len(ms) and ms[i].t_arrival <= t + 1e-12:
            eng.receive(ms[i])
            i += 1
        est = eng.estimate_at(t)
        if est is not None:
            x_out[j], P_out[j] = est
    while i < len(ms):                 # çıkış ızgarasından sonra gelenler (analiz için)
        eng.receive(ms[i])
        i += 1

    return {"t_out": output_times, "x": x_out, "P": P_out, "stats": dict(eng.stats),
            "engine": eng}
