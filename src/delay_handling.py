"""
Gecikmeli ölçümlerle füzyon (F5) + isteğe bağlı NIS kapılama (F6).

Paketler filtreye VARIŞ sırasıyla (t_arrival) ulaşır. Bir çıkış anı t'deki tahmin,
yalnızca t_arrival ≤ t olan paketlerle üretilir ve kaydedildikten sonra bir daha
değiştirilmez (gerçek zamanlı değerlendirme). Üç yöntem:

  naive  : Gecikmeyi yok say. Ölçümü VARIŞ anında alınmış gibi kullan.
  reject : Ölçümü kendi zamanında (t_meas) kullan; filtre o zamanı geçmişse REDDET.
  oosm   : Sıra dışı ölçüm için geri sar ve yeniden oynat (sınırlı geçmiş tamponu).

NIS kapılama (gate_threshold): güncellemeden önce NIS = rᵀS⁻¹r hesaplanır; eşiği
aşarsa ölçüm uygulanmaz (aykırı değer sayılır). Filtre tahmine devam eder.

Tüm güncellemeler tek bir yerden (_apply) geçer; F7'de adaptif R buraya eklenir.
"""
import bisect
import math

import numpy as np

from src.kalman_filter import H, H_VEL, KalmanFilterCV

METHODS = ("naive", "reject", "oosm")


class _HistoryEntry:
    """OOSM geçmişi: işlenen ölçüm ve işlendikten sonraki durum."""

    __slots__ = ("t", "m", "x", "P")

    def __init__(self, t, m, x, P):
        self.t, self.m, self.x, self.P = t, m, x, P


class DelayedFusion:
    """Varış sırasına göre gelen paketleri seçilen yöntemle işleyen füzyon motoru."""

    def __init__(self, method, sigma_a, buffer_len=1.5, vel_std=5.0, gate_threshold=None,
                 r_scale_fn=None):
        if method not in METHODS:
            raise ValueError(f"Bilinmeyen yöntem: {method}")
        self.method = method
        self.sigma_a = sigma_a
        self.buffer_len = buffer_len
        self.vel_std = vel_std
        self.gate_threshold = gate_threshold      # None → kapılama yok
        # F7: ölçüm başına R çarpanı (ör. 1/c). None → nominal R
        self.r_scale_fn = r_scale_fn
        self.kf = None
        self.history = []
        self.history_complete = True
        # Her paket için SON karar: True = filtreye uygulandı, False = kapıdan döndü
        self.decisions = {}
        self.stats = {"received": 0, "used": 0, "rejected": 0, "gated": 0,
                      "replayed_updates": 0, "reinitialized": 0}

    # ------------------------------------------------------------------ ortak
    def _init(self, m, t0):
        self.kf = KalmanFilterCV.from_first_measurement(m.z, m.R, t0, self.sigma_a,
                                                        self.vel_std)
        self.decisions[(m.sensor_id, m.packet_id)] = True

    def _apply(self, m, t_eval, replay=False):
        """
        Filtreyi t_eval anına ilerletir ve ölçümü (kapıdan geçerse) uygular.
        Döndürür: ölçüm uygulandı mı.
        """
        self.kf.predict_to(t_eval)
        R = m.R if self.r_scale_fn is None else m.R * self.r_scale_fn(m)
        Hm = H_VEL if getattr(m, "kind", "position") == "velocity" else H
        if self.gate_threshold is not None:
            _, _, nis = self.kf.innovation(m.z, R, Hm)
            if nis > self.gate_threshold:
                self.decisions[(m.sensor_id, m.packet_id)] = False
                if not replay:
                    self.stats["gated"] += 1
                return False
        self.kf.update(m.z, R, Hm)
        self.decisions[(m.sensor_id, m.packet_id)] = True
        return True

    def _snapshot(self, m):
        self.history.append(_HistoryEntry(self.kf.t, m, self.kf.x.copy(), self.kf.P.copy()))

    def receive(self, m):
        """Bir paket ulaştığında çağrılır (paketler t_arrival sırasıyla gelir)."""
        self.stats["received"] += 1
        if getattr(m, "kind", "position") == "velocity":
            # Hız ölçümü filtreyi başlatamaz (konum yok) ve en eski kayıttan eskiyse
            # (geçmişin başına) eklenemez → atlanır.
            if self.kf is None or (self.history and m.t_meas < self.history[0].t
                                   and self.method == "oosm"):
                self.stats["rejected"] += 1
                return
        getattr(self, f"_receive_{self.method}")(m)

    def estimate_at(self, t):
        """t anındaki gerçek zamanlı tahmin (x, P); filtre başlamadıysa None."""
        if self.kf is None:
            return None
        return self.kf.predicted_at(max(t, self.kf.t))

    def state_at(self, t):
        """
        t anındaki tahmin (x, P). t filtre zamanından eskiyse (yalnız OOSM'de)
        geçmişteki en yakın önceki kayıttan ileri tahmin edilir. Durum değişmez.
        """
        if self.kf is None:
            return None
        if t >= self.kf.t or not self.history:
            return self.kf.predicted_at(max(t, self.kf.t))
        i = bisect.bisect_right([h.t for h in self.history], t)
        if i == 0:
            return None
        h = self.history[i - 1]
        tmp = KalmanFilterCV(h.x, h.P, h.t, self.sigma_a)
        return tmp.predicted_at(t)

    def refresh(self):
        """
        (OOSM) Tampondaki ölçümleri GÜNCEL R çarpanlarıyla yeniden işler. Bir sensör
        arızalı ilan edildiğinde, tampondaki son paketlerinin etkisini geri almak için.
        Geçmiş çıktılar değişmez; yalnızca bundan sonraki tahminler etkilenir.
        """
        if self.method != "oosm" or len(self.history) < 2:
            return
        base, tail = self.history[0], [h.m for h in self.history[1:]]
        self.kf.x, self.kf.P, self.kf.t = base.x.copy(), base.P.copy(), base.t
        self.history = [base]
        self._replay(tail)

    # ------------------------------------------------------------------ naive
    def _receive_naive(self, m):
        if self.kf is None:
            self._init(m, m.t_arrival)
        else:
            self._apply(m, m.t_arrival)
        self.stats["used"] += 1

    # ------------------------------------------------------------------ reject
    def _receive_reject(self, m):
        if self.kf is None:
            self._init(m, m.t_meas)
            self.stats["used"] += 1
        elif m.t_meas >= self.kf.t:
            self._apply(m, m.t_meas)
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
            self._apply(m, m.t_meas)
            self._snapshot(m)
            self.stats["used"] += 1
        else:
            self._insert_out_of_sequence(m)
        self._prune()

    def _insert_out_of_sequence(self, m):
        times = [h.t for h in self.history]
        i = bisect.bisect_right(times, m.t_meas)

        if i == 0:
            if self.history_complete:
                old = [h.m for h in self.history]
                self._init(m, m.t_meas)
                self.history = []
                self._snapshot(m)
                self._replay(old)
                self.stats["reinitialized"] += 1
                self.stats["used"] += 1
            else:
                self.stats["rejected"] += 1
            return

        base = self.history[i - 1]
        tail = [h.m for h in self.history[i:]]
        self.kf.x, self.kf.P, self.kf.t = base.x.copy(), base.P.copy(), base.t
        self.history = self.history[:i]
        # Yeni ölçüm ilk kez işleniyor (istatistik sayılır), sonrakiler yeniden oynatma
        self._apply(m, m.t_meas)
        self._snapshot(m)
        self.stats["used"] += 1
        self._replay(tail)

    def _replay(self, measurements):
        for mm in measurements:
            self._apply(mm, mm.t_meas, replay=True)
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


def run_delayed_fusion(measurements, method, sigma_a, output_times, buffer_len=1.5,
                       gate_threshold=None):
    """
    Paketleri varış sırasıyla işler; her çıkış anında gerçek zamanlı tahmini kaydeder.

    Döndürür: sözlük t_out, x (M,4), P (M,4,4), stats, decisions, engine
    """
    ms = sorted(measurements, key=lambda m: (m.t_arrival, m.t_meas, m.sensor_id))
    eng = DelayedFusion(method, sigma_a, buffer_len, gate_threshold=gate_threshold)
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
    while i < len(ms):
        eng.receive(ms[i])
        i += 1

    return {"t_out": output_times, "x": x_out, "P": P_out, "stats": dict(eng.stats),
            "decisions": dict(eng.decisions), "engine": eng}
