"""
Zaman alanı izleme (F7c, F7e): gecikme imzası, imkânsız paketler, saat ofseti kestirimi ve
onarımı, saat hatası / ağ gecikmesi ayrımı (LLR). ReliabilityFusion bu sınıftan miras alır.
"""
from collections import deque
from dataclasses import replace

import numpy as np

from rsf.reliability_params import SUSPECT


class TimingMixin:
    def _timing_check(self, m):
        """
        Gecikme imzası izleme (zaman alanı). Döndürür: (işlenecek paket veya None, şüphe değişti mi).

        Algılama (ölçülen değerden bağımsız):
          • İmkânsız paket: t_meas > t_arrival → sensörün saati ileri gitmiş.
          • Olağan dışı gecikme: ısınmada öğrenilen [min, max] (± pay) dışına düşen paket oranı
            son W pakette ≥ eşik → saat kaymış olabilir.
        Tepki:
          • timing_repair=True (önerilen): değer doğru, yalnız zaman etiketi yanlış. Saat hatası
            görünen gecikmenin olağan ortalamadan sapmasından kestirilir ve düzeltilir:
                ê = ort(son gecikmeler) − μ_olağan,     t_düzeltilmiş = t_meas + ê
            Düzeltilmiş paket hafifçe azaltılmış güvenle (c_repair) kullanılır.
          • timing_repair=False (ablasyon): sensör şüpheli ilan edilir, imkânsız paketler atılır.
        Varsayım/sınır: olağan gecikme dağılımı durağandır. Ağ tıkanıklığı gibi gerçek gecikme
        değişimleri de saat hatası sanılabilir.
        """
        p, st = self.p, self.state[m.sensor_id]
        now, delay = m.t_arrival, m.t_arrival - m.t_meas
        if st.first_arrival is None:
            st.first_arrival = now

        if st.delay_range is None:                       # ısınma: olağan gecikmeyi öğren
            if delay < -1e-6:
                self.stats["impossible_packets"] += 1
                return None, False
            st.delay_seen.append(delay)
            if now - st.first_arrival >= p.timing_warmup and len(st.delay_seen) >= 5:
                st.delay_range = (min(st.delay_seen), max(st.delay_seen))
                st.delay_nominal = float(np.mean(st.delay_seen))
                st.delay_flags = deque(maxlen=p.timing_window)
                st.recent_delays = deque(maxlen=p.repair_window)
            return m, False

        lo, hi = st.delay_range
        impossible = delay < -1e-6
        if impossible:
            self.stats["impossible_packets"] += 1
        st.delay_flags.append(impossible or not (lo - p.timing_margin <= delay <= hi + p.timing_margin))
        st.recent_delays.append(delay)
        frac = np.mean(st.delay_flags) if len(st.delay_flags) == st.delay_flags.maxlen else 0.0
        fault = impossible or frac >= p.timing_frac

        if not p.timing_repair:                          # ablasyon: dışla
            changed = False
            if fault:
                if st.mode != SUSPECT:
                    self.stats["timing_events"] += 1
                changed = self._set_suspect(m.sensor_id, "zaman")
                st.quiet_since = None
            elif st.mode == SUSPECT and st.reason == "zaman":
                if frac == 0.0:
                    st.quiet_since = st.quiet_since or now
                    if now - st.quiet_since >= p.t_recover:
                        self._release(m.sensor_id, now)
                else:
                    st.quiet_since = None
            return (None if impossible else m), changed

        # önerilen: zaman damgasını onar
        if fault and not st.repairing:
            st.repairing = True
            st.clock_hyp = not self.hyp_test
            st.impossible_seen = False
            st.timing_llr = deque(maxlen=p.llr_window)
            self.stats["timing_events"] += 1
        if st.repairing:
            st.clock_offset_est = float(np.mean(st.recent_delays)) - st.delay_nominal
            if frac == 0.0 and abs(st.clock_offset_est) < p.timing_margin / 2:
                st.quiet_since = st.quiet_since or now
                if now - st.quiet_since >= p.t_recover:
                    st.repairing, st.clock_offset_est = False, 0.0
                    st.clock_hyp = False
            else:
                st.quiet_since = None
        if not st.repairing:
            return (None if impossible else m), False
        t_fixed = min(m.t_meas + st.clock_offset_est, m.t_arrival)
        if self.hyp_test and not st.clock_hyp:
            st.impossible_seen |= impossible
            llr = self._timing_llr(m, t_fixed)
            if llr is not None:
                st.timing_llr.append(llr)
            if st.impossible_seen or sum(st.timing_llr) > p.t_llr:
                st.clock_hyp = True              # kanıt saat hatasını gösteriyor → onarıma geç
                self.stats["clock_decisions"] += 1
                self.clock_decision_log.append((m.sensor_id, now))
                return replace(m, t_meas=t_fixed), True
            return m, False                      # (şimdilik) ağ gecikmesi: etiket doğru, OOSM halleder
        return replace(m, t_meas=t_fixed), False

    def _timing_llr(self, m, t_fixed):
        """
        Saat hatası (H_s) mı, ağ tıkanıklığı (H_a) mı? Değer zamanı ele verir:
        paket, bu sensörü İÇERMEYEN bir referans çözümle iki zaman etiketinde karşılaştırılır.
            H_a: z, etiketteki t_meas ile tutarlı     NIS_a = ν(t_meas)ᵀ S⁻¹ ν(t_meas)
            H_s: z, düzeltilmiş t_fixed ile tutarlı   NIS_s = ν(t_fixed)ᵀ S⁻¹ ν(t_fixed)
            log-olabilirlik oranı ≈ ½ (NIS_a − NIS_s)   (Gauss; det farkı ihmal)
        Hareket yokken iki hipotez ayırt edilemez — ama o zaman zaman hatası da zararsızdır.
        Referans: F7d'de diğer sensör + C (aided), yoksa diğer sensörün izi.
        """
        others = [o for o in self.ids if o != m.sensor_id]
        if not others:
            return None
        ref = self.aided[others[0]] if self.fuse_vel else self.tracks[others[0]]
        a, b = ref.state_at(m.t_meas), ref.state_at(t_fixed)
        if a is None or b is None:
            return None
        nis = []
        for x, P in (a, b):
            nu = m.z - x[:2]
            nis.append(float(nu @ np.linalg.solve(P[:2, :2] + m.R, nu)))
        return 0.5 * (nis[0] - nis[1])
