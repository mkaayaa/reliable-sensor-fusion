"""
Güven ve suçlama (F7a): öz/çapraz tutarlılık, ayrışma olayları, gürültü kuralı, toparlanma,
R ölçekleme (R0 / c) ve son çare kuralı. ReliabilityFusion bu sınıftan miras alır.
"""
import numpy as np

from rsf.reliability_params import NORMAL, RECOVERING, SUSPECT


class TrustMixin:
    def _r_scale(self, m):
        if m.kind == "velocity":                   # hakem sağlıksızsa hız ölçümüne güvenme
            base = self.p.vel_r_inflation
            ok = self.arb_ok and not (self.fuse_vel and self.vel_excluded)
            return base if ok else base / self.p.c_min
        st = self.state[m.sensor_id]
        c = st.c * (self.p.c_repair if st.repairing and st.clock_hyp else 1.0)
        if c < self.p.c_last_resort and self._others_silent(m.sensor_id):
            c = self.p.c_last_resort               # son çare: gürültülü veri, hiç veriden iyidir
        return 1.0 / max(c, 1e-6)

    def _others_silent(self, sid):
        """Diğer konum sensörlerinin HEPSİ t_stale'dir paket göndermediyse True (ör. kesinti)."""
        for o in self.ids:
            if o == sid:
                continue
            last = self.state[o].last_arrival
            if last is not None and self.now - last <= self.p.t_stale:
                return False
        return True

    def _self_nis(self, m):
        st = self.tracks[m.sensor_id].state_at(m.t_meas)
        if st is None:
            return None
        x, P = st
        r = m.z - x[:2]
        S = P[:2, :2] + m.R
        return float(r @ np.linalg.solve(S, r))

    def _cross_distance(self, t):
        if len(self.ids) < 2:
            return None
        a, b = self.ids[0], self.ids[1]
        sa, sb = self.tracks[a].state_at(t), self.tracks[b].state_at(t)
        if sa is None or sb is None:
            return None
        dp = sa[0][:2] - sb[0][:2]
        S = sa[1][:2, :2] + sb[1][:2, :2]
        return float(dp @ np.linalg.solve(S, dp))

    def _evidence(self, s, t0, t1):
        """[t0, t1] içindeki paketlerin ortalama öz-NIS'i (H0 altında ≈ 2). Birikimli kanıt."""
        vals = [v for (t, v) in self.state[s].nis_log if t0 <= t <= t1]
        return float(np.mean(vals)) if len(vals) >= 3 else 0.0

    def _set_suspect(self, s, reason="ayrışma"):
        st = self.state[s]
        changed = st.mode != SUSPECT
        if changed:
            self.stats["suspect_events"] += 1
        if changed or reason in ("ayrışma", "zaman"):   # bu kararlar gürültü kararından güçlüdür
            st.reason = reason
        st.mode, st.c, st.recover_start = SUSPECT, self.p.c_min, None
        return changed

    def _count(self, s, now):
        return sum(1 for (t, _) in self.state[s].anomalies if t >= now - self.p.noise_window)

    def _decide_noise(self, now):
        """
        Sürekli öz-anomali kuralı: bir sensörde anomaliler sık tekrarlanıyor, diğer(ler)inde
        hiç yoksa → o sensörün gürültüsü artmış. (Manevra iki sensörü birlikte etkiler.)
        """
        p, changed = self.p, False
        counts = {s: self._count(s, now) for s in self.ids}
        for s in self.ids:
            others_quiet = all(counts[o] == 0 for o in self.ids if o != s)
            st = self.state[s]
            if counts[s] >= p.noise_count and others_quiet:
                changed |= self._set_suspect(s, "gürültü")
                st.quiet_since = None
            elif st.mode == SUSPECT and st.reason == "gürültü":
                if counts[s] == 0:
                    st.quiet_since = st.quiet_since or now
                    if now - st.quiet_since >= p.t_recover:
                        self._release(s, now)
                else:
                    st.quiet_since = None
        return changed

    def _release(self, s, now):
        st = self.state[s]
        if st.mode == SUSPECT:
            st.released_at = now
            if self.p.use_latch:
                st.mode, st.recover_start = RECOVERING, now
            else:
                st.mode, st.c = NORMAL, 1.0

    def _ramp(self, now):
        p = self.p
        for st in self.state.values():
            if st.mode == RECOVERING:
                st.c = p.c_min + (1 - p.c_min) * (1 - np.exp(-(now - st.recover_start) / p.tau))
                if st.c >= 0.95:
                    st.mode, st.c = NORMAL, 1.0

    def _decide_cross(self, now, d):
        """Ayrışma olaylarını yönetir. Döndürür: yeni şüpheli ilan edildi mi."""
        p = self.p
        changed = False
        above = d is not None and d > p.t_cross
        below = d is not None and d < p.t_cross_low
        self.above_since = (self.above_since or now) if above else None
        self.below_since = (self.below_since or now) if below else None

        if not self.episode and above and now - self.above_since >= p.t_persist:
            self.episode, self.onset, self.decided = True, self.above_since, False
            self.stats["episodes"] += 1

        if self.episode and not self.decided and now >= self.onset + p.t_memory:
            self.decided = True
            arb_choice = None
            if self.arbiter_id is not None and self.arb_ok:
                means = {s: self._arb_mean(s, self.onset - p.t_memory, now) for s in self.ids}
                if all(v is not None for v in means.values()):
                    bad = [s for s in self.ids if means[s] > p.t_arb]
                    if len(bad) == 1 and not self._cooling(bad[0], now):
                        arb_choice = bad[0]
            if arb_choice is not None:
                self.stats["arbiter_decisions"] += 1
                changed |= self._set_suspect(arb_choice)
            elif p.use_self:
                window = (self.onset - p.t_memory, now)
                score = {s: self._evidence(s, *window) for s in self.ids}
                cand = [s for s in self.ids if score[s] > p.t_blame]
                ranked = sorted(score.values(), reverse=True)
                clear = len(ranked) < 2 or ranked[0] >= p.t_blame_ratio * ranked[1]
                if cand and clear:
                    changed |= self._set_suspect(max(cand, key=score.get))
                else:
                    self.stats["ambiguous"] += 1     # ayrışma var, suçlu belirsiz
            else:
                for s in self.ids:                   # yalnız çapraz: kimi suçlayacağını bilemez
                    changed |= self._set_suspect(s)

        ended = (self.episode and self.below_since is not None
                 and now - self.below_since >= (p.t_recover if p.use_latch else 0.0))
        if not p.use_latch and self.episode and not above:
            ended = True
        if ended:
            self.episode = False
            for s in self.ids:
                st = self.state[s]
                if st.reason not in ("gürültü", "hakem", "zaman", "referans"):
                    if self._ref_says(s, "tutarlı"):
                        self._release(s, now)
                    elif st.mode == SUSPECT:
                        # (F7j) ayrışma bitti ama sensör mutlak referansla hâlâ tutarsız
                        # (ör. dönüşte A–B farkı küçüldü, bias sürüyor) → şüphe referansa devredilir
                        st.reason, st.quiet_since = "referans", None
        return changed

    def _decide_ref(self, now):
        """(F7j) Gerekçesi 'referans' olan şüpheliler: mutlak referansla t_recover boyunca tutarlı
        kalınca bırakılır."""
        for s in self.ids:
            st = self.state[s]
            if st.mode == SUSPECT and st.reason == "referans":
                if self._ref_says(s, "tutarlı"):
                    st.quiet_since = st.quiet_since or now
                    if now - st.quiet_since >= self.p.t_recover:
                        self._release(s, now)
                else:
                    st.quiet_since = None

    def _decide_self_only(self, sid, now, mean):
        """Ablasyon: yalnız öz-tutarlılık (manevrayı arızadan ayıramaz)."""
        if mean is not None and mean > self.p.t_self:
            return self._set_suspect(sid)
        st = self.state[sid]
        if st.mode == SUSPECT:
            self._release(sid, now)
        return False
