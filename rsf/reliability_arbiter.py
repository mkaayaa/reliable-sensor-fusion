"""
Hız sensörü C (F7b hakem, F7d füzyon + FDE): yer değiştirme karşılaştırması, hakem kararları,
hakem sağlığı, C'nin ana füzyondan dışlanması (çözüm ayrımı testi). ReliabilityFusion bu sınıftan
miras alır.
"""
import numpy as np

from rsf.reliability_params import RECOVERING, SUSPECT


class ArbiterMixin:
    def _r_scale_vel(self, m):
        return self._r_scale(m) if m.kind == "velocity" else 1.0

    def _refresh_aided(self):
        for e in self.aided.values():
            e.refresh()

    def _record_tracks(self, now):
        for s in self.ids:
            st = self.tracks[s].state_at(now)
            if st is not None:
                self.track_log[s].append((now, st[0][:2].copy(), st[1][:2, :2].copy()))

    def _track_at_log(self, s, t):
        """Kayıtlı iz geçmişinde t'den önceki en yakın kayıt (o anda bilinen tahmin)."""
        best = None
        for rec in self.track_log[s]:
            if rec[0] <= t:
                best = rec
            else:
                break
        return best

    def _arbiter_scores(self):
        """
        Her konum izi için hakem tutarsızlığı:
          Δp_s = p_s(t1) − p_s(t0)            iz yer değiştirmesi
          Δp_C = Σ v_C,k · Δt_k                hız sensörünün integrali (ölü hesap)
          D_s  = (Δp_s − Δp_C)ᵀ Σ⁻¹ (Δp_s − Δp_C),  Σ = P_s(t1) + P_s(t0) + R_C·Σ Δt_k²
        t1 = son hız ölçümü anı − gecikme payı, t0 = t1 − W.
        """
        if len(self.c_log) < 3:
            return None
        t1 = self.c_log[-1][0] - self.p.arb_lag
        t0 = t1 - self.p.arb_window
        samples = [(t, z) for (t, z) in self.c_log if t0 < t <= t1]
        if len(samples) < 3 or self.c_log[0][0] > t0:
            return None
        disp, var_c, prev = np.zeros(2), 0.0, t0
        for t, z in samples:
            dt = t - prev
            disp += z * dt
            var_c += dt * dt
            prev = t
        scores = {}
        for s in self.ids:
            rec0 = self._track_at_log(s, t0)
            st1 = self.tracks[s].state_at(t1)
            if rec0 is None or st1 is None:
                return None
            dps = st1[0][:2] - rec0[1]
            Sig = st1[1][:2, :2] + rec0[2] + self.c_R * var_c
            e = dps - disp
            scores[s] = float(e @ np.linalg.solve(Sig, e))
        return scores

    def _arb_mean(self, s, t0, t1):
        vals = [v for (t, v) in self.arb_log[s] if t0 <= t <= t1]
        return float(np.mean(vals)) if len(vals) >= 3 else None

    def _decide_arbiter(self, now, d):
        """
        Hakem kuralları:
          • Hakem sağlığı: tüm konum izleri hakemle tutarsız AMA birbirleriyle tutarlıysa (d küçük)
            → sorun hakemde (ör. tekerlek kayması/ölçek hatası) → hakem devre dışı.
          • Kayma kuralı: bir iz hakemle sürekli tutarsız, diğer(ler)i tutarlı → o sensör şüpheli
            (iki sensörle atanamayan yavaş kaymayı yakalamak için).
        """
        p, changed = self.p, False
        w0 = now - p.arb_rule_window
        means = {s: self._arb_mean(s, w0, now) for s in self.ids}
        if any(v is None for v in means.values()):
            self._release_arbiter_suspects(now)    # hakem karar veremiyor → kararı bırak
            return False
        all_bad = all(v > p.t_arb for v in means.values())
        all_good = all(v < p.t_arb_low for v in means.values())
        any_cooling = any(self._cooling(s, now) for s in self.ids)
        if self.arb_ok and all_bad and not any_cooling and (d is None or d < p.t_cross):
            self.arb_ok = False
            self.arb_quiet_since = None
            self.stats["arbiter_faults"] += 1
        elif not self.arb_ok:
            if all_good:
                self.arb_quiet_since = self.arb_quiet_since or now
                if now - self.arb_quiet_since >= p.t_recover:
                    self.arb_ok = True
            else:
                self.arb_quiet_since = None
        if not self.arb_ok:
            self._release_arbiter_suspects(now)
            return False
        for s in self.ids:
            others_ok = all(means[o] < p.t_arb_low for o in self.ids if o != s)
            st = self.state[s]
            if (means[s] > p.t_arb and others_ok and not self._cooling(s, now)
                    and self._ref_says(s, "tutarsız")):
                changed |= self._set_suspect(s, "hakem")
                st.quiet_since = None
            elif st.mode == SUSPECT and st.reason == "hakem":
                if means[s] < p.t_arb_low and self._ref_says(s, "tutarlı"):
                    st.quiet_since = st.quiet_since or now
                    if now - st.quiet_since >= p.t_recover:
                        self._release(s, now)
                else:
                    st.quiet_since = None
        return changed

    def _ref_nis(self, m):
        """(F7j) Paketin, kendi sensörünü İÇERMEYEN çözüme (diğer konum sensörü + C) göre NIS'i:
        ν = z − p̂_ref(t_meas),  S = P_ref + R  (referansın kendi belirsizliği dahil)."""
        others = [o for o in self.ids if o != m.sensor_id]
        if not others:
            return None
        est = self.aided[others[0]].state_at(m.t_meas)
        if est is None:
            return None
        x, P = est
        nu = m.z - x[:2]
        return float(nu @ np.linalg.solve(P[:2, :2] + m.R, nu))

    def _ref_says(self, s, verdict):
        """(F7j) Mutlak referansın hükmü. Kapı kapalıysa / F7d değilse / veri yetersizse
        hakemin kararına dokunmaz (eski davranış)."""
        if not (self.fuse_vel and self.p.ref_gate):
            return True
        win = self.state[s].ref_nis
        if len(win) < win.maxlen // 2:
            return True
        mean = float(np.mean(win))
        return mean > self.p.t_ref if verdict == "tutarsız" else mean < self.p.t_ref_low

    def _cooling(self, s, now):
        """Sensör yakın zamanda serbest bırakıldı/toparlanıyor: hakem penceresi eski sıçramayı
        hâlâ içeriyor olabilir → hakem bu sensör hakkında güvenilir değil."""
        st, p = self.state[s], self.p
        recent = st.released_at is not None and now - st.released_at < p.arb_window + p.arb_lag
        return recent or st.mode == RECOVERING

    def _release_arbiter_suspects(self, now):
        """Hakem verisi yok / hakem sağlıksız: hakem kararıyla şüpheli olanları t_recover sonra bırak."""
        for s in self.ids:
            st = self.state[s]
            if st.mode == SUSPECT and st.reason == "hakem":
                st.quiet_since = st.quiet_since or now
                if now - st.quiet_since >= self.p.t_recover:
                    self._release(s, now)

    def _receive_arbiter(self, m):
        now = m.t_arrival
        self.c_R = m.R
        self.c_log.append((m.t_meas, m.z.copy()))
        horizon = now - 3 * self.p.arb_window - 5.0
        while self.c_log and self.c_log[0][0] < horizon:
            self.c_log.popleft()
        for s in self.ids:
            while self.track_log[s] and self.track_log[s][0][0] < horizon:
                self.track_log[s].popleft()
            while self.arb_log[s] and self.arb_log[s][0][0] < horizon:
                self.arb_log[s].popleft()
        scores = self._arbiter_scores()
        if scores is not None:
            for s, v in scores.items():
                self.arb_log[s].append((now, v))
        d = self._cross_distance(now)
        was_ok = self.arb_ok
        refresh = self._decide_arbiter(now, d) if scores is not None else False
        self._ramp(now)
        if self.fuse_vel and was_ok and not self.arb_ok:
            refresh = True                     # hakem bozuldu: tampondaki hız ölçümlerini geri al
        if refresh:
            self.main.refresh()
            if self.fuse_vel:
                self.main_noC.refresh()
                if self.p.nested_trust or not self.arb_ok or was_ok != self.arb_ok:
                    self._refresh_aided()
        self.decisions[(m.sensor_id, m.packet_id)] = self.arb_ok
        if self.fuse_vel:
            if self.p.vel_fde and self._vel_fde(m, d):
                self.main.refresh()            # tampondaki C ölçümlerini yeni güvenle yeniden işle
                self._refresh_aided()
            self.main.receive(m)
            for s in self.ids:
                self.aided[s].receive(m)

    def _vel_fde(self, m, d):
        """
        F7d: füzyona giren hız sensörünün arıza tespiti ve dışlanması (FDE).
        "C arızalı" hipotezinin çözüm ayrımı testi (RAIM'deki FDE mantığı), konum alanında:
            Δx = x̂_ana − x̂_C'siz ,  ΔP = P_C'siz − P_ana ,  T = Δxᵀ ΔP⁻¹ Δx   (≈ χ²(2))
        Pencere ortalaması t_vel_fde'yi aşarsa VE A ile B birbiriyle uyumluysa (d < vel_fde_d_max:
        bozuk olan konum sensörlerinden biri değil) C ana füzyondan dışlanır.
        Neden hız alanında değil? C'siz çözümün hız belirsizliği (P_vv) büyük olduğundan %20'lik
        ölçek hatası anlık hız NIS'inde görünmez (denendi: NIS ort. < 4); hata konumda BİRİKİR.
        Neden ana çözüme karşı C-NIS değil? C ana çözümü kendine çeker (kendini doğrulama).
        """
        now = m.t_arrival
        a_, b_ = self.main.state_at(now), self.main_noC.state_at(now)
        if a_ is None or b_ is None:
            return False
        dx = a_[0][:2] - b_[0][:2]                       # çözüm ayrımı (solution separation)
        dP = b_[1][:2, :2] - a_[1][:2, :2]               # ayrımın kovaryansı (iç içe çözümler)
        w, V = np.linalg.eigh(0.5 * (dP + dP.T))
        w = np.maximum(w, 1e-6)
        self.vel_nis.append(float(dx @ (V @ np.diag(1 / w) @ V.T) @ dx))
        if len(self.vel_nis) < self.vel_nis.maxlen:
            return False
        p = self.p
        mean = float(np.mean(self.vel_nis))
        consistent = d is None or d < p.vel_fde_d_max
        if not self.vel_excluded:
            if mean > p.t_vel_fde and consistent:
                self.vel_bad_since = self.vel_bad_since or now
                if now - self.vel_bad_since >= p.t_persist:
                    self.vel_excluded, self.vel_quiet_since = True, None
                    self.stats["vel_exclusions"] += 1
                    return True
            else:
                self.vel_bad_since = None
        else:
            if mean < p.t_vel_fde_low:
                self.vel_quiet_since = self.vel_quiet_since or now
                if now - self.vel_quiet_since >= p.t_recover:
                    self.vel_excluded, self.vel_bad_since = False, None
                    return True
            else:
                self.vel_quiet_since = None
        return False
