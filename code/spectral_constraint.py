"""
1. Fuel-measurement dynamics (estimated ONCE per trajectory from OBSERVED kinematics):
       measured F(t + d) ~ LPF_tau[ VT-CPFM-1(v(t), a(t)) ]
   first-order lag tau and pure delay d are chosen on a grid by the exact
   alpha least squares on observed kinematics. They are a sensor model, fixed
   before calibration, and shared by every method. Because the lag filter is
   linear, alpha is still profiled exactly (filter the feature rows).

2. Spectral consistency of the simulated kinematics, computed INSIDE the
   simulation loop at negligible cost: band powers of simulated acceleration in
   LF = (0, f_c] and HF = (f_c, F_MAX] (2nd-order Butterworth sections), against
   the same statistics of the observed acceleration.
       D_spec = |log(P_LF,sim / P_LF,obs)| + |log(P_HF,sim / P_HF,obs)|
   Constraint used during search AND selection:
       D_spec(beta) <= D_spec(spacing-best point found so far) + delta
   i.e. the calibration may trade spacing for fuel only through trajectories
   that are no more spectrally distorted than the pure CF fit.

With a_lag = 0, delay = 0 the kernel reproduces profiled_kernel exactly.

"""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy import signal

import calibration_config as C
from calibration_config import ACC_MIN, ACC_MAX, COLLISION_SPACING_PENALTY
from calibration_config import get_model_config
from numba_joint_kernel import _cf_acc
from profiled_kernel import _box_qp3, _power, FUEL_LB, FUEL_UB


@njit(cache=True, nogil=True, inline="always")
def _acc_row(G, bv, yy, p0, p1, p2, y, flb, fub):
    c0 = p0 * (fub[0] - flb[0])
    c1 = p1 * (fub[1] - flb[1])
    c2 = p2 * (fub[2] - flb[2])
    r = y - (p0 * flb[0] + p1 * flb[1] + p2 * flb[2])
    G[0, 0] += c0 * c0
    G[0, 1] += c0 * c1
    G[0, 2] += c0 * c2
    G[1, 1] += c1 * c1
    G[1, 2] += c1 * c2
    G[2, 2] += c2 * c2
    bv[0] += c0 * r
    bv[1] += c1 * r
    bv[2] += c2 * r
    return yy + r * r


@njit(cache=True, nogil=True, inline="always")
def _biquad(x, b, a, z):
    y = b[0] * x + z[0]
    z[0] = b[1] * x - a[1] * y + z[1]
    z[1] = b[2] * x - a[2] * y
    return y


@njit(cache=True, nogil=True)
def _profile_one_v3(model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
                    x0, v0, sp_denom, fr_denom, cf, flb, fub, a_lag, dly,
                    bl, al, bh, ah):
    n = t.shape[0]
    G = np.zeros((3, 3))
    bv = np.zeros(3)
    yy = 0.0
    const_sse = 0.0
    sse_sp = 0.0
    x = x0
    v = v0
    f0 = 0.0
    f1 = 0.0
    f2 = 0.0
    init = False
    q0 = 1000.0
    q1 = 0.0
    q2 = 0.0
    zl = np.zeros(2)
    zh = np.zeros(2)
    sL = 0.0
    sLL = 0.0
    sH = 0.0
    sHH = 0.0
    na = 0
    collision_index = -1

    for i in range(1, n):
        dt = t[i] - t[i - 1]
        dX = xl[i - 1] - x
        dV = vl[i - 1] - v
        if dX <= 0.0:
            collision_index = i
            break
        a = _cf_acc(model_code, v, dX, dV, cf)
        if np.isnan(a) or np.isinf(a):
            a = 0.0
        if a < ACC_MIN:
            a = ACC_MIN
        elif a > ACC_MAX:
            a = ACC_MAX
        if v <= 0.0 and a < 0.0:
            a = 0.0
        vn = v + a * dt
        if vn < 0.0:
            vn = 0.0
        xn = x + (v + vn) * dt / 2.0

        P = _power(vn * 3.6, a, mass[i], Af[i], eta[i], Cd[i])
        if P >= 0.0:
            q0, q1, q2 = 1000.0, 1000.0 * P, 1000.0 * P * P
        else:
            q0, q1, q2 = 1000.0, 0.0, 0.0
        if not init:
            f0, f1, f2 = q0, q1, q2
            init = True
        else:
            f0 = a_lag * f0 + (1.0 - a_lag) * q0
            f1 = a_lag * f1 + (1.0 - a_lag) * q1
            f2 = a_lag * f2 + (1.0 - a_lag) * q2
        j = i + dly
        if j < n:
            yy = _acc_row(G, bv, yy, f0, f1, f2, fr_obs[j], flb, fub)

        ylo = _biquad(a, bl, al, zl)
        yhi = _biquad(a, bh, ah, zh) - ylo
        sL += ylo
        sLL += ylo * ylo
        sH += yhi
        sHH += yhi * yhi
        na += 1

        e_sp = (xl[i] - xn) - sp_obs[i]
        sse_sp += e_sp * e_sp
        x, v = xn, vn

    if collision_index >= 0:
        for i in range(collision_index, n):
            e_sp = COLLISION_SPACING_PENALTY - sp_obs[i]
            sse_sp += e_sp * e_sp
            j = i + dly
            if init:
                f0 = a_lag * f0 + (1.0 - a_lag) * q0
                f1 = a_lag * f1 + (1.0 - a_lag) * q1
                f2 = a_lag * f2 + (1.0 - a_lag) * q2
                if j < n:
                    yy = _acc_row(G, bv, yy, f0, f1, f2, fr_obs[j], flb, fub)
            elif j < n:
                d = fr_obs[0] - fr_obs[j]
                const_sse += d * d

    u, sse_fr = _box_qp3(G, bv, yy)
    sse_fr += const_sse
    alpha = np.empty(3)
    for k in range(3):
        alpha[k] = flb[k] + u[k] * (fub[k] - flb[k])
    nrmse_sp = np.sqrt(sse_sp / n) / sp_denom
    nrmse_fr = np.sqrt(sse_fr / (n - dly)) / fr_denom
    if na > 1:
        pLF = sLL / na - (sL / na) ** 2
        pHF = sHH / na - (sH / na) ** 2
    else:
        pLF = np.nan
        pHF = np.nan
    return nrmse_sp, nrmse_fr, alpha, pLF, pHF


@njit(cache=True, nogil=True, parallel=True)
def profile_batch_v3_numba(model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
                           x0, v0, sp_denom, fr_denom, cands, flb, fub, a_lag, dly,
                           bl, al, bh, ah):
    m = cands.shape[0]
    out = np.empty((m, 2))
    aux = np.empty((m, 5))
    for k in prange(m):
        s, f, alpha, pl, ph = _profile_one_v3(
            model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
            x0, v0, sp_denom, fr_denom, cands[k], flb, fub, a_lag, dly, bl, al, bh, ah)
        if np.isnan(s) or np.isnan(f) or np.isinf(s) or np.isinf(f):
            out[k, 0] = 1e6
            out[k, 1] = 1e6
        else:
            out[k, 0] = s
            out[k, 1] = f
        aux[k, 0] = alpha[0]
        aux[k, 1] = alpha[1]
        aux[k, 2] = alpha[2]
        aux[k, 3] = pl
        aux[k, 4] = ph
    return out, aux


# -----------------------------------------------------------------------------
# Python side
# -----------------------------------------------------------------------------
MB_EDGES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)     # Hz -> 7 bands, top band up to Nyquist


def multiband_filters(edges):
    """
        2nd-order Butterworth low-pass sections at each edge (empty if edges is None).
    """
    if not edges:
        return np.zeros((0, 3)), np.zeros((0, 3))
    B, A = zip(*[signal.butter(2, e, btype="low", fs=C.FS) for e in edges])
    return np.ascontiguousarray(np.array(B)), np.ascontiguousarray(np.array(A))


def multiband_split(x, edges=MB_EDGES):
    """
        Same band decomposition as the kernel, for an arbitrary signal.
    """
    B, A = multiband_filters(edges)
    ys = [signal.lfilter(B[e], A[e], x) for e in range(len(edges))]
    bands, prev = [], 0.0
    for y in ys:
        bands.append(y - prev)
        prev = y
    bands.append(x - prev)
    return np.array([np.var(b) for b in bands])


def band_filters(fc):
    bl, al = signal.butter(2, fc, btype="low", fs=C.FS)
    bh, ah = signal.butter(2, C.F_MAX, btype="low", fs=C.FS)
    return bl, al, bh, ah


def observed_band_powers(traj, fc):
    bl, al, bh, ah = band_filters(fc)
    a = traj.a_obs[1:]
    lo = signal.lfilter(bl, al, a)
    hi = signal.lfilter(bh, ah, a) - lo
    return float(np.var(lo)), float(np.var(hi))


def _obs_features(traj):
    P = _power_np(traj.v_obs * 3.6, traj.a_obs, traj.mass, traj.A_f, traj.eta, traj.C_d)
    Pp = np.where(P >= 0, P, 0.0)
    return 1000.0 * np.c_[np.ones_like(P), Pp, Pp * Pp][1:]          # rows i = 1..n-1


def _power_np(v_kmh, a, mass, Af, eta, Cd):
    R = (C.RHO * Cd * C.C_H * Af * v_kmh * v_kmh / 25.92
         + C.GRAVITY * mass * (C.C_R * (C.ROLL_C1 * v_kmh + C.ROLL_C2) / 1000.0))
    return ((R + C.MASS_FACTOR * mass * a) / (3600.0 * eta)) * v_kmh


def _lag_filter(Phi, a_lag):
    if a_lag == 0.0:
        return Phi
    return signal.lfilter([1 - a_lag], [1, -a_lag], Phi, axis=0, zi=a_lag * Phi[:1])[0]


def _fit_rows(Phi, y):
    c = Phi * (FUEL_UB - FUEL_LB)[None]
    r = y - Phi @ FUEL_LB
    G = c.T @ c
    bv = c.T @ r
    u, sse = _box_qp3(np.ascontiguousarray(G), np.ascontiguousarray(bv), float(r @ r))
    return FUEL_LB + u * (FUEL_UB - FUEL_LB), sse


def estimate_fuel_dynamics(traj, taus=(0, 0.5, 1, 1.5, 2, 2.5, 3, 4), delays_s=np.arange(0, 3.01, 0.25)):
    """
        Grid search of (tau, delay) on OBSERVED kinematics with exact alpha LS.
    """
    n = len(traj.t)
    dt = float(np.median(np.diff(traj.t)))
    Phi = _obs_features(traj)
    raw = None
    best = (np.inf, 0.0, 0, 0.0)
    for tau in taus:
        a_lag = 0.0 if tau == 0 else float(np.exp(-dt / tau))
        Pf = _lag_filter(Phi, a_lag)
        for ds in delays_s:
            d = int(round(ds / dt))
            _, sse = _fit_rows(Pf[: n - 1 - d], traj.fuel_obs[1 + d: n])
            v = np.sqrt(sse / (n - d)) / traj.fuel_denom
            if tau == 0 and d == 0:
                raw = v
            if v < best[0]:
                best = (v, float(tau), d, a_lag)
    return {"floor_aligned": best[0], "tau": best[1], "delay_samples": best[2],
            "a_lag": best[3], "floor_raw": raw}


class ProfiledProblemV3:
    """
        CF-only search; alpha profiled under the chosen fuel-measurement model;
        aux = [alpha0, alpha1, alpha2, P_LF(sim acc), P_HF(sim acc)].
    """
    kind = "profiled_v3"

    def __init__(self, traj, cfm, fc, a_lag=0.0, delay=0):
        self.traj, self.cfm, self.cfg = traj, cfm, get_model_config(cfm)
        self.dim, self.aux_dim = self.cfg["cf_dim"], 5
        self.a_lag, self.delay = float(a_lag), int(delay)
        self.filters = tuple(np.ascontiguousarray(f, dtype=np.float64) for f in band_filters(fc))

    def evaluate(self, U):
        cf = self.cfg["cf_lb"] + np.asarray(U) * (self.cfg["cf_ub"] - self.cfg["cf_lb"])
        return self.evaluate_cf(cf)

    def evaluate_cf(self, cf):
        tr = self.traj
        return profile_batch_v3_numba(
            self.cfg["code"], tr.t, tr.x_lead, tr.v_lead, tr.sp_obs, tr.fuel_obs,
            tr.mass, tr.A_f, tr.eta, tr.C_d, tr.x0, tr.v0, tr.sp_denom, tr.fuel_denom,
            np.ascontiguousarray(np.atleast_2d(cf), dtype=np.float64), FUEL_LB, FUEL_UB,
            self.a_lag, self.delay, *self.filters)

    def to_beta(self, U, aux):
        cf = self.cfg["cf_lb"] + U * (self.cfg["cf_ub"] - self.cfg["cf_lb"])
        return np.hstack([cf, aux[:, :3]])


def spectral_distortion(aux, p_obs):
    pl = np.maximum(aux[:, 3], 1e-30)
    ph = np.maximum(aux[:, 4], 1e-30)
    return np.abs(np.log(pl / p_obs[0])) + np.abs(np.log(ph / p_obs[1]))


def make_spectral_penalty(p_obs, delta):
    """
        Additive penalty for D-CEM elite selection (feasible -> 0).
    """
    def penalty(rec, v):
        D = spectral_distortion(rec.aux[v], p_obs)
        limit = D[np.argmin(rec.F[v, 0])] + delta
        return np.where(D <= limit, 0.0, 1e3 + (D - limit))
    return penalty


# =============================================================================
# v4: v3 + speed cross-correlation lag (phase), computed inside the loop
# =============================================================================
@njit(cache=True, nogil=True)
def _profile_one_v4(model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
                    x0, v0, sp_denom, fr_denom, cf, flb, fub, a_lag, dly,
                    bl, al, bh, ah, vo_c, lags, afix, sig_mode, MBb, MBa):
    n = t.shape[0]
    nl = lags.shape[0]
    nE = MBb.shape[0]
    nB = nE + 1 if nE > 0 else 0
    zm = np.zeros((max(nE, 1), 2))
    ym = np.zeros(max(nE, 1))
    msum = np.zeros(max(nB, 1))
    msq = np.zeros(max(nB, 1))
    xc = np.zeros(nl)
    so = np.zeros(nl)
    sv = 0.0
    G = np.zeros((3, 3))
    bv = np.zeros(3)
    yy = 0.0
    const_sse = 0.0
    sse_sp = 0.0
    x = x0
    v = v0
    f0 = 0.0
    f1 = 0.0
    f2 = 0.0
    init = False
    q0 = 1000.0
    q1 = 0.0
    q2 = 0.0
    zl = np.zeros(2)
    zh = np.zeros(2)
    sL = 0.0
    sLL = 0.0
    sH = 0.0
    sHH = 0.0
    sV = 0.0
    sVV = 0.0
    na = 0
    collision_index = -1
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        dX = xl[i - 1] - x
        dV = vl[i - 1] - v
        if dX <= 0.0:
            collision_index = i
            break
        a = _cf_acc(model_code, v, dX, dV, cf)
        if np.isnan(a) or np.isinf(a):
            a = 0.0
        if a < ACC_MIN:
            a = ACC_MIN
        elif a > ACC_MAX:
            a = ACC_MAX
        if v <= 0.0 and a < 0.0:
            a = 0.0
        vn = v + a * dt
        if vn < 0.0:
            vn = 0.0
        xn = x + (v + vn) * dt / 2.0
        P = _power(vn * 3.6, a, mass[i], Af[i], eta[i], Cd[i])
        if P >= 0.0:
            q0, q1, q2 = 1000.0, 1000.0 * P, 1000.0 * P * P
        else:
            q0, q1, q2 = 1000.0, 0.0, 0.0
        if not init:
            f0, f1, f2 = q0, q1, q2
            init = True
        else:
            f0 = a_lag * f0 + (1.0 - a_lag) * q0
            f1 = a_lag * f1 + (1.0 - a_lag) * q1
            f2 = a_lag * f2 + (1.0 - a_lag) * q2
        j = i + dly
        if j < n:
            yy = _acc_row(G, bv, yy, f0, f1, f2, fr_obs[j], flb, fub)
        sig = vn if sig_mode == 1 else a
        ylo = _biquad(sig, bl, al, zl)
        yfull = _biquad(sig, bh, ah, zh)
        yhi = yfull - ylo
        yvh = sig - yfull
        sL += ylo
        sLL += ylo * ylo
        sH += yhi
        sHH += yhi * yhi
        sV += yvh
        sVV += yvh * yvh
        if nE > 0:
            for e in range(nE):
                ym[e] = _biquad(sig, MBb[e], MBa[e], zm[e])
            prev = 0.0
            for e in range(nE):
                bb = ym[e] - prev
                msum[e] += bb
                msq[e] += bb * bb
                prev = ym[e]
            bb = sig - prev
            msum[nE] += bb
            msq[nE] += bb * bb
        na += 1
        sv += vn
        for k in range(nl):
            jj = i - lags[k]
            if jj >= 0 and jj < n:
                xc[k] += vn * vo_c[jj]
                so[k] += vo_c[jj]
        e_sp = (xl[i] - xn) - sp_obs[i]
        sse_sp += e_sp * e_sp
        x, v = xn, vn
    if collision_index >= 0:
        for i in range(collision_index, n):
            e_sp = COLLISION_SPACING_PENALTY - sp_obs[i]
            sse_sp += e_sp * e_sp
            j = i + dly
            if init:
                f0 = a_lag * f0 + (1.0 - a_lag) * q0
                f1 = a_lag * f1 + (1.0 - a_lag) * q1
                f2 = a_lag * f2 + (1.0 - a_lag) * q2
                if j < n:
                    yy = _acc_row(G, bv, yy, f0, f1, f2, fr_obs[j], flb, fub)
            elif j < n:
                d = fr_obs[0] - fr_obs[j]
                const_sse += d * d
    if afix[0] >= 0.0:
        # full-parameter mode: fuel error at the GIVEN alpha (same quadratic form)
        G[1, 0] = G[0, 1]
        G[2, 0] = G[0, 2]
        G[2, 1] = G[1, 2]
        u = np.empty(3)
        for k in range(3):
            u[k] = (afix[k] - flb[k]) / (fub[k] - flb[k])
        sse_fr = yy - 2.0 * (bv[0] * u[0] + bv[1] * u[1] + bv[2] * u[2])
        for k in range(3):
            for l in range(3):
                sse_fr += u[k] * G[k, l] * u[l]
        if sse_fr < 0.0:
            sse_fr = 0.0
    else:
        u, sse_fr = _box_qp3(G, bv, yy)
    sse_fr += const_sse
    out_aux = np.empty(7 + nB)
    for k in range(3):
        out_aux[k] = flb[k] + u[k] * (fub[k] - flb[k])
    if na > 1:
        out_aux[3] = sLL / na - (sL / na) ** 2
        out_aux[4] = sHH / na - (sH / na) ** 2
        out_aux[6] = sVV / na - (sV / na) ** 2
        for b in range(nB):
            out_aux[7 + b] = msq[b] / na - (msum[b] / na) ** 2
    else:
        out_aux[3] = np.nan
        out_aux[4] = np.nan
        out_aux[6] = np.nan
        for b in range(nB):
            out_aux[7 + b] = np.nan
    # lag of simulated speed behind observed speed (s), parabolic refinement
    if na > 0:
        ms = sv / na
        for k in range(nl):
            xc[k] -= ms * so[k]          # de-mean the simulated speed
    kb = 0
    for k in range(1, nl):
        if xc[k] > xc[kb]:
            kb = k
    lag = float(lags[kb])
    if kb > 0 and kb < nl - 1:
        den = xc[kb - 1] - 2.0 * xc[kb] + xc[kb + 1]
        if den < 0.0:
            lag += 0.5 * (xc[kb - 1] - xc[kb + 1]) / den * (lags[kb + 1] - lags[kb])
    out_aux[5] = lag / 30.0
    return np.sqrt(sse_sp / n) / sp_denom, np.sqrt(sse_fr / (n - dly)) / fr_denom, out_aux


@njit(cache=True, nogil=True, parallel=True)
def profile_batch_v4_numba(model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
                           x0, v0, sp_denom, fr_denom, cands, flb, fub, a_lag, dly,
                           bl, al, bh, ah, vo_c, lags, AF, sig_mode, MBb, MBa):
    m = cands.shape[0]
    out = np.empty((m, 2))
    nB = MBb.shape[0] + 1 if MBb.shape[0] > 0 else 0
    aux = np.empty((m, 7 + nB))
    for k in prange(m):
        s, f, ax = _profile_one_v4(model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta,
                                   Cd, x0, v0, sp_denom, fr_denom, cands[k], flb, fub,
                                   a_lag, dly, bl, al, bh, ah, vo_c, lags, AF[k], sig_mode,
                                   MBb, MBa)
        if np.isnan(s) or np.isnan(f) or np.isinf(s) or np.isinf(f):
            out[k, 0] = 1e6
            out[k, 1] = 1e6
        else:
            out[k, 0] = s
            out[k, 1] = f
        for j in range(7 + nB):
            aux[k, j] = ax[j]
    return out, aux


class ProfiledProblemV4(ProfiledProblemV3):
    """
        aux = [alpha(3), P_LF, P_HF, speed lag (s), P_VHF (> F_MAX, simulated acceleration)].
    """
    kind = "profiled_v4"

    def __init__(self, traj, cfm, fc, a_lag=0.0, delay=0, max_lag_s=2.5, step=5,
                 signal="acc", band_edges=None):
        super().__init__(traj, cfm, fc, a_lag, delay)
        self.sig_mode = 1 if signal == "speed" else 0
        self.MBb, self.MBa = multiband_filters(band_edges)
        assert abs(C.FS - 30.0) < 1e-9
        self.aux_dim = 7 + (len(band_edges) + 1 if band_edges else 0)
        L = int(round(max_lag_s * C.FS))
        self.lags = np.arange(-L, L + 1, step).astype(np.int64)
        self.vo_c = np.ascontiguousarray(traj.v_obs - traj.v_obs.mean())

    def evaluate_cf(self, cf, alpha=None):
        tr = self.traj
        cf = np.ascontiguousarray(np.atleast_2d(cf), dtype=np.float64)
        AF = (-np.ones((len(cf), 3)) if alpha is None
              else np.ascontiguousarray(np.atleast_2d(alpha), dtype=np.float64))
        return profile_batch_v4_numba(
            self.cfg["code"], tr.t, tr.x_lead, tr.v_lead, tr.sp_obs, tr.fuel_obs,
            tr.mass, tr.A_f, tr.eta, tr.C_d, tr.x0, tr.v0, tr.sp_denom, tr.fuel_denom,
            cf, FUEL_LB, FUEL_UB, self.a_lag, self.delay, *self.filters, self.vo_c,
            self.lags, AF, self.sig_mode, self.MBb, self.MBa)


class FullProblemV4(ProfiledProblemV4):
    """
        Search over normalised [CF, alpha] (paper-style Joint) under the same fuel
        sensor model; alpha is taken from the candidate, not profiled.
    """
    kind = "full_v4"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dim = self.cfg["param_dim"]

    def evaluate(self, U):
        beta = self.cfg["lb"] + np.asarray(U) * (self.cfg["ub"] - self.cfg["lb"])
        c = self.cfg["cf_dim"]
        return self.evaluate_cf(beta[:, :c], beta[:, c:])

    def to_beta(self, U, aux):
        return self.cfg["lb"] + U * (self.cfg["ub"] - self.cfg["lb"])


def feasibility(F, aux, p_obs, delta, lag_tol=None):
    """
        Magnitude (and optionally phase) consistency relative to the spacing-best point.
    """
    D = spectral_distortion(aux, p_obs)
    sb = int(np.argmin(F[:, 0]))
    ok = D <= D[sb] + delta
    viol = np.maximum(D - (D[sb] + delta), 0.0)
    if lag_tol is not None:
        lim = abs(aux[sb, 5]) + lag_tol
        ok &= np.abs(aux[:, 5]) <= lim
        viol = viol + np.maximum(np.abs(aux[:, 5]) - lim, 0.0)
    return ok, viol


def make_consistency_penalty(p_obs, delta, lag_tol=None):
    def penalty(rec, v):
        ok, viol = feasibility(rec.F[v], rec.aux[v], p_obs, delta, lag_tol)
        return np.where(ok, 0.0, 1e3 + viol)
    return penalty


def global_fuel_dynamics(trajs, taus=(0, 0.5, 1, 1.5, 2, 2.5, 3, 4), delays_s=np.arange(0, 3.01, 0.25)):
    """
        One (tau, delay) for the whole fleet, chosen on CALIBRATION trajectories by the
        mean aligned floor (observed kinematics, exact alpha per trajectory).
    """
    grid = [(tau, ds) for tau in taus for ds in delays_s]
    acc = np.zeros(len(grid))
    for tr in trajs:
        n = len(tr.t)
        dt = float(np.median(np.diff(tr.t)))
        Phi = _obs_features(tr)
        for g, (tau, ds) in enumerate(grid):
            a_lag = 0.0 if tau == 0 else float(np.exp(-dt / tau))
            d = int(round(ds / dt))
            Pf = _lag_filter(Phi, a_lag)
            _, sse = _fit_rows(Pf[: n - 1 - d], tr.fuel_obs[1 + d: n])
            acc[g] += np.sqrt(sse / (n - d)) / tr.fuel_denom
    g = int(np.argmin(acc))
    tau, ds = grid[g]
    return {"tau": float(tau), "delay_s": float(ds), "mean_floor": acc[g] / len(trajs),
            "mean_floor_raw": acc[grid.index((0, 0.0))] / len(trajs)}



# =============================================================================
# full-band consistency (adds an excess penalty above F_MAX, e.g. numerical chattering)
# =============================================================================
def observed_band_powers3(traj, fc, which="acc"):
    bl, al, bh, ah = band_filters(fc)
    a = traj.v_obs[1:] if which == "speed" else traj.a_obs[1:]
    lo = signal.lfilter(bl, al, a)
    full = signal.lfilter(bh, ah, a)
    return float(np.var(lo)), float(np.var(full - lo)), float(np.var(a - full))


def spectral_distortion_full(aux, p_obs3):
    """
        Two-sided log-ratio in LF and HF + one-sided EXCESS above F_MAX.
    """
    D = spectral_distortion(aux, p_obs3[:2])
    pv = np.maximum(aux[:, 6], 1e-30)
    return D + np.maximum(np.log(pv / max(p_obs3[2], 1e-12)), 0.0)


def make_consistency_penalty_full(p_obs3, delta):
    def penalty(rec, v):
        D = spectral_distortion_full(rec.aux[v], p_obs3)
        lim = D[np.argmin(rec.F[v, 0])] + delta
        return np.where(D <= lim, 0.0, 1e3 + (D - lim))
    return penalty


def feasibility_admissible(F, aux, p_obs3, delta, vhf_cap=np.log(4.0)):
    """
        Absolute admissibility (simulated acceleration power above F_MAX at most
        exp(vhf_cap) x observed) + relative LF/HF consistency w.r.t. the spacing-best
        ADMISSIBLE point. Returns (ok, violation).
    """
    D2 = spectral_distortion(aux, p_obs3[:2])
    ex = np.maximum(np.log(np.maximum(aux[:, 6], 1e-30) / max(p_obs3[2], 1e-12)), 0.0)
    adm = ex <= vhf_cap
    if adm.any():
        idx = np.where(adm)[0]
        sb = idx[np.argmin(F[idx, 0])]
        lim = D2[sb] + delta
        ok = adm & (D2 <= lim)
        viol = np.maximum(ex - vhf_cap, 0.0) + np.maximum(D2 - lim, 0.0)
    else:
        ok = ex <= ex.min() + 1e-12
        viol = ex - ex.min()
    return ok, viol


def make_admissibility_penalty(p_obs3, delta, vhf_cap=np.log(4.0)):
    def penalty(rec, v):
        ok, viol = feasibility_admissible(rec.F[v], rec.aux[v], p_obs3, delta, vhf_cap)
        return np.where(ok, 0.0, 1e3 + viol)
    return penalty



# =============================================================================
# wide-band multi-band admissibility (acceleration, octave bands 0.25 Hz - Nyquist)
# =============================================================================
def observed_multiband_powers(traj, edges=MB_EDGES):
    return multiband_split(traj.a_obs[1:], edges)


def multiband_excess(aux, p_mb, det_from=1, floor_frac=0.0):
    """
        Max over detection bands (default: all bands above the first edge, i.e. >0.25 Hz)
        of the one-sided log power excess of simulation over observation. The reference
        power of each band is floored at floor_frac x total observed power, so bands where
        the data only contain reconstruction/smoothing residue do not raise false alarms.
    """
    P = np.maximum(aux[:, 7:7 + len(p_mb)], 1e-30)
    ref = np.maximum(p_mb, max(floor_frac * float(np.sum(p_mb)), 1e-12))
    ex = np.log(P[:, det_from:] / ref[det_from:][None])
    return np.maximum(ex, 0.0).max(1), np.argmax(ex, 1) + det_from


def feasibility_admissible_mb(F, aux, p_obs3, p_mb, delta, cap=np.log(4.0), floor_frac=0.0):
    """
        Every octave band above 0.25 Hz: simulated power <= cap x observed; plus the
        relative LF/HF consistency w.r.t. the spacing-best admissible point.
    """
    D2 = spectral_distortion(aux, p_obs3[:2])
    ex, _ = multiband_excess(aux, p_mb, floor_frac=floor_frac)
    adm = ex <= cap
    if adm.any():
        idx = np.where(adm)[0]
        sb = idx[np.argmin(F[idx, 0])]
        lim = D2[sb] + delta
        ok = adm & (D2 <= lim)
        viol = np.maximum(ex - cap, 0.0) + np.maximum(D2 - lim, 0.0)
    else:
        ok = ex <= ex.min() + 1e-12
        viol = ex - ex.min()
    return ok, viol


def make_admissibility_penalty_mb(p_obs3, p_mb, delta, cap=np.log(4.0), floor_frac=0.0):
    def penalty(rec, v):
        ok, viol = feasibility_admissible_mb(rec.F[v], rec.aux[v], p_obs3, p_mb, delta, cap,
                                             floor_frac)
        return np.where(ok, 0.0, 1e3 + viol)
    return penalty
