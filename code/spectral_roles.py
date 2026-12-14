"""
Helpers for the two spectral-role experiments (screening proxy, admissibility check).

Self-contained apart from the original SAPC modules (SPAC, spectral_constraint,
profiled_kernel, numba_joint_kernel, calibration_config). Nothing in those modules is
modified.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import signal, stats

import calibration_config as C
from calibration_config import get_model_config
import numba_joint_kernel as K
import profiled_kernel as PK
import SPAC as S
import spectral_constraint as SC

TAUS = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)


# ----------------------------------------------------------------------------- data
def segment(tr, i0, i1):
    sl = slice(i0, i1)
    sp, fr = tr.sp_obs[sl].copy(), tr.fuel_obs[sl].copy()
    return replace(
        tr, t=tr.t[sl].copy(), x_lead=tr.x_lead[sl].copy(), v_lead=tr.v_lead[sl].copy(),
        pos_obs=tr.pos_obs[sl].copy(), v_obs=tr.v_obs[sl].copy(), a_obs=tr.a_obs[sl].copy(),
        fuel_obs=fr, mass=tr.mass[sl].copy(), A_f=tr.A_f[sl].copy(), eta=tr.eta[sl].copy(),
        C_d=tr.C_d[sl].copy(), idle=tr.idle[sl].copy(), x0=float(tr.pos_obs[i0]),
        v0=float(tr.v_obs[i0]), sp_obs=sp,
        sp_denom=float(np.sqrt(np.mean(sp * sp)) + 1e-10),
        fuel_denom=float(np.sqrt(np.mean(fr * fr)) + 1e-10))


def vehicle_type(tr):
    return (float(tr.mass[0]), float(tr.A_f[0]), float(tr.C_d[0]), float(tr.idle[0]))


def a_lag_of(tau, dt=1.0 / C.FS):
    return 0.0 if tau == 0 else float(np.exp(-dt / tau))


def sensor_table(prep):
    """
        Fuel-sensor lag/delay per vehicle type, estimated on PRIOR-TRAINING trajectories only.
    """
    groups = {}
    for k in prep["train"]:
        groups.setdefault(vehicle_type(prep["trajs"][k]), []).append(prep["trajs"][k])
    return {vt: SC.global_fuel_dynamics(trs, taus=TAUS) for vt, trs in groups.items()}


def vsp(v, a):
    return v * (1.1 * a + 0.132) + 0.000302 * v ** 3          # kW/t, flat road


def vhf_share(x):
    b, a = signal.butter(2, C.F_MAX, fs=C.FS)
    return float(np.var(x - signal.lfilter(b, a, x)) / (np.var(x) + 1e-30))


# ------------------------------------------------------------- response proxy (Eq. 3.11)
def _coefficients(cf, cfm, ve):
    """
        Equilibrium spacing and local response coefficients (ks, kv, k_delta).
    """
    cf = np.atleast_2d(np.asarray(cf, float))
    m = len(cf)
    se = np.full(m, np.nan)
    ve = max(ve, 1e-8)
    if cfm == "idm":
        s0, T, am, b, vm, delta = cf.T
        r = 1 - (ve / vm) ** delta
        ok = r > 0
        st = s0 + T * ve
        se[ok] = st[ok] / np.sqrt(r[ok])
        ks = 2 * am * st ** 2 / se ** 3
        kv = am * delta * (ve / vm) ** (delta - 1) / vm + 2 * am * st * T / se ** 2
        kd = am * st * ve / (np.sqrt(am * b) * se ** 2)
    elif cfm == "ovm":
        v1, v2, c1, c2, nu = cf.T
        r = (ve - v1) / v2
        ok = np.abs(r) < 1
        se[ok] = (np.arctanh(r[ok]) + c2[ok]) / c1[ok]
        ks, kv, kd = nu * v2 * c1 * (1 - r * r), nu, np.zeros(m)
    elif cfm == "gipps":
        tau, th, am, b, s0, vm = cf.T
        ok = ve < vm
        se[ok] = s0[ok] + ve * (tau[ok] + th[ok])
        rad = ve + b * (0.5 * tau + th)
        ks = b / (tau * rad)
        kv = (1 - (2 * ve - b * tau) / (2 * rad)) / tau
        kd = ve / (tau * rad)
    else:
        raise ValueError(f"response proxy undefined for {cfm} (neutral spacing mode)")
    exists = np.isfinite(se) & (se > 0) & np.isfinite(ks) & np.isfinite(kv) & np.isfinite(kd)
    return se, ks, kv, kd, exists


def _stable(ks, kv, kd, dt):
    m = len(ks)
    A = np.empty((m, 2, 2))
    d = kv + kd
    A[:, 0, 0] = 1 - 0.5 * dt ** 2 * ks
    A[:, 0, 1] = -dt + 0.5 * dt ** 2 * d
    A[:, 1, 0] = dt * ks
    A[:, 1, 1] = 1 - dt * d
    fin = np.isfinite(A).all(axis=(1, 2))
    rho = np.full(m, np.inf)
    rho[fin] = np.max(np.abs(np.linalg.eigvals(A[fin])), axis=1)
    return fin & (rho < 1 - 1e-9)


def _discrete_response(f, dt, ks, kv, kd):
    z = np.exp(2j * np.pi * np.asarray(f) * dt)
    chi, gam, delt = dt * dt * (z + 1) / 2, dt * (z - 1), (z - 1) ** 2
    den = delt + ks[:, None] * chi + (kv + kd)[:, None] * gam
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ks[:, None] * chi + kd[:, None] * gam) / den


class ResponseProxy:
    """
        Simulation-free spacing proxy: equilibrium mismatch (+ n_modes leader-excited
        harmonics of the periodic discrete response). n_modes = 0 gives the
        equilibrium-only (zero-frequency) control.
    """
    def __init__(self, tr, cfm, n_modes):
        self.cfm, self.cfg, self.n_modes = cfm, get_model_config(cfm), int(n_modes)
        self.dt = float(np.median(np.diff(tr.t)))
        self.ve = float(tr.v_lead.mean())
        self.den = tr.sp_denom
        n = len(tr.v_lead) - 1
        f = np.fft.rfftfreq(n, self.dt)
        w = np.full(len(f), 2.0)
        w[0] = 1
        if n % 2 == 0:
            w[-1] = 1
        cu = np.fft.rfft(tr.v_lead[1:]) / n
        cs = np.fft.rfft(tr.sp_obs[1:]) / n
        self.cs0 = cs[0].real
        z = np.exp(2j * np.pi * f[1:] * self.dt)
        T = self.dt / 2 * (z + 1) / (z - 1)
        exc = w[1:] * np.abs(T * cu[1:]) ** 2
        take = np.argsort(exc)[-min(max(self.n_modes, 1), len(exc)):]
        omit = np.ones(len(exc), bool)
        omit[take] = False
        self.f, self.w, self.T = f[1:][take], w[1:][take], T[take]
        self.cu, self.cs = cu[1:][take], cs[1:][take]
        self.fixed = float((w[1:][omit] * np.abs(cs[1:][omit]) ** 2).sum())

    def __call__(self, U):
        cf = self.cfg["cf_lb"] + np.asarray(U) * (self.cfg["cf_ub"] - self.cfg["cf_lb"])
        se, ks, kv, kd, ok = _coefficients(cf, self.cfm, self.ve)
        ok &= _stable(ks, kv, kd, self.dt)
        out = np.full(len(cf), np.inf)
        if self.n_modes == 0:
            out[ok] = np.abs(se[ok] - self.cs0) / self.den
            return out
        ix = np.where(ok)[0]
        if len(ix):
            h = _discrete_response(self.f, self.dt, ks[ix], kv[ix], kd[ix])
            es = self.T[None] * (1 - h) * self.cu[None] - self.cs[None]
            mse = (se[ix] - self.cs0) ** 2 + (self.w[None] * np.abs(es) ** 2).sum(1) + self.fixed
            out[ix] = np.sqrt(np.maximum(mse, 0)) / self.den
        return np.where(np.isfinite(out), out, np.inf)


def screened_dcem(rec, rng, proxy, mode, screen_until=None, lambdas=C.PREF_LAMBDAS,
                  batch=C.DEFAULT_N_CANDIDATES, guided_ratio=C.GUIDED_RATIO, n_elite=10,
                  smooth=0.7, sigma_floor=0.002, sigma_max=C.SIGMA_MAX, rho=C.TCHEBY_RHO,
                  mult=4):
    """
        D-CEM (uniform start). In spacing-weighted subproblems (lambda >= 0.5) draw mult x
        candidates and simulate the best 1/mult by the proxy. Fuel-weighted subproblems and
        the uniform exploration share are never screened. Screening stops once
        rec.n >= screen_until (None = never stops). Returns proxy wall time.
    """
    lambdas = np.asarray(lambdas, float)
    W = np.stack([lambdas, 1 - lambdas], 1)
    Kp, d = len(lambdas), rec.problem.dim
    n_guided = int(round(guided_ratio * batch))
    per = np.full(Kp, n_guided // Kp)
    per[: n_guided - per.sum()] += 1
    proxy_time = 0.0
    rec(rng.random((batch, d)))
    mu, sigma = np.full((Kp, d), 0.5), np.full((Kp, d), 0.3)

    def update(first):
        nonlocal mu, sigma
        v = rec.valid()
        Sc = S.tchebycheff_scores(rec.F[v], W, rho)
        for k in range(Kp):
            E = rec.U[v[np.argpartition(Sc[k], n_elite - 1)[:n_elite]]]
            if first:
                mu[k], sigma[k] = E.mean(0), E.std(0)
            else:
                mu[k] = smooth * E.mean(0) + (1 - smooth) * mu[k]
                sigma[k] = smooth * E.std(0) + (1 - smooth) * sigma[k]
        sigma = np.clip(sigma, sigma_floor, sigma_max)

    update(True)
    import time as _t
    while not rec.done:
        active = mode != "none" and (screen_until is None or rec.n < screen_until)
        parts = []
        for k in range(Kp):
            m_k = mult if (active and lambdas[k] >= 0.5) else 1
            c = np.clip(mu[k] + sigma[k] * rng.standard_normal((m_k * per[k], d)), 0, 1)
            if m_k > 1:
                t0 = _t.perf_counter()
                s = proxy(c)
                proxy_time += _t.perf_counter() - t0
                c = c[np.argsort(s, kind="stable")[: per[k]]]
            parts.append(c)
        parts.append(rng.random((batch - n_guided, d)))
        rec(np.vstack(parts))
        update(False)
    return proxy_time


# ------------------------------------------------------------------ admissibility rules
ADM_ARMS = ("none", "band2", "adm_fullband", "adm_multiband")


def make_rule(arm, cal, fc):
    """
        Return (penalty for D-CEM or None, feasibility(F, aux) -> bool mask).
    """
    p2 = SC.observed_band_powers(cal, fc)
    p3 = SC.observed_band_powers3(cal, fc)
    pmb = SC.observed_multiband_powers(cal)
    
    if arm in ("none", "none_rawfuel"):
        return None, lambda F, aux: np.ones(len(F), bool)
    if arm == "band2":
        return (SC.make_consistency_penalty(p2, 0.25),
                lambda F, aux: SC.feasibility(F, aux, p2, 0.25)[0])
    if arm == "adm_fullband":
        return (SC.make_admissibility_penalty(p3, 0.25),
                lambda F, aux: SC.feasibility_admissible(F, aux, p3, 0.25)[0])
    if arm == "adm_multiband":
        return (SC.make_admissibility_penalty_mb(p3, pmb, 0.25, np.log(4.0), 0.005),
                lambda F, aux: SC.feasibility_admissible_mb(F, aux, p3, pmb, 0.25,
                                                            np.log(4.0), 0.005)[0])
    raise ValueError(arm)


def deliver(F, ok, eps=0.10):
    """
        Lowest fuel among feasible points with spacing <= (1+eps) x best feasible spacing.
    """
    idx = np.where(ok)[0]
    if len(idx) == 0:
        idx = np.arange(len(F))
    sb = idx[np.argmin(F[idx, 0])]
    cand = idx[F[idx, 0] <= (1 + eps) * F[sb, 0]]
    return int(cand[np.argmin(F[cand, 1])])


def score_holdout(test, cfm, cf, alpha, al, dl):
    """
        Hold-out metrics with alpha fixed from calibration.
    """
    pt = SC.ProfiledProblemV4(test, cfm, 0.1, al, dl)
    Ft, _ = pt.evaluate_cf(cf, alpha)
    beta = np.r_[cf, alpha]
    pm = K.post_metrics(test, beta, cfm)
    xs, vs, acc, fs = PK.simulate_states(test, beta, cfm)
    m = np.isfinite(vs)
    m[0] = False
    vo = vsp(test.v_obs[1:], test.a_obs[1:])

    return {"test_spacing_nrmse": Ft[0, 0], "test_fuel_nrmse_aligned": Ft[0, 1],
            "test_fuel_nrmse_raw": pm["nrmse_fr"], "test_fuel_mape_raw": pm["mape_fr"],
            "test_chatter": bool(vhf_share(acc[m]) > 0.2),
            "test_acc_w1": stats.wasserstein_distance(test.a_obs[1:], acc[m]),
            "test_vsp_w1": stats.wasserstein_distance(vo, vsp(vs[m], acc[m]))}
