"""
Profiled CF + VT-CPFM-1 evaluator (variable projection over alpha0..alpha2).

Why this exists
---------------
In `numba_joint_kernel._vtcpfm1` the simulated fuel rate is

    F_i = 1000 * (a0 + a1 * P_i + a2 * P_i**2)   if P_i >= 0
    F_i = 1000 * a0                              otherwise,

where P_i depends only on the CF parameters (through the simulated v, a).
With the bounds in `calibration_config.FUEL_CONFIG` (all lower bounds > 0)
the `fc < 0` clip is never active, so for a FIXED CF candidate the fuel NRMSE
is a convex quadratic in (a0, a1, a2) and its box-constrained minimum can be
found exactly. Spacing NRMSE does not depend on alpha at all. Therefore every
Pareto-optimal (cf, alpha) pair must use the alpha that minimises fuel NRMSE
for its cf; searching alpha by sampling is wasted effort.

This kernel reproduces the simulation loop of `_evaluate_one` line by line
(same CF dispatch, clipping, ballistic update, collision penalty and NRMSE
denominators), accumulates the 3x3 normal equations while simulating, and
solves the 3-variable box QP by enumerating its 27 active sets. One call =
one closed-loop simulation, i.e. the same cost unit as the shared kernel.
`run_self_test()` checks the result against the shared kernel.
"""
from __future__ import annotations
import numpy as np
from numba import njit, prange

from calibration_config import (
    ACC_MIN, ACC_MAX, COLLISION_SPACING_PENALTY,
    RHO, C_H, C_R, ROLL_C1, ROLL_C2, GRAVITY, MASS_FACTOR,
    FUEL_CONFIG, get_model_config,
    )
from numba_joint_kernel import _cf_acc, TrajectoryArrays

FUEL_LB = FUEL_CONFIG["lb"].astype(np.float64)
FUEL_UB = FUEL_CONFIG["ub"].astype(np.float64)


@njit(cache=True, nogil=True, inline="always")
def _power(v_kmh, a, mass, Af, eta, Cd):
    # Identical expression to numba_joint_kernel._vtcpfm1
    R = (
        RHO * Cd * C_H * Af * v_kmh * v_kmh / 25.92
        + GRAVITY * mass * (C_R * (ROLL_C1 * v_kmh + ROLL_C2) / 1000.0)
    )
    return ((R + MASS_FACTOR * mass * a) / (3600.0 * eta)) * v_kmh


@njit(cache=True, nogil=True, inline="always")
def _accumulate(G, bv, yy, P, y, flb, fub):
    """
    Add one residual row in the scaled variable u in [0,1]^3.
    """
    if P >= 0.0:
        p0, p1, p2 = 1000.0, 1000.0 * P, 1000.0 * P * P
    else:
        p0, p1, p2 = 1000.0, 0.0, 0.0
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


@njit(cache=True, nogil=True)
def _solve_small(A, rhs, nf):
    """
        Gaussian elimination with partial pivoting for nf <= 3. 
        Returns (x, ok).
    """
    M = np.empty((3, 4))
    for i in range(nf):
        for j in range(nf):
            M[i, j] = A[i, j]
        M[i, 3] = rhs[i]
    for k in range(nf):
        piv = k
        best = abs(M[k, k])
        for i in range(k + 1, nf):
            if abs(M[i, k]) > best:
                best = abs(M[i, k])
                piv = i
        if best < 1e-300:
            return np.zeros(3), False
        if piv != k:
            for j in range(4):
                tmp = M[k, j]
                M[k, j] = M[piv, j]
                M[piv, j] = tmp
        for i in range(k + 1, nf):
            f = M[i, k] / M[k, k]
            for j in range(k, nf):
                M[i, j] -= f * M[k, j]
            M[i, 3] -= f * M[k, 3]
    x = np.zeros(3)
    for i in range(nf - 1, -1, -1):
        s = M[i, 3]
        for j in range(i + 1, nf):
            s -= M[i, j] * x[j]
        x[i] = s / M[i, i]
    return x, True


@njit(cache=True, nogil=True)
def _box_qp3(G, bv, yy):
    """
        min_u u'Gu - 2 bv'u + yy  s.t. 0 <= u <= 1 (exact, 27 active sets).
    """
    # symmetrise
    G[1, 0] = G[0, 1]
    G[2, 0] = G[0, 2]
    G[2, 1] = G[1, 2]
    ridge = 1e-12 * (G[0, 0] + G[1, 1] + G[2, 2]) + 1e-300
    best_val = np.inf
    best_u = np.zeros(3)
    u = np.zeros(3)
    state = np.zeros(3, dtype=np.int64)
    free = np.zeros(3, dtype=np.int64)
    A = np.zeros((3, 3))
    rhs = np.zeros(3)
    for code in range(27):
        c = code
        nf = 0
        for j in range(3):
            state[j] = c % 3
            c //= 3
            if state[j] == 0:
                u[j] = 0.0
            elif state[j] == 1:
                u[j] = 1.0
            else:
                free[nf] = j
                nf += 1
        if nf > 0:
            for p in range(nf):
                jp = free[p]
                s = bv[jp]
                for j in range(3):
                    if state[j] != 2:
                        s -= G[jp, j] * u[j]
                rhs[p] = s
                for q in range(nf):
                    A[p, q] = G[jp, free[q]]
                A[p, p] += ridge
            sol, ok = _solve_small(A, rhs, nf)
            if not ok:
                continue
            feasible = True
            for p in range(nf):
                if sol[p] < -1e-9 or sol[p] > 1.0 + 1e-9:
                    feasible = False
                    break
            if not feasible:
                continue
            for p in range(nf):
                u[free[p]] = min(1.0, max(0.0, sol[p]))
        val = yy - 2.0 * (bv[0] * u[0] + bv[1] * u[1] + bv[2] * u[2])
        for j in range(3):
            for l in range(3):
                val += u[j] * G[j, l] * u[l]
        if val < best_val:
            best_val = val
            for j in range(3):
                best_u[j] = u[j]
    if best_val < 0.0:
        best_val = 0.0
    return best_u, best_val


@njit(cache=True, nogil=True)
def _profile_one(
    model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
    x0, v0, sp_denom, fr_denom, cf, flb, fub,
    ):
    n = t.shape[0]
    G = np.zeros((3, 3))
    bv = np.zeros(3)
    yy = 0.0
    const_sse = 0.0
    sse_sp = 0.0
    x = x0
    v = v0
    have_last = False
    P_last = 0.0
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
        yy = _accumulate(G, bv, yy, P, fr_obs[i], flb, fub)
        e_sp = (xl[i] - xn) - sp_obs[i]
        sse_sp += e_sp * e_sp
        P_last = P
        have_last = True
        x, v = xn, vn

    if collision_index >= 0:
        for i in range(collision_index, n):
            e_sp = COLLISION_SPACING_PENALTY - sp_obs[i]
            sse_sp += e_sp * e_sp
            if have_last:
                # kernel keeps fp_prev = last simulated fuel -> same row, new target
                yy = _accumulate(G, bv, yy, P_last, fr_obs[i], flb, fub)
            else:
                d = fr_obs[0] - fr_obs[i]
                const_sse += d * d

    u, sse_fr = _box_qp3(G, bv, yy)
    sse_fr += const_sse
    alpha = np.empty(3)
    for j in range(3):
        alpha[j] = flb[j] + u[j] * (fub[j] - flb[j])
    nrmse_sp = np.sqrt(sse_sp / n) / sp_denom
    nrmse_fr = np.sqrt(sse_fr / n) / fr_denom
    return nrmse_sp, nrmse_fr, alpha


@njit(cache=True, nogil=True, parallel=True)
def profile_batch_numba(
    model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
    x0, v0, sp_denom, fr_denom, cf_candidates, flb, fub,
    ):
    m = cf_candidates.shape[0]
    out = np.empty((m, 2))
    alphas = np.empty((m, 3))
    for k in prange(m):
        a, b, al = _profile_one(
            model_code, t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd,
            x0, v0, sp_denom, fr_denom, cf_candidates[k], flb, fub,
        )
        if np.isnan(a) or np.isnan(b) or np.isinf(a) or np.isinf(b):
            out[k, 0] = 1e6
            out[k, 1] = 1e6
        else:
            out[k, 0] = a
            out[k, 1] = b
        for j in range(3):
            alphas[k, j] = al[j]
    return out, alphas


@njit(cache=True, nogil=True)
def _fit_alpha_observed(v_obs, a_obs, fr_obs, mass, Af, eta, Cd, flb, fub):
    """
        Split-style fuel calibration: LS on OBSERVED kinematics (exact optimum).
    """
    n = v_obs.shape[0]
    G = np.zeros((3, 3))
    bv = np.zeros(3)
    yy = 0.0
    for i in range(1, n):
        P = _power(v_obs[i] * 3.6, a_obs[i], mass[i], Af[i], eta[i], Cd[i])
        yy = _accumulate(G, bv, yy, P, fr_obs[i], flb, fub)
    u, _ = _box_qp3(G, bv, yy)
    alpha = np.empty(3)
    for j in range(3):
        alpha[j] = flb[j] + u[j] * (fub[j] - flb[j])
    return alpha


@njit(cache=True, nogil=True)
def _simulate_states(model_code, t, xl, vl, mass, Af, eta, Cd, x0, v0, cf, alpha):
    """
        Simulate the states of the vehicle given the model code and initial conditions.
        Return simulated (x, v, a, fuel) series; mirrors the shared kernel.
    """
    n = t.shape[0]
    xs = np.full(n, np.nan)
    vs = np.full(n, np.nan)
    acc = np.zeros(n)
    fs = np.full(n, np.nan)
    xs[0] = x0
    vs[0] = v0
    x = x0
    v = v0
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        dX = xl[i - 1] - x
        dV = vl[i - 1] - v
        if dX <= 0.0:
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
            fs[i] = 1000.0 * (alpha[0] + alpha[1] * P + alpha[2] * P * P)
        else:
            fs[i] = 1000.0 * alpha[0]
        xs[i], vs[i], acc[i] = xn, vn, a
        x, v = xn, vn
    return xs, vs, acc, fs


# -----------------------------------------------------------------------------
# Python wrappers
# -----------------------------------------------------------------------------
def profile_batch(traj: TrajectoryArrays, cf_candidates, cfm="idm"):
    """
        Profile a batch of trajectories with different CF parameters.

        cf_candidates: (m, cf_dim) physical CF parameters.
        Returns F (m, 2) = [spacing NRMSE, fuel NRMSE] and alpha* (m, 3).
    """
    cfg = get_model_config(cfm)
    c = np.ascontiguousarray(np.asarray(cf_candidates, dtype=np.float64))
    return profile_batch_numba(
        cfg["code"], traj.t, traj.x_lead, traj.v_lead, traj.sp_obs, traj.fuel_obs,
        traj.mass, traj.A_f, traj.eta, traj.C_d,
        traj.x0, traj.v0, traj.sp_denom, traj.fuel_denom, c, FUEL_LB, FUEL_UB,
    )


def fit_alpha_observed(traj: TrajectoryArrays):
    return _fit_alpha_observed(
        traj.v_obs, traj.a_obs, traj.fuel_obs, traj.mass, traj.A_f, traj.eta,
        traj.C_d, FUEL_LB, FUEL_UB,
    )


def simulate_states(traj: TrajectoryArrays, beta, cfm="idm"):
    cfg = get_model_config(cfm)
    beta = np.asarray(beta, dtype=np.float64)
    cf = np.ascontiguousarray(beta[: cfg["cf_dim"]])
    al = np.ascontiguousarray(beta[cfg["cf_dim"]:])
    return _simulate_states(
        cfg["code"], traj.t, traj.x_lead, traj.v_lead, traj.mass, traj.A_f,
        traj.eta, traj.C_d, traj.x0, traj.v0, cf, al,
    )


def run_self_test(traj: TrajectoryArrays, cfm="idm", n=300, seed=0):
    """
        Check (i) profiled fuel NRMSE equals the shared kernel at alpha*, and
        (ii) alpha* is never beaten by random alphas for the same CF candidate.
    """
    import numba_joint_kernel as K
    cfg = get_model_config(cfm)
    rng = np.random.default_rng(seed)
    cf = cfg["cf_lb"] + rng.random((n, cfg["cf_dim"])) * (cfg["cf_ub"] - cfg["cf_lb"])
    F, al = profile_batch(traj, cf, cfm)
    ref = K.evaluate_batch(traj, np.hstack([cf, al]), cfm)
    ok = F[:, 0] < 1e6
    err_sp = np.max(np.abs(F[ok, 0] - ref[ok, 0]))
    err_fr = np.max(np.abs(F[ok, 1] - ref[ok, 1]) / np.maximum(ref[ok, 1], 1e-12))
    # random alphas for the same cf
    worse = 0
    for _ in range(5):
        ra = FUEL_LB + rng.random((n, 3)) * (FUEL_UB - FUEL_LB)
        Fr = K.evaluate_batch(traj, np.hstack([cf, ra]), cfm)
        worse += int(np.sum(Fr[ok, 1] < F[ok, 1] - 1e-9))
    return {"max_abs_err_spacing": float(err_sp),
            "max_rel_err_fuel": float(err_fr),
            "random_alpha_better_count": worse,
            "n_valid": int(ok.sum())}
