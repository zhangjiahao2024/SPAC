"""
Numba-accelerated common CF + VT-CPFM-1 evaluation kernel.

This module is intentionally optimizer-agnostic. SAPC, Joint-NSGA-II and other
baselines should call the same functions so simulation-call comparisons use the
same physical model, numerical integration, constraints and objective formulas.

"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

from calibration_config import (
    ACC_MIN, ACC_MAX, COLLISION_SPACING_PENALTY, GHR_V_FLOOR,
    RHO, C_H, C_R, ROLL_C1, ROLL_C2, GRAVITY, MASS_FACTOR,
    get_model_config,
)


@dataclass
class TrajectoryArrays:
    t: np.ndarray
    x_lead: np.ndarray
    v_lead: np.ndarray
    pos_obs: np.ndarray
    v_obs: np.ndarray
    a_obs: np.ndarray
    fuel_obs: np.ndarray
    mass: np.ndarray
    A_f: np.ndarray
    eta: np.ndarray
    C_d: np.ndarray
    idle: np.ndarray
    x0: float
    v0: float
    sp_obs: np.ndarray
    sp_denom: float
    fuel_denom: float


def _contig(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def prepare_trajectory(data) -> TrajectoryArrays:
    """
    Extract contiguous arrays once per trajectory (not once per candidate)."""
    t = _contig(data["t"].to_numpy())
    xl = _contig(data["x_lead"].to_numpy())
    vl = _contig(data["v_lead"].to_numpy())
    pos = _contig(data["pos"].to_numpy())
    v = _contig(data["v"].to_numpy())
    a = _contig(data["a"].to_numpy())
    fr = _contig(data["fuel_rate"].to_numpy())
    mass = _contig(data["mass"].to_numpy())
    Af = _contig(data["A_f"].to_numpy())
    eta = _contig(data["eta"].to_numpy())
    Cd = _contig(data["C_d"].to_numpy())
    idle = _contig(data["idle"].to_numpy())
    sp = _contig(xl - pos)
    sp_den = float(np.sqrt(np.mean(sp * sp)) + 1e-10)
    fr_den = float(np.sqrt(np.mean(fr * fr)) + 1e-10)
    return TrajectoryArrays(
        t, xl, vl, pos, v, a, fr, mass, Af, eta, Cd, idle,
        float(pos[0]), float(v[0]), sp, sp_den, fr_den,
    )


@njit(cache=True, nogil=True, inline="always")
def _vtcpfm1(v_kmh, a, b0, b1, b2, mass, Af, eta, Cd, idle):
    # idle is retained in the interface for consistency with the dataset/model.
    R = (
        RHO * Cd * C_H * Af * v_kmh * v_kmh / 25.92
        + GRAVITY * mass * (C_R * (ROLL_C1 * v_kmh + ROLL_C2) / 1000.0)
    )
    P = ((R + MASS_FACTOR * mass * a) / (3600.0 * eta)) * v_kmh
    if P >= 0.0:
        fc = b0 + b1 * P + b2 * P * P
        if fc < 0.0:
            fc = 0.0
        return fc * 1000.0
    return b0 * 1000.0


@njit(cache=True, nogil=True, inline="always")
def _idm_acc(v, dX, dV, p):
    s0, T, a_max, b, v_max, delta = p[0], p[1], p[2], p[3], p[4], p[5]
    s_star = s0 + max(T * v - 0.5 * v * dV / (np.sqrt(a_max * b) + 1e-12), 0.0)
    return a_max * (1.0 - (v / max(v_max, 0.1)) ** delta - (s_star / dX) ** 2)


@njit(cache=True, nogil=True, inline="always")
def _ghr_acc(v, dX, dV, p):
    # Gazis-Herman-Rothery law without reaction time: a = c * v^m * dv / s^l.
    # The speed is floored at GHR_V_FLOOR (start-up from standstill, finite v^m for m < 0)
    # and the spacing at 0.01 m (finite s^l).
    c, m, l = p[0], p[1], p[2]
    return c * max(v, GHR_V_FLOOR) ** m * dV / max(dX, 0.01) ** l


@njit(cache=True, nogil=True, inline="always")
def _gipps_acc(v, dX, dV, p):
    tau, theta, a_max, b, s0, v_max = p[0], p[1], p[2], p[3], p[4], p[5]
    dX = max(dX, 0.01)
    free_term = v + 2.5 * a_max * tau * (1.0 - v / v_max) * np.sqrt(0.025 + v / v_max)
    rad = b * b * (0.5 * tau + theta) ** 2 + b * (2.0 * (dX - s0) - tau * v + (v + dV) ** 2 / b)
    if rad < 0.0:
        return np.nan
    safe_term = -b * (0.5 * tau + theta) + np.sqrt(rad)
    return min(free_term, safe_term) / tau - v / tau


@njit(cache=True, nogil=True, inline="always")
def _ovm_acc(v, dX, dV, p):
    v1, v2, c1, c2, kv = p[0], p[1], p[2], p[3], p[4]
    v_star = max(0.0, v1 + v2 * np.tanh(c1 * dX - c2))
    return kv * (v_star - v)


@njit(cache=True, nogil=True, inline="always")
def _cf_acc(model_code, v, dX, dV, cf_params):
    if model_code == 0:
        return _idm_acc(v, dX, dV, cf_params)
    if model_code == 1:
        return _ghr_acc(v, dX, dV, cf_params)
    if model_code == 2:
        return _gipps_acc(v, dX, dV, cf_params)
    return _ovm_acc(v, dX, dV, cf_params)


@njit(cache=True, nogil=True)
def _evaluate_one(
    model_code, cf_dim,
    t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd, idle,
    x0, v0, sp_denom, fr_denom, beta,
    ):
    n = t.shape[0]
    cf = beta[:cf_dim]
    b0, b1, b2 = beta[cf_dim], beta[cf_dim + 1], beta[cf_dim + 2]

    x = x0
    v = v0
    fp_prev = fr_obs[0]
    sse_sp = 0.0
    sse_fr = 0.0

    # k=0: simulated spacing equals observed spacing by aligned initial position;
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

        fp = _vtcpfm1(vn * 3.6, a, b0, b1, b2, mass[i], Af[i], eta[i], Cd[i], idle[i])
        sp_sim = xl[i] - xn
        e_sp = sp_sim - sp_obs[i]
        e_fr = fp - fr_obs[i]
        sse_sp += e_sp * e_sp
        sse_fr += e_fr * e_fr

        x, v, fp_prev = xn, vn, fp

    if collision_index >= 0:
        # Same explicit post-collision penalty used by the accelerated SAPC files
        # in revise.zip: x_sim = x_lead - 100 -> simulated spacing = 100 m.
        for i in range(collision_index, n):
            sp_sim = COLLISION_SPACING_PENALTY
            e_sp = sp_sim - sp_obs[i]
            e_fr = fp_prev - fr_obs[i]
            sse_sp += e_sp * e_sp
            sse_fr += e_fr * e_fr

    rmse_sp = np.sqrt(sse_sp / n)
    rmse_fr = np.sqrt(sse_fr / n)
    return rmse_sp / sp_denom, rmse_fr / fr_denom


@njit(cache=True, nogil=True, parallel=True)
def evaluate_batch_numba(
    model_code, cf_dim,
    t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd, idle,
    x0, v0, sp_denom, fr_denom, candidates,
    ):
    """
        Evaluate many candidates in parallel. Output columns are spacing/fuel NRMSE.
    """
    m = candidates.shape[0]
    out = np.empty((m, 2), dtype=np.float64)
    for k in prange(m):
        a, b = _evaluate_one(
            model_code, cf_dim,
            t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd, idle,
            x0, v0, sp_denom, fr_denom, candidates[k],
        )
        if np.isnan(a) or np.isnan(b) or np.isinf(a) or np.isinf(b):
            out[k, 0] = 1e6
            out[k, 1] = 1e6
        else:
            out[k, 0] = a
            out[k, 1] = b
    return out


@njit(cache=True, nogil=True)
def _post_metrics_one(
    model_code, cf_dim,
    t, xl, vl, sp_obs, fr_obs, mass, Af, eta, Cd, idle,
    x0, v0, sp_denom, fr_denom, beta,
    ):
    n = t.shape[0]
    cf = beta[:cf_dim]
    b0, b1, b2 = beta[cf_dim], beta[cf_dim + 1], beta[cf_dim + 2]
    x = x0
    v = v0
    fp_prev = fr_obs[0]
    sse_sp = 0.0
    sse_fr = 0.0
    ape_sum = 0.0
    ape_n = 0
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
        vn = max(0.0, v + a * dt)
        xn = x + (v + vn) * dt / 2.0
        fp = _vtcpfm1(vn * 3.6, a, b0, b1, b2, mass[i], Af[i], eta[i], Cd[i], idle[i])
        sp_sim = xl[i] - xn
        e_sp = sp_sim - sp_obs[i]
        e_fr = fp - fr_obs[i]
        sse_sp += e_sp * e_sp
        sse_fr += e_fr * e_fr
        if abs(fr_obs[i]) > 1e-6:
            ape_sum += abs(e_fr) / (abs(fr_obs[i]) + 1e-6)
            ape_n += 1
        x, v, fp_prev = xn, vn, fp

    if collision_index >= 0:
        for i in range(collision_index, n):
            sp_sim = COLLISION_SPACING_PENALTY
            e_sp = sp_sim - sp_obs[i]
            e_fr = fp_prev - fr_obs[i]
            sse_sp += e_sp * e_sp
            sse_fr += e_fr * e_fr
            if abs(fr_obs[i]) > 1e-6:
                ape_sum += abs(e_fr) / (abs(fr_obs[i]) + 1e-6)
                ape_n += 1

    rmse_sp = np.sqrt(sse_sp / n)
    nrmse_sp = rmse_sp / sp_denom
    nrmse_fr = np.sqrt(sse_fr / n) / fr_denom
    mape_fr = (ape_sum / ape_n * 100.0) if ape_n > 0 else np.nan
    return nrmse_sp, nrmse_fr, rmse_sp, mape_fr


def evaluate_batch(traj: TrajectoryArrays, candidates, cfm="idm"):
    cfg = get_model_config(cfm)
    c = np.ascontiguousarray(np.asarray(candidates, dtype=np.float64))
    return evaluate_batch_numba(
        cfg["code"], cfg["cf_dim"],
        traj.t, traj.x_lead, traj.v_lead, traj.sp_obs, traj.fuel_obs,
        traj.mass, traj.A_f, traj.eta, traj.C_d, traj.idle,
        traj.x0, traj.v0, traj.sp_denom, traj.fuel_denom, c,
    )


def evaluate_one(traj: TrajectoryArrays, beta, cfm="idm"):
    return evaluate_batch(traj, np.asarray(beta, dtype=np.float64).reshape(1, -1), cfm)[0]


def post_metrics(traj: TrajectoryArrays, beta, cfm="idm"):
    cfg = get_model_config(cfm)
    vals = _post_metrics_one(
        cfg["code"], cfg["cf_dim"],
        traj.t, traj.x_lead, traj.v_lead, traj.sp_obs, traj.fuel_obs,
        traj.mass, traj.A_f, traj.eta, traj.C_d, traj.idle,
        traj.x0, traj.v0, traj.sp_denom, traj.fuel_denom,
        np.ascontiguousarray(np.asarray(beta, dtype=np.float64)),
    )
    return {
        "nrmse_sp": float(vals[0]),
        "nrmse_fr": float(vals[1]),
        "rmse_sp": float(vals[2]),
        "mape_fr": float(vals[3]),
    }


def configure_numba_threads(n_threads: int | None):
    if n_threads is not None and int(n_threads) > 0:
        set_num_threads(int(n_threads))
    return get_num_threads()


def warmup_numba(traj: TrajectoryArrays, cfm="idm"):
    """
        Compile the relevant kernels before timing calibration.
    """
    cfg = get_model_config(cfm)
    beta = 0.5 * (cfg["lb"] + cfg["ub"])
    _ = evaluate_batch(traj, np.vstack([beta, beta]), cfm)
    _ = post_metrics(traj, beta, cfm)
