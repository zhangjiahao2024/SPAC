"""
Section 6.1 - Empirical evidence of spectral asymmetry and structural trade-offs.

Reads existing data only (no new CF calibration runs):
  work/prep.pkl                       trajectories, descriptors, train/held-out split
  work/<model>/training/<key>.pkl     offline preference elites (119 training trajectories)
  results_spac/<model>/runs/*.pkl     Phase 1 Pareto archives (41 held-out trajectories)

Layer 1  objective-specific spectral sensitivity: spacing-oriented (lambda = 0.95) and
         fuel-oriented (lambda = 0.05) elites are re-simulated; residual energy of each
         objective is decomposed by frequency (Parseval) and compared with Eq. (21).
Layer 2  structural restriction of CF responses: linearised coefficients, stability
         indicators, leader-to-follower responses, observation-implied targets
         (Eqs. (17)-(18)) and the surrogate target-inconsistency term C_lambda.
Layer 3  attainable trade-offs: best-known fronts (union of all Phase 1 archives),
         trade-off diagnostics and the empirical conflict gap of Proposition 3.

Outputs: results_spac/section6/6_1/ (CSV tables, printed summary).

Usage (from SPAC_Two_Stage_Code/):
  python -u code/analyze_sec_6_1.py --root . --prep work/prep.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration_config as C
import numba_joint_kernel as K
import profiled_kernel as PK
import SPAC as S
from spectral_roles import _coefficients, _discrete_response, _stable

warnings.filterwarnings("ignore", category=RuntimeWarning)

MODELS = ["idm", "gipps", "ovm", "ghr"]
LABEL = {"idm": "IDM", "gipps": "Gipps", "ovm": "OVM", "ghr": "GHR"}
PHASE1_ARMS = ["spac_full", "nsga2_full", "nsga2_prof", "moead_full", "moead_prof", "dcem_full", "dcem_uniform"]
LAMBDAS = np.asarray(C.PREF_LAMBDAS, float)
K_SPACING, K_FUEL = int(np.argmax(LAMBDAS)), int(np.argmin(LAMBDAS))   # lambda 0.95 / 0.05
BANDS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, np.inf]
BAND_LABELS = ["<0.02", "0.02-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1", "1-2", ">2"]
FGRID = np.r_[0.0, np.geomspace(0.003, 15.0, 240)]
FGRID_H = np.geomspace(0.005, 2.0, 120)
RELAX = np.linspace(0, 1.0, 101)
GAP_LAMBDAS = (0.25, 0.5, 0.75)


# ------------------------------------------------------------------------------ helpers
def regime(key):
    return "smooth" if key[0] in "ABCDE" else "oscillatory"


def one_sided_energy(x, dt):
    """
        Periodogram scaled so that energy.sum() == mean(x**2) (Parseval, DC included).
    """
    x = np.asarray(x, float)
    n = len(x)
    e = np.abs(np.fft.rfft(x)) ** 2 / n ** 2
    e[1:] *= 2.0
    if n % 2 == 0:
        e[-1] /= 2.0
    return np.fft.rfftfreq(n, dt), e


def band_sums(f, e):
    return np.array([e[(f >= lo) & (f < hi)].sum() for lo, hi in zip(BANDS[:-1], BANDS[1:])])


def cumulative(f, e):
    c = np.cumsum(e) / max(e.sum(), 1e-300)
    return np.interp(FGRID, f, c)


def f_quantile(f, e, q=0.5):
    c = np.cumsum(e) / max(e.sum(), 1e-300)
    return float(f[min(np.searchsorted(c, q), len(f) - 1)])


def simulate(tr, beta, cfm):
    xs, vs, acc, fs = PK.simulate_states(tr, np.asarray(beta, float), cfm)
    m = np.isfinite(vs)
    m[0] = False
    return {"m": m, "s": tr.x_lead - xs, "v": vs, "a": acc, "F": fs}


def power_np(v_ms, a, tr):
    """
        VT-CPFM-1 power demand (same expression as the simulator), vectorised.
    """
    vk = np.asarray(v_ms) * 3.6
    R = PK.RHO * tr.C_d * PK.C_H * tr.A_f * vk ** 2 / 25.92 \
        + PK.GRAVITY * tr.mass * (PK.C_R * (PK.ROLL_C1 * vk + PK.ROLL_C2) / 1000.0)
    return (R + PK.MASS_FACTOR * tr.mass * a) / (3600.0 * tr.eta) * vk


def fuel_np(v_ms, a, tr, alpha):
    P = power_np(v_ms, a, tr)
    return 1000.0 * np.where(P >= 0, alpha[0] + alpha[1] * P + alpha[2] * P ** 2, alpha[0])


def fuel_sensitivity(tr, alpha, ve, h=1e-3):
    """
        q_v and q_a of Eq. (10) at (v_e, 0), finite differences on the positive branch.
    """
    n = len(tr.t)
    one = lambda v, a: float(fuel_np(np.full(n, v), np.full(n, a), tr, alpha)[1])
    return (one(ve + h, 0.0) - one(ve - h, 0.0)) / (2 * h), (one(ve, h) - one(ve, 0.0)) / h


def objective_weights(tr, qv, qa):
    """
        Relative frequency weights of Eq. (21) for the observed leader excitation.
    """
    dt = float(np.median(np.diff(tr.t)))
    f, eU = one_sided_energy(tr.v_lead[1:] - tr.v_lead[1:].mean(), dt)
    w = 2 * np.pi * f
    wS = np.where(f > 0, eU / np.maximum(w, 1e-12) ** 2, 0.0)
    wF = np.where(f > 0, eU * (qv ** 2 + (w * qa) ** 2), 0.0)
    return f, wS, wF


def linear_coeffs(cfm, cf, ve, sbar):
    """
        (k_s, k_v, k_Delta) of Eq. (3). GHR: a = c * v^m * dv / s^l, so k_Delta = c * v_e^m / s_e^l
        (k_s = k_v = 0 at equilibrium, dv = 0).
    """
    if cfm == "ghr":
        c, m_, l_ = cf[0], cf[1], cf[2]
        return {"ks": 0.0, "kv": 0.0, "kd": c * max(ve, C.GHR_V_FLOOR) ** m_ / max(sbar, 0.01) ** l_,
                "exists": True}
    se, ks, kv, kd, ok = _coefficients(np.atleast_2d(cf), cfm, ve)
    return {"ks": ks[0], "kv": kv[0], "kd": kd[0], "exists": bool(ok[0])}


def h_discrete(f, dt, ks, kv, kd):
    """
        Leader-to-follower speed response of the simulator's discrete update.
    """
    return _discrete_response(np.asarray(f, float), dt, np.array([ks]), np.array([kv]), np.array([kd]))[0]


def surrogate_targets(tr, qv, qa, lam=0.5, n_harm=128, fmax=2.0):
    """
        Discrete counterparts of Eqs. (17)-(26) on the n_harm strongest leader harmonics
        below fmax: targets H_S, H_F, weights w_S, w_F, compromise z and C_lambda.
    """
    dt = float(np.median(np.diff(tr.t)))
    u, s, Fo = tr.v_lead[1:], tr.sp_obs[1:], tr.fuel_obs[1:]
    n = len(u)
    U, So, Fj = (np.fft.rfft(x) * 2.0 / n for x in (u, s, Fo))
    f = np.fft.rfftfreq(n, dt)
    idx = np.where((f > 0) & (f <= fmax))[0]
    idx = idx[np.argsort(np.abs(U[idx]))[-n_harm:]]
    z = np.exp(2j * np.pi * f[idx] * dt)
    T = dt / 2 * (z + 1) / (z - 1)                  # ballistic integration
    Q = qv + qa * (1 - 1 / z) / dt                  # fuel response to speed (backward difference)
    HS = 1.0 - So[idx] / (T * U[idx])
    HF = Fj[idx] / (Q * U[idx])
    wS = np.abs(T * U[idx]) ** 2 / (2 * np.mean(s ** 2))
    wF = np.abs(Q * U[idx]) ** 2 / (2 * np.mean(Fo ** 2))
    r = lam * wS + (1 - lam) * wF
    zc = (lam * wS * HS + (1 - lam) * wF * HF) / r
    C_lam = float(np.sum(lam * (1 - lam) * wS * wF / r * np.abs(HS - HF) ** 2))
    return {"f": f[idx], "r": r, "z": zc, "C": C_lam, "dt": dt}


def restriction_term(sur, ks, kv, kd):
    """
        D_lambda(h) = sum_j r_j |h_j - z_j|^2 for the response of a found solution.
    """
    h = h_discrete(sur["f"], sur["dt"], ks, kv, kd)
    return float(np.sum(sur["r"] * np.abs(h - sur["z"]) ** 2))


def d_min_search(sur, cfm, ve, sbar, rng, n_random=20000, n_iter=6, n_cem=2000, chunk=5000):
    """
        Numerical minimum over the admissible CF parameter box of the surrogate
        model-restriction term D_lambda(theta) = sum_j r_j |h_theta(omega_j) - z_j|^2,
        restricted to responses that are locally stable under the discrete update
        (GHR: neutral spacing mode, stable speed mode 0 < k_Delta*dt < 2).
        Random search followed by a cross-entropy refinement; no CF simulation is needed.
        Returns (D_min, k_s, k_v, k_Delta) of the minimiser (an upper bound on the true infimum).
    """
    cfg = C.get_model_config(cfm)
    lb, ub = cfg["cf_lb"], cfg["cf_ub"]
    dt = sur["dt"]

    def evaluate(Ux):
        cf = lb + np.clip(Ux, 0, 1) * (ub - lb)
        if cfm == "ghr":
            ks = np.zeros(len(cf)); kv = np.zeros(len(cf))
            kd = cf[:, 0] * max(ve, C.GHR_V_FLOOR) ** cf[:, 1] / max(sbar, 0.01) ** cf[:, 2]
            ok = np.isfinite(kd) & (kd > 0) & (kd * dt < 2)
        else:
            _, ks, kv, kd, ok = _coefficients(cf, cfm, ve)
            ok = ok & (ks > 0) & (kv + kd > 0)
            ok[ok] = _stable(ks[ok], kv[ok], kd[ok], dt)
        D = np.full(len(cf), np.inf)
        idx = np.where(ok)[0]
        for a in range(0, len(idx), chunk):
            b = idx[a:a + chunk]
            h = _discrete_response(sur["f"], dt, ks[b], kv[b], kd[b])
            D[b] = np.sum(sur["r"][None, :] * np.abs(h - sur["z"][None, :]) ** 2, axis=1)
        D[~np.isfinite(D)] = np.inf
        return D, ks, kv, kd

    U = rng.random((n_random, len(lb)))
    D, ks, kv, kd = evaluate(U)
    if not np.isfinite(D).any():
        return np.nan, np.nan, np.nan, np.nan
    elite = U[np.argsort(D)[:50]]
    best_i = int(np.argmin(D)); best = (D[best_i], ks[best_i], kv[best_i], kd[best_i])
    mu, sd = elite.mean(0), np.maximum(elite.std(0), 0.02)
    for _ in range(n_iter):
        Uc = np.clip(mu + sd * rng.standard_normal((n_cem, len(lb))), 0, 1)
        Dc, ksc, kvc, kdc = evaluate(Uc)
        i = int(np.argmin(Dc))
        if Dc[i] < best[0]:
            best = (Dc[i], ksc[i], kvc[i], kdc[i])
        el = Uc[np.argsort(Dc)[:50]]
        mu, sd = 0.7 * el.mean(0) + 0.3 * mu, np.maximum(0.7 * el.std(0) + 0.3 * sd, 0.005)
    return float(best[0]), float(best[1]), float(best[2]), float(best[3])


def merge_near_duplicates(P, tol):
    """
        Merge front points whose objectives agree within a relative tolerance.
    """
    if tol <= 0 or len(P) < 2:
        return P
    key = np.round(np.log(np.maximum(P, 1e-300)) / tol).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    Q = P[np.sort(first)]
    return Q[S.nondominated(Q)]


def fuel_obs_reference(tr):
    """
        Fuel-rate NRMSE of VT-CPFM-1 driven by the observed kinematics (exact coefficients).
    """
    alpha = PK.fit_alpha_observed(tr)
    Fm = fuel_np(tr.v_obs, tr.a_obs, tr, alpha)[1:]
    return float(np.sqrt(np.sum((Fm - tr.fuel_obs[1:]) ** 2) / np.sum(tr.fuel_obs[1:] ** 2)))


def tradeoff(P, eps):
    P = P[np.argsort(P[:, 0])]
    mS, mF = P[:, 0].min(), P[:, 1].min()
    F_at_mS, S_at_mF = P[np.argmin(P[:, 0]), 1], P[np.argmin(P[:, 1]), 0]
    F_eps = P[P[:, 0] <= (1 + eps) * mS, 1].min()
    
    out = {"m_S": mS, "m_F": mF, "fuel_penalty_at_spacing_opt": F_at_mS / mF - 1,
           "spacing_penalty_at_fuel_opt": S_at_mF / mS - 1,
           "fuel_gain_eps_relaxation": 1 - F_eps / F_at_mS, "front_size": len(P)
           }
   
    for lam in GAP_LAMBDAS:
        mlam = np.min(lam * P[:, 0] ** 2 + (1 - lam) * P[:, 1] ** 2)
        out[f"gap_{lam}"] = mlam / (lam * mS ** 2 + (1 - lam) * mF ** 2) - 1
    return out


# ------------------------------------------------------------------------- layers 1-2
def layers_1_2(args, prep, out):

    TRAJ, TRAIN = prep["trajs"], prep["train"]
    rows1, rows2, curves, resp = [], [], [], []
    for cfm in args.models:
        tdir = Path(args.root) / "work" / cfm / "training"
        keys = [k for k in TRAIN if (tdir / f"{k}.pkl").exists()]
        if args.max_train:
            keys = keys[: args.max_train]
        if not keys:
            print(cfm, ": no training elites found, skipped", flush=True)
            continue
        cfg = C.get_model_config(cfm)
        for key in keys:
            E = pickle.load(open(tdir / f"{key}.pkl", "rb"))["elites"]
            tr = TRAJ[key]
            dt = float(np.median(np.diff(tr.t)))
            prob = S.ProfiledProblem(tr, cfm)
            U = E.reshape(-1, E.shape[-1])
            F, aux = prob.evaluate(U)
            lam_of = np.repeat(LAMBDAS, E.shape[1])
            valid = np.all(F < 1e5, axis=1)
            iS = np.where(valid & (lam_of == LAMBDAS[K_SPACING]))[0]
            iF = np.where(valid & (lam_of == LAMBDAS[K_FUEL]))[0]
            if not len(iS) or not len(iF):
                continue
            iS, iF = iS[np.argmin(F[iS, 0])], iF[np.argmin(F[iF, 1])]
            ve, sbar = float(tr.v_lead.mean()), float(tr.sp_obs.mean())
            sol = {}
            for name, i in (("spacing", iS), ("fuel", iF)):
                beta = prob.to_beta(U[i:i + 1], aux[i:i + 1])[0]
                sim = simulate(tr, beta, cfm)
                m = sim["m"]
                es, ef = sim["s"][m] - tr.sp_obs[m], sim["F"][m] - tr.fuel_obs[m]
                ms, mf = np.mean(tr.sp_obs[m] ** 2), np.mean(tr.fuel_obs[m] ** 2)
                f, Es = one_sided_energy(es, dt)
                _, Ef = one_sided_energy(ef, dt)
                sol[name] = {"beta": beta}
                row = {"cfm": cfm, "key": key, "regime": regime(key), "solution": name,
                       "J_S": F[i, 0], "J_F": F[i, 1],
                       "f50_spacing_residual": f_quantile(f, Es),
                       "f50_fuel_residual": f_quantile(f, Ef),
                       "S_dc_share": Es[0] / Es.sum(), "F_dc_share": Ef[0] / Ef.sum(),
                       "f50_spacing_residual_demeaned": f_quantile(f[1:], Es[1:]),
                       "f50_fuel_residual_demeaned": f_quantile(f[1:], Ef[1:])}
                for obj, Ex in (("S", Es), ("F", Ef)):
                    dyn = Ex[1:].sum()
                    row[f"{obj}_dm_share_below_0.05Hz"] = Ex[1:][f[1:] < 0.05].sum() / dyn
                    row[f"{obj}_dm_share_above_0.5Hz"] = Ex[1:][f[1:] >= 0.5].sum() / dyn
                for lab, v in zip(BAND_LABELS, band_sums(f, Es) / ms):
                    row[f"S_band_{lab}"] = v
                for lab, v in zip(BAND_LABELS, band_sums(f, Ef) / mf):
                    row[f"F_band_{lab}"] = v
                rows1.append(row)
                curves.append({"cfm": cfm, "solution": name,
                               "cum_S": cumulative(f, Es), "cum_F": cumulative(f, Ef),
                               "cum_S_dm": cumulative(f[1:], Es[1:]), "cum_F_dm": cumulative(f[1:], Ef[1:])})
            alpha = sol["spacing"]["beta"][cfg["cf_dim"]:]
            qv, qa = fuel_sensitivity(tr, alpha, ve)
            fw, wS, wF = objective_weights(tr, qv, qa)
            curves.append({"cfm": cfm, "solution": "theory",
                           "cum_S": cumulative(fw, wS), "cum_F": cumulative(fw, wF)})
            sur = surrogate_targets(tr, qv, qa, lam=0.5)
            r2 = {"cfm": cfm, "key": key, "regime": regime(key), "qv": qv, "qa": qa,
                  "f50_wS_theory": f_quantile(fw, wS), "f50_wF_theory": f_quantile(fw, wF),
                  "C_half": sur["C"]}
            Hs = {}
            for name in ("spacing", "fuel"):
                c = linear_coeffs(cfm, sol[name]["beta"][:cfg["cf_dim"]], ve, sbar)
                ks, kv, kd = c["ks"], c["kv"], c["kd"]
                neutral = cfm == "ghr"
                r2[f"{name}_exists"] = c["exists"]
                r2[f"{name}_neutral_spacing_mode"] = neutral
                # Eq. (6) and local stability apply only to the stable class with k_s > 0
                r2[f"{name}_local_stable"] = (np.nan if neutral else
                                              float(c["exists"] and ks > 0 and kv + kd > 0 and
                                                    bool(_stable(np.array([ks]), np.array([kv]),
                                                                 np.array([kd]), dt)[0])))
                r2[f"{name}_string_nonamp_eq6"] = (np.nan if neutral else
                                                   float(c["exists"] and kv ** 2 + 2 * kv * kd - 2 * ks >= 0))
                r2[f"{name}_nyquist_index"] = (kv + kd) * dt
                if c["exists"]:
                    Hs[name] = h_discrete(FGRID_H, dt, ks, kv, kd)
                    r2[f"{name}_peak_gain"] = float(np.max(np.abs(Hs[name])))
                    r2[f"{name}_D_half"] = restriction_term(sur, ks, kv, kd)
                else:
                    Hs[name] = np.full(len(FGRID_H), np.nan)
                    r2[f"{name}_peak_gain"] = r2[f"{name}_D_half"] = np.nan
                resp.append({"cfm": cfm, "solution": name, "absH": np.abs(Hs[name])})
            D_best = np.nanmin([r2["spacing_D_half"], r2["fuel_D_half"]])
            r2["C_share_within_surrogate"] = sur["C"] / (sur["C"] + D_best) if np.isfinite(D_best) else np.nan
            if not args.skip_dmin:
                rng = np.random.default_rng(abs(hash((cfm, key))) % (2 ** 32))
                Dm, ks_m, kv_m, kd_m = d_min_search(sur, cfm, ve, sbar, rng)
                r2["D_half_min"] = Dm
                r2["D_found_over_min"] = D_best / Dm if Dm > 0 else np.nan
                r2["C_share_at_D_min"] = sur["C"] / (sur["C"] + Dm) if np.isfinite(Dm) else np.nan
                r2["dmin_ks"], r2["dmin_kv"], r2["dmin_kd"] = ks_m, kv_m, kd_m
            fu, eU = one_sided_energy(tr.v_lead[1:] - tr.v_lead[1:].mean(), dt)
            wU = np.interp(FGRID_H, fu, eU)
            r2["response_divergence"] = float(np.sqrt(np.nansum(wU * np.abs(Hs["fuel"] - Hs["spacing"]) ** 2)
                                                      / np.sum(wU)))
            rows2.append(r2)
        print(cfm, "layers 1-2:", sum(r["cfm"] == cfm for r in rows2), "trajectories", flush=True)
    L1, L2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
    if L1.empty:
        return None
    L1.to_csv(out / "layer1_per_trajectory.csv", index=False)
    L2.to_csv(out / "layer2_per_trajectory.csv", index=False)
    pickle.dump({"FGRID": FGRID, "FGRID_H": FGRID_H, "BAND_LABELS": BAND_LABELS,
                 "curves": curves, "resp": resp}, open(out / "figdata_layers12.pkl", "wb"))

    # Table 6.1a
    qmed = lambda x: x.median()
    sp = L1[L1.solution == "spacing"]
    T1 = sp.groupby("cfm").agg(f50_spacing_residual=("f50_spacing_residual", qmed),
                               f50_fuel_residual=("f50_fuel_residual", qmed))
    T1 = T1.join(L2.groupby("cfm").agg(f50_wS_theory=("f50_wS_theory", qmed),
                                       f50_wF_theory=("f50_wF_theory", qmed)))
    for obj in ("S", "F"):
        tot = sp[[f"{obj}_band_{b}" for b in BAND_LABELS]].sum(axis=1)
        low = sp[[f"{obj}_band_{b}" for b in BAND_LABELS[:2]]].sum(axis=1) / tot
        high = sp[[f"{obj}_band_{b}" for b in BAND_LABELS[5:]]].sum(axis=1) / tot
        T1[f"{obj}_share_below_0.05Hz"] = low.groupby(sp.cfm).median()
        T1[f"{obj}_share_above_0.5Hz"] = high.groupby(sp.cfm).median()
    for col in ("S_dc_share", "F_dc_share", "f50_spacing_residual_demeaned", "f50_fuel_residual_demeaned",
                "S_dm_share_below_0.05Hz", "F_dm_share_below_0.05Hz",
                "S_dm_share_above_0.5Hz", "F_dm_share_above_0.5Hz"):
        T1[col] = sp.groupby("cfm")[col].median()
    T1 = T1.reindex([m for m in MODELS if m in T1.index])
    T1.to_csv(out / "table_6_1a_spectral_distribution.csv")



    # Table 6.1b
    pv = L1.pivot_table(index=["cfm", "key"], columns="solution", values=[f"S_band_{b}" for b in BAND_LABELS] + [f"F_band_{b}" for b in BAND_LABELS])
    rows = []
    for cfm in T1.index:
        X = pv.loc[cfm]
        r = {"cfm": cfm}
        for obj in ("S", "F"):
            for b in BAND_LABELS:
                r[f"d{obj}_{b}"] = float(np.median(X[(f"{obj}_band_{b}", "fuel")] - X[(f"{obj}_band_{b}", "spacing")]))
        rows.append(r)
    T1b = pd.DataFrame(rows).set_index("cfm")
    T1b.to_csv(out / "table_6_1b_bandwise_tradeoff.csv")
    

    # Table 6.1c
    agg = {}
    for name in ("spacing", "fuel"):
        agg[f"{name}_local_stable"] = (f"{name}_local_stable", "mean")          # NaN for GHR
        agg[f"{name}_string_nonamp_eq6"] = (f"{name}_string_nonamp_eq6", "mean")  # NaN for GHR
        agg[f"{name}_peak_gain"] = (f"{name}_peak_gain", "median")
        agg[f"{name}_nyquist_share"] = (f"{name}_nyquist_index", lambda v: float(np.mean(v >= 2)))
        agg[f"{name}_D_half"] = (f"{name}_D_half", "median")
    agg["response_divergence"] = ("response_divergence", "median")
    agg["C_half"] = ("C_half", "median")
    agg["C_share_within_surrogate"] = ("C_share_within_surrogate", "median")
    if "D_half_min" in L2:
        agg["D_half_min"] = ("D_half_min", "median")
        agg["D_half_min_q25"] = ("D_half_min", lambda v: float(np.nanpercentile(v, 25)))
        agg["D_half_min_q75"] = ("D_half_min", lambda v: float(np.nanpercentile(v, 75)))
        agg["D_found_over_min"] = ("D_found_over_min", "median")
        agg["C_share_at_D_min"] = ("C_share_at_D_min", "median")
    T1c = L2.groupby("cfm").agg(**agg).reindex(T1.index)
    T1c.to_csv(out / "table_6_1c_structural_restriction.csv")
    return T1, T1b, T1c


# ---------------------------------------------------------------------------- layer 3
def layer_3(args, prep, out):

    TRAJ, VAL = prep["trajs"], prep["val"]
    runs = Path(args.root) / "results_spac"
    cache = out / "best_known_fronts_v2.pkl"
    if cache.exists() and not args.rebuild_cache:
        FRONTS, AUDIT = pickle.load(open(cache, "rb"))
    else:
        FRONTS, audit_rows = {}, []
        expected = len(PHASE1_ARMS) * len(args.seeds)
        for cfm in args.models:
            rdir = runs / cfm / "runs"
            if not rdir.exists():
                continue
            for key in VAL:
                Fa, Fd, used, missing = [], [], [], []
                for arm in PHASE1_ARMS:
                    for seed in args.seeds:
                        p = rdir / f"{key}__s{seed}__{arm}.pkl"
                        if not p.exists():
                            missing.append(f"{arm}/s{seed}")
                            continue
                        snaps = pickle.load(open(p, "rb"))["snapshots"]
                        b = max(c for c in snaps if c <= args.final_budget)
                        used.append(b)
                        Fa.append(snaps[b]["F"]); Fd.append(snaps[b]["F_adm"])
                audit_rows.append({"cfm": cfm, "key": key, "runs_found": len(used),
                                   "runs_expected": expected,
                                   "min_checkpoint": min(used) if used else np.nan,
                                   "max_checkpoint": max(used) if used else np.nan,
                                   "missing": ";".join(missing)})
                if Fa:
                    A, D = np.vstack(Fa), np.vstack(Fd)
                    FRONTS[(cfm, key)] = {"all": A[S.nondominated(A)], "adm": D[S.nondominated(D)]}
            print(cfm, "layer 3:", sum(k[0] == cfm for k in FRONTS), "fronts", flush=True)
        AUDIT = pd.DataFrame(audit_rows)
        pickle.dump((FRONTS, AUDIT), open(cache, "wb"))
    if not FRONTS:
        return None
    AUDIT.to_csv(out / "audit_archives_per_trajectory.csv", index=False)
    aud = AUDIT.groupby("cfm").agg(trajectories=("key", "count"),
                                   runs_found_min=("runs_found", "min"),
                                   runs_expected=("runs_expected", "max"),
                                   checkpoint_min=("min_checkpoint", "min"),
                                   incomplete_trajectories=("runs_found",
                                                            lambda v: int(np.sum(v < AUDIT.runs_expected.max()))))
    aud["seeds"] = " ".join(map(str, args.seeds))
    aud.to_csv(out / "audit_archives_summary.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\nArchive audit (expected checkpoint", args.final_budget, ")\n", aud, flush=True)
    ref = {k: fuel_obs_reference(TRAJ[k]) for k in {k for _, k in FRONTS}}
    rows3, tcurves = [], []
    for (cfm, key), fr in FRONTS.items():
        for kind in ("all", "adm"):
            P = fr[kind]
            r = {"cfm": cfm, "key": key, "regime": regime(key), "archive": kind,
                 **tradeoff(P, args.eps), "fuel_obs_ref": ref[key],
                 "front_size_merged": len(merge_near_duplicates(P, args.merge_tol))}
            r["m_F_over_obs_ref"] = r["m_F"] / ref[key]
            rows3.append(r)
            if kind == "all":
                mS, F0 = P[:, 0].min(), P[np.argmin(P[:, 0]), 1]
                g = np.array([P[P[:, 0] <= (1 + q) * mS, 1].min() for q in RELAX])
                tcurves.append({"cfm": cfm, "key": key, "regime": regime(key), "gain": 1 - g / F0})
    L3 = pd.DataFrame(rows3)
    L3.to_csv(out / "layer3_per_trajectory.csv", index=False)
    pickle.dump({"RELAX": RELAX, "tcurves": tcurves, "eps": args.eps, "merge_tol": args.merge_tol},
                open(out / "figdata_layer3.pkl", "wb"))

    def summarise(X):
        return pd.Series({"n": len(X), "m_S": X.m_S.median(), "m_F": X.m_F.median(),
                          "fuel_obs_ref": X.fuel_obs_ref.median(),
                          "m_F_over_obs_ref": X.m_F_over_obs_ref.median(),
                          "fuel_penalty_at_spacing_opt": X.fuel_penalty_at_spacing_opt.median(),
                          "spacing_penalty_at_fuel_opt": X.spacing_penalty_at_fuel_opt.median(),
                          "fuel_gain_eps": X.fuel_gain_eps_relaxation.median(),
                          "gap_0.5": X["gap_0.5"].median(),
                          "conflict_share": float(np.mean(X["gap_0.5"] > args.gap_threshold)),
                          "front_size_raw": X.front_size.median(),
                          "front_size_merged": X.front_size_merged.median()})
    A = L3[L3.archive == "all"]
    T1d = pd.concat({"all": A.groupby("cfm").apply(summarise),
                     **{rg: A[A.regime == rg].groupby("cfm").apply(summarise)
                        for rg in ("smooth", "oscillatory") if (A.regime == rg).any()}},
                    names=["regime"])
    T1d.to_csv(out / "table_6_1d_tradeoffs.csv")
    L3[L3.archive == "adm"].groupby("cfm").apply(summarise).to_csv(out / "table_6_1d_tradeoffs_admissible.csv")

    return T1d


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--prep", default="work/prep.pkl")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--final-budget", type=int, default=20000, help="largest snapshot <= this value is used")
    ap.add_argument("--eps", type=float, default=0.10, help="spacing tolerance")
    ap.add_argument("--gap-threshold", type=float, default=0.01, help="relative conflict gap regarded as material")
    ap.add_argument("--skip-dmin", action="store_true", help="skip the surrogate minimisation of the model-restriction term")
    ap.add_argument("--merge-tol", type=float, default=1e-6, help="relative tolerance for merging near-duplicate front points")
    ap.add_argument("--rebuild-cache", action="store_true", help="recompute best-known fronts after new runs")
    ap.add_argument("--max-train", type=int, default=0, help="testing only")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    K.configure_numba_threads(args.threads)
    out = Path(args.root) / "results_spac" / "section6" / "6_1"
    out.mkdir(parents=True, exist_ok=True)
    prep = pickle.load(open(Path(args.root) / args.prep if not Path(args.prep).is_absolute() else args.prep, "rb"))
    print(f"{len(prep['train'])} training and {len(prep['val'])} held-out trajectories", flush=True)

    res12 = layers_1_2(args, prep, out)
    T1d = layer_3(args, prep, out)

    print("\n=== Summary for Section 6.1 ===")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        if res12 is not None:
            T1, T1b, T1c = res12
            print("\nTable 6.1a spectral distribution\n", T1.round(3))
            print("\nTable 6.1c structural restriction\n", T1c.round(3))
            for cfm in T1.index:
                t, s = T1.loc[cfm], T1c.loc[cfm]
                print(f"{LABEL[cfm]}: f50 spacing residual {t.f50_spacing_residual:.3f} Hz vs fuel residual "
                      f"{t.f50_fuel_residual:.3f} Hz (theory {t.f50_wS_theory:.3f} vs {t.f50_wF_theory:.3f} Hz); "
                      f"(mean removed: {t.f50_spacing_residual_demeaned:.3f} vs {t.f50_fuel_residual_demeaned:.3f} Hz; "
                      f"DC share {t.S_dc_share:.2f} vs {t.F_dc_share:.2f}); response divergence "
                      f"{s.response_divergence:.3f}; surrogate C_0.5 {s.C_half:.3g}, D_0.5 spacing/fuel "
                      f"{s.spacing_D_half:.3g}/{s.fuel_D_half:.3g}"
                      + (f", D_0.5 min {s.D_half_min:.3g} (found/min {s.D_found_over_min:.2f}), "
                         f"C/(C+D_min) {s.C_share_at_D_min:.2f}" if "D_half_min" in s else ""))
        if T1d is not None:
            print("\nTable 6.1d trade-offs (unrestricted best-known fronts)\n", T1d.round(3))
    print("\nOutputs in", out.resolve())
    print("ANALYSIS 6.1 COMPLETE", flush=True)


# ==============================================================================
# Additional Analysis
# ==============================================================================

"""Task 1 core logic -- v3: adds a model-constrained "Level 3" bound (tighter than v2's
free-R^3 relaxation) and a shared-vs-independent-frequency diagnostic (Gamma^shared).

Level 3 (L_model_{ghr,ovm,gipps,idm}): restricts v2's free-R^3 least-squares fit to each
model's TRUE structural subspace, using an EXACT (not sampled) range for the relevant
coefficient ratio, then a dense grid search + exact closed-form LS within that range:
  - GHR:   k_s = k_v = 0 always -> exact closed-form 1-D LS over k_Delta only.
  - OVM:   k_Delta = 0 always; k_s/k_v = W(v1,v2,c1), exact range via corner analysis ->
           dense grid over W, exact closed-form 1-D LS over k_v at each grid point.
  - Gipps: k_s/k_Delta = b/v_e exactly -> dense grid over this ratio, exact closed-form
           2-D LS over (k_v, k_Delta) at each grid point.
  - IDM:   k_s/k_Delta = 2*sqrt(a_max*b*r)/v_e, r = 1-(v_e/v_max)^delta, exact range via
           the same corner analysis as OVM -> same 2-D LS scheme as Gipps.
  All four ranges verified against brute-force sampling / to machine precision (Dec 2026).
  

Gamma^shared (D_independent_discrete): D^joint = D_half_min_table4 (one theta shared
across all frequencies); D^ind relaxes this to "each frequency gets its own theta".
Provably D^ind <= D^joint (the shared-theta solution is itself a valid per-frequency
candidate). Both are independent numerical estimates (different optimizers/budgets), so
the raw difference D^joint,num - D^ind,num can occasionally come out slightly negative
without indicating a bug; report Gamma_shared = max(0, that difference) as the headline
"sharing cost" and keep the raw value for diagnosis. This answers a different question
from L_gain/L_shared/L_model, which measure how much the CF functional FORM limits the
fit -- Gamma^shared measures the cost of requiring one shared theta across frequencies.
"""

import numpy as np


def _cgd(f, dt):
    z = np.exp(2j * np.pi * np.asarray(f, float) * dt)
    chi = dt * dt * (z + 1) / 2
    gam = dt * (z - 1)
    delt = (z - 1) ** 2
    return z, chi, gam, delt


def D_lambda_discrete(sur, ks, kv, kd, discrete_response_fn):
    h = discrete_response_fn(sur["f"], sur["dt"], np.array([ks]), np.array([kv]), np.array([kd]))[0]
    return float(np.sum(sur["r"] * np.abs(h - sur["z"]) ** 2))


def L_gain(sur, hbar):
    return float(np.sum(sur["r"] * np.clip(np.abs(sur["z"]) - hbar, 0, None) ** 2))


def L_shared_discrete(sur, s_lo, s_hi, c_lo, c_hi):
    f, r, ztgt = sur["f"], sur["r"], sur["z"]
    _, chi, gam, delt = _cgd(f, sur["dt"])
    corners = [(s_lo, c_lo), (s_lo, c_hi), (s_hi, c_lo), (s_hi, c_hi)]
    dbar = np.max([np.abs(delt + s * chi + c * gam) for s, c in corners], axis=0)
    dbar = np.maximum(dbar, 1e-300)
    L = np.stack([chi * (ztgt - 1), gam * ztgt, gam * (ztgt - 1)], axis=1)
    y = -delt * ztgt
    scale = np.sqrt(r) / dbar
    A = np.concatenate([scale[:, None] * L.real, scale[:, None] * L.imag], axis=0)
    b = np.concatenate([scale * y.real, scale * y.imag])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = A @ sol - b
    return float(np.sum(resid ** 2)), sol


def B_Mlambda_discrete(sur, s_lo, s_hi, c_lo, c_hi, hbar):
    Lg = L_gain(sur, hbar)
    Ls, k_star = L_shared_discrete(sur, s_lo, s_hi, c_lo, c_hi)
    return dict(B=sur["C"] + max(Lg, Ls), L_gain=Lg, L_shared=Ls, C=sur["C"], k_star=k_star)


def admissible_mask(cfm, cf, ve, sbar, dt, coefficients_fn, stable_fn, ghr_v_floor=1.0):
    n = len(cf)
    if cfm == "ghr":
        ks, kv = np.zeros(n), np.zeros(n)
        c_, m_, l_ = cf[:, 0], cf[:, 1], cf[:, 2]
        with np.errstate(over="ignore", invalid="ignore"):
            kd = c_ * np.maximum(ve, ghr_v_floor) ** m_ / max(sbar, 0.01) ** l_
        ok = np.isfinite(kd) & (kd > 0) & (kd * dt < 2)
    else:
        se, ks, kv, kd, ok = coefficients_fn(cf, cfm, ve)
        ok = ok & (ks > 0) & (kv + kd > 0)
        ok[ok] = stable_fn(ks[ok], kv[ok], kd[ok], dt)
    return ok, ks, kv, kd


def _refine_extremum(score_fn, lb, ub, rng, n_random=20_000, n_iter=6, n_cem=2000, n_elite=40):
    d = len(lb)
    U = rng.random((n_random, d))
    s = score_fn(lb + U * (ub - lb))
    if not np.isfinite(s).any():
        return np.nan
    best = float(np.max(s[np.isfinite(s)]))
    elite = U[np.argsort(np.where(np.isfinite(s), s, -np.inf))[-n_elite:]]
    mu, sd = elite.mean(0), np.maximum(elite.std(0), 0.02)
    for _ in range(n_iter):
        Uc = np.clip(mu + sd * rng.standard_normal((n_cem, d)), 0, 1)
        sc = score_fn(lb + Uc * (ub - lb))
        if np.isfinite(sc).any():
            best = max(best, float(np.max(sc[np.isfinite(sc)])))
        el = Uc[np.argsort(np.where(np.isfinite(sc), sc, -np.inf))[-n_elite:]]
        mu, sd = 0.7 * el.mean(0) + 0.3 * mu, np.maximum(0.7 * el.std(0) + 0.3 * sd, 0.005)
    return best


def coefficient_range_discrete(cfm, ve, sbar, dt, cf_lb, cf_ub, coefficients_fn, stable_fn, ghr_v_floor=1.0, n_samples=80_000, rng=None, refine=True):
    rng = rng or np.random.default_rng(0)
    U = rng.random((n_samples, len(cf_lb)))
    cf = cf_lb + U * (cf_ub - cf_lb)
    ok, ks, kv, kd = admissible_mask(cfm, cf, ve, sbar, dt, coefficients_fn, stable_fn, ghr_v_floor)
    csum = kv + kd
    out = dict(frac_admissible=float(np.mean(ok)), n_used=int(ok.sum()), n_samples=n_samples)
    if not ok.any():
        out.update(s_lo=np.nan, s_hi=np.nan, c_lo=np.nan, c_hi=np.nan)
        return out
    s_lo, s_hi = float(ks[ok].min()), float(ks[ok].max())
    c_lo, c_hi = float(csum[ok].min()), float(csum[ok].max())
    if refine:
        def _score(which, sign):
            def fn(cand):
                ok_, ks_, kv_, kd_ = admissible_mask(cfm, cand, ve, sbar, dt, coefficients_fn,
                                                     stable_fn, ghr_v_floor)
                val = ks_ if which == "s" else (kv_ + kd_)
                return np.where(ok_, sign * val, -np.inf)
            return fn
        s_hi = max(s_hi, _refine_extremum(_score("s", +1), cf_lb, cf_ub, rng))
        s_lo = min(s_lo, -_refine_extremum(_score("s", -1), cf_lb, cf_ub, rng))
        c_hi = max(c_hi, _refine_extremum(_score("c", +1), cf_lb, cf_ub, rng))
        c_lo = min(c_lo, -_refine_extremum(_score("c", -1), cf_lb, cf_ub, rng))
    out.update(s_lo=s_lo, s_hi=s_hi, c_lo=c_lo, c_hi=c_hi)
    return out


def h_bar_sup(cfm, ve, sbar, dt, cf_lb, cf_ub, coefficients_fn, stable_fn, discrete_response_fn,
              fmax=2.0, n_fgrid=200, ghr_v_floor=1.0, n_samples=80_000, rng=None, refine=True,
              safety_margin=1e-4):
    rng = rng or np.random.default_rng(0)
    fgrid = np.geomspace(max(1.0 / (50 * 60), 1e-5), fmax, n_fgrid)
    
    def per_theta_peak(cand):
        ok, ks, kv, kd = admissible_mask(cfm, cand, ve, sbar, dt, coefficients_fn, stable_fn, ghr_v_floor)
        out = np.full(len(cand), -np.inf)
        idx = np.where(ok)[0]
        if len(idx):
            h = discrete_response_fn(fgrid, dt, ks[idx], kv[idx], kd[idx])
            out[idx] = np.max(np.abs(h), axis=1)
        return out

    U = rng.random((n_samples, len(cf_lb)))
    cf = cf_lb + U * (cf_ub - cf_lb)
    peaks = per_theta_peak(cf)
    finite = np.isfinite(peaks)
    best = float(np.max(peaks[finite])) if finite.any() else np.nan
    if refine and finite.any():
        refined = _refine_extremum(per_theta_peak, cf_lb, cf_ub, rng)
        best = max(best, refined)
    best = best * (1 + safety_margin) if np.isfinite(best) else best
    return best, {"n_admissible": int(finite.sum()), "n_samples": n_samples, "fgrid_n": n_fgrid}


def L_model_ghr(sur, s_lo, s_hi, c_lo, c_hi):
    """
        EXACT closed-form 1-D LS over the k_Delta direction only (k_s=k_v=0 forced).
        Uses the SAME 4-corner dbar as L_shared_discrete (safe even though s_lo=s_hi=0
        degenerates two of the four corners -- no separate/bespoke denominator logic).
    """
    f, r, ztgt = sur["f"], sur["r"], sur["z"]
    _, chi, gam, delt = _cgd(f, sur["dt"])
    corners = [(s_lo, c_lo), (s_lo, c_hi), (s_hi, c_lo), (s_hi, c_hi)]
    dbar = np.max([np.abs(delt + s * chi + c * gam) for s, c in corners], axis=0)
    dbar = np.maximum(dbar, 1e-300)
    scale = np.sqrt(r) / dbar
    col = gam * (ztgt - 1)                       # k_Delta column only
    y = -delt * ztgt
    a_re, a_im = scale * col.real, scale * col.imag
    b_re, b_im = scale * y.real, scale * y.imag
    denom = max(float(np.sum(a_re ** 2 + a_im ** 2)), 1e-300)
    num = float(np.sum(a_re * b_re + a_im * b_im))
    kd_star = num / denom
    resid = float(np.sum(b_re ** 2 + b_im ** 2)) - num ** 2 / denom
    return float(max(resid, 0.0)), {"kd_star": kd_star}


def L_model_ovm(sur, s_lo, s_hi, c_lo, c_hi, v1_lb, v1_ub, v2_lb, v2_ub, c1_lb, c1_ub, ve, n_grid=4000):
    """
        EXACT rho=k_s/k_v range (see module docstring), dense-grid search over rho for
        the (otherwise exact, closed-form) 1-D LS over k_v (k_Delta column dropped: =0
        always for OVM). dbar reuses the SAME real (k_s,k_v) box as Level 2 -- the rho
        range only restricts which DIRECTION within that box the fit may use, not the box's
        own extent (which the denominator bound still needs).
    """
    f, r, ztgt = sur["f"], sur["r"], sur["z"]
    _, chi, gam, delt = _cgd(f, sur["dt"])
    corners = [(s_lo, c_lo), (s_lo, c_hi), (s_hi, c_lo), (s_hi, c_hi)]
    dbar = np.max([np.abs(delt + s * chi + c * gam) for s, c in corners], axis=0)
    dbar = np.maximum(dbar, 1e-300)
    scale = np.sqrt(r) / dbar

    ks_col = chi * (ztgt - 1)            # (n_freq,) complex
    kv_col = gam * ztgt                  # (n_freq,) complex
    y = -delt * ztgt
    b2 = float(np.sum((scale * y.real) ** 2 + (scale * y.imag) ** 2))
    by_re, by_im = scale * y.real, scale * y.imag

    v1_star = np.clip(ve, v1_lb, v1_ub)
    g_vals = [v2 * (1 - ((ve - v1) / v2) ** 2) for v1 in (v1_lb, v1_ub, v1_star) for v2 in (v2_lb, v2_ub)]
    g_lo, g_hi = min(g_vals), max(g_vals)
    rho_corners = [c1_lb * g_lo, c1_lb * g_hi, c1_ub * g_lo, c1_ub * g_hi]
    rho_lo, rho_hi = min(rho_corners), max(rho_corners)

    rho_grid = np.linspace(rho_lo, rho_hi, n_grid)                                   # (G,)
    combined = rho_grid[:, None] * ks_col[None, :] + kv_col[None, :]                  # (G,n_freq) complex
    Ac_re = scale[None, :] * combined.real
    Ac_im = scale[None, :] * combined.imag
    den = np.sum(Ac_re ** 2 + Ac_im ** 2, axis=1)                                     # (G,)
    den = np.maximum(den, 1e-300)
    num = np.sum(Ac_re * by_re[None, :] + Ac_im * by_im[None, :], axis=1)             # (G,)
    resid = b2 - num ** 2 / den
    g_best = int(np.argmin(resid))
    return float(max(resid[g_best], 0.0)), {"rho_star": float(rho_grid[g_best]),
                                             "kv_star": float(num[g_best] / den[g_best]),
                                             "rho_lo": rho_lo, "rho_hi": rho_hi}


def L_model_gipps(sur, s_lo, s_hi, c_lo, c_hi, b_lb, b_ub, ve, n_grid=4000):
    """
        EXACT rho=k_s/k_Delta=b/ve range (trivial, see module docstring), dense-grid
        search over rho for the (otherwise exact, closed-form) 2-D LS over (k_v, k_Delta)
        -- k_v left fully free (safe relaxation), only (k_s,k_Delta) tied via rho.
    """
    f, r, ztgt = sur["f"], sur["r"], sur["z"]
    _, chi, gam, delt = _cgd(f, sur["dt"])
    corners = [(s_lo, c_lo), (s_lo, c_hi), (s_hi, c_lo), (s_hi, c_hi)]
    dbar = np.max([np.abs(delt + s * chi + c * gam) for s, c in corners], axis=0)
    dbar = np.maximum(dbar, 1e-300)
    scale = np.sqrt(r) / dbar

    ks_col = chi * (ztgt - 1)
    kv_col = gam * ztgt
    kd_col = gam * (ztgt - 1)
    y = -delt * ztgt
    b2 = float(np.sum((scale * y.real) ** 2 + (scale * y.imag) ** 2))
    by_re, by_im = scale * y.real, scale * y.imag

    rho_lo, rho_hi = b_lb / ve, b_ub / ve
    rho_grid = np.linspace(rho_lo, rho_hi, n_grid)
    combined = rho_grid[:, None] * ks_col[None, :] + kd_col[None, :]      # (G,n_freq), coeff=k_Delta
    A1 = scale * kv_col                                                   # (n_freq,), coeff=k_v (fixed col)
    A1_re, A1_im = A1.real, A1.imag
    Ac_re = scale[None, :] * combined.real
    Ac_im = scale[None, :] * combined.imag

    M11 = np.sum(Ac_re ** 2 + Ac_im ** 2, axis=1)                         # (G,)
    M22 = float(np.sum(A1_re ** 2 + A1_im ** 2))                          # scalar
    M12 = np.sum(Ac_re * A1_re[None, :] + Ac_im * A1_im[None, :], axis=1)  # (G,)
    v1 = np.sum(Ac_re * by_re[None, :] + Ac_im * by_im[None, :], axis=1)   # (G,)
    v2 = float(np.sum(A1_re * by_re + A1_im * by_im))                      # scalar

    det = M11 * M22 - M12 ** 2
    det = np.where(np.abs(det) < 1e-300, np.nan, det)
    kd_star = (v1 * M22 - v2 * M12) / det
    kv_star = (M11 * v2 - M12 * v1) / det
    resid = b2 - (kd_star * v1 + kv_star * v2)
    resid = np.where(np.isfinite(resid), resid, np.inf)
    g_best = int(np.argmin(resid))
    return float(max(resid[g_best], 0.0)), {"rho_star": float(rho_grid[g_best]),
                                             "kd_star": float(kd_star[g_best]),
                                             "kv_star": float(kv_star[g_best]),
                                             "rho_lo": rho_lo, "rho_hi": rho_hi}


def L_model_idm(sur, s_lo, s_hi, c_lo, c_hi, am_lb, am_ub, b_lb, b_ub, vm_lb, vm_ub, delta_lb, delta_ub, ve, n_grid=4000):
    """
        EXACT rho=k_s/k_Delta range for IDM (see module docstring), dense-grid search over
        rho for the (otherwise exact, closed-form) 2-D LS over (k_v, k_Delta) -- k_v left
        fully free. Structurally IDENTICAL to L_model_gipps (k_v free; k_s and k_Delta tied
        via a ratio); only the rho-range derivation differs.

        rho := k_s/k_Delta = 2*sqrt(a_max*b*r)/ve, r := 1-(ve/v_max)**delta (from
        spectral_roles._coefficients' idm branch -- st=s0+T*ve and se=st/sqrt(r) cancel
        exactly in the ratio, leaving no dependence on s0 or T at all). rho is monotonically
        increasing in a_max, b, and r independently, and r(v_max,delta) is monotonically
        increasing in both v_max and delta whenever ve<v_max (required for r>0), so rho's
        exact range over the box is corner-exact, exactly as for OVM's g(v1,v2); when
        ve>=v_max_lb the effective v_max lower bound for the corner search is
        clip(ve,v_max_lb,v_max_ub) from above (v_max->ve+ gives r->0+), mirroring OVM's
        v1*=clip(ve,v1_lb,v1_ub).
    """
    f, r_w, ztgt = sur["f"], sur["r"], sur["z"]
    _, chi, gam, delt = _cgd(f, sur["dt"])
    corners = [(s_lo, c_lo), (s_lo, c_hi), (s_hi, c_lo), (s_hi, c_hi)]
    dbar = np.max([np.abs(delt + s * chi + c * gam) for s, c in corners], axis=0)
    dbar = np.maximum(dbar, 1e-300)
    scale = np.sqrt(r_w) / dbar

    ks_col = chi * (ztgt - 1)
    kv_col = gam * ztgt
    kd_col = gam * (ztgt - 1)
    y = -delt * ztgt
    b2 = float(np.sum((scale * y.real) ** 2 + (scale * y.imag) ** 2))
    by_re, by_im = scale * y.real, scale * y.imag

    vm_eff_lb = max(vm_lb, ve)
    r_lo = (1 - (ve / vm_eff_lb) ** delta_lb) if vm_eff_lb > ve else 0.0
    r_lo = max(r_lo, 0.0)
    r_hi = (1 - (ve / vm_ub) ** delta_ub) if vm_ub > ve else float("nan")
    if not (vm_ub > ve) or not np.isfinite(r_hi) or r_hi <= 0:
        return float("nan"), {"reason": "ve >= v_max_ub: no admissible IDM point at this ve"}

    rho_lo = 2.0 * np.sqrt(am_lb * b_lb * r_lo) / ve
    rho_hi = 2.0 * np.sqrt(am_ub * b_ub * r_hi) / ve

    rho_grid = np.linspace(rho_lo, rho_hi, n_grid)
    combined = rho_grid[:, None] * ks_col[None, :] + kd_col[None, :]
    A1 = scale * kv_col
    A1_re, A1_im = A1.real, A1.imag
    Ac_re = scale[None, :] * combined.real
    Ac_im = scale[None, :] * combined.imag

    M11 = np.sum(Ac_re ** 2 + Ac_im ** 2, axis=1)
    M22 = float(np.sum(A1_re ** 2 + A1_im ** 2))
    M12 = np.sum(Ac_re * A1_re[None, :] + Ac_im * A1_im[None, :], axis=1)
    v1 = np.sum(Ac_re * by_re[None, :] + Ac_im * by_im[None, :], axis=1)
    v2 = float(np.sum(A1_re * by_re + A1_im * by_im))

    det = M11 * M22 - M12 ** 2
    det = np.where(np.abs(det) < 1e-300, np.nan, det)
    kd_star = (v1 * M22 - v2 * M12) / det
    kv_star = (M11 * v2 - M12 * v1) / det
    resid = b2 - (kd_star * v1 + kv_star * v2)
    resid = np.where(np.isfinite(resid), resid, np.inf)
    g_best = int(np.argmin(resid))
    return float(max(resid[g_best], 0.0)), {"rho_star": float(rho_grid[g_best]),
                                             "kd_star": float(kd_star[g_best]),
                                             "kv_star": float(kv_star[g_best]),
                                             "rho_lo": rho_lo, "rho_hi": rho_hi}


def L_model_discrete(cfm, sur, s_lo, s_hi, c_lo, c_hi, ve, cf_lb, cf_ub, n_grid=4000):
    """
        Dispatches to the per-model Level-3 bound. Returns (L_model, info); L_model can
        still be NaN for a model/trajectory combination with no admissible IDM point at this
        ve (ve >= v_max_ub -- see L_model_idm), not because no constraint has been derived.
        Callers MUST treat NaN as 'not available' (e.g. via np.nanmax against
        L_gain/L_shared), never as zero, and never silently drop it into a plain max().
    """
    if cfm == "ghr":
        return L_model_ghr(sur, s_lo, s_hi, c_lo, c_hi)
    elif cfm == "ovm":
        v1_lb, v2_lb, c1_lb, c2_lb, nu_lb = cf_lb
        v1_ub, v2_ub, c1_ub, c2_ub, nu_ub = cf_ub
        return L_model_ovm(sur, s_lo, s_hi, c_lo, c_hi, v1_lb, v1_ub, v2_lb, v2_ub, c1_lb, c1_ub, ve, n_grid)
    elif cfm == "gipps":
        tau_lb, th_lb, am_lb, b_lb, s0_lb, vm_lb = cf_lb
        tau_ub, th_ub, am_ub, b_ub, s0_ub, vm_ub = cf_ub
        return L_model_gipps(sur, s_lo, s_hi, c_lo, c_hi, b_lb, b_ub, ve, n_grid)
    elif cfm == "idm":
        s0_lb, T_lb, am_lb, b_lb, vm_lb, delta_lb = cf_lb
        s0_ub, T_ub, am_ub, b_ub, vm_ub, delta_ub = cf_ub
        return L_model_idm(sur, s_lo, s_hi, c_lo, c_hi, am_lb, am_ub, b_lb, b_ub, vm_lb, vm_ub, delta_lb, delta_ub, ve, n_grid)
    return float("nan"), {}


def D_independent_discrete(cfm, sur, ve, sbar, dt, cf_lb, cf_ub, coefficients_fn, stable_fn,
                           discrete_response_fn, ghr_v_floor=1.0, n_samples=20_000, rng=None,
                           refine=True, n_random_refine=3000, n_iter_refine=3, n_cem_refine=300):
    """
        D^ind = sum_j r_j * min_{theta_j in Theta_M} |H(f_j;theta_j)-z_j|^2 (each
        frequency gets its own theta, vs. D^joint=D_half_min_table4's single shared theta).
        A MINIMISATION, so any evaluated candidate is a legitimate upper bound: under-
        searching can only make D_ind,num an OVER-estimate, so Gamma^shared,num :=
        D_half_min_table4 - D_ind,num is a CONSERVATIVE estimate of the true sharing cost.
    """
    rng = rng or np.random.default_rng(0)
    f, r, ztgt = sur["f"], sur["r"], sur["z"]
    n_freq = len(f)
    U = rng.random((n_samples, len(cf_lb)))
    cf = cf_lb + U * (cf_ub - cf_lb)
    ok, ks, kv, kd = admissible_mask(cfm, cf, ve, sbar, dt, coefficients_fn, stable_fn, ghr_v_floor)
    idx = np.where(ok)[0]
    best_per_freq = np.full(n_freq, np.inf)
    if len(idx):
        H = discrete_response_fn(f, dt, ks[idx], kv[idx], kd[idx])          # (n_admissible, n_freq)
        err2 = np.abs(H - ztgt[None, :]) ** 2
        best_per_freq = np.min(err2, axis=0)
    if refine:
        for j in range(n_freq):
            def score(cand, j=j):
                ok_, ks_, kv_, kd_ = admissible_mask(cfm, cand, ve, sbar, dt, coefficients_fn,
                                                     stable_fn, ghr_v_floor)
                out = np.full(len(cand), -np.inf)
                i2 = np.where(ok_)[0]
                if len(i2):
                    h = discrete_response_fn(f[j:j + 1], dt, ks_[i2], kv_[i2], kd_[i2])[:, 0]
                    out[i2] = -np.abs(h - ztgt[j]) ** 2
                return out
            best_neg = _refine_extremum(score, cf_lb, cf_ub, rng, n_random=n_random_refine,
                                        n_iter=n_iter_refine, n_cem=n_cem_refine)
            if np.isfinite(best_neg):
                best_per_freq[j] = min(best_per_freq[j], -best_neg)
    ok_all = np.isfinite(best_per_freq).all()
    D_ind = float(np.sum(r * best_per_freq)) if ok_all else float("nan")
    return D_ind, {"n_admissible": int(len(idx)), "n_freq": n_freq}


# ----- shared: task3_core (5 functions; identical in task_3.ipynb and
# task_3_preference_dependent.ipynb, confirmed via diff before merging) -----


import numpy as np

def ell_Mlambda_grid(cfm, sur_by_lambda, s_lo, s_hi, c_lo, c_hi, hbar, ve, cf_lb, cf_ub, n_grid_level3=4000):
    """
        ell_{M,lambda} = C_lambda + max(L_gain, L_shared, L_model) at every
        lambda in sur_by_lambda, for ONE trajectory.

        sur_by_lambda : dict {lambda_value: sur}, one entry per lambda in the
            weight grid Lambda, each `sur` the output of this project's
            surrogate_targets(tr, qv, qa, lam=lambda_value) -- built with the
            SAME (qv, qa), i.e. the same fixed reference phi_0, at every lambda
            (see module docstring's caveat: this is what makes ell_{M,lambda} a
            fixed-phi, not profiled, bound).
        s_lo, s_hi, c_lo, c_hi : admissible-coefficient-range bounds for this
            trajectory (as already used by L_shared_discrete/L_model_discrete in
            task1_core_v3.py; typically from coefficient_range_discrete).
        hbar : h_bar_sup(...) for this trajectory (as used by L_gain).
        ve, cf_lb, cf_ub : as passed to L_model_discrete elsewhere in this
            project.
        n_grid_level3 : dense-grid resolution for L_model_discrete's internal
            scan (same meaning/default order of magnitude as build_notebook_v3.py's
            N_GRID_LEVEL3; pass the same value used there for consistency).

        Returns a dict of parallel 1-D arrays, each of length len(sur_by_lambda),
        sorted by lam ascending: lam, ell, L_gain, L_shared, L_model, C.
        L_model is NaN wherever the per-model closed-form restriction has not been
        derived (currently: idm) -- ell then falls back to the Level-2 value at
        that lambda via np.fmax, exactly as build_notebook_v3.py's B_level3 does.
    """
    lams = np.asarray(sorted(sur_by_lambda.keys()), dtype=float)
    n = len(lams)
    ell = np.empty(n); Lg_arr = np.empty(n); Ls_arr = np.empty(n)
    Lm_arr = np.empty(n); C_arr = np.empty(n)
    for i, lam in enumerate(lams):
        sur = sur_by_lambda[float(lam)]
        b = B_Mlambda_discrete(sur, s_lo, s_hi, c_lo, c_hi, hbar)
        Lm, _ = L_model_discrete(cfm, sur, s_lo, s_hi, c_lo, c_hi, ve,
                                  cf_lb, cf_ub, n_grid=n_grid_level3)
        L_level3_or_shared = np.fmax(b["L_shared"], Lm)
        ell[i] = b["C"] + np.fmax(b["L_gain"], L_level3_or_shared)
        Lg_arr[i], Ls_arr[i], Lm_arr[i], C_arr[i] = b["L_gain"], b["L_shared"], Lm, b["C"]
    return dict(lam=lams, ell=ell, L_gain=Lg_arr, L_shared=Ls_arr, L_model=Lm_arr, C=C_arr)


def L_M_curve(eps_s_grid, lam, ell):
    """
        L_M(eps_s) = max{0, sup_{lambda in Lambda} (ell_lambda - lambda*eps_s^2) / (1-lambda)}.

        eps_s_grid : 1-D array of spacing-NRMSE tolerances (NOT squared).
        lam, ell : parallel 1-D arrays -- the weight grid Lambda and ell_{M,lambda}
            at each point. May be a single trajectory's ell_Mlambda_grid output,
            or an aggregate (e.g. a per-model median/quantile of ell at each
            lambda, taken across trajectories) -- the formula is the same either
            way; which to use is an aggregation choice made by the caller, not by
            this function.

        Returns L_M evaluated at every eps_s in eps_s_grid (same shape), computed
        as the upper envelope of len(lam) lines in (eps_s^2, L)-space:
            L_lambda(eps_s^2) = ell_lambda/(1-lambda) - [lambda/(1-lambda)] * eps_s^2
        Entries with lam<=0, lam>=1, or non-finite ell are dropped before taking
        the envelope (they supply no valid line). If nothing remains, returns 0
        everywhere (an uninformative but valid bound, matching Eq. 3.30's own
        "finitely many weights give a valid, potentially weaker bound").
    """
    eps_s_grid = np.asarray(eps_s_grid, dtype=float)
    lam = np.asarray(lam, dtype=float)
    ell = np.asarray(ell, dtype=float)
    ok = (lam > 0) & (lam < 1) & np.isfinite(ell)
    if not ok.any():
        return np.zeros_like(eps_s_grid)
    lam_ok, ell_ok = lam[ok], ell[ok]
    eps_s2 = eps_s_grid ** 2
    L_per_lambda = ((ell_ok[:, None] - lam_ok[:, None] * eps_s2[None, :]) / (1.0 - lam_ok[:, None]))
    return np.maximum(0.0, np.max(L_per_lambda, axis=0))


def U_M_curve(eps_s_grid, J_S, J_F):
    """
        U_M(eps_s) = min_{r: S_M(theta^r) <= eps_s^2} F_M(theta^r, phi^r),
        from a pooled archive of real calibrated (spacing_NRMSE, fuel_NRMSE)
        points, e.g. the union of Phase-1 Pareto fronts across held-out
        trajectories (analyze_sec_6_1.py's FRONTS[(cfm, key)]["all"], pooled over
        key for one model cfm).

        J_S, J_F : 1-D arrays of equal length: spacing- and fuel-NRMSE (NOT
            squared) of each archive point r. Since S_M(theta^r) = J_S[r]^2 and
            F_M(theta^r,phi^r) = J_F[r]^2, the constraint "S_M(theta^r) <=
            eps_s^2" is simply "J_S[r] <= eps_s" -- no unit conversion beyond
            squaring J_F for the return value is needed.

        Returns U_M(eps_s) in NRMSE^2 units (matching Psi_M's own scale) at every
        eps_s in eps_s_grid; +inf wherever no archive point meets the spacing cap
        (Eq. 3.30's own stated convention: "The archive upper bound is +infinity
        when no point meets the cap").
    """
    eps_s_grid = np.asarray(eps_s_grid, dtype=float)
    J_S = np.asarray(J_S, dtype=float)
    J_F = np.asarray(J_F, dtype=float)
    out = np.full(eps_s_grid.shape, np.inf)
    if len(J_S) == 0:
        return out
    order = np.argsort(J_S)
    J_S_sorted = J_S[order]
    F2_sorted = J_F[order] ** 2
    running_min = np.minimum.accumulate(F2_sorted)
    idx = np.searchsorted(J_S_sorted, eps_s_grid, side="right") - 1
    valid = idx >= 0
    out[valid] = running_min[idx[valid]]
    return out


def load_phase1_fronts(root, models, val_keys, arms, seeds, final_budget, nondominated_fn, pickle_load_fn=None):
    """
    Walk results_spac/<cfm>/runs/{key}__s{seed}__{arm}.pkl Phase-1 Pareto
    archives and pool them into FRONTS[(cfm, key)] = {"all": array, "adm":
    array}, one entry per (model, held-out trajectory) that has at least one
    archive file on disk.

    """
    import pickle as _pickle
    from pathlib import Path

    if pickle_load_fn is None:
        pickle_load_fn = lambda p: _pickle.load(open(p, "rb"))

    FRONTS, audit = {}, []
    expected = len(list(arms)) * len(list(seeds))
    for cfm in models:
        rdir = Path(root) / "results_spac" / cfm / "runs"
        for key in val_keys:
            Fa, Fd, used, missing = [], [], [], []
            if rdir.exists():
                for arm in arms:
                    for seed in seeds:
                        p = rdir / f"{key}__s{seed}__{arm}.pkl"
                        if not p.exists():
                            missing.append(f"{arm}/s{seed}")
                            continue
                        snaps = pickle_load_fn(p)["snapshots"]
                        valid_b = [c for c in snaps if c <= final_budget]
                        if not valid_b:
                            missing.append(f"{arm}/s{seed}(no budget<=final)")
                            continue
                        b = max(valid_b)
                        used.append(b)
                        Fa.append(np.asarray(snaps[b]["F"], dtype=float))
                        Fd.append(np.asarray(snaps[b]["F_adm"], dtype=float))
            audit.append({"cfm": cfm, "key": key, "runs_found": len(used),
                          "runs_expected": expected,
                          "min_checkpoint": min(used) if used else float("nan"),
                          "max_checkpoint": max(used) if used else float("nan"),
                          "missing": ";".join(missing)})
            if Fa:
                A = np.vstack(Fa)
                front = {"all": A[nondominated_fn(A)]}
                if any(len(d) for d in Fd):
                    D = np.vstack([d for d in Fd if len(d)])
                    front["adm"] = D[nondominated_fn(D)]
                else:
                    front["adm"] = np.empty((0, 2))
                FRONTS[(cfm, key)] = front
    return FRONTS, audit


def pool_fronts_for_model(FRONTS, cfm, kind="all"):
    """
        Pool FRONTS[(cfm,key)][kind] across every held-out key available for
        one model into a single (J_S,J_F) pair, ready for U_M_curve. Eq. (3.30)'s
        U_M(eps_s) is a per-MODEL quantity (the best any held-out calibration for
        that model achieved), not a per-trajectory one -- pooling across keys
        before calling U_M_curve is therefore the intended use, mirroring how
        L_M_curve's own docstring describes feeding it a per-model aggregate of
        ell across trajectories rather than one trajectory's alone.

        Returns (J_S, J_F), each a 1-D array (possibly empty if no key for this
        model has a front of the requested kind).
    """
    rows = [v[kind] for (m, _key), v in FRONTS.items() if m == cfm and len(v.get(kind, []))]
    if not rows:
        return np.empty(0), np.empty(0)
    pooled = np.vstack(rows)
    return pooled[:, 0], pooled[:, 1]


# ----- Task 1 (v3) runner -----
def run_task1_v3(root=None, prep="work/prep.pkl"):
    """
        Task 1 (v3): Levels 1-3 analytical bound + the Gamma^shared diagnostic, benchmarked against Table 4 (layer2_per_trajectory.csv). Verbatim port of tasks_1_2.ipynb's own flow (see that notebook for full derivations/rationale in its markdown cells) -- only self-references to this module (A6 dot-prefix) were rewritten to bare names since this now runs inside analyze_sec_6_1.py itself, and the standalone smoke-test block was removed per request.
        root : repo root; if None, auto-detected from cwd exactly as the original
        notebook did (walking up for work/prep.pkl + code/calibration_config.py).
        prep : path to prep.pkl, relative to root unless absolute (same convention
        as the original notebook's PREP constant).

        Requires analyze_sec_6_1.py's own layers_1_2()/layer_3() to have ALREADY
        been run at least once for this root (reads their output CSVs under
        results_spac/section6/6_1/, which is also where THIS function's own
        tables/figures are written -- same folder as Section 6.1's own outputs).
    """

    import sys, pickle, time
    from pathlib import Path
    import numpy as np
    import pandas as pd

    PREP = prep  # overridable via the run_* function parameter

    def _find_repo_root(markers=("work/prep.pkl", "code/calibration_config.py"), max_up=4):
        p = Path.cwd().resolve()
        for _ in range(max_up + 1):
            if all((p / m).exists() for m in markers):
                return p
            if p.parent == p:
                break
            p = p.parent
        return None

    _auto_root = _find_repo_root()
    ROOT = root if root is not None else (str(_auto_root) if _auto_root is not None else ".")
    print(f"cwd = {Path.cwd()}")
    print(f"ROOT = {ROOT!r}" + ("  (auto-detected)" if _auto_root is not None else
          "  (auto-detection FAILED -- falling back to '.'; set ROOT manually below if this is wrong)"))

    CODE_DIR = str(Path(ROOT) / "code")
    sys.path.insert(0, CODE_DIR)
    import calibration_config as C
    import SPAC as S
    from spectral_roles import _coefficients, _discrete_response, _stable

    LAM = 0.5
    N_SAMPLES = 80_000      # for coefficient_range_discrete / h_bar_sup per trajectory
    N_FGRID = 200
    N_GRID_LEVEL3 = 4000         # dense rho-grid resolution for OVM/Gipps' Level-3 bound (task1_core_v3)
    N_SAMPLES_DIND = 20_000      # coarse per-trajectory sample budget for D_independent_discrete
    N_RANDOM_REFINE_DIND = 1500  # per-FREQUENCY CEM refine budget for D_independent_discrete -- this
    N_ITER_REFINE_DIND = 2       # is the potentially slow part: it loops once per frequency bin, so
    N_CEM_REFINE_DIND = 150      # total cost scales with n_freq*(N_RANDOM_REFINE_DIND +
                                 # N_ITER_REFINE_DIND*N_CEM_REFINE_DIND). Any evaluated candidate is a
                                 # legitimate upper bound on D_ind regardless of this budget (never a
                                 # validity risk, only a tightness/runtime trade) -- lower these if the
                                 # main loop below is too slow, raise them for a tighter (smaller)
                                 # Gamma_shared if you have compute to spare.
    FMAX = C.F_MAX
    RNG_SEED = 0
    RESULTS_DIR = Path(ROOT) / "results_spac" / "section6" / "6_1"
    OUT_DIR = RESULTS_DIR  # merged: Task 1/3 outputs now land in the same 6_1 folder as Section 6.1's own tables/figures
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("results (Table 4 source) dir:", RESULTS_DIR.resolve())
    print("output dir:", OUT_DIR.resolve())



    prep_path = Path(ROOT) / PREP if not Path(PREP).is_absolute() else Path(PREP)
    if not prep_path.exists():
        raise FileNotFoundError(
            f"Could not find {prep_path}. If this notebook lives in code/, ROOT should have been "
            "auto-detected as the repo root above; if ROOT looks wrong, set it manually and re-run.")
    prep = pickle.load(open(prep_path, "rb"))
    print(f"{len(prep['train'])} training and {len(prep['val'])} held-out trajectories")

    L2_PATH = RESULTS_DIR / "layer2_per_trajectory.csv"
    if not L2_PATH.exists():
        raise FileNotFoundError(
            f"{L2_PATH} not found. Run `python -u code/analyze_sec_6_1.py --root {ROOT} --prep {PREP}` "
            "first (this is what produces Table 4 / layer2_per_trajectory.csv).")
    L2 = pd.read_csv(L2_PATH)
    missing_cols = [c for c in ("D_half_min", "C_half") if c not in L2.columns]
    if missing_cols:
        raise RuntimeError(
            f"layer2_per_trajectory.csv is missing {missing_cols}. If 'D_half_min' is missing, it looks "
            "like it was produced with `analyze_sec_6_1.py --skip-dmin`; rerun WITHOUT --skip-dmin:\n"
            f"  python -u code/analyze_sec_6_1.py --root {ROOT} --prep {PREP} --rebuild-cache")
    L2 = L2.set_index(["cfm", "key"])
    print(f"layer2_per_trajectory.csv: {len(L2)} rows, columns include D_half_min and C_half: OK")



    MODELS = ["idm", "gipps", "ovm", "ghr"]

    def get_trajectory_surrogate(cfm, key, prep):
        # Returns (status, payload). status is one of:
        #   "ok"                     payload = (sur, ve, sbar, cfg)
        #   "no_elites_file"         no work/<cfm>/training/<key>.pkl at all
        #   "dim_mismatch"           that file's "elites" array's last dim != cfg["cf_dim"] --
        #                            almost always a STALE file from an older parameterisation
        #                            of this model (e.g. GHR before/after a reformulation);
        #                            caught explicitly so it degrades to a clear skip reason
        #                            instead of a ValueError deep inside ProfiledProblem.evaluate.
        #   "no_valid_spacing_elite" elites loaded fine, but none is a valid (F<1e5) spacing-
        #                            oriented (lambda=0.95) candidate
        # Mirrors analyze_sec_6_1.layers_1_2's own trajectory-selection logic exactly, for the
        # "ok" path.
        cfg = C.get_model_config(cfm)
        tdir = Path(ROOT) / "work" / cfm / "training"
        fpath = tdir / f"{key}.pkl"
        if not fpath.exists():
            return "no_elites_file", {"path": str(fpath)}
        E = pickle.load(open(fpath, "rb"))["elites"]
        if E.shape[-1] != cfg["cf_dim"]:
            return "dim_mismatch", {"path": str(fpath), "E_last_dim": int(E.shape[-1]),
                                    "expected_cf_dim": cfg["cf_dim"]}
        tr = prep["trajs"][key]
        prob = S.ProfiledProblem(tr, cfm)
        U = E.reshape(-1, E.shape[-1])
        F, aux = prob.evaluate(U)
        lam_of = np.repeat(LAMBDAS, E.shape[1])
        valid = np.all(F < 1e5, axis=1)
        iS = np.where(valid & (lam_of == LAMBDAS[K_SPACING]))[0]
        if not len(iS):
            return "no_valid_spacing_elite", {}
        iS = iS[np.argmin(F[iS, 0])]
        beta = prob.to_beta(U[iS:iS + 1], aux[iS:iS + 1])[0]
        alpha = beta[cfg["cf_dim"]:]
        ve, sbar = float(tr.v_lead.mean()), float(tr.sp_obs.mean())
        qv, qa = fuel_sensitivity(tr, alpha, ve)
        sur = surrogate_targets(tr, qv, qa, lam=LAM)
        return "ok", (sur, ve, sbar, cfg)


    # --- Pre-flight audit: elites file availability & dimension match, BEFORE the expensive
    # loop below. An elite_last_dims_found that is neither [] nor [expected_cf_dim] means
    # some/all of that model's offline elites were generated by a different parameterisation
    # than the one currently in calibration_config.py (commonly: GHR elites fit before its
    # (c,m,l) reformulation) -- those trajectories cannot contribute to Task 1 for that model
    # until their elites are regenerated with the current run_spac.py / calibration_config.py.
    audit_rows = []
    for cfm in MODELS:
        cfg = C.get_model_config(cfm)
        keys = [k for k in prep["train"] if (cfm, k) in L2.index]
        tdir = Path(ROOT) / "work" / cfm / "training"
        n_missing, dims_seen = 0, {}
        for k in keys:
            fpath = tdir / f"{k}.pkl"
            if not fpath.exists():
                n_missing += 1
                continue
            d = int(pickle.load(open(fpath, "rb"))["elites"].shape[-1])
            dims_seen[d] = dims_seen.get(d, 0) + 1
        audit_rows.append(dict(cfm=cfm, n_keys_in_table4=len(keys), n_elites_missing=n_missing,
                               expected_cf_dim=cfg["cf_dim"], elite_last_dims_found=dims_seen))
    AUDIT = pd.DataFrame(audit_rows)
    with pd.option_context("display.width", 160):
        print("=== Pre-flight audit (elites file availability / dimension) ===")
        print(AUDIT.to_string(index=False))
    mismatched = [r for r in audit_rows
                  if any(d != r["expected_cf_dim"] for d in r["elite_last_dims_found"])]
    if mismatched:
        print("\nWARNING: the model(s) below have elites whose stored dimension does not match "
              "the CURRENT calibration_config.py cf_dim -- those trajectories will be skipped "
              "with status 'dim_mismatch' in the loop below, and will be ABSENT from the results "
              "for that model until their offline elites are regenerated under the current model:")
        for r in mismatched:
            print(f"  {r['cfm']}: found last-dim(s) {r['elite_last_dims_found']}, "
                  f"expected {r['expected_cf_dim']}")
    else:
        print("\nNo dimension mismatches found -- every available elites file matches the "
              "current calibration_config.py.")


    rows = []
    skip_counts = {cfm: {} for cfm in MODELS}
    rng_master = np.random.default_rng(RNG_SEED)
    t_start = time.perf_counter()
    for cfm in MODELS:
        keys = [k for k in prep["train"] if (cfm, k) in L2.index]
        n_done = 0
        for key in keys:
            status, payload = get_trajectory_surrogate(cfm, key, prep)
            if status != "ok":
                skip_counts[cfm][status] = skip_counts[cfm].get(status, 0) + 1
                continue
            sur, ve, sbar, cfg = payload
            dt = sur["dt"]
            row = L2.loc[(cfm, key)]

            enc = coefficient_range_discrete(cfm, ve, sbar, dt, cfg["cf_lb"], cfg["cf_ub"],
                                             _coefficients, _stable, n_samples=N_SAMPLES,
                                             rng=np.random.default_rng(rng_master.integers(2**32)))
            hbar, hmeta = h_bar_sup(cfm, ve, sbar, dt, cfg["cf_lb"], cfg["cf_ub"], _coefficients, _stable,
                                   _discrete_response, fmax=FMAX, n_fgrid=N_FGRID, n_samples=N_SAMPLES,
                                   rng=np.random.default_rng(rng_master.integers(2**32)))
            if not (np.isfinite(enc["s_lo"]) and np.isfinite(hbar)):
                continue
            res_b = B_Mlambda_discrete(sur, enc["s_lo"], enc["s_hi"], enc["c_lo"], enc["c_hi"], hbar)
            Lm, lm_meta = L_model_discrete(cfm, sur, enc["s_lo"], enc["s_hi"], enc["c_lo"], enc["c_hi"], ve, cfg["cf_lb"], cfg["cf_ub"], n_grid=N_GRID_LEVEL3)
            D_ind, dind_meta = D_independent_discrete(
                cfm, sur, ve, sbar, dt, cfg["cf_lb"], cfg["cf_ub"], _coefficients, _stable, _discrete_response,
                n_samples=N_SAMPLES_DIND, rng=np.random.default_rng(rng_master.integers(2**32)),
                n_random_refine=N_RANDOM_REFINE_DIND, n_iter_refine=N_ITER_REFINE_DIND,
                n_cem_refine=N_CEM_REFINE_DIND)

            Gamma_shared_raw = (float(row["D_half_min"]) - D_ind) if np.isfinite(D_ind) else np.nan

            numerical_min_obj = float(row["C_half"] + row["D_half_min"]) if np.isfinite(row["D_half_min"]) else np.nan
            rows.append(dict(
                cfm=cfm, key=key, regime=("smooth" if key[0] in "ABCDE" else "oscillatory"),
                ve=ve, sbar=sbar, dt=dt,
                C_fresh=sur["C"], C_half_table4=float(row["C_half"]),
                D_half_min_table4=float(row["D_half_min"]),
                numerical_min_obj=numerical_min_obj,
                s_lo=enc["s_lo"], s_hi=enc["s_hi"], c_lo=enc["c_lo"], c_hi=enc["c_hi"],
                frac_admissible=enc["frac_admissible"], h_bar=hbar, n_admissible_hbar=hmeta["n_admissible"],
                L_gain=res_b["L_gain"], L_shared=res_b["L_shared"], B=res_b["B"],
                L_model=Lm, D_independent=D_ind, Gamma_shared_raw=Gamma_shared_raw,
            ))
            n_done += 1
        print(f"{cfm:6s}: {n_done} trajectories done, skipped {dict(skip_counts[cfm])}  "
              f"({time.perf_counter()-t_start:.0f}s elapsed)")

    if any(skip_counts[cfm].get("dim_mismatch") for cfm in MODELS):
        print("\nNote: one or more models had trajectories skipped with 'dim_mismatch' -- see the "
              "pre-flight audit above for which model(s) and how many. Those are ABSENT below, not "
              "zero/invalid; regenerate that model's offline elites under the current "
              "calibration_config.py to include them.")

    R = pd.DataFrame(rows)
    R["C_mismatch_rel"] = (R.C_fresh - R.C_half_table4).abs() / R.C_half_table4.abs().clip(lower=1e-12)
    R["tightness_ratio"] = R.B / R.numerical_min_obj
    R["gap"] = R.numerical_min_obj - R.B
    R["rho_D"] = np.maximum(R.L_gain, R.L_shared) / R.D_half_min_table4.clip(lower=1e-300)
    R["L_level3_or_shared"] = np.fmax(R.L_shared, R.L_model)
    R["B_level3"] = R.C_fresh + np.fmax(R.L_gain, R["L_level3_or_shared"])
    R["tightness_ratio_level3"] = R.B_level3 / R.numerical_min_obj
    R["rho_D_L3"] = np.fmax(R.L_gain, R["L_level3_or_shared"]) / R.D_half_min_table4.clip(lower=1e-300)
    R["Gamma_shared"] = R["Gamma_shared_raw"].clip(lower=0)
    R.to_csv(OUT_DIR / "task1_bounds_v3_per_trajectory.csv", index=False)
    print(f"\n{len(R)} (model, trajectory) rows written to "
          f"{(OUT_DIR / 'task1_bounds_v3_per_trajectory.csv').resolve()}")

    print("\n=== Consistency check: freshly recomputed C vs. layer2_per_trajectory.csv's C_half ===")
    print(R.groupby("cfm").C_mismatch_rel.describe()[["mean", "50%", "max"]].round(6))
    bad = R[R.C_mismatch_rel > 1e-3]
    if len(bad):
        print(f"\nWARNING: {len(bad)} rows have >0.1% relative mismatch between freshly computed C and "
              "C_half -- check that this notebook's per-trajectory extraction (ProfiledProblem/"
              "fuel_sensitivity call pattern) still matches analyze_sec_6_1.layers_1_2 exactly.")
    else:
        print("\nAll rows match C_half to within 0.1% -- per-trajectory extraction is faithful.")

    print("\n=== Sanity: bound must never exceed the numerical estimate (B <= C_half + D_half_min) ===")
    viol = R[R.B > R.numerical_min_obj * 1.0001]
    print(f"{len(viol)} / {len(R)} rows violate B <= numerical_min_obj (should be 0; small floating-point "
          "slack of 0.01% is tolerated above)")

    print("\n=== Sanity: Level 3 must never be looser than Level 2 (L_model >= L_shared) ===")
    viol_l3 = R[R.L_model.notna() & (R.L_model < R.L_shared - 1e-9)]
    print(f"{len(viol_l3)} / {R.L_model.notna().sum()} rows (with a derived L_model) violate "
          "L_model >= L_shared (should be 0)")

    print("\n=== Sanity: Level-3 bound must never be looser than the Level-2 bound (B_level3 >= B) ===")
    viol_b3 = R[R.B_level3 < R.B - 1e-9]
    print(f"{len(viol_b3)} / {len(R)} rows violate B_level3 >= B (should be 0)")

    print("\n=== Informational: raw Gamma_shared (D_joint - D_ind, both themselves numerical estimates) ===")
    _has_dind = R.Gamma_shared_raw.notna()
    _neg = R[_has_dind & (R.Gamma_shared_raw < 0)]
    _rel_gap = (R.D_independent - R.D_half_min_table4) / R.D_half_min_table4.abs().clip(lower=1e-300)
    print(f"{len(_neg)} / {_has_dind.sum()} rows have a negative RAW estimate (D_ind numerically came out "
          "above D_joint=D_half_min_table4 for that trajectory). This is NOT a violation of the (provably "
          "true) Gamma_shared>=0 inequality -- D_joint comes from d_min_search's own optimizer and D_ind "
          "from D_independent_discrete above, two INDEPENDENT numerical searches with independent search "
          "noise/budgets, so one can outperform the other on any single trajectory (see task1_core_v3's "
          "module docstring, point 5). Largest observed relative gap (D_ind vs. D_joint): "
          f"{_rel_gap.abs().max():.2%}. The headline `Gamma_shared` column reported from here on is "
          "floor-clipped at 0 (the proven true lower bound); `Gamma_shared_raw` keeps the unclipped "
          "difference for diagnosis.")



    summary = R.groupby("cfm").agg(
        n=("key", "count"),
        B_median=("B", "median"),
        B_level3_median=("B_level3", "median"),
        numerical_min_obj_median=("numerical_min_obj", "median"),
        tightness_ratio_median=("tightness_ratio", "median"),
        tightness_ratio_level3_median=("tightness_ratio_level3", "median"),
        rho_D_median=("rho_D", "median"),
        rho_D_L3_median=("rho_D_L3", "median"),
        L_gain_median=("L_gain", "median"),
        L_shared_median=("L_shared", "median"),
        L_model_median=("L_model", "median"),
        share_rows_L_shared_binds=("L_shared", lambda s: float((s >= R.loc[s.index, "L_gain"]).mean())),
        share_rows_L_model_binds=("L_model", lambda s: (float((s >= R.loc[s.index, "L_gain"]).mean())
                                                         if s.notna().any() else np.nan)),
        D_independent_median=("D_independent", "median"),
        Gamma_shared_median=("Gamma_shared", "median"),
        Gamma_shared_raw_median=("Gamma_shared_raw", "median"),
        h_bar_median=("h_bar", "median"),
        frac_admissible_median=("frac_admissible", "median"),
    ).reindex(["idm", "gipps", "ovm", "ghr"])
    summary.to_csv(OUT_DIR / "task1_bounds_v3_summary_by_model.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(summary)
    print("\ntightness_ratio(_level3) = B(_level3) / (C_half+D_half_min)   -- overall bound validity/"
          "tightness, Level 2 vs. Level 3")
    print("rho_D / rho_D_L3         = max(L_gain, L_shared|L_model) / D_half_min   -- CF-structural share "
          "only, C_half removed from both sides (see markdown note above the main loop); rho_D_L3 is NaN "
          "only on the rare row where L_model itself is NaN (no admissible point in that model's box at "
          "this trajectory's v_e, e.g. IDM with v_e >= v_max_ub)")
    print("Gamma_shared_median      = median(max(0, D_half_min - D_independent))   -- the 'sharing cost': "
          "how much of D_half_min comes from having to use ONE theta for every frequency, as distinct from "
          "the CF functional form itself (already measured by L_gain/L_shared/L_model); floor-clipped at 0, "
          "the proven true lower bound -- see the informational check above the summary")
    print("Gamma_shared_raw_median  = median(D_half_min - D_independent), UNCLIPPED   -- can be negative "
          "for individual trajectories (two independent numerical searches; not a bug, see above); kept for "
          "transparency, not the recommended headline number")




# ----- Task 3 runner -----
def run_task3(root=None, prep="work/prep.pkl"):
    import sys, pickle, time
    from pathlib import Path
    import numpy as np
    import pandas as pd

    PREP = prep  # overridable via the run_* function parameter

    def _find_repo_root(markers=("work/prep.pkl", "code/calibration_config.py"), max_up=4):
        p = Path.cwd().resolve()
        for _ in range(max_up + 1):
            if all((p / m).exists() for m in markers):
                return p
            if p.parent == p:
                break
            p = p.parent
        return None

    _auto_root = _find_repo_root()
    ROOT = root if root is not None else (str(_auto_root) if _auto_root is not None else ".")
    print(f"cwd = {Path.cwd()}")
    print(f"ROOT = {ROOT!r}" + ("  (auto-detected)" if _auto_root is not None else
          "  (auto-detection FAILED -- falling back to '.'; set ROOT manually below if this is wrong)"))

    CODE_DIR = str(Path(ROOT) / "code")
    sys.path.insert(0, CODE_DIR)
    import calibration_config as C
    import SPAC as S
    from spectral_roles import _coefficients, _discrete_response, _stable
                                    # K_SPACING, PHASE1_ARMS

    MODELS = ["idm", "gipps", "ovm", "ghr"]
    PREF_LAMBDAS = np.asarray(C.PREF_LAMBDAS, dtype=float)
    SEEDS = [0, 1, 2]
    FINAL_BUDGET = C.DEFAULT_EVAL_BUDGET
    N_SAMPLES = 80_000
    N_FGRID = 200
    N_GRID_LEVEL3 = 4000
    FMAX = C.F_MAX
    RNG_SEED = 0
    EPS_S_GRID = np.geomspace(1e-3, 5.0, 200)  # shared across models for a simple, comparable
                                                # panel layout; a real model's own ell/archive
                                                # magnitudes may make part of this range
                                                # uninformative (flat) for that model -- the
                                                # log x-axis in the figure below is chosen so
                                                # that is visible rather than hidden, rather
                                                # than silently picking a per-model range that
                                                # happens to look nicer.

    RESULTS_DIR = Path(ROOT) / "results_spac" / "section6" / "6_1"
    OUT_DIR = RESULTS_DIR  # merged: Task 1/3 outputs now land in the same 6_1 folder as Section 6.1's own tables/figures
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("results (Table 4 source) dir:", RESULTS_DIR.resolve())
    print("output dir:", OUT_DIR.resolve())



    prep_path = Path(ROOT) / PREP if not Path(PREP).is_absolute() else Path(PREP)
    prep = pickle.load(open(prep_path, "rb"))
    L2 = pd.read_csv(RESULTS_DIR / "layer2_per_trajectory.csv").set_index(["cfm", "key"])
    print(f"{len(prep['train'])} training and {len(prep['val'])} held-out trajectories")
    if not prep["val"]:
        print("NOTE: no held-out trajectories in prep['val'] -- U_M(eps_s) will be +inf "
              "everywhere for every model (no archives to look for). L_M(eps_s) is unaffected.")



    def get_trajectory_surrogate_grid(cfm, key, prep):
        # Same status strings as Task 1/2's get_trajectory_surrogate: "ok" / "no_elites_file" /
        # "dim_mismatch" / "no_valid_spacing_elite". payload on "ok" = (sur_by_lambda, ve, sbar, cfg).
        cfg = C.get_model_config(cfm)
        tdir = Path(ROOT) / "work" / cfm / "training"
        fpath = tdir / f"{key}.pkl"
        if not fpath.exists():
            return "no_elites_file", {"path": str(fpath)}
        E = pickle.load(open(fpath, "rb"))["elites"]
        if E.shape[-1] != cfg["cf_dim"]:
            return "dim_mismatch", {"path": str(fpath), "E_last_dim": int(E.shape[-1]),
                                    "expected_cf_dim": cfg["cf_dim"]}
        tr = prep["trajs"][key]
        prob = S.ProfiledProblem(tr, cfm)
        U = E.reshape(-1, E.shape[-1])
        F, aux = prob.evaluate(U)
        lam_of = np.repeat(LAMBDAS, E.shape[1])
        valid = np.all(F < 1e5, axis=1)
        iS = np.where(valid & (lam_of == LAMBDAS[K_SPACING]))[0]
        if not len(iS):
            return "no_valid_spacing_elite", {}
        iS = iS[np.argmin(F[iS, 0])]
        beta = prob.to_beta(U[iS:iS + 1], aux[iS:iS + 1])[0]
        alpha = beta[cfg["cf_dim"]:]
        ve, sbar = float(tr.v_lead.mean()), float(tr.sp_obs.mean())
        qv, qa = fuel_sensitivity(tr, alpha, ve)
        sur_by_lambda = {float(lam): surrogate_targets(tr, qv, qa, lam=float(lam))
                         for lam in PREF_LAMBDAS}
        return "ok", (sur_by_lambda, ve, sbar, cfg)


    ell_rows = {}   # (cfm,key) -> ell_Mlambda_grid(...) output dict
    skip_counts = {cfm: {} for cfm in MODELS}
    rng_master = np.random.default_rng(RNG_SEED)
    t_start = time.perf_counter()
    for cfm in MODELS:
        keys = [k for k in prep["train"] if (cfm, k) in L2.index]
        n_done = 0
        for key in keys:
            status, payload = get_trajectory_surrogate_grid(cfm, key, prep)
            if status != "ok":
                skip_counts[cfm][status] = skip_counts[cfm].get(status, 0) + 1
                continue
            sur_by_lambda, ve, sbar, cfg = payload
            dt = next(iter(sur_by_lambda.values()))["dt"]

            enc = coefficient_range_discrete(cfm, ve, sbar, dt, cfg["cf_lb"], cfg["cf_ub"],
                                             _coefficients, _stable, n_samples=N_SAMPLES,
                                             rng=np.random.default_rng(rng_master.integers(2**32)))
            hbar, hmeta = h_bar_sup(cfm, ve, sbar, dt, cfg["cf_lb"], cfg["cf_ub"], _coefficients, _stable,
                                   _discrete_response, fmax=FMAX, n_fgrid=N_FGRID, n_samples=N_SAMPLES,
                                   rng=np.random.default_rng(rng_master.integers(2**32)))
            if not (np.isfinite(enc["s_lo"]) and np.isfinite(hbar)):
                continue
            out = ell_Mlambda_grid(cfm, sur_by_lambda, enc["s_lo"], enc["s_hi"], enc["c_lo"], enc["c_hi"],
                                   hbar, ve, cfg["cf_lb"], cfg["cf_ub"], n_grid_level3=N_GRID_LEVEL3)
            ell_rows[(cfm, key)] = out
            n_done += 1
        print(f"{cfm:6s}: {n_done} trajectories done, skipped {dict(skip_counts[cfm])}  "
              f"({time.perf_counter()-t_start:.0f}s elapsed)")

    if any(skip_counts[cfm].get("dim_mismatch") for cfm in MODELS):
        print("\nNote: one or more models had trajectories skipped with 'dim_mismatch' -- same "
              "meaning as in task1_analytical_bounds_v3.ipynb's own pre-flight audit: that "
              "model's offline elites are stale relative to the current calibration_config.py.")

    LAM_GRID = next(iter(ell_rows.values()))["lam"] if ell_rows else PREF_LAMBDAS

    ell_by_model = {}
    for cfm in MODELS:
        arrs = [v["ell"] for (m, k), v in ell_rows.items() if m == cfm]
        ell_by_model[cfm] = np.min(np.vstack(arrs), axis=0) if arrs else None

    L_M = {cfm: (L_M_curve(EPS_S_GRID, LAM_GRID, ell_by_model[cfm])
                 if ell_by_model[cfm] is not None else None)
           for cfm in MODELS}

    FRONTS, archive_audit = load_phase1_fronts(ROOT, MODELS, prep["val"], PHASE1_ARMS, SEEDS,
                                               FINAL_BUDGET, nondominated_fn=S.nondominated)
    AUDIT = pd.DataFrame(archive_audit)
    if len(AUDIT):
        agg = AUDIT.groupby("cfm").agg(held_out_keys_requested=("key", "count"),
                                       keys_with_any_archive=("runs_found", lambda v: int((v > 0).sum())),
                                       runs_found_total=("runs_found", "sum"),
                                       runs_expected_per_key=("runs_expected", "max"))
        with pd.option_context("display.width", 160):
            print("=== Phase-1 archive coverage (held-out set) ===")
            print(agg.reindex(MODELS))
    AUDIT.to_csv(OUT_DIR / "archive_audit_per_key.csv", index=False)

    achieved = {}   # cfm -> (J_S, J_F) pooled raw achieved points, for the validity check + scatter
    U_M = {}
    for cfm in MODELS:
        J_S, J_F = pool_fronts_for_model(FRONTS, cfm, kind="all")
        achieved[cfm] = (J_S, J_F)
        U_M[cfm] = U_M_curve(EPS_S_GRID, J_S, J_F)
        n_keys_cov = sum(1 for (m, _k) in FRONTS if m == cfm)
        print(f"{cfm:6s}: {len(J_S):3d} pooled archive points across {n_keys_cov} held-out "
              f"trajector{'y' if n_keys_cov == 1 else 'ies'} with coverage")



    print("=== Sanity: no achieved (J_S,J_F) point may fall below sqrt(L_M(J_S)) ===")
    for cfm in MODELS:
        J_S, J_F = achieved[cfm]
        if not len(J_S) or ell_by_model[cfm] is None:
            print(f"  {cfm:6s}: skipped (no archive points and/or no L_M -- nothing to check)")
            continue
        L_at_points = L_M_curve(J_S, LAM_GRID, ell_by_model[cfm])
        viol = J_F < np.sqrt(np.maximum(L_at_points, 0.0)) - 1e-9
        print(f"  {cfm:6s}: {int(viol.sum())} / {len(J_S)} points violate the bound  "
              f"({'PASS' if not viol.any() else 'FAIL'})")
        assert not viol.any(), f"{cfm}: an achieved point fell inside the provably-excluded region"



    probe_eps_s = np.geomspace(EPS_S_GRID.min(), EPS_S_GRID.max(), 6)
    rows = []
    for cfm in MODELS:
        if ell_by_model[cfm] is None:
            continue
        Lp = L_M_curve(probe_eps_s, LAM_GRID, ell_by_model[cfm])
        Up = U_M_curve(probe_eps_s, *achieved[cfm])
        for es, l, u in zip(probe_eps_s, Lp, Up):
            rows.append(dict(cfm=cfm, eps_s=es, L_M=l, U_M=u,
                             sqrt_L_M=np.sqrt(max(l, 0.0)), sqrt_U_M=np.sqrt(u)))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "task3_bounds_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(summary.pivot(index="eps_s", columns="cfm", values=["sqrt_L_M", "sqrt_U_M"]))


# ----- Task 3 (preference-dependent) runner -----
def run_task3_preference_dependent(root=None, prep="work/prep.pkl"):

    import sys, pickle, time
    from pathlib import Path
    import numpy as np
    import pandas as pd

    PREP = prep  # overridable via the run_* function parameter

    def _find_repo_root(markers=("work/prep.pkl", "code/calibration_config.py"), max_up=4):
        p = Path.cwd().resolve()
        for _ in range(max_up + 1):
            if all((p / m).exists() for m in markers):
                return p
            if p.parent == p:
                break
            p = p.parent
        return None

    _auto_root = _find_repo_root()
    ROOT = root if root is not None else (str(_auto_root) if _auto_root is not None else ".")
    print(f"cwd = {Path.cwd()}")
    print(f"ROOT = {ROOT!r}" + ("  (auto-detected)" if _auto_root is not None else
          "  (auto-detection FAILED -- falling back to '.'; set ROOT manually below if this is wrong)"))

    CODE_DIR = str(Path(ROOT) / "code")
    sys.path.insert(0, CODE_DIR)
    import calibration_config as C
    import SPAC as S
    from spectral_roles import _coefficients, _discrete_response, _stable
                                    # K_SPACING, PHASE1_ARMS

    MODELS = ["idm", "gipps", "ovm", "ghr"]
    PREF_LAMBDAS = np.asarray(C.PREF_LAMBDAS, dtype=float)
    SEEDS = [0, 1, 2]
    FINAL_BUDGET = C.DEFAULT_EVAL_BUDGET
    N_SAMPLES = 80_000
    N_FGRID = 200
    N_GRID_LEVEL3 = 4000
    FMAX = C.F_MAX
    RNG_SEED = 0
    # Prefer a small matched experiment before extending to the full training set.
    # Set to None to use all 119 available training keys (computationally expensive).
    N_LOCAL_KEYS = 2
    N_LOCAL_SOBOL = 16384
    N_LOCAL_REFINE_STARTS = 1
    N_LOCAL_REFINE_MAXITER = 70
    RUN_EXPLORATORY_NONLINEAR_REFERENCE = False
    EPS_S_GRID = np.geomspace(1e-3, 5.0, 200)  # shared across models for a simple, comparable
                                                # panel layout; a real model's own ell/archive
                                                # magnitudes may make part of this range
                                                # uninformative (flat) for that model -- the
                                                # log x-axis in the figure below is chosen so
                                                # that is visible rather than hidden, rather
                                                # than silently picking a per-model range that
                                                # happens to look nicer.

    RESULTS_DIR = Path(ROOT) / "results_spac" / "section6" / "6_1"
    OUT_DIR = RESULTS_DIR  # merged: Task 1/3 outputs now land in the same 6_1 folder as Section 6.1's own tables/figures
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("results (Table 4 source) dir:", RESULTS_DIR.resolve())
    print("output dir:", OUT_DIR.resolve())



    prep_path = Path(ROOT) / PREP if not Path(PREP).is_absolute() else Path(PREP)
    prep = pickle.load(open(prep_path, "rb"))
    L2 = pd.read_csv(RESULTS_DIR / "layer2_per_trajectory.csv").set_index(["cfm", "key"])
    print(f"{len(prep['train'])} training and {len(prep['val'])} held-out trajectories")
    if not prep["val"]:
        print("NOTE: no held-out trajectories in prep['val'] -- U_M(eps_s) will be +inf "
              "everywhere for every model (no archives to look for). L_M(eps_s) is unaffected.")



    def get_trajectory_surrogate_grid(cfm, key, prep):
        # Same status strings as Task 1/2's get_trajectory_surrogate: "ok" / "no_elites_file" /
        # "dim_mismatch" / "no_valid_spacing_elite". payload on "ok" = (sur_by_lambda, ve, sbar, cfg, qv, qa).
        cfg = C.get_model_config(cfm)
        tdir = Path(ROOT) / "work" / cfm / "training"
        fpath = tdir / f"{key}.pkl"
        if not fpath.exists():
            return "no_elites_file", {"path": str(fpath)}
        E = pickle.load(open(fpath, "rb"))["elites"]
        if E.shape[-1] != cfg["cf_dim"]:
            return "dim_mismatch", {"path": str(fpath), "E_last_dim": int(E.shape[-1]),
                                    "expected_cf_dim": cfg["cf_dim"]}
        tr = prep["trajs"][key]
        prob = S.ProfiledProblem(tr, cfm)
        U = E.reshape(-1, E.shape[-1])
        F, aux = prob.evaluate(U)
        lam_of = np.repeat(LAMBDAS, E.shape[1])
        valid = np.all(F < 1e5, axis=1)
        iS = np.where(valid & (lam_of == LAMBDAS[K_SPACING]))[0]
        if not len(iS):
            return "no_valid_spacing_elite", {}
        iS = iS[np.argmin(F[iS, 0])]
        beta = prob.to_beta(U[iS:iS + 1], aux[iS:iS + 1])[0]
        alpha = beta[cfg["cf_dim"]:]
        ve, sbar = float(tr.v_lead.mean()), float(tr.sp_obs.mean())
        qv, qa = fuel_sensitivity(tr, alpha, ve)
        sur_by_lambda = {float(lam): surrogate_targets(tr, qv, qa, lam=float(lam))
                         for lam in PREF_LAMBDAS}
        return "ok", (sur_by_lambda, ve, sbar, cfg, qv, qa)



    ell_rows = {}   # (cfm,key) -> existing ell_Mlambda_grid(...) output dict
    sur_grid_by_key = {}  # (cfm,key) -> the same fixed-phi frequency targets
    case_meta = {}        # (cfm,key) -> (ve,sbar,cfg,qv,qa)
    skip_counts = {cfm: {} for cfm in MODELS}
    rng_master = np.random.default_rng(RNG_SEED)
    t_start = time.perf_counter()
    for cfm in MODELS:
        keys = [k for k in prep["train"] if (cfm, k) in L2.index]
        if N_LOCAL_KEYS is not None and len(keys) > N_LOCAL_KEYS:
            positions = np.unique(np.linspace(0, len(keys)-1, N_LOCAL_KEYS, dtype=int))
            keys = [keys[int(i)] for i in positions]
        print(f"{cfm}: matched local keys = {keys}")
        n_done = 0
        for key in keys:
            status, payload = get_trajectory_surrogate_grid(cfm, key, prep)
            if status != "ok":
                skip_counts[cfm][status] = skip_counts[cfm].get(status, 0) + 1
                continue
            sur_by_lambda, ve, sbar, cfg, qv, qa = payload
            dt = next(iter(sur_by_lambda.values()))["dt"]

            enc = coefficient_range_discrete(cfm, ve, sbar, dt, cfg["cf_lb"], cfg["cf_ub"],
                                             _coefficients, _stable, n_samples=N_SAMPLES,
                                             rng=np.random.default_rng(rng_master.integers(2**32)))
            hbar, hmeta = h_bar_sup(cfm, ve, sbar, dt, cfg["cf_lb"], cfg["cf_ub"], _coefficients, _stable,
                                   _discrete_response, fmax=FMAX, n_fgrid=N_FGRID, n_samples=N_SAMPLES,
                                   rng=np.random.default_rng(rng_master.integers(2**32)))
            if not (np.isfinite(enc["s_lo"]) and np.isfinite(hbar)):
                continue
            out = ell_Mlambda_grid(cfm, sur_by_lambda, enc["s_lo"], enc["s_hi"], enc["c_lo"], enc["c_hi"],
                                   hbar, ve, cfg["cf_lb"], cfg["cf_ub"], n_grid_level3=N_GRID_LEVEL3)
            ell_rows[(cfm, key)] = out
            sur_grid_by_key[(cfm, key)] = sur_by_lambda
            case_meta[(cfm, key)] = (ve, sbar, cfg, qv, qa)
            n_done += 1
        print(f"{cfm:6s}: {n_done} trajectories done, skipped {dict(skip_counts[cfm])}  "
              f"({time.perf_counter()-t_start:.0f}s elapsed)")

    if any(skip_counts[cfm].get("dim_mismatch") for cfm in MODELS):
        print("\nNote: one or more models had trajectories skipped with 'dim_mismatch' -- same "
              "meaning as in task1_analytical_bounds_v3.ipynb's own pre-flight audit: that "
              "model's offline elites are stale relative to the current calibration_config.py.")


    from scipy.stats import qmc
    from scipy.optimize import minimize
    import warnings


    def local_spectral_targets(tr, qv, qa, sur):
        """
            Reconstruct EXACT selected-frequency terms of surrogate_targets.
        """
        dt = float(np.median(np.diff(tr.t)))
        u, s, fuel = tr.v_lead[1:], tr.sp_obs[1:], tr.fuel_obs[1:]
        n = len(u)
        U, So, Fj = (np.fft.rfft(x) * 2.0 / n for x in (u, s, fuel))
        f_all = np.fft.rfftfreq(n, dt)
        f = np.asarray(sur["f"], dtype=float)
        idx = np.searchsorted(f_all, f)
        if not (np.all(idx < len(f_all)) and np.allclose(f_all[idx], f, rtol=1e-9, atol=1e-12)):
            raise ValueError("Frequency mismatch against surrogate_targets")
        z = np.exp(2j * np.pi * f * dt)
        T = 0.5 * dt * (z + 1) / (z - 1)
        Q = qv + qa * (1 - 1 / z) / dt
        with np.errstate(divide="ignore", invalid="ignore"):
            HS = 1.0 - So[idx] / (T * U[idx])
            HF = Fj[idx] / (Q * U[idx])
        wS = np.abs(T * U[idx]) ** 2 / (2.0 * np.mean(s ** 2))
        wF = np.abs(Q * U[idx]) ** 2 / (2.0 * np.mean(fuel ** 2))
        if not (np.isfinite(HS).all() and np.isfinite(HF).all()
                and np.isfinite(wS).all() and np.isfinite(wF).all()):
            raise ValueError("Nonfinite local targets; inspect leader excitation or fuel sensitivities")
        return dict(f=f, dt=dt, HS=HS, HF=HF, wS=wS, wF=wF)


    def local_cf_coefficients(cfm, U, ve, sbar, dt, cfg):
        """Exact same coefficient/stability policy as d_min_search and Task 1."""
        U = np.atleast_2d(np.asarray(U, dtype=float))
        cf = cfg["cf_lb"] + np.clip(U, 0, 1) * (cfg["cf_ub"] - cfg["cf_lb"])
        if cfm == "ghr":
            ks = np.zeros(len(cf)); kv = np.zeros(len(cf))
            kd = cf[:, 0] * max(ve, C.GHR_V_FLOOR) ** cf[:, 1] / max(sbar, .01) ** cf[:, 2]
            ok = np.isfinite(kd) & (kd > 0) & (kd * dt < 2)
        else:
            _, ks, kv, kd, ok = _coefficients(cf, cfm, ve)
            ok = ok & (ks > 0) & (kv + kd > 0)
            stable = np.zeros(len(cf), dtype=bool)
            valid = np.where(ok)[0]
            if len(valid):
                stable[valid] = _stable(ks[valid], kv[valid], kd[valid], dt)
            ok &= stable
        return ks, kv, kd, ok


    def evaluate_local_pair(cfm, U, target, ve, sbar, cfg, chunk=2048):
        U = np.atleast_2d(np.asarray(U, float))
        S2, F2 = np.full(len(U), np.inf), np.full(len(U), np.inf)
        for start in range(0, len(U), chunk):
            stop = min(start + chunk, len(U))
            ks, kv, kd, ok = local_cf_coefficients(cfm, U[start:stop], ve, sbar, target["dt"], cfg)
            if not np.any(ok):
                continue
            hh = _discrete_response(target["f"], target["dt"], ks[ok], kv[ok], kd[ok])
            with np.errstate(invalid="ignore", over="ignore"):
                sv = np.sum(target["wS"][None, :] * abs(hh - target["HS"][None, :])**2, axis=1)
                fv = np.sum(target["wF"][None, :] * abs(hh - target["HF"][None, :])**2, axis=1)
            ix = np.arange(start, stop)[ok]
            S2[ix], F2[ix] = sv, fv
        return S2, F2


    def check_surrogate_identity(cfm, key, target, sur_by_lambda, U, ve, sbar, cfg, rtol=1e-6):
        S2, F2 = evaluate_local_pair(cfm, U, target, ve, sbar, cfg)
        ks, kv, kd, ok = local_cf_coefficients(cfm, U, ve, sbar, target["dt"], cfg)
        valid = np.where(ok & np.isfinite(S2) & np.isfinite(F2))[0][:8]
        if not len(valid):
            raise ValueError(f"No stable CF responses for {cfm}/{key}")
        h = _discrete_response(target["f"], target["dt"], ks[valid], kv[valid], kd[valid])
        for lam, sur in sur_by_lambda.items():
            expected = sur["C"] + np.sum(sur["r"][None,:] * abs(h-sur["z"][None,:])**2, axis=1)
            actual = lam*S2[valid]+(1-lam)*F2[valid]
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-9,
                                       err_msg=f"Local objective mismatch at {cfm}/{key}, lambda={lam}")
        return len(valid)


    def generate_local_front(cfm, key, target, meta, seed=0, n_sobol=N_LOCAL_SOBOL, n_starts=N_LOCAL_REFINE_STARTS):
        ve, sbar, cfg, _, _ = meta
        dim = len(cfg["cf_lb"])
        sobol = qmc.Sobol(d=dim, scramble=True, seed=int(seed))
        U = sobol.random_base2(int(np.ceil(np.log2(max(2, n_sobol)))))[:n_sobol]
        S2, F2 = evaluate_local_pair(cfm, U, target, ve, sbar, cfg)
        ok = np.isfinite(S2) & np.isfinite(F2)
        if not np.any(ok):
            raise RuntimeError(f"No feasible local CF parameter sampled: {cfm}/{key}")
        U0, s0, f0 = U[ok], S2[ok], F2[ok]
        candidates = [U0]
        refinement_grid = np.unique(np.concatenate(([0.0, 1.0], PREF_LAMBDAS)))
        if n_starts > 0:
            for lam in refinement_grid:
                order = np.argsort(lam * s0 + (1-lam) * f0)
                for start_idx in order[:n_starts]:
                    x0 = U0[start_idx]
                    def objective(x):
                        s, f = evaluate_local_pair(cfm, x[None, :], target, ve, sbar, cfg)
                        value = lam*s[0] + (1-lam)*f[0]
                        return float(value) if np.isfinite(value) else 1e9
                    res = minimize(objective, x0, method="Powell",
                                   bounds=[(0.0, 1.0)]*dim,
                                   options={"maxiter": N_LOCAL_REFINE_MAXITER,
                                            "xtol": 3e-4, "ftol": 3e-5})
                    candidates.append(np.atleast_2d(res.x))
        Uall = np.vstack(candidates)
        Sall, Fall = evaluate_local_pair(cfm, Uall, target, ve, sbar, cfg)
        ok = np.isfinite(Sall) & np.isfinite(Fall)
        Pall = np.column_stack((Sall[ok], Fall[ok]))
        if len(Pall) == 0:
            raise RuntimeError(f"No feasible local Pareto candidates: {cfm}/{key}")
        nd = S.nondominated(Pall)   # user project's exact 2-D nondominated filter
        Pfront = Pall[nd]
        return dict(all=Pall, front=Pfront, n_feasible=len(Pall),
                    n_front=len(Pfront), n_random_feasible=int(np.sum(np.isfinite(S2)&np.isfinite(F2))),
                    param_candidates=Uall[ok])


    LOCAL_CASES = {}
    local_summary_rows = []
    local_curve_rows = []
    local_point_rows = []
    for case_index, ((cfm, key), bound) in enumerate(ell_rows.items()):
        meta = case_meta[(cfm, key)]
        ve, sbar, cfg, qv, qa = meta
        surs = sur_grid_by_key[(cfm, key)]
        target = local_spectral_targets(prep["trajs"][key], qv, qa, next(iter(surs.values())))
        front = generate_local_front(cfm, key, target, meta, seed=RNG_SEED+case_index)
        # Identity check: local objectives must decompose into C_lambda + D_lambda.
        cf_feasible = front["param_candidates"][:16]
        nchecked = check_surrogate_identity(cfm, key, target, surs, cf_feasible, ve, sbar, cfg)
        ell = bound["ell"]
        lam = bound["lam"]
        # Per-trajectory bounds and achievable local front, both in S^H/F^H units (squared).
        L = L_M_curve(EPS_S_GRID, lam, ell)
        J_S = np.sqrt(front["front"][:, 0]); J_F = np.sqrt(front["front"][:, 1])
        U = U_M_curve(EPS_S_GRID, J_S, J_F)
        L_at_all = L_M_curve(np.sqrt(front["all"][:,0]), lam, ell)
        violation_margin = L_at_all - front["all"][:,1]
        nviol = int((violation_margin > 1e-8).sum())
        max_violation = float(max(0., violation_margin.max()))
        mask = np.isfinite(U) & np.isfinite(L)
        gap = np.sqrt(U[mask]) - np.sqrt(np.maximum(0,L[mask]))
        LOCAL_CASES[(cfm,key)] = dict(front=front, bound=bound, target=target,
                                      L=L, U=U, n_viol=nviol)
        local_summary_rows.append(dict(cfm=cfm, key=key,
            n_feasible=front["n_feasible"], n_front=front["n_front"],
            n_identity_samples=nchecked, n_bound_violations=nviol,
            max_violation_margin=max_violation,
            median_nrmse_gap=float(np.median(gap)) if len(gap) else np.nan,
            min_nrmse_gap=float(np.min(gap)) if len(gap) else np.nan,
            fraction_eps_with_archive=float(mask.mean()),
            min_local_spacing=float(J_S.min()),
            min_local_fuel=float(J_F.min())))
        for e, ll, uu in zip(EPS_S_GRID, L, U):
            local_curve_rows.append(dict(cfm=cfm,key=key,eps_s=e,L_local=ll,U_local=uu,
                sqrt_L_local=np.sqrt(max(ll,0.)),sqrt_U_local=np.sqrt(uu)))
        for idx,(ss,ff) in enumerate(front["front"]):
            local_point_rows.append(dict(cfm=cfm,key=key,idx=idx,S_local=ss,F_local=ff,
                spacing_nrmse=np.sqrt(ss),fuel_nrmse=np.sqrt(ff)))
        status = "NO OBSERVED VIOLATIONS" if not nviol else "VIOLATIONS—CHECK BOUND ASSUMPTIONS"
        print(f"{cfm}/{key}: {front['n_feasible']} feasible, {front['n_front']} nondominated, "
              f"{nviol} bound violations; median gap={np.median(gap) if len(gap) else np.nan:.4g}  [{status}]")

    LOCAL_SUMMARY = pd.DataFrame(local_summary_rows)
    LOCAL_CURVES = pd.DataFrame(local_curve_rows)
    LOCAL_POINTS = pd.DataFrame(local_point_rows)
    LOCAL_SUMMARY.to_csv(OUT_DIR / "task3_local_front_summary.csv",index=False)
    LOCAL_CURVES.to_csv(OUT_DIR / "task3_local_curve_points.csv",index=False)
    LOCAL_POINTS.to_csv(OUT_DIR / "task3_local_pareto_points.csv",index=False)
    print(LOCAL_SUMMARY.to_string(index=False))
    if LOCAL_SUMMARY.n_bound_violations.sum():
        warnings.warn("The evaluated bound has numerical violations on matched local feasible points. "
                      "Do not describe this exclusion curve as a valid lower bound without resolving them.")




    if RUN_EXPLORATORY_NONLINEAR_REFERENCE:
        FRONTS, archive_audit = load_phase1_fronts(ROOT, MODELS, prep["val"],
                                    PHASE1_ARMS, SEEDS, FINAL_BUDGET,
                                    nondominated_fn=S.nondominated)
        pd.DataFrame(archive_audit).to_csv(OUT_DIR/"exploratory_nonlinear_archive_audit.csv", index=False)


if __name__ == "__main__":
    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument("--root", default=".")
    _p.add_argument("--prep", default="work/prep.pkl")
    _known, _ = _p.parse_known_args()

    main()

    print("\n=== Running Task 1 (v3) ===", flush=True)
    run_task1_v3(root=_known.root, prep=_known.prep)
    print("\n=== Running Task 3 ===", flush=True)
    run_task3(root=_known.root, prep=_known.prep)
    print("\n=== Running Task 3 (preference-dependent) ===", flush=True)
    run_task3_preference_dependent(root=_known.root, prep=_known.prep)
