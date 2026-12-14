"""
SPAC experiments in the SAPC_Two_Stage_Code architecture.

SPAC = exact fuel profiling + D-CEM + descriptor-conditioned prior (initialization)
       + frequency-response screening (first 1,000 simulations, spacing-weighted
         subproblems) + spectral-admissibility penalty (every iteration).
Objectives: raw spacing NRMSE and raw fuel-rate NRMSE (unchanged).

Phase 1  main comparison  (20,000 simulations)
Phase 2  prior/descriptor ablation with the full SPAC pipeline (5,000 simulations)
Phase 3  spectral-module ablation (5,000 simulations)
spac_full is always run with the Phase 1 budget and reused by Phases 2 and 3.

All arms use the same evaluator (profiled or full-parameter VT-CPFM-1 kernel that
also accumulates acceleration band powers), so admissibility can be assessed for every
evaluated candidate of every method with the same criterion. Objective values are
identical to the original kernels.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
from scipy import signal, stats

import calibration_config as C
import numba_joint_kernel as K
import profiled_kernel as PK
import SPAC as S
import spectral_constraint as SC
from baselines import nsga2_search
from moead_baseline import moead_search
from spac_search import spac_dcem
from spectral_roles import ResponseProxy

CPS_ALL = [200, 500, 1000, 2000, 5000, 10000, 20000]
KIN_CPS = {1000, 2000, 5000, 20000}
PHASE_BUDGET = {1: 20000, 2: 5000, 3: 5000, 4: 5000}
PHASE_ARMS = {
    1: ["spac_full", "nsga2_full", "nsga2_prof", "moead_full", "moead_prof",
        "dcem_full", "dcem_uniform"],
    2: ["spac_full", "spac_noprior", "prior_pop", "no_spectrum", "time_only",
        "spectral_only", "lf_only", "hf_only", "shuffled_spectrum", "spectral_conditioning"],
    3: ["spac_full", "spac_core", "spac_no_screen", "spac_no_adm", "spac_eq_screen",
        "spac_band2"],
}
ALIASES = {"dcem_prof": "dcem_uniform"}
_SP = dict(engine="spac", full=False, screen="sp", adm="mb")
ARM = {
    "spac_full": dict(_SP, prior="full"),
    "spac_core": dict(_SP, prior="full", screen=None, adm=None),
    "spac_no_screen": dict(_SP, prior="full", screen=None),
    "spac_no_adm": dict(_SP, prior="full", adm=None),
    "spac_eq_screen": dict(_SP, prior="full", screen="eq"),
    "spac_band2": dict(_SP, prior="full", adm="band2"),
    "spac_noprior": dict(_SP, prior=None),
    "prior_pop": dict(_SP, prior="pop"),
    "no_spectrum": dict(_SP, prior="no_spectrum"),
    "time_only": dict(_SP, prior="time_only"),
    "spectral_only": dict(_SP, prior="spectral_only"),
    "lf_only": dict(_SP, prior="lf_only"),
    "hf_only": dict(_SP, prior="hf_only"),
    "shuffled_spectrum": dict(_SP, prior="full", features="shuffled"),
    "spectral_conditioning": dict(_SP, prior="full", features="no_spectrum"),
    "dcem_uniform": dict(engine="spac", full=False, prior=None, screen=None, adm=None),
    "dcem_full": dict(engine="spac", full=True, prior=None, screen=None, adm=None),
    "nsga2_prof": dict(engine="nsga2", full=False, prior=None, screen=None, adm=None),
    "nsga2_full": dict(engine="nsga2", full=True, prior=None, screen=None, adm=None),
    "moead_prof": dict(engine="moead", full=False, prior=None, screen=None, adm=None),
    "moead_full": dict(engine="moead", full=True, prior=None, screen=None, adm=None),
}

# ---- Phase 4: one-factor-at-a-time sensitivity around the Table 3 baseline ------------
# Sensitivity values (Table 3). Interactions: B_s x r_s and c_pow x delta at the four corners.
SENS = {"tau": [0.75, 0.95],              # cumulative-energy threshold
        "psd": [32, 128],                 # PSD bins per signal (descriptors)
        "off": [2000, 8000],              # offline search budget of the prior labels
        "smin": [0.024, 0.036],           # prior scale lower bound
        "smax": [0.40, 0.60],             # prior scale upper bound (also caps the search sigma)
        "pg": [0.70, 0.90],               # guided-sampling probability
        "gamma": [0.60, 0.80],            # smoothing coefficient
        "rho": [0.01, 0.10],              # Tchebycheff augmentation in the search (metric unchanged)
        "Bs": [500, 2000],                # screening budget
        "rs": [2, 8],                     # oversampling factor
        "phi": [0.003, 0.008],            # reference-power floor
        "cpow": [2.0, 6.0],               # spectral power-excess threshold
        "delta": [0.20, 0.30]}            # LF/MF distortion tolerance
SENS_OPTIONAL = {"nh": [32, 128]}         # retained proxy harmonics (not run by default)
SENS_EXTRA_EPS = (0.05, 0.15)             # final spacing tolerance, saved with the baseline run


def _sens(name, ov, prior="full", prior_features=None, prior_sigma_min=None, prior_sigma_max=None,
          desc_variant=None, skip_ghr=False, prior_elites=None):
    spec = dict(_SP, prior=prior, ov=ov, skip_ghr=skip_ghr)
    if prior_elites:
        spec["prior_elites"] = int(prior_elites)
    if prior_features:
        spec["prior_features"] = prior_features
    if prior_sigma_min:
        spec["prior_sigma_min"] = prior_sigma_min
    if prior_sigma_max:
        spec["prior_sigma_max"] = prior_sigma_max
    if desc_variant:
        spec["desc_variant"] = desc_variant
    ARM[name] = spec
    return name


PHASE4 = [_sens("sens_base", {"extra_eps": SENS_EXTRA_EPS})]
for _v in SENS["tau"]:
    PHASE4.append(_sens(f"sens_tau_{_v:g}", {}, prior=f"full_tau{_v:g}", prior_features=f"full_tau{_v:g}",
                        desc_variant=f"tau{_v:g}"))
for _v in SENS["psd"]:
    PHASE4.append(_sens(f"sens_psd_{_v:g}", {}, prior=f"full_psd{_v:g}", prior_features=f"full_psd{_v:g}",
                        desc_variant=f"psd{_v:g}"))
for _v in SENS["off"]:
    PHASE4.append(_sens(f"sens_off_{_v:g}", {}, prior=f"full_off{_v:g}", prior_features="full",
                        prior_elites=_v))
for _v in SENS["smin"]:
    PHASE4.append(_sens(f"sens_smin_{_v:g}", {}, prior=f"full_smin{_v:g}", prior_features="full",
                        prior_sigma_min=_v))
for _v in SENS["smax"]:          # the upper bound limits both the prior output and the search sigma
    PHASE4.append(_sens(f"sens_smax_{_v:g}", {"sigma_max": _v}, prior=f"full_smax{_v:g}",
                        prior_features="full", prior_sigma_max=_v))
for _k, _ok in (("pg", "p_g"), ("gamma", "gamma"), ("rho", "rho"),
                ("phi", "phi"), ("cpow", "c_pow"), ("delta", "delta")):
    for _v in SENS[_k]:
        PHASE4.append(_sens(f"sens_{_k}_{_v:g}", {_ok: _v}))
for _k, _ok in (("Bs", "B_s"), ("rs", "r_s")):                  # screening: never active for GHR
    for _v in SENS[_k]:
        PHASE4.append(_sens(f"sens_{_k}_{_v:g}", {_ok: int(_v)}, skip_ghr=True))
for _v in SENS_OPTIONAL["nh"]:                                  # defined, run only if requested by --arms
    _sens(f"sens_nh_{_v:g}", {"n_modes": int(_v)}, skip_ghr=True)
for _b in SENS["Bs"]:                                           # interaction checks
    for _r in SENS["rs"]:
        PHASE4.append(_sens(f"sens_Bs{_b:g}_rs{_r:g}", {"B_s": int(_b), "r_s": int(_r)}, skip_ghr=True))
for _c in SENS["cpow"]:
    for _d in SENS["delta"]:
        PHASE4.append(_sens(f"sens_cpow{_c:g}_delta{_d:g}", {"c_pow": _c, "delta": _d}))
PHASE_ARMS[4] = PHASE4
RAW_CTX = [2, 3, 4, 5, 6, 11]           # time-domain contextual statistics
ADM_DELTA, ADM_CAP, ADM_FLOOR = 0.25, float(np.log(4.0)), 0.005
SCREEN_UNTIL, SCREEN_MULT, N_MODES = 1000, 4, 64
EPS_SPACING = 0.10


# ------------------------------------------------------------------------- helpers
def rng_for(seed, key, tag="search"):
    return np.random.default_rng([seed, zlib.crc32(f"{key}|{tag}".encode())])


def atomic_pickle(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(value, f, protocol=5)
    tmp.replace(path)


def elite_dataset(feat_by_key, elites_by_key, keys):
    Fs, Ls, Ys = [], [], []
    lam = np.asarray(C.PREF_LAMBDAS, float)
    for k in keys:
        E = elites_by_key[k]
        for j in range(E.shape[0]):
            Ys.append(E[j])
            Ls.append(np.full(E.shape[1], lam[j]))
            Fs.append(np.repeat(feat_by_key[k][None], E.shape[1], 0))
    return np.vstack(Fs), np.concatenate(Ls), np.vstack(Ys)


def time_features(tr):
    v, a, s = tr.v_obs, tr.a_obs, tr.sp_obs
    m = v > 1.0
    if m.sum() > 60 and np.ptp(v[m]) > 0.5:
        slope, icpt = np.polyfit(v[m], s[m], 1)
        hw = np.median(s[m] / v[m])
    else:
        slope, icpt, hw = 0.0, float(np.mean(s)), 0.0
    return np.array([v.mean(), v.std(), a.std(), s.mean(), s.std(), icpt, slope,
                     np.abs(tr.v_lead - v).mean(), np.percentile(s, 5), hw])


def vsp(v, a):
    return v * (1.1 * a + 0.132) + 0.000302 * v ** 3


_B_LP = signal.butter(2, C.F_MAX, fs=C.FS)


def vhf_share(x):
    if len(x) < 10:
        return np.nan
    return float(np.var(x - signal.lfilter(_B_LP[0], _B_LP[1], x)) / (np.var(x) + 1e-30))


def kinematics(tr, beta, cfm):
    """
        Realism of the delivered parameters on the calibration record.
    """
    xs, vs, acc, fs = PK.simulate_states(tr, np.asarray(beta, float), cfm)
    m = np.isfinite(vs)
    m[0] = False
    v, a = vs[m], acc[m]
    vo, ao = tr.v_obs[m], tr.a_obs[m]
    dt = float(np.median(np.diff(tr.t)))
    rm = lambda x, y: float(np.sqrt(np.mean((x - y) ** 2))) if len(x) else np.nan
    share = vhf_share(a)
    return {"speed_rmse": rm(v, vo), "acc_rmse": rm(a, ao),
            "jerk_rmse": rm(np.diff(a) / dt, np.diff(ao) / dt),
            "vhf_share": share, "chatter": bool(share > 0.2) if np.isfinite(share) else True,
            "acc_w1": float(stats.wasserstein_distance(ao, a)) if len(a) else np.nan,
            "vsp_w1": float(stats.wasserstein_distance(vsp(vo, ao), vsp(v, a))) if len(a) else np.nan,
            "simulated_share": float(m.mean())}


class SpacRecorder(S.EvalRecorder):
    """
        Exact checkpoints. Each snapshot stores the unconstrained and the admissible
        non-dominated fronts, the deliverables of several selection rules, and the
        kinematic realism of the delivered parameters.
    """

    def __init__(self, problem, budget, checkpoints, ctx):
        self.ctx = ctx
        super().__init__(problem, budget, checkpoints)

    def snapshot(self, cp, keep_beta=True):
        assert self.n == cp, (self.n, cp)
        ctx = self.ctx
        F, A = self.F[:cp], self.aux[:cp]
        valid = np.flatnonzero(np.isfinite(F).all(1) & (F < 1e5).all(1))
        if not len(valid):
            raise RuntimeError("No valid candidates")
        Fv, Av = F[valid], A[valid]
        adm = SC.feasibility_admissible_mb(Fv, Av, ctx["p3"], ctx["pmb"], ADM_DELTA,
                                           ADM_CAP, ADM_FLOOR)[0]
        band2 = SC.feasibility(Fv, Av, ctx["p2"], ADM_DELTA)[0]
        nd = valid[S.nondominated(Fv)]
        va = valid[adm] if adm.any() else valid
        nda = va[S.nondominated(F[va])]

        def eps_pick(pool, tol=EPS_SPACING):
            sb = pool[np.argmin(F[pool, 0])]
            cand = pool[F[pool, 0] <= (1 + tol) * F[sb, 0]]
            return int(cand[np.argmin(F[cand, 1])])

        idx = {"knee": int(nd[S.select_knee(F[nd])]), "eps": eps_pick(valid),
               "eps_adm": eps_pick(va),
               "eps_band2": eps_pick(valid[band2] if band2.any() else valid)}
        own = ctx.get("own_adm")                        # arm-specific thresholds (Phase 4)
        if own is not None and own != (ADM_DELTA, ADM_CAP, ADM_FLOOR):
            adm_own = SC.feasibility_admissible_mb(Fv, Av, ctx["p3"], ctx["pmb"], *own)[0]
            va_own = valid[adm_own] if adm_own.any() else valid
            idx["eps_adm_own"] = eps_pick(va_own)
        else:
            va_own = va
        for e in ctx.get("extra_eps", ()):
            idx[f"eps{e:g}_adm"] = eps_pick(va_own, e)
        if ctx["adm"] == "mb":
            idx["deliver"] = idx.get("eps_adm_own", idx["eps_adm"])
        else:
            idx["deliver"] = idx[{"band2": "eps_band2"}.get(ctx["adm"], "eps")]
        adm_set = set(valid[adm].tolist())
        chosen = {}
        for rule, i in idx.items():
            beta = self.problem.to_beta(self.U[i:i + 1], self.aux[i:i + 1])[0]
            item = {"F": F[i].copy(), "beta": beta.copy(), "admissible": i in adm_set}
            if cp in KIN_CPS or cp == self.budget:
                if rule in ("eps", "eps_adm", "deliver") or rule.startswith("eps0"):
                    item["kin"] = kinematics(ctx["tr"], beta, ctx["cfm"])
            chosen[rule] = item
        self.snapshots[cp] = {"F": F[nd].copy(), "F_adm": F[nda].copy(), "chosen": chosen,
                              "adm_share": float(adm.mean()),
                              "wall_s": time.perf_counter() - self.t0,
                              "n_invalid": int(cp - len(valid)), "n_evals": cp}


def make_features(prep):
    keys = prep["train"] + prep["val"]
    ntr = len(prep["train"])
    enc = S.FeatureEncoder(8).fit([prep["descs"][k] for k in prep["train"]])
    full = enc.transform([prep["descs"][k] for k in keys])
    dim = full.shape[1]
    spectral_idx = np.array([i for i in range(dim) if i not in RAW_CTX])
    mats = {"full": full}
    none = full.copy(); none[:, spectral_idx] = 0; mats["no_spectrum"] = none
    only = full.copy(); only[:, RAW_CTX] = 0; mats["spectral_only"] = only
    raw = np.stack([time_features(prep["trajs"][k]) for k in keys])
    mu, sd = raw[:ntr].mean(0), raw[:ntr].std(0) + 1e-9
    tm = np.zeros_like(full); tm[:, :raw.shape[1]] = np.clip((raw - mu) / sd, -6, 6)
    mats["time_only"] = tm
    mats["pop"] = np.zeros_like(full)                 # population prior: no trajectory info
    extra = {"full_encoder": enc, "time_mu": mu, "time_sd": sd, "spectral_idx": spectral_idx}
    centers = np.geomspace(C.F_MIN, C.F_MAX, C.PSD_BINS)
    for arm in ["lf_only", "hf_only"]:
        descs = []
        for key in keys:
            d = copy.deepcopy(prep["descs"][key]); fc = d["f_c"]
            mask = centers <= fc if arm == "lf_only" else centers > fc
            d["psd"][:, ~mask] = 0
            d["context"][[1, 9, 10, 12] if arm == "lf_only" else [7, 8]] = 0
            descs.append(d)
        e = S.FeatureEncoder(8).fit(descs[:ntr])
        mats[arm] = e.transform(descs); extra[arm + "_encoder"] = e
    feats = {a: dict(zip(keys, x)) for a, x in mats.items()}
    order = np.arange(len(prep["val"])); rg = np.random.default_rng(7)
    while True:
        perm = rg.permutation(order)
        if len(order) < 2 or np.all(perm != order):
            break
    shuffled = {}
    for i, key in enumerate(prep["val"]):
        x = feats["full"][key].copy()
        x[spectral_idx] = feats["full"][prep["val"][perm[i]]][spectral_idx]
        shuffled[key] = x
    feats["shuffled"] = shuffled
    extra["shuffle_map"] = {k: prep["val"][perm[i]] for i, k in enumerate(prep["val"])}
    return feats, extra


def descriptor_variant(prep, tau=None, nbins=None):
    """
        Descriptors and prior inputs recomputed with a different cumulative-energy threshold
        (tau) or number of log-spaced PSD bins (nbins).
    """
    keys = prep["train"] + prep["val"]
    orig_cut, orig_bin = S.adaptive_cutoff, S._binned_log_psd
    if tau is not None:
        S.adaptive_cutoff = lambda f, p, tau_=tau: orig_cut(f, p, tau=tau_)
    if nbins is not None:
        S._binned_log_psd = lambda f, p, nb=int(nbins): orig_bin(f, p, nbins=nb)
    try:
        descs = {k: S.spectral_descriptor(prep["trajs"][k]) for k in keys}
    finally:
        S.adaptive_cutoff, S._binned_log_psd = orig_cut, orig_bin
    enc = S.FeatureEncoder(8).fit([descs[k] for k in prep["train"]])
    X = enc.transform([descs[k] for k in keys])
    return dict(zip(keys, X)), descs


def fit_prior(feats, elites, fit_keys, hold_keys, cfm, steps, sigma_min=None, sigma_max=None):
    F, L, Y = elite_dataset(feats, elites, fit_keys)
    Fv, Lv, Yv = elite_dataset(feats, elites, hold_keys)
    t0 = time.perf_counter()
    p = S.AmortizedPrior(F.shape[1], C.get_model_config(cfm)["cf_dim"],
                         sigma_min=C.SIGMA_MIN if sigma_min is None else sigma_min,
                         sigma_max=C.SIGMA_MAX if sigma_max is None else sigma_max, seed=0)
    hist = p.fit(F, L, Y, Fv, Lv, Yv, steps=steps, seed=0)
    return p, {"seconds": time.perf_counter() - t0, "history": hist,
               "hold_nll": float(p.nll(Fv, Lv, Yv)), "input_dim": int(F.shape[1])}


def make_problem(tr, cfm, fc, full):
    cls = SC.FullProblemV4 if full else SC.ProfiledProblemV4
    return cls(tr, cfm, fc, 0.0, 0, max_lag_s=0.0, band_edges=SC.MB_EDGES)


def run_one(tr, desc, cfm, key, seed, arm, budget, priors, feats, variant_descs=None):
    spec = ARM[arm]
    if spec.get("desc_variant"):
        desc = variant_descs[spec["desc_variant"]][key]
    ov = spec.get("ov", {})
    a_delta, a_cap = ov.get("delta", ADM_DELTA), float(np.log(ov.get("c_pow", 4.0)))
    a_floor = ov.get("phi", ADM_FLOOR)
    fc = float(desc["f_c"])
    problem = make_problem(tr, cfm, fc, spec["full"])
    ctx = {"tr": tr, "cfm": cfm, "adm": spec["adm"],
           "p2": SC.observed_band_powers(tr, fc), "p3": SC.observed_band_powers3(tr, fc),
           "pmb": SC.observed_multiband_powers(tr),
           "own_adm": (a_delta, a_cap, a_floor) if spec["adm"] == "mb" else None,
           "extra_eps": tuple(ov.get("extra_eps", ()))}
    cps = [c for c in CPS_ALL if c <= budget]
    if budget not in cps:
        cps.append(budget)
    rec = SpacRecorder(problem, budget, cps, ctx)
    rg = rng_for(seed, key)
    t0 = time.perf_counter()
    proxy_s, screened = 0.0, False
    if spec["engine"] == "nsga2":
        nsga2_search(rec, rg)
    elif spec["engine"] == "moead":
        moead_search(rec, rg)
    else:
        init_mu = init_sigma = None
        if spec["prior"]:
            x = feats[spec.get("features", spec.get("prior_features", spec["prior"]))][key]
            init_mu, init_sigma = priors[spec["prior"]].predict(x, C.PREF_LAMBDAS)
        proxy = None
        if spec["screen"] and cfm != "ghr":         # proxy undefined for the neutral GHR law
            proxy = ResponseProxy(tr, cfm, ov.get("n_modes", N_MODES) if spec["screen"] == "sp" else 0)
            screened = True
        penalty = None
        if spec["adm"] == "mb":
            penalty = SC.make_admissibility_penalty_mb(ctx["p3"], ctx["pmb"], a_delta, a_cap, a_floor)
        elif spec["adm"] == "band2":
            penalty = SC.make_consistency_penalty(ctx["p2"], ADM_DELTA)
        proxy_s = spac_dcem(rec, rg, init_mu, init_sigma, proxy, ov.get("B_s", SCREEN_UNTIL),
                            ov.get("r_s", SCREEN_MULT), penalty,
                            guided_ratio=ov.get("p_g", C.GUIDED_RATIO), smooth=ov.get("gamma", 0.7),
                            rho=ov.get("rho", C.TCHEBY_RHO), sigma_max=ov.get("sigma_max", C.SIGMA_MAX))
    assert rec.n == budget and sorted(rec.snapshots) == cps, (rec.n, sorted(rec.snapshots))
    return {"cfm": cfm, "key": key, "seed": seed, "arm": arm, "spec": spec,
            "screen_active": screened, "snapshots": rec.snapshots, "budget": budget,
            "total_wall_s": time.perf_counter() - t0, "proxy_wall_s": proxy_s}


def run_shard(args, arms):
    """
        Worker for one shard of the (trajectory, seed, arm) task list. Requires
        run_spac.py --prepare-only for this model first (priors and slim inputs).
    """
    budget = args.budget or PHASE_BUDGET[args.phase]
    full_budget = args.budget or PHASE_BUDGET[1]
    root = Path(args.root)
    mdir = root / "work" / args.cfm
    src = mdir / "spac_shard_inputs.pkl"
    if not src.exists():
        raise SystemExit(f"{src} not found: run run_spac.py --prepare-only --cfm {args.cfm} first")
    inp = pickle.load(open(src, "rb"))
    rdir = root / "results_spac" / args.cfm / "runs"; rdir.mkdir(parents=True, exist_ok=True)
    K.configure_numba_threads(args.threads)
    val = inp["val"][: args.max_traj] if args.max_traj else inp["val"]
    missing = sorted({ARM[a]["prior"] for a in arms if ARM[a]["prior"]} - set(inp["priors"]))
    if missing:
        raise SystemExit(f"priors {missing} missing: rerun --prepare-only")
    tasks = [(k, s, a) for k in val for s in args.seeds for a in arms
             if not (args.cfm == "ghr" and ARM[a].get("skip_ghr"))]
    order = np.random.default_rng(12345).permutation(len(tasks))     # balance heavy arms
    mine = [tasks[i] for i in order[args.shard::args.nshards]]
    first = inp["trajs"][val[0]]
    for full in (False, True):
        pr = make_problem(first, args.cfm, inp["descs"][val[0]]["f_c"], full)
        pr.evaluate(np.full((2, pr.dim), 0.5))
    t0, done = time.perf_counter(), 0
    for key, seed, arm in mine:
        b = full_budget if arm == "spac_full" else budget
        path = rdir / f"{key}__s{seed}__{arm}.pkl"
        skip = False
        if path.exists():
            try:
                skip = pickle.load(open(path, "rb"))["budget"] >= b
            except Exception:
                skip = False
        if not skip:
            atomic_pickle(path, run_one(inp["trajs"][key], inp["descs"][key], args.cfm, key,
                                        seed, arm, b, inp["priors"], inp["feats"],
                                        inp.get("variant_descs", {})))
        done += 1
        if done % 5 == 0 or done == len(mine):
            print(args.cfm, "phase", args.phase, "shard", args.shard, done, "/", len(mine),
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    print(args.cfm, "SHARD COMPLETE", args.phase, args.shard, flush=True)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--cfm", choices=["idm", "ghr", "gipps", "ovm"], required=True)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=None, help="override the phase arm list")
    ap.add_argument("--budget", type=int, default=0, help="override the phase budget (testing)")
    ap.add_argument("--prior-steps", type=int, default=6000)
    ap.add_argument("--train-budget", type=int, default=5000)
    ap.add_argument("--max-train", type=int, default=0, help="testing only")
    ap.add_argument("--max-traj", type=int, default=0, help="testing only")
    ap.add_argument("--prepare-only", action="store_true",
                    help="Stage I elites, all priors and the slim shard inputs, then exit")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    arms = [ALIASES.get(a, a) for a in (args.arms or PHASE_ARMS[args.phase])]
    if args.nshards > 1:
        return run_shard(args, arms)
    budget = args.budget or PHASE_BUDGET[args.phase]
    full_budget = args.budget or PHASE_BUDGET[1]
    root = Path(args.root)
    mdir = root / "work" / args.cfm; mdir.mkdir(parents=True, exist_ok=True)
    rdir = root / "results_spac" / args.cfm / "runs"; rdir.mkdir(parents=True, exist_ok=True)
    prep = pickle.load(open(args.prep, "rb"))
    if args.max_train:
        prep["train"] = prep["train"][: args.max_train]
    if args.max_traj:
        prep["val"] = prep["val"][: args.max_traj]
    K.configure_numba_threads(args.threads)
    first = prep["trajs"][prep["val"][0]]
    for full in (False, True):                       # compile kernels before timing
        pr = make_problem(first, args.cfm, prep["descs"][prep["val"][0]]["f_c"], full)
        pr.evaluate(np.full((2, pr.dim), 0.5))

    feats, extra = make_features(prep)
    if not (mdir / "spac_feature_encoders.pkl").exists():
        atomic_pickle(mdir / "spac_feature_encoders.pkl", extra)

    # Stage I: preference elites on training trajectories (same as the two-stage code)
    tdir = mdir / "training"; tdir.mkdir(exist_ok=True)
    for i, key in enumerate(prep["train"]):
        p = tdir / f"{key}.pkl"
        if not p.exists():
            rec = S.EvalRecorder(S.ProfiledProblem(prep["trajs"][key], args.cfm),
                                 args.train_budget, [args.train_budget])
            S.dcem_search(rec, rng_for(0, key, "train"))
            atomic_pickle(p, {"elites": S.elites_per_lambda(rec), "n_evals": rec.n,
                              "wall_s": time.perf_counter() - rec.t0, "key": key})
        if (i + 1) % 20 == 0:
            print(args.cfm, "training", i + 1, "/", len(prep["train"]), flush=True)
    elites = {k: pickle.load(open(tdir / f"{k}.pkl", "rb"))["elites"] for k in prep["train"]}
    order = np.random.default_rng(0).permutation(prep["train"])
    nh = max(2, int(0.2 * len(order)))
    hold, fit = sorted(order[:nh]), sorted(order[nh:])

    phase_arms = arms if not args.prepare_only else sorted({a for v in PHASE_ARMS.values() for a in v})
    needed = {}
    for a in phase_arms:
        sp = ARM[a]
        if sp["prior"]:
            needed[sp["prior"]] = (sp.get("prior_features", sp["prior"]), sp.get("prior_sigma_min"),
                                   sp.get("prior_sigma_max"), sp.get("prior_elites"))
    variant_descs = {}
    for name, (fkey, _, _, _) in sorted(needed.items()):           # Phase 4: descriptor variants
        if fkey in feats:
            continue
        if fkey.startswith("full_tau"):
            tau = float(fkey[len("full_tau"):])
            feats[fkey], variant_descs[f"tau{tau:g}"] = descriptor_variant(prep, tau=tau)
            print(args.cfm, "descriptors recomputed for tau =", tau, flush=True)
        elif fkey.startswith("full_psd"):
            nb = int(float(fkey[len("full_psd"):]))
            feats[fkey], variant_descs[f"psd{nb}"] = descriptor_variant(prep, nbins=nb)
            print(args.cfm, "descriptors recomputed with", nb, "PSD bins", flush=True)
    elites_by_budget = {}                                          # Phase 4: offline-budget variants
    off_needed = sorted({n for (_, _, _, n) in needed.values() if n})
    if off_needed and not all((mdir / f"spac_prior_full_off{n}.pkl").exists() for n in off_needed):
        odir = mdir / "training_ckpt"; odir.mkdir(exist_ok=True)
        ck = sorted(set(off_needed) | {args.train_budget})
        run_budget = max(ck)                  # one offline run per trajectory, truncated at each budget
        for n in off_needed:
            elites_by_budget[n] = {}
        mismatch = 0
        for i, key in enumerate(prep["train"]):
            p = odir / f"{key}.pkl"
            d = pickle.load(open(p, "rb")) if p.exists() else None
            if d is None or not all(n in d["elites"] for n in ck):
                rec = S.EvalRecorder(S.ProfiledProblem(prep["trajs"][key], args.cfm),
                                     run_budget, [run_budget])
                S.dcem_search(rec, rng_for(0, key, "train"))      # same random stream as Stage I
                d, n_full = {"elites": {}, "key": key}, rec.n
                for n in ck:
                    rec.n = int(min(n, n_full))
                    d["elites"][n] = S.elites_per_lambda(rec)
                rec.n = n_full
                atomic_pickle(p, d)
            mismatch += int(not np.allclose(d["elites"][args.train_budget], elites[key]))
            if i == len(prep["train"]) - 1:
                print(args.cfm, "offline re-run reproduces Stage I elites at", args.train_budget, ":",
                      mismatch == 0, f"({mismatch} mismatches)", flush=True)
            for n in off_needed:
                elites_by_budget[n][key] = d["elites"][n]
            if (i + 1) % 20 == 0:
                print(args.cfm, "offline checkpoints", i + 1, "/", len(prep["train"]), flush=True)
    priors, meta = {}, {}
    for name, (fkey, smin, smax, n_off) in sorted(needed.items()):
        path = mdir / f"spac_prior_{name}.pkl"
        if path.exists():
            item = pickle.load(open(path, "rb"))
        else:
            el = elites_by_budget[n_off] if n_off else elites
            prior, m = fit_prior(feats[fkey], el, fit, hold, args.cfm, args.prior_steps, smin, smax)
            item = {"prior": prior, "meta": m, "fit_keys": fit, "hold_keys": hold}
            atomic_pickle(path, item)
        priors[name], meta[name] = item["prior"], item["meta"]
        print(args.cfm, "prior", name, "hold-out NLL", round(item["meta"]["hold_nll"], 3), flush=True)
    if args.prepare_only:
        val = prep["val"]
        slim = {"val": val, "train": prep["train"],
                "trajs": {k: prep["trajs"][k] for k in val},
                "descs": {k: prep["descs"][k] for k in val},
                "feats": {n: {k: f[k] for k in val if k in f} for n, f in feats.items()},
                "priors": priors, "prior_meta": meta, "shuffle_map": extra["shuffle_map"],
                "variant_descs": {t: {k: d[k] for k in val} for t, d in variant_descs.items()},
                "max_traj": args.max_traj, "max_train": args.max_train}
        atomic_pickle(mdir / "spac_shard_inputs.pkl", slim)
        print(args.cfm, "PREPARED shard inputs", len(val), "trajectories,",
              len(priors), "priors", flush=True)
        return

    total = len(prep["val"]) * len(args.seeds) * len(arms)
    done, t_all = 0, time.perf_counter()
    for key in prep["val"]:
        tr, desc = prep["trajs"][key], prep["descs"][key]
        for seed in args.seeds:
            for arm in arms:
                if args.cfm == "ghr" and ARM[arm].get("skip_ghr"):
                    done += 1
                    continue
                b = full_budget if arm == "spac_full" else budget
                path = rdir / f"{key}__s{seed}__{arm}.pkl"
                if path.exists():
                    old = pickle.load(open(path, "rb"))
                    if old["budget"] >= b:
                        done += 1
                        continue
                atomic_pickle(path, run_one(tr, desc, args.cfm, key, seed, arm, b, priors, feats,
                                            variant_descs))
                done += 1
        print(args.cfm, "phase", args.phase, key, done, "/", total,
              f"{time.perf_counter() - t_all:.0f}s", flush=True)
    manifest = {"cfm": args.cfm, "phase": args.phase, "arms": arms, "seeds": args.seeds,
                "budget": budget, "spac_full_budget": full_budget,
                "checkpoints": [c for c in CPS_ALL if c <= budget],
                "objectives": "raw spacing NRMSE and raw fuel-rate NRMSE",
                "admissibility": {"rule": "octave bands 0.25-15 Hz, cap 4x observed, floor 0.5%,"
                                          " relative LF/HF delta 0.25", "delta": ADM_DELTA},
                "screening": {"modes": N_MODES, "until": SCREEN_UNTIL, "mult": SCREEN_MULT,
                              "subproblems": "lambda >= 0.5", "ghr": "disabled (undefined)"},
                "deliverable": "spacing NRMSE <= 1.1 x minimum, then minimum fuel NRMSE",
                "priors": meta, "train_keys": prep["train"], "validation_keys": prep["val"],
                "shuffle_map": extra["shuffle_map"]}
    out = root / "results_spac" / args.cfm / f"phase{args.phase}_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, default=float))
    print(args.cfm, "PHASE COMPLETE", args.phase, flush=True)


if __name__ == "__main__":
    main()
