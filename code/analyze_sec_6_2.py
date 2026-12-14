"""
Section 6.2 - Calibration results on the 41 held-out trajectories.

Part A  Delivered-solution accuracy. For each held-out trajectory, seed and budget, the
        compromise delivered by SPAC and the standard (full-parameter) NSGA-II and MOEA/D
        is re-simulated: spacing RMSE and NRMSE, fuel-rate MAPE and NRMSE, and the RMSE of
        speed, acceleration and jerk, plus the share of chattering solutions.
Part B  Pareto approximation quality of all seven Phase 1 methods: hypervolume (unrestricted
        and spectrally admissible archives), R2-based preference regret, simulations SPAC
        needs to reach each baseline (Eq. (80)), seed robustness and traffic regimes.

Reads existing data only:
  work/prep.pkl, results_spac/<model>/runs/*.pkl, results_spac/spac_phase1_per_run.csv
  (the latter is produced by analyze_spac.py --phase 1; it is rebuilt if missing).
Outputs: results_spac/section6/6_2/ (CSV tables, summary).

Usage:
  python -u code/analyze_sec_6_2.py --root . --prep work/prep.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import wilcoxon


sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration_config as C
import numba_joint_kernel as K
import profiled_kernel as PK

warnings.filterwarnings("ignore", category=RuntimeWarning)

MODELS = ["idm", "gipps", "ovm", "ghr"]
LABEL = {"idm": "IDM", "gipps": "Gipps", "ovm": "OVM", "ghr": "GHR"}
ARMS7 = ["spac_full", "dcem_uniform", "moead_prof", "nsga2_prof", "dcem_full", "moead_full", "nsga2_full"]
ARM_LABEL = {"spac_full": "SPAC", "dcem_uniform": "D-CEM (prof.)", "moead_prof": "MOEA/D (prof.)",
             "nsga2_prof": "NSGA-II (prof.)", "dcem_full": "D-CEM", "moead_full": "MOEA/D",
             "nsga2_full": "NSGA-II"}
ARM_COLOR = {"spac_full": "#c0392b", "dcem_uniform": "#7f8c8d", "moead_prof": "#d68910",
             "nsga2_prof": "#2471a3", "dcem_full": "#bdc3c7", "moead_full": "#f5b041",
             "nsga2_full": "#85c1e9"}
ARM_STYLE = {a: ("-" if a in ("spac_full", "dcem_uniform", "moead_prof", "nsga2_prof") else "--") for a in ARMS7}
DELIVER_METRICS = {"spacing_rmse_m": "Spacing RMSE (m)", "fuel_mape_pct": "Fuel-rate MAPE (%)",
                   "speed_rmse": "Speed RMSE (m/s)", "acc_rmse": "Acceleration RMSE (m/s²)",
                   "jerk_rmse": "Jerk RMSE (m/s³)"}
EXTRA_METRICS = ["spacing_nrmse", "fuel_nrmse", "chatter"]
FRONT_METRICS = {"hv_all": "HV (unrestricted)", "hv_adm": "HV (admissible)",
                 "regret_all": "Regret (unrestricted)", "regret_adm": "Regret (admissible)"}
HIGHER_BETTER = {"hv_all", "hv_adm"}

_B_LP = signal.butter(2, C.F_MAX, fs=C.FS)


# ------------------------------------------------------------------------------ helpers
def regime(key):
    return "smooth" if key[0] in "ABCDE" else "oscillatory"




def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty(len(p))
    out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out


def paired_test(a, b):
    d = np.round(np.asarray(a) - np.asarray(b), 12)
    return wilcoxon(a, b).pvalue if np.count_nonzero(d) > 5 else np.nan


def delivered_metrics(tr, beta, cfm):
    """
        Re-simulate a delivered parameter vector (CF + fuel coefficients).
    """
    pm = K.post_metrics(tr, beta, cfm)
    xs, vs, acc, fs = PK.simulate_states(tr, np.asarray(beta, float), cfm)
    m = np.isfinite(vs)
    m[0] = False
    dt = float(np.median(np.diff(tr.t)))
    v, a, vo, ao = vs[m], acc[m], tr.v_obs[m], tr.a_obs[m]
    rm = lambda x, y: float(np.sqrt(np.mean((x - y) ** 2))) if len(x) else np.nan
    hf = a - signal.lfilter(_B_LP[0], _B_LP[1], a) if len(a) > 10 else a
    vhf = float(np.var(hf) / (np.var(a) + 1e-30)) if len(a) > 10 else np.nan
    return {"spacing_rmse_m": pm["rmse_sp"], "spacing_nrmse": pm["nrmse_sp"],
            "fuel_mape_pct": pm["mape_fr"], "fuel_nrmse": pm["nrmse_fr"],
            "speed_rmse": rm(v, vo), "acc_rmse": rm(a, ao),
            "jerk_rmse": rm(np.diff(a) / dt, np.diff(ao) / dt),
            "chatter": float(vhf > 0.2) if np.isfinite(vhf) else np.nan,
            "simulated_share": float(m.mean())}


def scale_exp(values):
    mx = np.nanmax(np.abs(values))
    return 0 if not np.isfinite(mx) or mx == 0 else int(np.floor(np.log10(mx)))


# ---------------------------------------------------------------------------- part A
def part_a(args, prep, out):
    TRAJ, VAL = prep["trajs"], prep["val"]
    rows = []
    for cfm in args.models:
        rdir = Path(args.root) / "results_spac" / cfm / "runs"
        n = 0
        for key in VAL:
            tr = TRAJ[key]
            for seed in args.seeds:
                for arm in args.deliver_arms:
                    p = rdir / f"{key}__s{seed}__{arm}.pkl"
                    if not p.exists():
                        continue
                    snaps = pickle.load(open(p, "rb"))["snapshots"]
                    for b in args.deliver_budgets:
                        if b not in snaps:
                            continue
                        d = snaps[b]["chosen"]["deliver"]
                        rows.append({"cfm": cfm, "key": key, "regime": regime(key), "seed": seed,
                                     "arm": arm, "budget": b, "admissible": float(d["admissible"]),
                                     **delivered_metrics(tr, d["beta"], cfm)})
                    n += 1
        print(cfm, "part A:", n, "runs re-simulated", flush=True)
    R = pd.DataFrame(rows)
    if R.empty:
        return None
    R.to_csv(out / "part_a_delivered_per_run.csv", index=False)
    metrics = list(DELIVER_METRICS) + EXTRA_METRICS + ["admissible"]
    T = R.groupby(["cfm", "key", "regime", "arm", "budget"], as_index=False)[metrics].mean()
    T.to_csv(out / "part_a_delivered_per_trajectory.csv", index=False)

    def summ(X):
        s = {}
        for mtr in metrics:
            v = X[mtr].dropna()
            if mtr in ("chatter", "admissible"):
                s[mtr] = v.mean()
            else:
                s[f"{mtr}_median"] = v.median()
                s[f"{mtr}_q25"], s[f"{mtr}_q75"] = np.percentile(v, [25, 75]) if len(v) else (np.nan, np.nan)
        return pd.Series(s)
    S_all = T.groupby(["cfm", "arm", "budget"]).apply(summ).reset_index().assign(regime="all")
    S_reg = T.groupby(["cfm", "regime", "arm", "budget"]).apply(summ).reset_index()
    TA = pd.concat([S_all, S_reg], ignore_index=True)
    TA.to_csv(out / "table_6_2a_delivered_accuracy.csv", index=False)

    tests = []
    for cfm in T.cfm.unique():
        for b in sorted(T.budget.unique()):
            X = T[(T.cfm == cfm) & (T.budget == b)]
            for mtr in list(DELIVER_METRICS) + ["spacing_nrmse", "fuel_nrmse"]:
                P = X.pivot(index="key", columns="arm", values=mtr)
                for base in [a for a in args.deliver_arms if a != "spac_full"]:
                    if "spac_full" not in P or base not in P:
                        continue
                    Q = P[["spac_full", base]].dropna()
                    tests.append({"cfm": cfm, "budget": b, "metric": mtr, "baseline": base,
                                  "median_spac": Q.spac_full.median(), "median_base": Q[base].median(),
                                  "median_rel_diff": float(np.median(Q.spac_full / Q[base] - 1)),
                                  "spac_better_share": float(np.mean(Q.spac_full < Q[base])),
                                  "p": paired_test(Q.spac_full, Q[base]), "n": len(Q)})
    TT = pd.DataFrame(tests)
    if not TT.empty:
        TT["p_holm"] = np.nan
        for _, idx in TT.groupby("metric").groups.items():
            TT.loc[idx, "p_holm"] = holm(TT.loc[idx, "p"].fillna(1))
    TT.to_csv(out / "table_6_2a_tests.csv", index=False)

    return TA, TT



# ---------------------------------------------------------------------------- part B
def budget_to_match(T, metric, tol, base_budgets):
    rows = []
    for cfm in T.cfm.unique():
        X = T[T.cfm == cfm]
        Bs = np.array(sorted(X.budget.unique()))
        for base in [a for a in X.arm.unique() if a != "spac_full"]:
            for Bb in [b for b in base_budgets if b in Bs]:
                vals, low = [], []
                for key, g in X.groupby("key"):
                    pv = g.pivot(index="budget", columns="arm", values=metric).reindex(Bs)
                    if "spac_full" not in pv or base not in pv:
                        continue
                    s, tgt = pv["spac_full"].to_numpy(), pv.loc[Bb, base] - tol
                    ok = s >= tgt - 1e-12
                    if not ok.any():
                        vals.append(np.inf); low.append(False); continue
                    i = int(np.argmax(ok))
                    if i == 0:
                        vals.append(float(Bs[0])); low.append(True); continue
                    x0, x1, y0, y1 = np.log(Bs[i - 1]), np.log(Bs[i]), s[i - 1], s[i]
                    vals.append(float(np.exp(x0 + (tgt - y0) / max(y1 - y0, 1e-12) * (x1 - x0))))
                    low.append(False)
                v = np.array(vals); med = np.median(v) if len(v) else np.nan
                rows.append({"cfm": cfm, "metric": metric, "tolerance": tol, "baseline": base,
                             "baseline_budget": int(Bb), "spac_median_sims": med,
                             "saving_factor": Bb / med if np.isfinite(med) else 0.0,
                             "lower_censored": bool(np.isfinite(med) and med <= Bs[0]),
                             "share_reached": float(np.isfinite(v).mean()) if len(v) else np.nan,
                             "share_at_first_checkpoint": float(np.mean(low)) if len(v) else np.nan})
    return pd.DataFrame(rows)


def part_b(args, prep, out):
    src = Path(args.root) / "results_spac" / "spac_phase1_per_run.csv"
    if src.exists():
        D = pd.read_csv(src)
    else:
        print("spac_phase1_per_run.csv not found: computing it with analyze_spac.load_rows ...", flush=True)
        import analyze_spac as AS
        D = AS.load_rows(Path(args.root), prep, 1, ARMS7, args.final_budget, args.seeds)
    D = D[D.cfm.isin(args.models) & D.arm.isin(ARMS7) & D.seed.isin(args.seeds)]
    D.to_csv(out / "part_b_front_quality_per_run.csv", index=False)
    mets = list(FRONT_METRICS)
    T = D.groupby(["cfm", "key", "regime", "arm", "budget"], as_index=False)[mets].mean()
    T.to_csv(out / "part_b_front_quality_per_trajectory.csv", index=False)
    budgets = sorted(T.budget.unique())

    def summ(X):
        s = {}
        for mtr in mets:
            v = X[mtr].dropna()
            s[f"{mtr}_median"] = v.median()
            s[f"{mtr}_q25"], s[f"{mtr}_q75"] = np.percentile(v, [25, 75])
            s[f"{mtr}_mean"] = v.mean()
        return pd.Series(s)
    TB = T.groupby(["cfm", "arm", "budget"]).apply(summ).reset_index()
    TB.to_csv(out / "table_6_2b_front_quality.csv", index=False)
    T.groupby(["cfm", "regime", "arm", "budget"]).apply(summ).reset_index() \
        .to_csv(out / "table_6_2e_front_quality_by_regime.csv", index=False)

    tests = []
    for cfm in T.cfm.unique():
        for b in [x for x in args.test_budgets if x in budgets]:
            X = T[(T.cfm == cfm) & (T.budget == b)]
            for mtr in mets:
                P = X.pivot(index="key", columns="arm", values=mtr)
                for base in [a for a in ARMS7 if a != "spac_full" and a in P]:
                    d = (P.spac_full - P[base]).to_numpy()
                    better = d > 1e-12 if mtr in HIGHER_BETTER else d < -1e-12
                    tests.append({"cfm": cfm, "budget": b, "metric": mtr, "baseline": base,
                                  "median_spac": P.spac_full.median(), "median_base": P[base].median(),
                                  "mean_diff": float(np.mean(d)),
                                  "rel_change_of_means": P.spac_full.mean() / P[base].mean() - 1,
                                  "spac_better_share": float(np.mean(better)),
                                  "p": paired_test(P.spac_full, P[base])})
    TT = pd.DataFrame(tests)
    TT["p_holm"] = np.nan
    for _, idx in TT.groupby("metric").groups.items():
        TT.loc[idx, "p_holm"] = holm(TT.loc[idx, "p"].fillna(1))
    TT.to_csv(out / "table_6_2b_tests.csv", index=False)

    match_budgets = [b for b in args.match_budgets if b in budgets] or budgets[1:]
    M = pd.concat([budget_to_match(T, mtr, tol, match_budgets)
                   for mtr in ("hv_all", "hv_adm") for tol in (0.002, 0.0, 0.005)], ignore_index=True)
    M.to_csv(out / "table_6_2c_budget_to_match.csv", index=False)

    # seed robustness: per-seed medians and SPAC win share per seed
    seed_rows = []
    for (cfm, b, seed), X in D[D.budget.isin(args.test_budgets)].groupby(["cfm", "budget", "seed"]):
        P = X.pivot(index="key", columns="arm", values="hv_all")
        R = X.pivot(index="key", columns="arm", values="regret_all")
        for arm in [a for a in ARMS7 if a in P]:
            r = {"cfm": cfm, "budget": b, "seed": seed, "arm": arm,
                 "hv_all_median": P[arm].median(), "regret_all_median": R[arm].median()}
            if arm != "spac_full" and "spac_full" in P:
                r["spac_hv_win_share"] = float(np.mean(P.spac_full > P[arm] + 1e-12))
            seed_rows.append(r)
    SR = pd.DataFrame(seed_rows)
    SR.to_csv(out / "table_6_2d_seed_robustness.csv", index=False)
    sd = D.groupby(["cfm", "arm", "budget", "key"])["hv_all"].std().groupby(["cfm", "arm", "budget"]).median()
    sd.rename("median_seed_sd_hv_all").reset_index().to_csv(out / "table_6_2d_seed_sd.csv", index=False)


    pickle.dump({"T": T, "M": M, "SR": SR}, open(out / "figdata_part_b.pkl", "wb"))
    return TB, TT, M


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--prep", default="work/prep.pkl")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--deliver-arms", nargs="+", default=["spac_full", "nsga2_full", "moead_full"],
                    help="methods re-simulated in Part A")
    ap.add_argument("--deliver-budgets", type=int, nargs="+", default=[1000, 5000, 20000])
    ap.add_argument("--test-budgets", type=int, nargs="+", default=[200, 1000, 5000, 20000])
    ap.add_argument("--match-budgets", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000],
                    help="baseline budgets B for the simulations-to-match analysis (Eq. 80)")
    ap.add_argument("--final-budget", type=int, default=20000)
    ap.add_argument("--skip-part-a", action="store_true")
    ap.add_argument("--skip-part-b", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    K.configure_numba_threads(args.threads)
    root = Path(args.root)
    out = root / "results_spac" / "section6" / "6_2"
    out.mkdir(parents=True, exist_ok=True)
    prep = pickle.load(open(root / args.prep if not Path(args.prep).is_absolute() else args.prep, "rb"))
    print(f"{len(prep['val'])} held-out trajectories; seeds {args.seeds}", flush=True)

    resA = None if args.skip_part_a else part_a(args, prep, out)
    resB = None if args.skip_part_b else part_b(args, prep, out)

    print("\n=== Summary for Section 6.2 ===")
    with pd.option_context("display.width", 230, "display.max_columns", 30, "display.max_rows", 200):
        if resA is not None:
            TA, TT = resA
            X = TA[TA.regime == "all"]
            cols = ["cfm", "arm", "budget"] + [f"{m}_median" for m in DELIVER_METRICS] + ["chatter", "admissible"]
            print("\nPart A - delivered compromises (medians over trajectories)\n", X[cols].round(3).to_string(index=False))
            Y = TT[TT.budget == max(TT.budget)]
            print("\nPart A - SPAC vs baselines at the largest budget\n",
                  Y[["cfm", "metric", "baseline", "median_rel_diff", "spac_better_share", "p_holm"]].round(3).to_string(index=False))
        if resB is not None:
            TB, TT, M = resB
            Z = TB[TB.budget.isin(args.test_budgets)].pivot_table(index=["cfm", "arm"], columns="budget",
                                                                   values="regret_all_median")
            print("\nPart B - median regret (unrestricted)\n", Z.round(4))
            Mm = M[(M.metric == "hv_all") & (M.tolerance == 0.002)]
            Mm = Mm[Mm.baseline_budget.isin([5000, 20000])] if Mm.baseline_budget.isin([5000, 20000]).any() else Mm
            print("\nPart B - simulations SPAC needs to reach each baseline (unrestricted HV, tol 0.002)\n",
                  Mm[["cfm", "baseline", "baseline_budget", "spac_median_sims", "saving_factor", "lower_censored",
                      "share_reached"]].round(2).to_string(index=False))
    print("\nOutputs in", out.resolve())
    print("ANALYSIS 6.2 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
