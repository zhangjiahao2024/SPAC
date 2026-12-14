"""
Section 6.3 - Component-wise ablation studies of SPAC.

All ablation arms of Phases 2 and 3 and the profiled D-CEM of Phase 1 are re-evaluated on a
COMMON per-trajectory reference (union of their final fronts at the ablation budget), so that
hypervolume and R2-based regret are comparable across phases.

Families of paired contrasts (41 held-out trajectories, seed-averaged):
  prior      : learned prior, trajectory conditioning, spectral descriptors (Phase 2)
  screening  : frequency-response screening and its spectral increment (Phase 3; GHR excluded,
               because the response proxy is undefined and screening is never active)
  admissibility: spectral admissibility check and the 0-2 Hz negative control (Phase 3)
  chain      : sequential contributions D-CEM (profiled) -> + prior -> + screening ->
               + admissibility (= SPAC)

Reads existing data only:
  work/prep.pkl, results_spac/<model>/runs/*.pkl
Outputs: results_spac/section6/6_3/ (CSV tables, summary).

Usage:
  python -u code/analyze_sec_6_3.py --root . --prep work/prep.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration_config as C
import numba_joint_kernel as K
import SPAC as S

warnings.filterwarnings("ignore", category=RuntimeWarning)

MODELS = ["idm", "gipps", "ovm", "ghr"]
PRIOR_ARMS = ["spac_noprior", "prior_pop", "no_spectrum", "time_only", "spectral_only", "lf_only", "hf_only", "shuffled_spectrum", "spectral_conditioning"]
MODULE_ARMS = ["spac_core", "spac_no_screen", "spac_no_adm", "spac_eq_screen", "spac_band2"]
ARMS = ["spac_full"] + PRIOR_ARMS + MODULE_ARMS + ["dcem_uniform"]
W = np.c_[C.PREF_LAMBDAS, 1 - C.PREF_LAMBDAS]
FRONT = ["hv_all", "hv_adm", "regret_all", "regret_adm"]
DELIVER = ["chatter", "vhf_share", "acc_w1", "vsp_w1", "speed_rmse", "acc_rmse", "jerk_rmse", "spacing_rmse_m", "spacing_nrmse", "fuel_nrmse", "fuel_mape_pct", "admissible"]
HIGHER_BETTER = {"hv_all", "hv_adm"}

FAMILIES = {
    "prior": [("spac_full", a) for a in PRIOR_ARMS]
             + [("prior_pop", "spac_noprior"), ("no_spectrum", "prior_pop"),
                ("spectral_only", "time_only"), ("lf_only", "hf_only"),
                ("no_spectrum", "spectral_conditioning")],
    "screening": [("spac_full", "spac_no_screen"), ("spac_full", "spac_eq_screen"), ("spac_no_adm", "spac_core")],
    "admissibility": [("spac_full", "spac_no_adm"), ("spac_full", "spac_band2"), ("spac_no_screen", "spac_core")],
    "chain": [("spac_core", "dcem_uniform"), ("spac_no_adm", "spac_core"), ("spac_full", "spac_no_adm"), ("spac_full", "dcem_uniform")],
}
CHAIN_LABEL = {("spac_core", "dcem_uniform"): "learned prior",
               ("spac_no_adm", "spac_core"): "screening",
               ("spac_full", "spac_no_adm"): "admissibility",
               ("spac_full", "dcem_uniform"): "all SPAC components"}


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


def scalar_min(F, ref):
    L = np.log(np.maximum(F / ref, 1e-12))
    A_, B_ = W[:, :1] * L[None, :, 0], W[:, 1:] * L[None, :, 1]
    return np.min(np.maximum(A_, B_) + C.TCHEBY_RHO * (A_ + B_), axis=1)


# ------------------------------------------------------------------------------ data
def load_rows(args, prep):
    rows, missing = [], []
    for cfm in args.models:
        rdir = Path(args.root) / "results_spac" / cfm / "runs"
        if not rdir.exists():
            continue
        for key in prep["val"]:
            runs = []
            for arm in ARMS:
                for seed in args.seeds:
                    p = rdir / f"{key}__s{seed}__{arm}.pkl"
                    if p.exists():
                        r = pickle.load(open(p, "rb"))
                        runs.append((arm, seed, r))
                    else:
                        missing.append(f"{cfm}/{key}__s{seed}__{arm}")
            if not runs:
                continue
            common = sorted(set.intersection(*[set(r["snapshots"]) for _, _, r in runs]))
            final = max(c for c in common if c <= args.final_budget)
            cps = [c for c in common if c <= final]
            fin = np.vstack([r["snapshots"][final]["F"] for _, _, r in runs])
            fin_adm = np.vstack([r["snapshots"][final]["F_adm"] for _, _, r in runs])
            ref = np.maximum(fin.min(0), 1e-12)
            best_all = scalar_min(fin[S.nondominated(fin)], ref)
            best_adm = scalar_min(fin_adm[S.nondominated(fin_adm)], ref)
            tr = prep["trajs"][key]
            for arm, seed, r in runs:
                for cp in cps:
                    sn = r["snapshots"][cp]
                    d = sn["chosen"]["deliver"]
                    row = {"cfm": cfm, "key": key, "regime": regime(key), "seed": seed, "arm": arm,
                           "budget": cp, "screen_active": bool(r.get("screen_active", False)),
                           "hv_all": S.hv_box(sn["F"], ref), "hv_adm": S.hv_box(sn["F_adm"], ref),
                           "regret_all": float(np.mean(scalar_min(sn["F"], ref) - best_all)),
                           "regret_adm": float(np.mean(scalar_min(sn["F_adm"], ref) - best_adm)),
                           "spacing_nrmse": d["F"][0], "fuel_nrmse": d["F"][1],
                           "spacing_rmse_m": d["F"][0] * tr.sp_denom,
                           "admissible": float(d["admissible"])}
                    if "kin" in d:
                        for k_ in ("chatter", "vhf_share", "acc_w1", "vsp_w1", "speed_rmse",
                                   "acc_rmse", "jerk_rmse"):
                            row[k_] = float(d["kin"][k_])
                    if cp in args.mape_budgets:
                        row["fuel_mape_pct"] = K.post_metrics(tr, d["beta"], cfm)["mape_fr"]
                    rows.append(row)
        print(cfm, "loaded", sum(r["cfm"] == cfm for r in rows), "rows", flush=True)
    return pd.DataFrame(rows), missing


# ------------------------------------------------------------------------------ stats
def contrasts(T, budgets, min_n=6):
    out = []
    for fam, pairs in FAMILIES.items():
        for cfm in T.cfm.unique():
            if fam == "screening" and cfm == "ghr":
                continue                       # screening never active for GHR
            for b in budgets:
                X = T[(T.cfm == cfm) & (T.budget == b)]
                metrics = FRONT + ([m for m in DELIVER if m in X and X[m].notna().any()]
                                   if fam in ("admissibility", "chain") else [])
                for m in metrics:
                    P = X.pivot(index="key", columns="arm", values=m)
                    for a, c in pairs:
                        if a not in P or c not in P:
                            continue
                        Q = P[[a, c]].dropna()
                        if len(Q) < min_n:
                            continue
                        d = (Q[a] - Q[c]).to_numpy()
                        better = d > 1e-12 if m in HIGHER_BETTER else d < -1e-12
                        rel_med = Q[a].median() / Q[c].median() - 1 if Q[c].median() != 0 else np.nan
                        out.append({"family": fam, "cfm": cfm, "budget": b, "metric": m,
                                    "contrast": f"{a} - {c}", "arm_a": a, "arm_b": c,
                                    "median_a": Q[a].median(), "median_b": Q[c].median(),
                                    "mean_a": Q[a].mean(), "mean_b": Q[c].mean(),
                                    "rel_change_of_medians": rel_med,
                                    "rel_change_of_means": Q[a].mean() / Q[c].mean() - 1 if Q[c].mean() else np.nan,
                                    "a_better_share": float(np.mean(better)),
                                    "p": paired_test(Q[a], Q[c]), "n": len(Q)})
    O = pd.DataFrame(out)
    if not O.empty:
        O["p_holm"] = np.nan
        for _, idx in O.groupby(["family", "metric"]).groups.items():
            O.loc[idx, "p_holm"] = holm(O.loc[idx, "p"].fillna(1))
    return O


def budget_to_match(T, pairs, metric="hv_all", tol=0.002):
    """
        Simulations arm a needs to reach the hypervolume of arm b at budget B (Eq. (80)).
    """
    rows = []
    for cfm in T.cfm.unique():
        X = T[T.cfm == cfm]
        Bs = np.array(sorted(X.budget.unique()))
        for a, c in pairs:
            for Bb in Bs[1:]:
                vals, low = [], []
                for key, g in X.groupby("key"):
                    pv = g.pivot(index="budget", columns="arm", values=metric).reindex(Bs)
                    if a not in pv or c not in pv:
                        continue
                    s, tgt = pv[a].to_numpy(), pv.loc[Bb, c] - tol
                    ok = s >= tgt - 1e-12
                    if not ok.any():
                        vals.append(np.inf); low.append(False); continue
                    i = int(np.argmax(ok))
                    if i == 0:
                        vals.append(float(Bs[0])); low.append(True); continue
                    x0, x1, y0, y1 = np.log(Bs[i - 1]), np.log(Bs[i]), s[i - 1], s[i]
                    vals.append(float(np.exp(x0 + (tgt - y0) / max(y1 - y0, 1e-12) * (x1 - x0))))
                    low.append(False)
                if not vals:
                    continue
                v = np.array(vals); med = np.median(v)
                rows.append({"cfm": cfm, "contrast": f"{a} - {c}", "arm_a": a, "arm_b": c,
                             "metric": metric, "tolerance": tol, "baseline_budget": int(Bb),
                             "median_sims": med, "saving_factor": Bb / med if np.isfinite(med) else 0.0,
                             "lower_censored": bool(np.isfinite(med) and med <= Bs[0]),
                             "share_reached": float(np.isfinite(v).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--prep", default="work/prep.pkl")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--final-budget", type=int, default=5000,
                    help="ablation budget; the largest common checkpoint <= this value is used")
    ap.add_argument("--mape-budgets", type=int, nargs="+", default=[1000, 5000],
                    help="checkpoints at which the delivered fuel-rate MAPE is re-simulated")
    ap.add_argument("--min-n", type=int, default=6, help="minimum trajectories per contrast")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    K.configure_numba_threads(args.threads)
    root = Path(args.root)
    out = root / "results_spac" / "section6" / "6_3"
    out.mkdir(parents=True, exist_ok=True)
    prep = pickle.load(open(root / args.prep if not Path(args.prep).is_absolute() else args.prep, "rb"))

    D, missing = load_rows(args, prep)
    if D.empty:
        raise SystemExit("no ablation runs found")
    if missing:
        print(f"WARNING: {len(missing)} run files missing (e.g. {missing[:3]})", flush=True)
    pd.Series(missing, name="missing_run").to_csv(out / "audit_missing_runs.csv", index=False)
    D.to_csv(out / "ablation_per_run.csv", index=False)

    num = [c for c in FRONT + DELIVER if c in D]
    T = D.groupby(["cfm", "key", "regime", "arm", "budget"], as_index=False)[num].mean()
    T.to_csv(out / "ablation_per_trajectory.csv", index=False)
    budgets = sorted(T.budget.unique())

    def summ(X):
        s = {}
        for m in num:
            v = X[m].dropna()
            if not len(v):
                continue
            if m in ("chatter", "admissible"):
                s[m] = v.mean()
            else:
                s[f"{m}_median"] = v.median()
                s[f"{m}_q25"], s[f"{m}_q75"] = np.percentile(v, [25, 75])
        return pd.Series(s)
    SUM = T.groupby(["cfm", "arm", "budget"]).apply(summ).reset_index()
    SUM.to_csv(out / "table_6_3_summary.csv", index=False)
    T.groupby(["cfm", "regime", "arm", "budget"]).apply(summ).reset_index() \
        .to_csv(out / "table_6_3_summary_by_regime.csv", index=False)

    O = contrasts(T, budgets, args.min_n)
    O.to_csv(out / "table_6_3_contrasts.csv", index=False)

    pairs = [("spac_full", "spac_noprior"), ("spac_full", "prior_pop"), ("spac_full", "no_spectrum"),
             ("spac_full", "spac_no_screen"), ("spac_full", "spac_eq_screen"),
             ("spac_core", "dcem_uniform"), ("spac_full", "dcem_uniform")]
    M = pd.concat([budget_to_match(T, pairs, mtr) for mtr in ("hv_all", "hv_adm")], ignore_index=True)
    M.to_csv(out / "table_6_3_budget_to_match.csv", index=False)
    pickle.dump({"T": T, "O": O, "M": M, "budgets": budgets, "families": FAMILIES,
                 "chain_label": {f"{a} - {c}": v for (a, c), v in CHAIN_LABEL.items()}},
                open(out / "figdata_6_3.pkl", "wb"))

    print("\n=== Summary for Section 6.3 ===")
    with pd.option_context("display.width", 230, "display.max_columns", 30, "display.max_rows", 400):
        if O.empty:
            print("no contrasts (too few trajectories)")
            key_rows = O
        else:
            key_rows = O[(O.metric == "regret_all") & O.budget.isin([b for b in (200, 1000, budgets[-1]) if b in budgets])]
        for fam in (FAMILIES if not O.empty else []):
            X = key_rows[key_rows.family == fam]
            if X.empty:
                continue
            X = X.assign(rel=(100 * X.rel_change_of_medians).round(1))
            print(f"\n[{fam}] relative change of median regret (a vs b, %), share where a is better, Holm p")
            print(X[["cfm", "budget", "contrast", "rel", "a_better_share", "p_holm"]].round(3).to_string(index=False))
        A = pd.DataFrame() if O.empty else O[(O.family == "admissibility") & (O.budget == budgets[-1]) &
              O.metric.isin(["chatter", "acc_w1", "vsp_w1", "jerk_rmse", "spacing_rmse_m", "fuel_mape_pct"])]
        if not A.empty:
            print(f"\n[admissibility] delivered compromises at {budgets[-1]:,} simulations")
            print(A[["cfm", "metric", "contrast", "median_a", "median_b", "mean_a", "mean_b", "p_holm"]]
                  .round(4).to_string(index=False))
    print("\nOutputs in", out.resolve())
    print("ANALYSIS 6.3 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
