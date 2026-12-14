"""
Section 6.4 - Hyperparameter sensitivity and robustness of SPAC.

One-factor-at-a-time perturbations around the Table 3 baseline (Phase 4 arms of run_spac.py),
evaluated with the profiled and standard baselines of Phase 1 on a COMMON per-trajectory
reference (union of all final fronts at the sensitivity budget; for the admissible archive,
union over all checkpoints, so that admissible regret is non-negative).

Outputs (results_spac/section6/6_4/):
  sens_per_run.csv, sens_per_trajectory.csv     detail
  table_6_4a_changes_vs_base.csv                change of each setting relative to the baseline
                                                (median paired difference, bootstrap 95% CI,
                                                Wilcoxon p, Holm within metric)
  table_6_4b_ranking_robustness.csv             each setting versus each baseline method
  table_6_4c_admissibility_thresholds.csv       delivered kinematics and regret cost (c_pow, delta, phi)
  table_6_4d_eps_selection.csv                  delivered compromises for eps_S = 0.05/0.10/0.15
  table_6_4e_interactions.csv                   observed versus additive effects (B_s x r_s, c_pow x delta)
  table_6_4f_screening_cost.csv                 proxy and total wall time per run
  figdata_6_4.pkl

Usage:
  python -u code/analyze_sec_6_4.py --root . --prep work/prep.pkl
"""
from __future__ import annotations

import argparse
import pickle
import re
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
from run_spac import ARM, PHASE_ARMS, SENS, SENS_EXTRA_EPS

warnings.filterwarnings("ignore", category=RuntimeWarning)

MODELS = ["idm", "gipps", "ovm", "ghr"]
SENS_ARMS = PHASE_ARMS[4]
BASELINES = ["dcem_uniform", "nsga2_prof", "moead_prof", "nsga2_full", "moead_full"]
W = np.c_[C.PREF_LAMBDAS, 1 - C.PREF_LAMBDAS]
FRONT = ["hv_all", "hv_adm", "regret_all", "regret_adm"]
DELIVER = ["chatter", "jerk_rmse", "acc_rmse", "acc_w1", "vsp_w1", "speed_rmse", "spacing_rmse_m", "spacing_nrmse", "fuel_nrmse", "fuel_mape_pct", "admissible"]
HIGHER_BETTER = {"hv_all", "hv_adm"}
BASE_VALUE = {"tau": 0.85, "psd": 64, "off": 5000, "smin": 0.03, "smax": 0.50, "pg": 0.80, "gamma": 0.70,
              "rho": 0.05, "Bs": 1000, "rs": 4, "nh": 64,
              "phi": 0.005, "cpow": 4.0, "delta": 0.25}
PARAM_LABEL = {"tau": "τ", "psd": "PSD bins", "off": "offline budget", "smin": "prior σ_min",
               "smax": "prior σ_max",
               "pg": "p_g", "gamma": "γ", "rho": "ρ_aug", "Bs": "B_s", "rs": "r_s", "nh": "harmonics",
               "phi": "φ", "cpow": "c_pow", "delta": "δ"}


def parse_arm(arm):
    """
        ('param', value) for one-factor arms; ('interaction', label) for two-factor arms.
    """
    if arm == "sens_base":
        return "base", None
    m = re.fullmatch(r"sens_([A-Za-z]+)_([0-9.]+)", arm)
    if m:
        return m.group(1), float(m.group(2))
    return "interaction", arm.replace("sens_", "")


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


def boot_ci(d, rng, n=2000):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return np.nan, np.nan
    idx = rng.integers(0, len(d), (n, len(d)))
    meds = np.median(d[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def scalar_min(F, ref):
    L = np.log(np.maximum(F / ref, 1e-12))
    A_, B_ = W[:, :1] * L[None, :, 0], W[:, 1:] * L[None, :, 1]
    return np.min(np.maximum(A_, B_) + C.TCHEBY_RHO * (A_ + B_), axis=1)


# ------------------------------------------------------------------------------ data
def load(args, prep):
    rows, eps_rows, cost_rows, missing = [], [], [], []
    arms_all = SENS_ARMS + BASELINES
    for cfm in args.models:
        rdir = Path(args.root) / "results_spac" / cfm / "runs"
        if not rdir.exists():
            continue
        for key in prep["val"]:
            runs = []
            for arm in arms_all:
                for seed in args.seeds:
                    p = rdir / f"{key}__s{seed}__{arm}.pkl"
                    if p.exists():
                        runs.append((arm, seed, pickle.load(open(p, "rb"))))
                    elif not (cfm == "ghr" and ARM.get(arm, {}).get("skip_ghr")):
                        missing.append(f"{cfm}/{key}__s{seed}__{arm}")
            if not runs:
                continue
            common = sorted(set.intersection(*[set(r["snapshots"]) for _, _, r in runs]))
            final = max(c for c in common if c <= args.final_budget)
            cps = [c for c in common if c <= final]
            fin = np.vstack([r["snapshots"][final]["F"] for _, _, r in runs])
            adm_all = np.vstack([r["snapshots"][c]["F_adm"] for _, _, r in runs for c in cps])
            ref = np.maximum(fin.min(0), 1e-12)
            best_all = scalar_min(fin[S.nondominated(fin)], ref)
            best_adm = scalar_min(adm_all[S.nondominated(adm_all)], ref)
            tr = prep["trajs"][key]
            for arm, seed, r in runs:
                for cp in cps:
                    sn = r["snapshots"][cp]
                    d = sn["chosen"]["deliver"]
                    row = {"cfm": cfm, "key": key, "regime": regime(key), "seed": seed, "arm": arm,
                           "budget": cp, "hv_all": S.hv_box(sn["F"], ref), "hv_adm": S.hv_box(sn["F_adm"], ref),
                           "regret_all": float(np.mean(scalar_min(sn["F"], ref) - best_all)),
                           "regret_adm": float(np.mean(scalar_min(sn["F_adm"], ref) - best_adm)),
                           "spacing_nrmse": d["F"][0], "fuel_nrmse": d["F"][1],
                           "spacing_rmse_m": d["F"][0] * tr.sp_denom, "admissible": float(d["admissible"])}
                    if "kin" in d:
                        for k_ in ("chatter", "jerk_rmse", "acc_rmse", "acc_w1", "vsp_w1", "speed_rmse"):
                            row[k_] = float(d["kin"][k_])
                    if arm in SENS_ARMS and cp in args.mape_budgets:
                        row["fuel_mape_pct"] = K.post_metrics(tr, d["beta"], cfm)["mape_fr"]
                    rows.append(row)
                    if arm == "sens_base" and cp in args.mape_budgets:
                        for rule, eps in [("deliver", 0.10)] + [(f"eps{e:g}_adm", e) for e in SENS_EXTRA_EPS]:
                            if rule not in sn["chosen"]:
                                continue
                            dd = sn["chosen"][rule]
                            er = {"cfm": cfm, "key": key, "regime": regime(key), "seed": seed, "budget": cp,
                                  "eps_S": eps, "spacing_nrmse": dd["F"][0], "fuel_nrmse": dd["F"][1],
                                  "spacing_rmse_m": dd["F"][0] * tr.sp_denom,
                                  "fuel_mape_pct": K.post_metrics(tr, dd["beta"], cfm)["mape_fr"]}
                            if "kin" in dd:
                                er.update({k_: float(dd["kin"][k_]) for k_ in
                                           ("chatter", "jerk_rmse", "acc_rmse", "acc_w1", "vsp_w1")})
                            eps_rows.append(er)
                if arm in SENS_ARMS:
                    cost_rows.append({"cfm": cfm, "key": key, "seed": seed, "arm": arm,
                                      "proxy_wall_s": r.get("proxy_wall_s", np.nan),
                                      "total_wall_s": r.get("total_wall_s", np.nan)})
        print(cfm, "loaded", sum(x["cfm"] == cfm for x in rows), "rows", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(eps_rows), pd.DataFrame(cost_rows), missing


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--prep", default="work/prep.pkl")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--final-budget", type=int, default=5000)
    ap.add_argument("--mape-budgets", type=int, nargs="+", default=[1000, 5000])
    ap.add_argument("--rank-budgets", type=int, nargs="+", default=[200, 1000, 5000])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--min-n", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    K.configure_numba_threads(args.threads)
    rng = np.random.default_rng(2024)
    root = Path(args.root)
    out = root / "results_spac" / "section6" / "6_4"
    out.mkdir(parents=True, exist_ok=True)
    prep = pickle.load(open(root / args.prep if not Path(args.prep).is_absolute() else args.prep, "rb"))

    D, E, COST, missing = load(args, prep)
    if D.empty:
        raise SystemExit("no Phase 4 runs found")
    if missing:
        print(f"WARNING: {len(missing)} run files missing (e.g. {missing[:3]})", flush=True)
    pd.Series(missing, name="missing_run").to_csv(out / "audit_missing_runs.csv", index=False)
    D.to_csv(out / "sens_per_run.csv", index=False)
    num = [c for c in FRONT + DELIVER if c in D]
    T = D.groupby(["cfm", "key", "regime", "arm", "budget"], as_index=False)[num].mean()
    T.to_csv(out / "sens_per_trajectory.csv", index=False)
    budgets = sorted(T.budget.unique())

    # (a) change of each setting relative to the baseline configuration
    rows = []
    for arm in [a for a in SENS_ARMS if a != "sens_base"]:
        param, val = parse_arm(arm)
        for cfm in T.cfm.unique():
            for b in budgets:
                X = T[(T.cfm == cfm) & (T.budget == b)]
                for m in [c for c in num if X[c].notna().any()]:
                    P = X.pivot(index="key", columns="arm", values=m)
                    if arm not in P or "sens_base" not in P:
                        continue
                    Q = P[[arm, "sens_base"]].dropna()
                    if len(Q) < args.min_n:
                        continue
                    d = (Q[arm] - Q.sens_base).to_numpy()
                    lo, hi = boot_ci(d, rng, args.n_boot)
                    rows.append({"cfm": cfm, "arm": arm, "param": param, "value": val, "budget": b,
                                 "metric": m, "median_base": Q.sens_base.median(), "median_arm": Q[arm].median(),
                                 "mean_base": Q.sens_base.mean(), "mean_arm": Q[arm].mean(),
                                 "delta_median": Q[arm].median() - Q.sens_base.median(),
                                 "rel_change_of_medians": Q[arm].median() / Q.sens_base.median() - 1
                                 if Q.sens_base.median() else np.nan,
                                 "median_paired_diff": float(np.median(d)), "ci_low": lo, "ci_high": hi,
                                 "p": paired_test(Q[arm], Q.sens_base), "n": len(Q)})
    A = pd.DataFrame(rows)
    if not A.empty:
        A["p_holm"] = np.nan
        for _, idx in A.groupby("metric").groups.items():
            A.loc[idx, "p_holm"] = holm(A.loc[idx, "p"].fillna(1))
    A.to_csv(out / "table_6_4a_changes_vs_base.csv", index=False)

    # (b) ranking robustness against the baseline methods
    rows = []
    for arm in SENS_ARMS:
        for cfm in T.cfm.unique():
            for b in [x for x in args.rank_budgets if x in budgets]:
                X = T[(T.cfm == cfm) & (T.budget == b)]
                P = X.pivot(index="key", columns="arm", values="regret_all")
                if arm not in P:
                    continue
                for base in [x for x in BASELINES if x in P]:
                    Q = P[[arm, base]].dropna()
                    if len(Q) < args.min_n:
                        continue
                    d = (Q[arm] - Q[base]).to_numpy()
                    lo, hi = boot_ci(d, rng, args.n_boot)
                    rows.append({"cfm": cfm, "arm": arm, "param": parse_arm(arm)[0], "value": parse_arm(arm)[1],
                                 "budget": b, "baseline": base, "share_better": float(np.mean(d < -1e-12)),
                                 "median_paired_diff": float(np.median(d)), "ci_low": lo, "ci_high": hi,
                                 "p": paired_test(Q[arm], Q[base])})
    B = pd.DataFrame(rows)
    if not B.empty:
        B["p_holm"] = holm(B["p"].fillna(1))
    B.to_csv(out / "table_6_4b_ranking_robustness.csv", index=False)

    # (c) admissibility thresholds
    adm_arms = ["sens_base"] + [a for a in SENS_ARMS if parse_arm(a)[0] in ("cpow", "delta", "phi")
                                or a.startswith("sens_cpow") and "delta" in a]
    Xc = T[T.arm.isin(adm_arms) & (T.budget == budgets[-1])]
    agg = {m: (m, "mean" if m in ("chatter", "admissible") else "median")
           for m in ["chatter", "jerk_rmse", "acc_rmse", "acc_w1", "vsp_w1", "spacing_rmse_m",
                     "fuel_mape_pct", "regret_all", "regret_adm", "admissible"] if m in Xc}
    Cc = Xc.groupby(["cfm", "arm"]).agg(**agg).reset_index()
    Cc["param"] = Cc.arm.map(lambda a: parse_arm(a)[0]); Cc["value"] = Cc.arm.map(lambda a: parse_arm(a)[1])
    Cc.to_csv(out / "table_6_4c_admissibility_thresholds.csv", index=False)

    # (d) final epsilon selection
    if not E.empty:
        Te = E.groupby(["cfm", "key", "eps_S", "budget"], as_index=False).mean(numeric_only=True)
        mets = [m for m in ["spacing_rmse_m", "spacing_nrmse", "fuel_nrmse", "fuel_mape_pct", "jerk_rmse",
                            "acc_rmse", "acc_w1", "vsp_w1", "chatter"] if m in Te]
        Ed = Te.groupby(["cfm", "budget", "eps_S"]).agg(
            **{f"{m}_median": (m, "median") for m in mets if m != "chatter"},
            **({"chatter": ("chatter", "mean")} if "chatter" in mets else {})).reset_index()
        Ed.to_csv(out / "table_6_4d_eps_selection.csv", index=False)
        Te.to_csv(out / "eps_selection_per_trajectory.csv", index=False)
    else:
        Te = Ed = pd.DataFrame()

    # (e) interactions: observed effect versus additive prediction from the one-factor arms
    rows = []
    med = T.groupby(["cfm", "arm", "budget"])[["regret_all", "chatter"]].median(numeric_only=True)
    for arm in [a for a in SENS_ARMS if parse_arm(a)[0] == "interaction"]:
        lab = arm.replace("sens_", "")
        m1 = re.fullmatch(r"Bs([0-9.]+)_rs([0-9.]+)", lab)
        m2 = re.fullmatch(r"cpow([0-9.]+)_delta([0-9.]+)", lab)
        if m1:
            a1, a2 = f"sens_Bs_{float(m1.group(1)):g}", f"sens_rs_{float(m1.group(2)):g}"
        elif m2:
            a1, a2 = f"sens_cpow_{float(m2.group(1)):g}", f"sens_delta_{float(m2.group(2)):g}"
        else:
            continue
        for cfm in T.cfm.unique():
            for b in budgets:
                for m in ("regret_all", "chatter"):
                    try:
                        base = med.loc[(cfm, "sens_base", b), m]
                        obs = med.loc[(cfm, arm, b), m] - base
                        add = (med.loc[(cfm, a1, b), m] - base) + (med.loc[(cfm, a2, b), m] - base)
                    except KeyError:
                        continue
                    if not np.isfinite(obs):
                        continue
                    rows.append({"cfm": cfm, "interaction": lab, "budget": b, "metric": m,
                                 "observed_delta": obs, "additive_delta": add, "interaction_residual": obs - add})
    I = pd.DataFrame(rows)
    I.to_csv(out / "table_6_4e_interactions.csv", index=False)

    # (f) screening cost
    if not COST.empty:
        Fc = COST.groupby(["cfm", "arm"])[["proxy_wall_s", "total_wall_s"]].median().reset_index()
        Fc.to_csv(out / "table_6_4f_screening_cost.csv", index=False)

    pickle.dump({"T": T, "A": A, "B": B, "C": Cc, "E": Te, "I": I, "budgets": budgets,
                 "SENS": SENS, "BASE_VALUE": BASE_VALUE, "PARAM_LABEL": PARAM_LABEL},
                open(out / "figdata_6_4.pkl", "wb"))

    print("\n=== Summary for Section 6.4 ===")
    with pd.option_context("display.width", 230, "display.max_columns", 30, "display.max_rows", 400):
        if not A.empty:
            X = A[(A.metric == "regret_all") & A.budget.isin([b for b in (200, 1000, budgets[-1]) if b in budgets])]
            X = X.assign(rel=(100 * X.rel_change_of_medians).round(1))
            print("\n[a] change of median unrestricted regret relative to the baseline (%) and Holm p")
            print(X.pivot_table(index=["param", "value"], columns=["cfm", "budget"], values="rel").round(1))
        if not B.empty:
            Y = B[(B.budget == min(args.rank_budgets[1:2] or [budgets[0]], key=lambda v: v))
                  & B.baseline.isin(["dcem_uniform", "nsga2_prof", "moead_prof"])]
            print("\n[b] share of trajectories in which each setting beats the profiled baselines (regret)")
            print(Y.pivot_table(index="arm", columns=["cfm", "baseline"], values="share_better").round(2))
        if not Cc.empty:
            print("\n[c] admissibility thresholds at the final budget")
            print(Cc.round(4).to_string(index=False))
        if not Ed.empty:
            print("\n[d] final epsilon selection")
            print(Ed.round(4).to_string(index=False))
    print("\nOutputs in", out.resolve())
    print("ANALYSIS 6.4 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
