"""
Analysis of the SPAC experiments (one phase at a time).

Outputs in results_spac/:
  spac_phase{p}_per_run.csv          every run x checkpoint
  spac_phase{p}_per_trajectory.csv   seed-averaged
  spac_phase{p}_summary.csv          medians / means per model x arm x budget
  spac_phase{p}_contrasts.csv        paired Wilcoxon tests (Holm within phase x metric)
  spac_phase1_budget_to_match.csv    simulations SPAC needs to reach each baseline
  spac_phase{p}_hypervolume.png      admissible-front hypervolume curves

hv_all : hypervolume of the non-dominated front of all valid evaluations
hv_adm : hypervolume of the front restricted to spectrally admissible evaluations (same criterion applied to every method)
Both use the same per-trajectory reference (minimum of all final fronts in the phase).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import calibration_config as C
import SPAC as S
from run_spac import CPS_ALL, PHASE_ARMS, PHASE_BUDGET

MODELS = ["idm", "ghr", "gipps", "ovm"]
W = np.c_[C.PREF_LAMBDAS, 1 - C.PREF_LAMBDAS]
KIN = ["chatter", "vhf_share", "acc_w1", "vsp_w1", "speed_rmse", "acc_rmse", "jerk_rmse"]
PAIRS = {
    1: [],
    2: [("spectral_only", "time_only"), ("prior_pop", "spac_noprior"),
        ("spac_full", "prior_pop"), ("no_spectrum", "prior_pop"), ("lf_only", "hf_only")],
    3: [("spac_no_screen", "spac_core"), ("spac_no_adm", "spac_core")],
}
HIGHER_BETTER = {"hv_all", "hv_adm"}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty(len(p))
    out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out


def scalar_min(F, ref):
    L = np.log(np.maximum(F / ref, 1e-12))
    A, B = W[:, :1] * L[None, :, 0], W[:, 1:] * L[None, :, 1]
    return np.min(np.maximum(A, B) + C.TCHEBY_RHO * (A + B), axis=1)


def load_rows(root, prep, phase, arms, budget, seeds):
    rows = []
    for cfm in MODELS:
        rdir = root / "results_spac" / cfm / "runs"
        if not rdir.exists():
            continue
        missing = [f"{k}__s{s}__{a}" for k in prep["val"] for s in seeds for a in arms
                   if not (rdir / f"{k}__s{s}__{a}.pkl").exists()]
        if missing:
            print(f"WARNING phase {phase}: {cfm} skipped, {len(missing)} runs missing "
                  f"(e.g. {missing[0]})", flush=True)
            continue
        for key in prep["val"]:
            paths = [rdir / f"{key}__s{s}__{a}.pkl" for s in seeds for a in arms]
            runs = [pickle.load(open(p, "rb")) for p in paths]
            fin = np.vstack([r["snapshots"][budget]["F"] for r in runs])
            fin_adm = np.vstack([r["snapshots"][budget]["F_adm"] for r in runs])
            ref = np.maximum(fin.min(0), 1e-12)
            best_all = scalar_min(fin[S.nondominated(fin)], ref)
            best_adm = scalar_min(fin_adm[S.nondominated(fin_adm)], ref)
            den = prep["trajs"][key].sp_denom
            for r in runs:
                for cp in [c for c in sorted(r["snapshots"]) if c <= budget]:
                    sn = r["snapshots"][cp]
                    d = sn["chosen"]["deliver"]
                    row = dict(phase=phase, cfm=cfm, key=key, case=key.split("_")[0],
                               regime="smooth" if key[0] in "ABCDE" else "oscillatory",
                               seed=r["seed"], arm=r["arm"], budget=cp,
                               screen_active=r.get("screen_active", False),
                               hv_all=S.hv_box(sn["F"], ref), hv_adm=S.hv_box(sn["F_adm"], ref),
                               regret_all=float(np.mean(scalar_min(sn["F"], ref) - best_all)),
                               regret_adm=float(np.mean(scalar_min(sn["F_adm"], ref) - best_adm)),
                               adm_share=sn["adm_share"],
                               deliver_spacing_nrmse=d["F"][0], deliver_fuel_nrmse=d["F"][1],
                               deliver_spacing_rmse_m=d["F"][0] * den,
                               deliver_admissible=d["admissible"],
                               eps_admissible=sn["chosen"]["eps"]["admissible"],
                               invalid_share=sn["n_invalid"] / cp, wall_s=sn["wall_s"])
                    if "kin" in d:
                        row.update({f"deliver_{k}": d["kin"][k] for k in KIN})
                    rows.append(row)
    D = pd.DataFrame(rows)
    for c in ["deliver_chatter", "deliver_admissible", "eps_admissible", "screen_active"]:
        if c in D:
            D[c] = pd.to_numeric(D[c].map({True: 1.0, False: 0.0}), errors="coerce")
    return D


def contrasts(T, phase, arms, budgets):
    pairs = list(dict.fromkeys([("spac_full", a) for a in arms if a != "spac_full"] + PAIRS[phase]))
    metrics = ["hv_adm", "hv_all", "regret_adm"]
    kin = [f"deliver_{k}" for k in ["chatter", "acc_w1", "vsp_w1", "jerk_rmse"]]
    out = []
    for cfm in T.cfm.unique():
        for b in budgets:
            X = T[(T.cfm == cfm) & (T.budget == b)]
            for m in metrics + [k for k in kin if k in X and X[k].notna().any()]:
                P = X.pivot(index="key", columns="arm", values=m)
                for a, c in pairs:
                    if a not in P or c not in P or P[[a, c]].isna().any().any():
                        continue
                    d = (P[a] - P[c]).to_numpy()
                    nz = np.count_nonzero(np.round(d, 12))
                    p = wilcoxon(P[a], P[c]).pvalue if nz > 5 else np.nan
                    better = d > 1e-12 if m in HIGHER_BETTER else d < -1e-12
                    out.append(dict(cfm=cfm, budget=b, metric=m, contrast=f"{a} - {c}",
                                    mean_a=P[a].mean(), mean_b=P[c].mean(), mean_diff=d.mean(),
                                    rel_change=P[a].mean() / P[c].mean() - 1 if P[c].mean() else np.nan,
                                    better_share=better.mean(), p=p))
    O = pd.DataFrame(out)
    if not O.empty:
        O["p_holm"] = np.nan
        for _, idx in O.groupby("metric").groups.items():
            O.loc[idx, "p_holm"] = holm(O.loc[idx, "p"].fillna(1))
    return O


def budget_to_match(T, metric="hv_adm", tol=0.002):
    rows = []
    for cfm in T.cfm.unique():
        X = T[T.cfm == cfm]
        Bs = np.array(sorted(X.budget.unique()))
        for base in [a for a in X.arm.unique() if a != "spac_full"]:
            for Bb in [b for b in Bs if b >= 1000]:
                vals, low = [], []
                for key, g in X.groupby("key"):
                    pv = g.pivot(index="budget", columns="arm", values=metric).reindex(Bs)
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
                v = np.array(vals)
                med = np.median(v)
                rows.append(dict(cfm=cfm, metric=metric, baseline=base, baseline_budget=int(Bb),
                                 spac_median_sims=med,
                                 saving_factor=Bb / med if np.isfinite(med) else 0.0,
                                 share_reached=np.isfinite(v).mean(),
                                 share_at_first_checkpoint=np.mean(low)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=int, default=0, help="testing only")
    ap.add_argument("--max-traj", type=int, default=0, help="testing only")
    args = ap.parse_args()

    root, phase = Path(args.root), args.phase
    arms = PHASE_ARMS[phase]
    budget = args.budget or PHASE_BUDGET[phase]
    prep = pickle.load(open(args.prep, "rb"))

    if args.max_traj:
        prep["val"] = prep["val"][: args.max_traj]
    out = root / "results_spac"
    D = load_rows(root, prep, phase, arms, budget, args.seeds)
    D.to_csv(out / f"spac_phase{phase}_per_run.csv", index=False)
    num = [c for c in D.columns if c not in ("phase", "cfm", "key", "case", "regime", "seed", "arm", "budget")]
    T = D.groupby(["cfm", "key", "regime", "arm", "budget"], as_index=False)[num].mean(numeric_only=True)
    T.to_csv(out / f"spac_phase{phase}_per_trajectory.csv", index=False)
    budgets = sorted(T.budget.unique())

    agg = {"hv_adm": "median", "hv_all": "median", "regret_adm": "mean", "regret_all": "mean",
           "adm_share": "mean", "deliver_admissible": "mean", "eps_admissible": "mean",
           "deliver_spacing_rmse_m": "median", "deliver_fuel_nrmse": "median"}
    for k in KIN:
        if f"deliver_{k}" in T:
            agg[f"deliver_{k}"] = "mean" if k == "chatter" else "median"
    summ = T.groupby(["cfm", "arm", "budget"]).agg(agg).reset_index()
    summ.to_csv(out / f"spac_phase{phase}_summary.csv", index=False)
    O = contrasts(T, phase, arms, budgets)
    O.to_csv(out / f"spac_phase{phase}_contrasts.csv", index=False)

    if phase == 1:
        M = pd.concat([budget_to_match(T, "hv_adm"), budget_to_match(T, "hv_all")])
        M.to_csv(out / "spac_phase1_budget_to_match.csv", index=False)

    # fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    # for cfm, ax in zip(MODELS, axes.flat):
    #     X = T[T.cfm == cfm]
    #     for arm in arms:
    #         g = X[X.arm == arm].groupby("budget").hv_adm.median()
    #         if len(g):
    #             ax.plot(g.index, g.values, "o-", lw=2.2 if arm == "spac_full" else 1.2, label=arm)
    #     ax.set_title(cfm.upper()); ax.set_xscale("log"); ax.grid(alpha=0.2)
    #     ax.set_xlabel("CF simulations per trajectory"); ax.set_ylabel("Admissible-front hypervolume")
    # h, l = axes[0, 0].get_legend_handles_labels()
    # fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=9)
    # fig.savefig(out / f"spac_phase{phase}_hypervolume.png", dpi=170)
    # plt.close(fig)
    cols = ["cfm", "arm", "budget", "hv_adm", "hv_all", "regret_adm", "deliver_admissible"]
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(summ[cols].round(4).to_string(index=False))
    print("ANALYSIS COMPLETE", phase, flush=True)


if __name__ == "__main__":
    main()
