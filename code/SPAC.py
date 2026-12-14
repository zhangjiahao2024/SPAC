"""
Both objectives are NRMSE (spacing NRMSE, fuel-rate NRMSE), computed by the
shared kernel `numba_joint_kernel` / its profiled twin `profiled_kernel`.

Three components, each of which can be switched off for ablation:

1. Exact fuel-coefficient profiling (variable projection).
   The search space is the CF parameters only; alpha0..alpha2 are solved
   exactly for every CF candidate (see profiled_kernel.py). This is lossless
   for the Pareto front because spacing NRMSE does not depend on alpha.

2. D-CEM: decomposition-based multi-objective cross-entropy search.
   One diagonal Gaussian per preference lambda in PREF_LAMBDAS. Elites of
   subproblem k are the best evaluated points under the augmented Tchebycheff
   scalarisation of LOG objectives (scale-free: lambda trades relative
   degradation of spacing vs fuel). Mean/std are updated in closed form
   (the MLE of a diagonal Gaussian), with smoothing. A fraction
   1 - GUIDED_RATIO of each batch is uniform exploration.

3. Amortised spectral prior.
   A small network q(beta_cf | spectral descriptors, lambda) is trained ACROSS
   calibration trajectories on the D-CEM elites, then used to initialise the
   per-lambda Gaussians for an unseen trajectory.
"""
from __future__ import annotations

import time
import numpy as np
from scipy import signal
from scipy.integrate import cumulative_trapezoid

import calibration_config as C
from calibration_config import get_model_config
import numba_joint_kernel as K
import profiled_kernel as PK


# =============================================================================
# 1. Spectral descriptors of an OBSERVED trajectory
# =============================================================================
def _welch(x):
    n = len(x)
    nper = int(min(2048, n))
    f, p = signal.welch(np.asarray(x, float) - np.mean(x), fs=C.FS, nperseg=nper,
                        noverlap=nper // 2, detrend="constant")
    return f, p


def adaptive_cutoff(f, p, tau=C.ENERGY_THRESHOLD):
    """
        Smallest f in [F_MIN, F_MAX] whose cumulative PSD energy >= tau (Eq. 41)
        and the implied high-frequency energy ratio (Eq. 42).
    """
    m = (f >= C.F_MIN) & (f <= C.F_MAX)
    ff, pp = f[m], p[m]
    if len(ff) < 3 or not np.all(np.isfinite(pp)) or pp.sum() <= 0:
        return C.LF_CUTOFF_DEFAULT, np.nan
    cum = cumulative_trapezoid(pp, ff, initial=0.0)
    E = cum[-1]
    if E <= 0:
        return C.LF_CUTOFF_DEFAULT, np.nan
    idx = int(min(np.searchsorted(cum, tau * E), len(ff) - 1))
    fc = float(max(ff[idx], C.F_MIN))
    r_hf = float(1.0 - cum[idx] / E)
    return fc, r_hf


def _filt(x, fc, btype):
    sos = signal.butter(4, fc, btype=btype, fs=C.FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def _binned_log_psd(f, p, nbins=C.PSD_BINS):
    centers = np.geomspace(C.F_MIN, C.F_MAX, nbins)
    ok = f > 0
    return np.interp(np.log(centers), np.log(f[ok]), np.log(p[ok] + 1e-12))


CONTEXT_NAMES = (
    "log_fc", "r_hf", "v_mean", "v_std", "a_std", "s_mean", "s_std",
    "s_eq_intercept", "s_eq_slope", "s_hf_frac", "a_hf_std", "dv_abs_mean",
    "a_spec_centroid",
)
assert len(CONTEXT_NAMES) == C.CONTEXT_DIM


def spectral_descriptor(traj: K.TrajectoryArrays) -> dict:
    """
        Trajectory-level descriptors computed from observed data only.
    """
    v, a, s = traj.v_obs, traj.a_obs, traj.sp_obs
    dv = traj.v_lead - v
    f, pv = _welch(v)
    _, pa = _welch(a)
    _, ps = _welch(s)
    fc, r_hf = adaptive_cutoff(f, pv)
    s_lf = _filt(s, fc, "low")
    v_lf = _filt(v, fc, "low")
    s_hf = s - s_lf
    a_hf = _filt(a, fc, "high")
    # LF "behavioural skeleton": equilibrium spacing-speed relation s ~ s0 + T v
    m = v_lf > 1.0
    if m.sum() > 60 and np.ptp(v_lf[m]) > 0.5:
        slope, intercept = np.polyfit(v_lf[m], s_lf[m], 1)
    else:
        slope, intercept = 0.0, float(np.mean(s))
    band = (f >= C.F_MIN) & (f <= C.F_MAX)
    centroid = float(np.sum(f[band] * pa[band]) / (np.sum(pa[band]) + 1e-12))
    ctx = np.array([
        np.log(fc), np.nan_to_num(r_hf, nan=0.15), v.mean(), v.std(), a.std(),
        s.mean(), s.std(), intercept, slope, s_hf.std() / (s.std() + 1e-9),
        a_hf.std(), np.abs(dv).mean(), centroid,
    ], dtype=np.float64)
    psd = np.stack([_binned_log_psd(f, pv), _binned_log_psd(f, pa),
                    _binned_log_psd(f, ps)])          # (3, PSD_BINS) HF tokens
    return {"context": ctx, "psd": psd, "f_c": fc, "r_hf": r_hf}


class FeatureEncoder:
    """
        Standardised context + PCA of the 3 x PSD_BINS log-PSD (fit on calibration
        trajectories only). With ~10^2 trajectories a conv/attention encoder of the
        raw spectra is not identifiable; a compact linear projection is.
    """

    def __init__(self, n_pca=8):
        self.n_pca = n_pca

    def fit(self, descs):
        Xc = np.stack([d["context"] for d in descs])
        Xp = np.stack([d["psd"].ravel() for d in descs])
        self.c_mu, self.c_sd = Xc.mean(0), Xc.std(0) + 1e-9
        self.p_mu, self.p_sd = Xp.mean(0), Xp.std(0) + 1e-9
        Z = (Xp - self.p_mu) / self.p_sd
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        k = int(min(self.n_pca, Vt.shape[0]))
        self.V = Vt[:k].T
        sc = Z @ self.V
        self.s_sd = sc.std(0) + 1e-9
        self.explained = float((S[:k] ** 2).sum() / (S ** 2).sum())
        return self

    def transform(self, descs):
        Xc = np.stack([d["context"] for d in descs])
        Xp = np.stack([d["psd"].ravel() for d in descs])
        zc = np.clip((Xc - self.c_mu) / self.c_sd, -6, 6)
        zp = np.clip(((Xp - self.p_mu) / self.p_sd) @ self.V / self.s_sd, -6, 6)
        return np.hstack([zc, zp])

    @property
    def dim(self):
        return C.CONTEXT_DIM + self.V.shape[1]


# =============================================================================
# 2. Amortised, preference-conditioned Gaussian prior (numpy MLP, Adam)
# =============================================================================
def _lam_feat(lam):
    x = 2.0 * np.asarray(lam, float) - 1.0
    return np.stack([x, x * x], axis=-1)


class AmortizedPrior:
    """
        q(u | features, lambda) = N(mu, diag sigma^2) on the normalised CF space.
        mu = sigmoid(.), log sigma bounded to [log SIGMA_MIN, log SIGMA_MAX].
    """
    def __init__(self, in_dim, out_dim, hidden=C.EMBED_DIM,
                 sigma_min=C.SIGMA_MIN, sigma_max=C.SIGMA_MAX, seed=0):
        rng = np.random.default_rng(seed)
        self.in_dim, self.out_dim = in_dim + 2, out_dim
        self.lo, self.hi = np.log(sigma_min), np.log(sigma_max)

        def init(fi, fo):
            return rng.normal(0, np.sqrt(1.0 / fi), (fi, fo))
        self.p = {
            "W1": init(self.in_dim, hidden), "b1": np.zeros(hidden),
            "W2": init(hidden, hidden), "b2": np.zeros(hidden),
            "W3": init(hidden, 2 * out_dim) * 0.1, "b3": np.zeros(2 * out_dim),
        }

    # --- forward / backward ------------------------------------------------
    def _forward(self, X):
        p = self.p
        h1 = np.tanh(X @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        o = h2 @ p["W3"] + p["b3"]
        d = self.out_dim
        mu = 1.0 / (1.0 + np.exp(-o[:, :d]))
        sg = 1.0 / (1.0 + np.exp(-o[:, d:]))
        logs = self.lo + (self.hi - self.lo) * sg
        return mu, logs, (X, h1, h2, mu, sg, logs)

    def _nll_grad(self, X, Y):
        mu, logs, (X, h1, h2, mu, sg, logs) = self._forward(X)
        inv = np.exp(-2 * logs)
        r = Y - mu
        B = X.shape[0]
        nll = np.mean(np.sum(logs + 0.5 * r * r * inv, axis=1))
        g_mu = -r * inv
        g_logs = 1.0 - r * r * inv
        go = np.hstack([g_mu * mu * (1 - mu), g_logs * (self.hi - self.lo) * sg * (1 - sg)]) / B
        p = self.p
        g = {"W3": h2.T @ go, "b3": go.sum(0)}
        gz2 = (go @ p["W3"].T) * (1 - h2 ** 2)
        g["W2"], g["b2"] = h1.T @ gz2, gz2.sum(0)
        gz1 = (gz2 @ p["W2"].T) * (1 - h1 ** 2)
        g["W1"], g["b1"] = X.T @ gz1, gz1.sum(0)
        return nll, g

    def _inputs(self, F, lam):
        return np.hstack([F, _lam_feat(lam)])

    def nll(self, F, lam, Y):
        mu, logs, _ = self._forward(self._inputs(F, lam))
        r = Y - mu
        return float(np.mean(np.sum(logs + 0.5 * r * r * np.exp(-2 * logs), 1)))

    def fit(self, F, lam, Y, F_val=None, lam_val=None, Y_val=None, lr=1e-3,
            steps=6000, batch=C.REPLAY_BATCH_SIZE, wd=1e-4, eval_every=200,
            patience=8, seed=0, verbose=False):
        rng = np.random.default_rng(seed)
        X = self._inputs(F, lam)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        s = {k: np.zeros_like(v) for k, v in self.p.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        best, best_p, bad, hist = np.inf, None, 0, []
        for it in range(1, steps + 1):
            idx = rng.integers(0, X.shape[0], batch)
            _, g = self._nll_grad(X[idx], Y[idx])
            for k in self.p:
                if k.startswith("W"):
                    g[k] = g[k] + wd * self.p[k]
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                s[k] = b2 * s[k] + (1 - b2) * g[k] ** 2
                mh = m[k] / (1 - b1 ** it)
                sh = s[k] / (1 - b2 ** it)
                self.p[k] -= lr * mh / (np.sqrt(sh) + eps)
            if F_val is not None and it % eval_every == 0:
                v = self.nll(F_val, lam_val, Y_val)
                hist.append((it, self.nll(F, lam, Y), v))
                if verbose:
                    print(f"  step {it}: train NLL {hist[-1][1]:.3f}  val NLL {v:.3f}")
                if v < best - 1e-4:
                    best, best_p, bad = v, {k: x.copy() for k, x in self.p.items()}, 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best_p is not None:
            self.p = best_p
        return hist

    def predict(self, feat, lambdas):
        lambdas = np.asarray(lambdas, float)
        Fr = np.repeat(np.atleast_2d(feat), len(lambdas), axis=0)
        mu, logs, _ = self._forward(self._inputs(Fr, lambdas))
        return mu, np.exp(logs)


# =============================================================================
# 3. Problems, evaluation recorder, Pareto utilities
# =============================================================================
class ProfiledProblem:
    """
    Search over normalised CF parameters; alpha solved exactly per candidate.
    """
    kind = "profiled"

    def __init__(self, traj, cfm):
        self.traj, self.cfm, self.cfg = traj, cfm, get_model_config(cfm)
        self.dim = self.cfg["cf_dim"]
        self.aux_dim = 3

    def evaluate(self, U):
        cf = self.cfg["cf_lb"] + U * (self.cfg["cf_ub"] - self.cfg["cf_lb"])
        return PK.profile_batch(self.traj, cf, self.cfm)

    def to_beta(self, U, aux):
        cf = self.cfg["cf_lb"] + U * (self.cfg["cf_ub"] - self.cfg["cf_lb"])
        return np.hstack([cf, aux])


class FullProblem:
    """
        Search over normalised [CF, alpha] with the shared kernel (paper-style Joint).
    """
    kind = "full"

    def __init__(self, traj, cfm):
        self.traj, self.cfm, self.cfg = traj, cfm, get_model_config(cfm)
        self.dim = self.cfg["param_dim"]
        self.aux_dim = 0

    def evaluate(self, U):
        beta = self.cfg["lb"] + U * (self.cfg["ub"] - self.cfg["lb"])
        return K.evaluate_batch(self.traj, beta, self.cfm), np.zeros((len(U), 0))

    def to_beta(self, U, aux):
        return self.cfg["lb"] + U * (self.cfg["ub"] - self.cfg["lb"])


class FixedAlphaProblem:
    """
        CF-only search with alpha fixed (Split: alpha fitted on observed kinematics).
        F[:,0] = spacing NRMSE (what Split optimises), F[:,1] = resulting fuel NRMSE.
    """
    kind = "fixed_alpha"

    def __init__(self, traj, cfm, alpha):
        self.traj, self.cfm, self.cfg = traj, cfm, get_model_config(cfm)
        self.alpha = np.asarray(alpha, float)
        self.dim = self.cfg["cf_dim"]
        self.aux_dim = 0

    def evaluate(self, U):
        beta = self.to_beta(U, None)
        return K.evaluate_batch(self.traj, beta, self.cfm), np.zeros((len(U), 0))

    def to_beta(self, U, aux):
        cf = self.cfg["cf_lb"] + U * (self.cfg["cf_ub"] - self.cfg["cf_lb"])
        return np.hstack([cf, np.repeat(self.alpha[None], len(U), 0)])


def nondominated(F):
    """
        Indices of the 2-D non-dominated subset (minimisation), sorted by f0.
    """
    F = np.asarray(F)
    if len(F) == 0:
        return np.zeros(0, int)
    order = np.lexsort((F[:, 1], F[:, 0]))
    keep, best1 = [], np.inf
    for i in order:
        if F[i, 1] < best1:
            keep.append(i)
            best1 = F[i, 1]
    return np.asarray(keep, int)


class EvalRecorder:
    """
        Owns the simulation budget. Every evaluation goes through here, so all
        methods are compared on the same number of closed-loop simulations.
    """

    def __init__(self, problem, budget, checkpoints):
        self.problem, self.budget = problem, int(budget)
        self.U = np.empty((self.budget, problem.dim))
        self.F = np.empty((self.budget, 2))
        self.aux = np.empty((self.budget, problem.aux_dim))
        self.n = 0
        self.cps = sorted(c for c in checkpoints if c <= self.budget)
        if self.budget not in self.cps:
            self.cps.append(self.budget)
        self.snapshots = {}
        self.t0 = time.perf_counter()

    @property
    def done(self):
        return self.n >= self.budget

    @property
    def remaining(self):
        return self.budget - self.n

    def __call__(self, U):
        U = np.clip(np.asarray(U, float)[: self.remaining], 0.0, 1.0)
        if len(U) == 0:
            return np.zeros((0, 2))
        F, aux = self.problem.evaluate(U)
        a, b = self.n, self.n + len(U)
        self.U[a:b], self.F[a:b], self.aux[a:b] = U, F, aux
        self.n = b
        for cp in self.cps:
            if a < cp <= b and cp not in self.snapshots:
                self.snapshot(cp)
        return F

    def valid(self):
        F = self.F[: self.n]
        return np.where(np.all(F < 1e5, axis=1) & np.all(np.isfinite(F), axis=1))[0]

    def snapshot(self, cp, keep_beta=True):
        v = self.valid()
        nd = v[nondominated(self.F[v])]
        snap = {"F": self.F[nd].copy(), "wall": time.perf_counter() - self.t0}
        if keep_beta:
            snap["beta"] = self.problem.to_beta(self.U[nd], self.aux[nd])
        self.snapshots[cp] = snap


def select_eps(F_nd, eps=0.10):
    """
        Deliverable rule: lowest fuel NRMSE among solutions whose spacing NRMSE is
        within (1+eps) of the best spacing found. Normalisation-free.
    """
    lim = (1 + eps) * F_nd[:, 0].min()
    ok = np.where(F_nd[:, 0] <= lim)[0]
    return int(ok[np.argmin(F_nd[ok, 1])])


def select_knee(F_nd):
    """
        Paper rule (Eqs. 72-73): min-max normalise inside the archive, closest to (0,0).
    """
    lo, hi = F_nd.min(0), F_nd.max(0)
    Z = (F_nd - lo) / (hi - lo + 1e-12)
    return int(np.argmin(np.linalg.norm(Z, axis=1)))


def hv_box(F_nd, ref, box=2.0):
    """
        Normalised hypervolume inside [ref, box*ref] (ref = per-trajectory best
        known spacing / fuel). 1.0 would mean one solution matching both refs.
    """
    Q = np.asarray(F_nd) / np.asarray(ref)[None]
    Q = Q[(Q[:, 0] < box) & (Q[:, 1] < box)]
    if len(Q) == 0:
        return 0.0
    Q = Q[nondominated(Q)]
    Q = np.maximum(Q, 1.0)
    xs = np.append(Q[:, 0], box)
    hv = np.sum((xs[1:] - xs[:-1]) * (box - Q[:, 1]))
    return float(hv / (box - 1.0) ** 2)


# =============================================================================
# 4. D-CEM search engine
# =============================================================================
def tchebycheff_scores(F, W, rho=C.TCHEBY_RHO):
    """
        Augmented Tchebycheff on log objectives. F: (n,2), W: (K,2) -> (K,n).
    """
    L = np.log(np.maximum(F, 1e-12))
    D = L - L.min(0)
    WD0 = W[:, :1] * D[None, :, 0]
    WD1 = W[:, 1:2] * D[None, :, 1]
    return np.maximum(WD0, WD1) + rho * (WD0 + WD1)


def dcem_search(rec: EvalRecorder, rng, init_mu=None, init_sigma=None,
                lambdas=C.PREF_LAMBDAS, batch=C.DEFAULT_N_CANDIDATES,
                guided_ratio=C.GUIDED_RATIO, n_elite=10, smooth=0.7,
                sigma_floor=0.002, sigma_max=C.SIGMA_MAX, rho=C.TCHEBY_RHO,
                penalty=None):
    """
        D-CEM search engine.
        penalty(rec, valid_idx) -> additive score penalty (constraint handling).
    """
    lambdas = np.asarray(lambdas, float)
    W = np.stack([lambdas, 1 - lambdas], 1)
    Kp, d = len(lambdas), rec.problem.dim

    if init_mu is None:
        rec(rng.random((batch, d)))
        mu = np.full((Kp, d), 0.5)
        sigma = np.full((Kp, d), 0.3)
        first_fit = True
    else:
        mu = np.clip(np.asarray(init_mu, float), 0, 1).copy()
        sigma = np.clip(np.asarray(init_sigma, float), sigma_floor, sigma_max).copy()
        first_fit = False

    n_guided = int(round(guided_ratio * batch))
    per = np.full(Kp, n_guided // Kp)
    per[: n_guided - per.sum()] += 1

    def update(first):
        nonlocal mu, sigma
        v = rec.valid()
        if len(v) < n_elite:
            return
        S = tchebycheff_scores(rec.F[v], W, rho)
        if penalty is not None:
            S = S + penalty(rec, v)[None, :]
        for k in range(Kp):
            top = v[np.argpartition(S[k], n_elite - 1)[:n_elite]]
            E = rec.U[top]
            if first:
                mu[k], sigma[k] = E.mean(0), E.std(0)
            else:
                mu[k] = smooth * E.mean(0) + (1 - smooth) * mu[k]
                sigma[k] = smooth * E.std(0) + (1 - smooth) * sigma[k]
        sigma = np.clip(sigma, sigma_floor, sigma_max)

    if first_fit:
        update(first=True)
    while not rec.done:
        parts = [mu[k] + sigma[k] * rng.standard_normal((per[k], d)) for k in range(Kp)]
        parts.append(rng.random((batch - n_guided, d)))
        rec(np.clip(np.vstack(parts), 0.0, 1.0))
        update(first=False)
    return mu, sigma


def elites_per_lambda(rec: EvalRecorder, lambdas=C.PREF_LAMBDAS, n_elite=10, rho=C.TCHEBY_RHO):
    """
        Training targets for the amortised prior: top-n_elite points per lambda.
    """
    lambdas = np.asarray(lambdas, float)
    W = np.stack([lambdas, 1 - lambdas], 1)
    v = rec.valid()
    S = tchebycheff_scores(rec.F[v], W, rho)
    out = []
    for k in range(len(lambdas)):
        top = v[np.argsort(S[k])[:n_elite]]
        out.append(rec.U[top].copy())
    return np.stack(out)              # (K, n_elite, d)
