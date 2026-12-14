"""
SPAC online search: preference-decomposed cross-entropy method (D-CEM) with
(i) optional prior initialization, (ii) optional frequency-response screening during
the early phase, and (iii) optional spectral-admissibility penalty in elite selection.

With proxy=None and penalty=None this function reproduces SPAC.dcem_search exactly
(same random-number consumption and updates).
"""
from __future__ import annotations

import time

import numpy as np

import calibration_config as C
import SPAC as S


def spac_dcem(rec, rng, init_mu=None, init_sigma=None, proxy=None, screen_until=1000,
              mult=4, penalty=None, lambdas=C.PREF_LAMBDAS, batch=C.DEFAULT_N_CANDIDATES,
              guided_ratio=C.GUIDED_RATIO, n_elite=10, smooth=0.7, sigma_floor=0.002,
              sigma_max=C.SIGMA_MAX, rho=C.TCHEBY_RHO):
    """
        Performs the SPAC D-CEM search.

        Screening: while rec.n < screen_until, each spacing-weighted subproblem
        (lambda >= 0.5) draws mult x its share and keeps the best 1/mult by the proxy.
        Fuel-weighted subproblems and the uniform share are never screened.
        Penalty: penalty(rec, valid_idx) is added to the log-Tchebycheff scores before
        elite selection (inadmissible candidates are ranked last).
    """
    lambdas = np.asarray(lambdas, float)
    W = np.stack([lambdas, 1 - lambdas], 1)
    Kp, d = len(lambdas), rec.problem.dim
    n_guided = int(round(guided_ratio * batch))
    per = np.full(Kp, n_guided // Kp)
    per[: n_guided - per.sum()] += 1
    proxy_time = 0.0

    if init_mu is None:
        rec(rng.random((batch, d)))
        mu, sigma = np.full((Kp, d), 0.5), np.full((Kp, d), 0.3)
        first_fit = True
    else:
        mu = np.clip(np.asarray(init_mu, float), 0, 1).copy()
        sigma = np.clip(np.asarray(init_sigma, float), sigma_floor, sigma_max).copy()
        first_fit = False

    def update(first):
        nonlocal mu, sigma
        v = rec.valid()
        if len(v) < n_elite:
            return
        Sc = S.tchebycheff_scores(rec.F[v], W, rho)
        if penalty is not None:
            Sc = Sc + penalty(rec, v)[None, :]
        for k in range(Kp):
            E = rec.U[v[np.argpartition(Sc[k], n_elite - 1)[:n_elite]]]
            if first:
                mu[k], sigma[k] = E.mean(0), E.std(0)
            else:
                mu[k] = smooth * E.mean(0) + (1 - smooth) * mu[k]
                sigma[k] = smooth * E.std(0) + (1 - smooth) * sigma[k]
        sigma = np.clip(sigma, sigma_floor, sigma_max)

    if first_fit:
        update(True)
    while not rec.done:
        active = proxy is not None and rec.n < screen_until
        parts = []
        for k in range(Kp):
            m_k = mult if (active and lambdas[k] >= 0.5) else 1
            c = mu[k] + sigma[k] * rng.standard_normal((m_k * per[k], d))
            if m_k > 1:
                c = np.clip(c, 0.0, 1.0)
                t0 = time.perf_counter()
                s = np.asarray(proxy(c), float)
                proxy_time += time.perf_counter() - t0
                s = np.where(np.isfinite(s), s, np.inf)
                c = c[np.argsort(s, kind="stable")[: per[k]]]
            parts.append(c)
        parts.append(rng.random((batch - n_guided, d)))
        rec(np.clip(np.vstack(parts), 0.0, 1.0))
        update(False)
    return proxy_time
