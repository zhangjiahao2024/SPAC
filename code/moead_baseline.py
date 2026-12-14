"""
Standard MOEA/D baseline (pymoo implementation) on the shared SAPC simulator.

pymoo MOEAD with its defaults for two objectives: Tchebycheff decomposition,
20 neighbours, neighbour-mating probability 0.9, SBX + polynomial mutation.
100 uniform reference directions give a population of 100, as for NSGA-II.
Every evaluation goes through the shared EvalRecorder, so the budget, checkpoints,
archive and deliverable rule are identical to the other arms.
"""
import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions


class _RecorderProblem(Problem):
    def __init__(self, rec):
        super().__init__(n_var=rec.problem.dim, n_obj=2, xl=0.0, xu=1.0)
        self.rec = rec

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.atleast_2d(X)
        F = np.full((len(X), 2), 1e6)
        if not self.rec.done:
            Fr = self.rec(X)                      # records, checkpoints, stops at budget
            F[: len(Fr)] = Fr
        out["F"] = np.where(np.isfinite(F), F, 1e6)


def moead_search(rec, rng, n_partitions=99, n_neighbors=20, prob_neighbor_mating=0.9):
    ref_dirs = get_reference_directions("uniform", 2, n_partitions=n_partitions)
    algorithm = MOEAD(ref_dirs, n_neighbors=n_neighbors,
                      prob_neighbor_mating=prob_neighbor_mating)
    minimize(_RecorderProblem(rec), algorithm, termination=("n_eval", rec.budget),
             seed=int(rng.integers(0, 2 ** 31 - 1)), verbose=False)
    return rec
