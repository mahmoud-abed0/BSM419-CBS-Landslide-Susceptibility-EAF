"""
Particle Swarm Optimization (PSO) for hyper-parameter tuning.
Kennedy & Eberhart (1995).

Every particle is one set of hyper-parameters. Each iteration it moves towards
  * the best position it has found itself   (cognitive part, c1)
  * the best position found by the swarm    (social part,    c2)
  v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x);   x = x + v
The inertia weight w decreases linearly (exploration -> exploitation).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Param:
    name: str
    low: float
    high: float
    kind: str = "float"   # "float", "int" or "log" (searched on log10 scale)

    def bounds(self):
        if self.kind == "log":
            return np.log10(self.low), np.log10(self.high)
        return self.low, self.high

    def decode(self, v):
        if self.kind == "log":
            return float(10 ** v)
        if self.kind == "int":
            return int(round(v))
        return float(v)


@dataclass
class PSOResult:
    best_params: dict
    best_score: float
    history: list = field(default_factory=list)   # best score after each iteration
    n_evaluations: int = 0


def pso_optimize(objective, space, n_particles=12, n_iter=15, w_max=0.9, w_min=0.4,
                 c1=1.5, c2=1.5, seed=42, verbose=True):
    """Maximise objective(params: dict) -> float over the search space (list of Param)."""
    rng = np.random.default_rng(seed)
    lo = np.array([p.bounds()[0] for p in space])
    hi = np.array([p.bounds()[1] for p in space])
    dim = len(space)
    vmax = 0.2 * (hi - lo)

    def decode(x):
        return {p.name: p.decode(v) for p, v in zip(space, x)}

    cache = {}

    def evaluate(x):
        params = decode(x)
        key = tuple(sorted(params.items()))
        if key not in cache:           # integer params often repeat -> do not re-train
            cache[key] = objective(params)
        return cache[key]

    X = lo + rng.random((n_particles, dim)) * (hi - lo)
    V = rng.uniform(-vmax, vmax, (n_particles, dim))
    scores = np.array([evaluate(x) for x in X])
    pbest, pbest_score = X.copy(), scores.copy()
    g = int(np.argmax(scores))
    gbest, gbest_score = X[g].copy(), scores[g]
    history = [float(gbest_score)]
    if verbose:
        print(f"    iter  0: best CV-AUC = {gbest_score:.4f}")

    for it in range(1, n_iter + 1):
        w = w_max - (w_max - w_min) * it / n_iter
        r1, r2 = rng.random((n_particles, dim)), rng.random((n_particles, dim))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, lo, hi)
        scores = np.array([evaluate(x) for x in X])
        improved = scores > pbest_score
        pbest[improved], pbest_score[improved] = X[improved], scores[improved]
        g = int(np.argmax(pbest_score))
        if pbest_score[g] > gbest_score:
            gbest, gbest_score = pbest[g].copy(), pbest_score[g]
        history.append(float(gbest_score))
        if verbose:
            print(f"    iter {it:2d}: best CV-AUC = {gbest_score:.4f}")

    return PSOResult(decode(gbest), float(gbest_score), history, len(cache))
