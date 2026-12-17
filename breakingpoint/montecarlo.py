"""Monte Carlo estimation with Wilson score intervals (spec §2.6).

Monte Carlo is the fallback when a BDD would be too large, and an independent cross-check of the
exact engine in tests. Sampling is vectorised: every basic event is drawn for all samples at
once, studies are the AND of their events, and each gate is one NumPy reduction over its
children (see :func:`~breakingpoint.structure.evaluate_vectorized`). The cost is
O((events + V + E) · samples) with no per-sample Python loop.

Observed failures are handled by *rejection*: only samples in which every failed study fails
are kept, which is exactly conditioning. The number of accepted samples is always reported.

The 95% **Wilson score interval** is used rather than the normal ("Wald") interval because it
stays inside [0, 1] and keeps close to its nominal coverage when p̂ is near 0 or 1, which is
common here (a conclusion that almost always holds).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from breakingpoint.correlation import ReliabilityModel
from breakingpoint.importance import MEASURES, StudyImportance
from breakingpoint.model import ArgumentGraph
from breakingpoint.structure import evaluate_vectorized

#: z for a two-sided 95% interval.
Z95 = 1.959963984540054

SetProbability = Callable[[frozenset[str]], float]


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. O(1).

    centre = (p̂ + z²/2n) / (1 + z²/n),  half-width = z/(1 + z²/n) · √(p̂(1 − p̂)/n + z²/4n²)
    """
    if n <= 0:
        return 0.0, 1.0
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1 - phat) / n + z2 / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class WilsonEstimate:
    """A proportion with its interval and the sampling details needed to reproduce it."""

    estimate: float
    low: float
    high: float
    samples: int
    accepted_samples: int
    seed: int


@dataclass
class Estimate:
    """Sampled node values, already restricted to the samples consistent with the failures."""

    graph: ArgumentGraph
    model: ReliabilityModel
    samples: int
    seed: int
    accepted: int
    events: dict[str, NDArray[np.bool_]]
    studies: dict[str, NDArray[np.bool_]]
    nodes: dict[str, NDArray[np.bool_]]
    failed: frozenset[str] = field(default_factory=frozenset)

    @property
    def p_holds(self) -> float:
        """Estimated P(conclusion holds | failures)."""
        return self.node_p(self.graph.conclusion)

    def node_p(self, node: str) -> float:
        """Estimated P(node holds | failures)."""
        if self.accepted == 0:
            return 0.0
        return float(np.count_nonzero(self.nodes[node])) / self.accepted

    def interval(self) -> WilsonEstimate:
        """The conclusion's estimate with its 95% Wilson interval."""
        hits = int(np.count_nonzero(self.nodes[self.graph.conclusion]))
        low, high = wilson_interval(hits, self.accepted)
        return WilsonEstimate(self.p_holds, low, high, self.samples, self.accepted, self.seed)

    def joint_failure(self, members: frozenset[str]) -> float:
        """Estimated P(all members fail | failures); a shock member means the shock happens."""
        if self.accepted == 0:
            return 0.0
        mask = np.ones(self.accepted, dtype=np.bool_)
        for m in members:
            holds = self.studies[m] if m in self.studies else self.events[m]
            mask &= ~holds
        return float(np.count_nonzero(mask)) / self.accepted

    def shock_posteriors(self) -> dict[str, float]:
        """Estimated P(shock happened | failures) for each active group."""
        out: dict[str, float] = {}
        for e in self.model.events.values():
            if e.kind == "shock" and self.accepted:
                out[e.ref] = 1.0 - float(np.count_nonzero(self.events[e.id])) / self.accepted
        return out


def estimate(
    graph: ArgumentGraph,
    model: ReliabilityModel,
    samples: int = 100_000,
    seed: int = 20_240_601,
    failed: Iterable[str] = (),
) -> Estimate:
    """Sample every basic event ``samples`` times and evaluate every node, vectorised.

    Uses NumPy's PCG64 generator seeded with ``seed`` so results are reproducible.
    """
    rng = np.random.default_rng(seed)
    failed_set = frozenset(failed)
    events = {e.id: rng.random(samples) < e.p_hold for e in model.events.values()}
    studies = {
        s: np.logical_and.reduce([events[e] for e in model.study_events[s]]) for s in graph.studies
    }
    mask = np.ones(samples, dtype=np.bool_)
    for s in failed_set:
        mask &= ~studies[s]
    if not mask.all():
        events = {k: v[mask] for k, v in events.items()}
        studies = {k: v[mask] for k, v in studies.items()}
    nodes = evaluate_vectorized(graph, studies)
    return Estimate(
        graph, model, samples, seed, int(np.count_nonzero(mask)), events, studies, nodes, failed_set
    )


def importance(
    est: Estimate, graph: ArgumentGraph, study_cut_sets: Iterable[frozenset[str]]
) -> list[StudyImportance]:
    """Importance measures estimated from the samples (fallback only).

    P₁ and P₀ are the conclusion's frequency among samples where the study holds or fails,
    which is the same conditioning the exact engine uses. Fussell–Vesely uses the cut sets
    supplied (possibly truncated by order).
    """
    top = est.nodes[graph.conclusion]
    n = est.accepted
    P = est.p_holds
    Q = 1.0 - P
    cuts = [c for c in study_cut_sets if c]
    rows: list[StudyImportance] = []
    for s in graph.studies:
        if s in est.failed:
            reason = "already marked as failed"
            rows.append(
                StudyImportance(
                    s,
                    0.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    undefined=dict.fromkeys(MEASURES, reason),
                )
            )
            continue
        holds = est.studies[s]
        n1 = int(np.count_nonzero(holds))
        n0 = n - n1
        undefined: dict[str, str] = {}
        p = n1 / n if n else 0.0
        p1 = float(np.count_nonzero(top & holds)) / n1 if n1 else None
        p0 = float(np.count_nonzero(top & ~holds)) / n0 if n0 else None
        ib = None if p1 is None or p0 is None else p1 - p0
        if ib is None:
            for m in ("birnbaum", "criticality", "replication_value", "raw", "rrw"):
                undefined[m] = "no samples where this study held, or none where it failed"
        no_fail = "the conclusion never failed in the samples"
        crit = raw = rrw = fv = None
        if Q <= 0.0:
            for m in ("criticality", "raw", "rrw", "fussell_vesely"):
                undefined[m] = no_fail
        else:
            if ib is not None:
                crit = ib * (1 - p) / Q
            if p0 is not None:
                raw = (1 - p0) / Q
            if p1 is not None:
                if p1 < 1.0:
                    rrw = Q / (1 - p1)
                else:
                    undefined["rrw"] = (
                        "confirming this study made the conclusion certain in the samples"
                    )
            involving = np.zeros(n, dtype=np.bool_)
            for c in cuts:
                if s in c:
                    involving |= np.logical_and.reduce([~est.studies[x] for x in c])
            fv = float(np.count_nonzero(involving)) / n / Q if n else None
        rv = None if ib is None else 2 * p * (1 - p) * abs(ib)
        rows.append(StudyImportance(s, p, p1, p0, ib, crit, fv, raw, rrw, rv, undefined=undefined))

    ranked = sorted(
        (r for r in rows if r.replication_value is not None),
        key=lambda r: (-(r.replication_value or 0.0), r.study),
    )
    rank_of = {r.study: i + 1 for i, r in enumerate(ranked)}
    return [replace(r, rank=rank_of.get(r.study)) for r in rows]
