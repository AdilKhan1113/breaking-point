"""Uncertainty about the trust scores: two-level sampling with Beta priors (spec §2.10).

Users rarely know a study's trust ``p_i`` exactly. A study may carry a ``beta: {alpha, beta}``
prior instead of (or as well as) its point value. Then:

1. draw every uncertain ``p_i`` from its Beta distribution (studies without a prior keep ``p``);
2. compute P(conclusion holds) **exactly** with the BDD for that draw;
3. repeat (default 2,000 times) and report the distribution: mean, 5th/50th/95th percentiles
   and a histogram.

The BDD is built once; only the variable probabilities change between draws, so all draws are
evaluated in one vectorised pass (:meth:`~breakingpoint.bdd.BDD.probability_batch`), costing
O(|BDD| · draws) NumPy work and a single Python-level traversal.

Under the shock model a drawn ``p_i`` can exceed ``∏(1 − s_g)``, which the calibration cannot
represent. Each prior is therefore *truncated* to the allowed range: out-of-range draws are
redrawn (rejection sampling, which is exactly conditioning the prior on the constraint), and the
share of prior mass that lay outside is reported per study (docs/PLAN.md, S11). The same draws are
used for the independent and correlated models, so the two distributions stay comparable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from breakingpoint.correlation import ReliabilityModel, Scenario, max_trust
from breakingpoint.exact import CompiledModel, Conditioned
from breakingpoint.model import ArgumentGraph

DEFAULT_DRAWS = 2_000
HISTOGRAM_BINS = 20


@dataclass(frozen=True)
class UncertaintySummary:
    """Distribution of P(conclusion holds) over draws of the uncertain trust scores."""

    draws: int
    seed: int
    mean: float
    p05: float
    p50: float
    p95: float
    histogram_edges: tuple[float, ...]
    histogram_counts: tuple[int, ...]
    uncertain_studies: tuple[str, ...]
    truncated_priors: dict[str, float]


@dataclass(frozen=True)
class TrustDraws:
    """Draws of every study's trust. ``outside[s]`` is the share of s's prior above its cap."""

    values: dict[str, NDArray[np.float64]]
    uncertain: tuple[str, ...]
    outside: dict[str, float]
    seed: int
    count: int


def draw_trust(
    graph: ArgumentGraph, scenario: Scenario, draws: int = DEFAULT_DRAWS, seed: int = 20_240_601
) -> TrustDraws:
    """Beta draws for studies with a prior (truncated to [0, cap]); constants for the rest.

    The cap is ∏(1 − s_g) over the study's groups. Rejection sampling redraws out-of-range
    values up to 100 rounds; anything still out of range (a prior almost entirely above its cap)
    is set to the cap, and the reported outside share tells the user. O(draws · studies).
    """
    rng = np.random.default_rng(seed)
    values: dict[str, NDArray[np.float64]] = {}
    outside: dict[str, float] = {}
    uncertain: list[str] = []
    for st in graph.source.studies:
        if st.beta is None or st.id in scenario.failed:
            values[st.id] = np.full(draws, scenario.p[st.id])
            continue
        uncertain.append(st.id)
        cap = max_trust(graph, scenario.shocks, st.id)
        x = rng.beta(st.beta.alpha, st.beta.beta, size=draws)
        over = x > cap
        if over.any():
            outside[st.id] = float(over.mean())
            for _ in range(100):
                n = int(np.count_nonzero(over))
                if n == 0:
                    break
                x[over] = rng.beta(st.beta.alpha, st.beta.beta, size=n)
                over = x > cap
            x = np.minimum(x, cap)
        values[st.id] = x
    return TrustDraws(values, tuple(uncertain), outside, seed, draws)


def _hold_matrix(
    cm: CompiledModel, model: ReliabilityModel, trust: TrustDraws
) -> NDArray[np.float64]:
    """Per-level holding probabilities for every draw (own reliabilities calibrated per draw)."""
    rows = np.empty((len(cm.order), trust.count), dtype=np.float64)
    for level, event_id in enumerate(cm.order):
        event = model.events[event_id]
        if event.kind == "shock":
            rows[level] = event.p_hold
            continue
        study = event.ref
        survive = math.prod(model.events[e].p_hold for e in model.study_events[study][1:])
        p = trust.values[study]
        rows[level] = np.minimum(p / survive, 1.0) if survive > 0 else 0.0
    return rows


def uncertainty(cond: Conditioned, trust: TrustDraws) -> UncertaintySummary | None:
    """Distribution of P(conclusion holds | failures) over the trust draws.

    Returns ``None`` when no study has a prior (the distribution would be a single point).
    Cost: O(|φ ∧ E| · draws) vectorised.
    """
    if not trust.uncertain:
        return None
    cm = cond.cm
    hold = _hold_matrix(cm, cm.model, trust)
    num = cm.bdd.probability_batch(cond.joint(cm.conclusion), hold)
    den = cm.bdd.probability_batch(cond.evidence, hold)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(den > 0, num / den, np.nan)
    values = np.clip(values[~np.isnan(values)], 0.0, 1.0)
    counts, edges = np.histogram(values, bins=HISTOGRAM_BINS, range=(0.0, 1.0))
    p05, p50, p95 = np.percentile(values, [5, 50, 95])
    return UncertaintySummary(
        draws=int(values.size),
        seed=trust.seed,
        mean=float(values.mean()),
        p05=float(p05),
        p50=float(p50),
        p95=float(p95),
        histogram_edges=tuple(float(e) for e in edges),
        histogram_counts=tuple(int(c) for c in counts),
        uncertain_studies=trust.uncertain,
        truncated_priors=dict(trust.outside),
    )
