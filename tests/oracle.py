"""Brute-force oracle: enumerate every state of the basic events. TESTS ONLY.

This module must never be imported by the product code in ``breakingpoint/``; a test checks
that. It is the independent method the BDD is checked against (spec §2.5).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from itertools import combinations

import numpy as np

from breakingpoint.correlation import ReliabilityModel
from breakingpoint.model import ArgumentGraph
from breakingpoint.structure import evaluate_vectorized

MAX_EVENTS = 18


def all_states(n: int) -> np.ndarray:
    """All 2^n boolean rows, shape (2^n, n)."""
    assert n <= MAX_EVENTS, "brute force is only for small models"
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(bool)


def enumerate_model(graph: ArgumentGraph, model: ReliabilityModel):
    """Return (weights, node_values, study_values) over every basic-event state."""
    events = list(model.events)
    states = all_states(len(events))
    p = np.array([model.events[e].p_hold for e in events])
    weights = np.prod(np.where(states, p, 1.0 - p), axis=1)
    col = {e: j for j, e in enumerate(events)}
    studies = {
        s: np.logical_and.reduce([states[:, col[e]] for e in model.study_events[s]])
        for s in graph.studies
    }
    values = evaluate_vectorized(graph, studies)
    return weights, values, studies


def probability(
    graph: ArgumentGraph,
    model: ReliabilityModel,
    target: str | None = None,
    failed: Iterable[str] = (),
) -> float:
    """P(target holds | the failed studies fail), by summing over all states."""
    weights, values, studies = enumerate_model(graph, model)
    mask = np.ones(len(weights), dtype=bool)
    for s in failed:
        mask &= ~studies[s]
    target = target or graph.conclusion
    num = math.fsum(weights[mask & values[target]])
    den = math.fsum(weights[mask])
    return num / den


def independent_probability(
    graph: ArgumentGraph, p: Mapping[str, float], target: str | None = None
) -> float:
    """P(target holds) with independent studies, by enumerating all 2^n study states."""
    studies = list(graph.studies)
    states = all_states(len(studies))
    pv = np.array([p[s] for s in studies])
    weights = np.prod(np.where(states, pv, 1.0 - pv), axis=1)
    values = evaluate_vectorized(graph, {s: states[:, j] for j, s in enumerate(studies)})
    return math.fsum(weights[values[target or graph.conclusion]])


def phi_with_failed(graph: ArgumentGraph, failed: Iterable[str]) -> bool:
    """φ when exactly the given studies fail and every other study holds."""
    failed = set(failed)
    states = {s: np.array([s not in failed]) for s in graph.studies}
    return bool(evaluate_vectorized(graph, states)[graph.conclusion][0])


def minimal_cut_sets(
    graph: ArgumentGraph, among: Iterable[str] | None = None
) -> set[frozenset[str]]:
    """All minimal cut sets by checking every subset in order of size."""
    studies = list(among if among is not None else graph.studies)
    found: list[frozenset[str]] = []
    for r in range(len(studies) + 1):
        for combo in combinations(studies, r):
            c = frozenset(combo)
            if any(f <= c for f in found):
                continue
            if not phi_with_failed(graph, c):
                found.append(c)
    return set(found)


def minimal_path_sets(graph: ArgumentGraph) -> set[frozenset[str]]:
    """All minimal path sets by checking every subset in order of size."""
    studies = list(graph.studies)
    found: list[frozenset[str]] = []
    for r in range(len(studies) + 1):
        for combo in combinations(studies, r):
            c = frozenset(combo)
            if any(f <= c for f in found):
                continue
            if phi_with_failed(graph, set(studies) - c):
                found.append(c)
    return set(found)
