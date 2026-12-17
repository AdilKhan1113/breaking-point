"""The structure function φ: which nodes hold, given which studies hold.

Every gate is a threshold gate (see :mod:`breakingpoint.model`): a node holds when at least
``threshold`` of its children hold. Two evaluators share that one rule:

* :func:`evaluate` works on one state and is written to be obviously correct.
* :func:`evaluate_vectorized` works on many states at once with NumPy, for Monte Carlo and the
  brute-force test oracle. Tests check the two agree.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from breakingpoint.model import ArgumentGraph

BoolArray = NDArray[np.bool_]


def evaluate(graph: ArgumentGraph, holds: Mapping[str, bool]) -> dict[str, bool]:
    """Value of every node for one assignment of study states.

    ``holds`` maps every study id to ``True`` (the finding holds) or ``False``. Returns a map
    from every node id to its value. O(V + E).
    """
    value: dict[str, bool] = {}
    for nid in graph.topo_order:
        node = graph.nodes[nid]
        if node.kind == "study":
            value[nid] = bool(holds[nid])
        else:
            count = sum(1 for child in node.children if value[child])
            value[nid] = count >= node.threshold
    return value


def phi(graph: ArgumentGraph, holds: Mapping[str, bool]) -> bool:
    """The structure function: does the conclusion hold? O(V + E)."""
    return evaluate(graph, holds)[graph.conclusion]


def evaluate_vectorized(
    graph: ArgumentGraph, study_states: Mapping[str, BoolArray]
) -> dict[str, BoolArray]:
    """Value of every node for many states at once.

    ``study_states[s]`` is a boolean array of shape ``(m,)``, one entry per sampled state. Returns
    one boolean array of shape ``(m,)`` per node. Each gate is a NumPy reduction over its
    children, so the cost is O((V + E) · m) with a small constant.
    """
    value: dict[str, BoolArray] = {}
    for nid in graph.topo_order:
        node = graph.nodes[nid]
        if node.kind == "study":
            value[nid] = np.asarray(study_states[nid], dtype=np.bool_)
            continue
        kids = [value[c] for c in node.children]
        n = len(kids)
        if node.threshold == n:
            value[nid] = np.logical_and.reduce(kids)
        elif node.threshold == 1:
            value[nid] = np.logical_or.reduce(kids)
        else:
            counts = np.sum(np.stack(kids), axis=0, dtype=np.int32)
            value[nid] = counts >= node.threshold
    return value
