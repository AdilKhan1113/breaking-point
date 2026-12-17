from __future__ import annotations

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from breakingpoint.model import compile_graph
from breakingpoint.structure import evaluate, evaluate_vectorized, phi
from tests.strategies import argument_maps


def test_demo_structure(demo_graph):
    holds = dict.fromkeys(demo_graph.studies, True)
    assert phi(demo_graph, holds)
    assert not phi(demo_graph, {**holds, "S3": False, "S5": False})
    assert phi(demo_graph, {**holds, "S3": False, "S4": False})  # L1 still stands
    v = evaluate(demo_graph, {**holds, "S1": False})
    assert v["L1"] is False and v["L2"] is True and v["C"] is True


@given(argument_maps(max_studies=8), st.data())
def test_vectorised_matches_scalar(m, data):
    g = compile_graph(m)
    rows = data.draw(
        st.lists(
            st.lists(st.booleans(), min_size=len(g.studies), max_size=len(g.studies)),
            min_size=1,
            max_size=20,
        )
    )
    arr = np.array(rows, dtype=bool)
    vec = evaluate_vectorized(g, {s: arr[:, j] for j, s in enumerate(g.studies)})
    for i, row in enumerate(rows):
        scalar = evaluate(g, dict(zip(g.studies, row, strict=True)))
        for nid in g.nodes:
            assert bool(vec[nid][i]) == scalar[nid]
