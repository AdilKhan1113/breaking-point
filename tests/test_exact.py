from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from breakingpoint.correlation import build_scenario, independent_model
from breakingpoint.exact import ORDERINGS, Conditioned, EvidenceError, compile_model
from breakingpoint.model import compile_graph, map_from_data
from tests import oracle
from tests.strategies import argument_maps


def exact_p(graph, p=None, ordering="dfs", node=None):
    scenario = build_scenario(graph, overrides=p)
    cm = compile_model(graph, independent_model(graph, scenario), ordering=ordering)
    return Conditioned(cm).node_probability(node or graph.conclusion)


@settings(max_examples=500)
@given(argument_maps(max_studies=14))
def test_bdd_equals_brute_force(m):
    """Spec §8: BDD probability = brute-force oracle to 1e-12, on 500 random DAGs."""
    g = compile_graph(m)
    p = {s.id: s.p for s in m.studies}
    cm = compile_model(g, independent_model(g, build_scenario(g)))
    cond = Conditioned(cm)
    for nid in g.topo_order:
        assert cond.node_probability(nid) == pytest.approx(
            oracle.independent_probability(g, p, nid), abs=1e-12
        )


@settings(max_examples=100)
@given(argument_maps(max_studies=10), st.data())
def test_all_orderings_agree(m, data):
    g = compile_graph(m)
    results = {name: exact_p(g, ordering=name) for name in ORDERINGS}
    shuffled = data.draw(st.permutations(list(g.studies)))
    results["random"] = exact_p(g, ordering=shuffled)
    first = results["dfs"]
    assert all(v == pytest.approx(first, abs=1e-12) for v in results.values())


@settings(max_examples=150)
@given(argument_maps(max_studies=10), st.data())
def test_monotone_in_every_p(m, data):
    """Raising any p_i never lowers P(holds)."""
    g = compile_graph(m)
    s = data.draw(st.sampled_from(g.studies))
    old = m.studies[g.studies.index(s)].p
    new = data.draw(st.floats(old, 1.0))
    assert exact_p(g, {s: new}) >= exact_p(g) - 1e-12


@settings(max_examples=150)
@given(argument_maps(max_studies=10))
def test_bounds(m):
    g = compile_graph(m)
    assert 0.0 <= exact_p(g) <= 1.0
    relevant_ones = dict.fromkeys(g.studies, 1.0)
    relevant_zeros = dict.fromkeys(g.studies, 0.0)
    assert exact_p(g, relevant_ones) == pytest.approx(1.0, abs=1e-12)
    assert exact_p(g, relevant_zeros) == pytest.approx(0.0, abs=1e-12)


def test_shared_node_is_not_double_counted():
    data = {
        "version": 1,
        "title": "shared",
        "conclusion": {"id": "T", "text": "t", "gate": "AND"},
        "claims": [
            {"id": "L1", "text": "l1", "gate": "OR", "supports": ["T"]},
            {"id": "L2", "text": "l2", "gate": "OR", "supports": ["T"]},
        ],
        "studies": [{"id": "S", "text": "s", "p": 0.5, "supports": ["L1", "L2"]}],
    }
    g = compile_graph(map_from_data(data))
    # naive multiplication of the two lines would give 0.25
    assert exact_p(g) == pytest.approx(0.5)


def _pairs_graph(n):
    """OR of n two-study lines: the classic example where variable order matters."""
    claims = [{"id": f"L{i}", "text": "line", "gate": "AND", "supports": ["T"]} for i in range(n)]
    studies = []
    for i in range(n):
        studies.append({"id": f"X{i}", "text": "x", "p": 0.5, "supports": [f"L{i}"]})
    for i in range(n):
        studies.append({"id": f"Y{i}", "text": "y", "p": 0.5, "supports": [f"L{i}"]})
    data = {
        "version": 1,
        "title": "pairs",
        "conclusion": {"id": "T", "text": "t", "gate": "OR"},
        "claims": claims,
        "studies": studies,
    }
    return compile_graph(map_from_data(data))


def test_variable_order_changes_bdd_size():
    """DFS keeps each line's studies together (linear); file order X0..Xn,Y0..Yn is exponential."""
    n = 8
    g = _pairs_graph(n)
    model = independent_model(g, build_scenario(g))
    good = compile_model(g, model, ordering="dfs")
    bad = compile_model(g, model, ordering="declared")
    assert good.conclusion_size == 2 * n
    assert bad.conclusion_size == 2 ** (n + 1) - 2
    assert good.prob(good.conclusion) == pytest.approx(bad.prob(bad.conclusion))


def test_bfs_ordering_and_explicit_errors(demo_graph):
    model = independent_model(demo_graph, build_scenario(demo_graph))
    cm = compile_model(demo_graph, model, ordering="bfs")
    assert set(cm.order) == set(demo_graph.studies)
    with pytest.raises(ValueError, match="unknown ordering"):
        compile_model(demo_graph, model, ordering="nope")
    with pytest.raises(ValueError, match="every basic event"):
        compile_model(demo_graph, model, ordering=["S1"])


def test_conditioning_on_failures(demo_graph):
    model = independent_model(demo_graph, build_scenario(demo_graph))
    cm = compile_model(demo_graph, model)
    cond = Conditioned(cm, failed=["S3", "S5"])
    assert cond.p_holds() == pytest.approx(0.0)
    # under independence, conditioning on failure = setting p to 0
    cond1 = Conditioned(cm, failed=["S1"])
    assert cond1.p_holds() == pytest.approx(exact_p(demo_graph, {"S1": 0.0}))
    assert cond1.event_probability("S2") == pytest.approx(0.8)
    zero = compile_model(
        demo_graph,
        independent_model(
            demo_graph, build_scenario(demo_graph, overrides={"S1": 1.0}, correlation_scale=0.0)
        ),
    )
    with pytest.raises(EvidenceError):
        Conditioned(zero, failed=["S1"])


def test_with_probabilities_reuses_bdd(demo_graph):
    cm = compile_model(demo_graph, independent_model(demo_graph, build_scenario(demo_graph)))
    other = cm.with_probabilities([1.0] * len(cm.order))
    assert other.bdd is cm.bdd
    assert other.prob(other.conclusion) == 1.0
    assert cm.prob(cm.conclusion) == pytest.approx(0.7938)
