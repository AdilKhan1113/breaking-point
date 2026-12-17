from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from breakingpoint.bdd import TRUE
from breakingpoint.correlation import (
    ShockMixture,
    build_scenario,
    correlated_model,
    independent_model,
)
from breakingpoint.cutsets import (
    SetWeights,
    bdd_cut_sets,
    bdd_path_sets,
    best_sets,
    minimize,
    mocus,
    rank_sets,
    rank_sets_enumerated,
)
from breakingpoint.exact import Conditioned, compile_model
from breakingpoint.model import compile_graph
from tests import oracle
from tests.strategies import argument_maps


def compiled(g, model_name="independent"):
    sc = build_scenario(g)
    model = independent_model(g, sc) if model_name == "independent" else correlated_model(g, sc)
    return compile_model(g, model), model


def test_demo_cut_sets(demo_graph):
    cm, _ = compiled(demo_graph)
    fam = bdd_cut_sets(cm)
    assert set(fam.sets()) == {
        frozenset({"S3", "S5"}),
        frozenset({"S4", "S5"}),
        frozenset({"S1", "S3", "S4"}),
        frozenset({"S2", "S3", "S4"}),
    }
    assert fam.min_size == 2 and fam.total == 4
    paths = set(bdd_path_sets(cm).sets())
    assert frozenset({"S1", "S2", "S5"}) in paths
    assert frozenset({"S3", "S4"}) in paths


@settings(max_examples=200)
@given(argument_maps(max_studies=9))
def test_cut_sets_match_brute_force_and_mocus(m):
    g = compile_graph(m)
    cm, model = compiled(g)
    bdd_cuts = set(bdd_cut_sets(cm).sets())
    assert bdd_cuts == oracle.minimal_cut_sets(g)
    mres = mocus(g, model, "cut")
    assert mres.complete
    assert mres.sets == bdd_cuts
    for c in bdd_cuts:  # each is a cut set and is minimal
        assert not oracle.phi_with_failed(g, c)
        for member in c:
            assert oracle.phi_with_failed(g, c - {member})


@settings(max_examples=200)
@given(argument_maps(max_studies=9))
def test_path_sets_match_and_intersect_cut_sets(m):
    g = compile_graph(m)
    cm, model = compiled(g)
    paths = set(bdd_path_sets(cm).sets())
    assert paths == oracle.minimal_path_sets(g)
    assert mocus(g, model, "path").sets == paths
    cuts = set(bdd_cut_sets(cm).sets())
    for p in paths:
        for c in cuts:
            assert p & c, "every minimal path set must intersect every minimal cut set"


@settings(max_examples=150)
@given(argument_maps(max_studies=9, min_studies=2), st.data())
def test_cut_sets_after_failures(m, data):
    g = compile_graph(m)
    failed = data.draw(st.sets(st.sampled_from(g.studies), max_size=2))
    cm, model = compiled(g)
    restricted = set(bdd_cut_sets(cm, failed).sets())
    expected = minimize(c - failed for c in oracle.minimal_cut_sets(g))
    assert restricted == set(expected)
    assert mocus(g, model, "cut", failed=failed).sets == restricted
    restricted_paths = set(bdd_path_sets(cm, failed).sets())
    assert mocus(g, model, "path", failed=failed).sets == restricted_paths
    assert all(not (p & failed) for p in restricted_paths)


@settings(max_examples=150)
@given(argument_maps(max_studies=8, with_groups=True))
def test_correlated_cut_sets_bdd_equals_mocus(m):
    g = compile_graph(m)
    cm, model = compiled(g, "correlated")
    assert set(bdd_cut_sets(cm).sets()) == mocus(g, model, "cut").sets
    assert set(bdd_path_sets(cm).sets()) == mocus(g, model, "path").sets


@settings(max_examples=100)
@given(argument_maps(max_studies=9), st.integers(1, 3))
def test_order_truncated_mocus_is_exact_up_to_order(m, order):
    g = compile_graph(m)
    cm, model = compiled(g)
    full = set(bdd_cut_sets(cm).sets())
    truncated = mocus(g, model, "cut", max_order=order)
    assert truncated.sets == {c for c in full if len(c) <= order}


def test_mocus_work_cap_marks_incomplete(demo_graph):
    _, model = compiled(demo_graph)
    assert not mocus(demo_graph, model, "cut", max_sets=2).complete


def test_rank_sets_orders_and_truncates(demo_graph):
    cm, model = compiled(demo_graph)
    fam = bdd_cut_sets(cm)
    scores = SetWeights.independent({s: 1 - model.events[s].p_hold for s in model.events})
    ranked = rank_sets(fam, scores, cap=3)
    assert ranked.total == 4 and ranked.truncated and len(ranked.sets) == 3
    sizes = [len(s) for s, _ in ranked.sets]
    assert sizes == sorted(sizes)
    # {S3,S5}: 0.3*0.4 = 0.12 beats {S4,S5}: 0.25*0.4 = 0.10
    assert ranked.sets[0] == (frozenset({"S3", "S5"}), pytest.approx(0.12))
    assert ranked.sets[1][1] == pytest.approx(0.10)
    # equal probabilities are ordered by ids
    assert ranked.sets[2][0] == frozenset({"S1", "S3", "S4"})
    full = rank_sets(fam, scores, cap=500)
    assert not full.truncated and full.min_size == 2
    enumerated = rank_sets_enumerated(fam, scores.score, cap=500)
    assert [s for s, _ in enumerated.sets] == [s for s, _ in full.sets]
    bounded = rank_sets_enumerated(fam, scores.score, cap=500, enumeration_bound=1)
    assert len(bounded.sets) == 2  # one per size class
    assert list(best_sets(fam, scores, 7)) == []


@settings(max_examples=150)
@given(argument_maps(max_studies=9, with_groups=True), st.integers(1, 6))
def test_best_first_ranking_is_exact(m, cap):
    """Best-first search returns exactly the top sets of a full sort, also under the shock mixture."""
    g = compile_graph(m)
    cm, model = compiled(g, "correlated")
    fam = bdd_cut_sets(cm)
    mixture = ShockMixture(g, model)
    scores = SetWeights(mixture.weights, {**mixture.fail, **mixture.shock})
    everything = sorted(
        ((c, scores.score(c)) for c in fam.sets()), key=lambda t: (len(t[0]), -t[1])
    )
    ranked = rank_sets(fam, scores, cap)
    assert len(ranked.sets) == min(cap, len(everything))
    for (got, p_got), (_, p_exp) in zip(ranked.sets, everything, strict=False):
        assert p_got == pytest.approx(p_exp, abs=1e-12)
        assert p_got == pytest.approx(mixture.joint_failure(got), abs=1e-12)
    # the scores are true joint probabilities: compare with the BDD
    cond = Conditioned(cm)
    for c, p in ranked.sets:
        f = TRUE
        for e in c:
            holds = cm.study_holds[e] if e in cm.study_holds else cm.bdd.var(cm.level[e])
            f = cm.bdd.and_(f, cm.bdd.not_(holds))
        assert cond.prob(f) == pytest.approx(p, abs=1e-12)
