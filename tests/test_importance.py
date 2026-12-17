from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from breakingpoint.correlation import build_scenario, correlated_model, independent_model
from breakingpoint.cutsets import bdd_cut_sets
from breakingpoint.exact import Conditioned, compile_model
from breakingpoint.importance import MEASURES, PLAIN_MEANING, importance
from breakingpoint.model import compile_graph, map_from_data
from tests import oracle
from tests.strategies import argument_maps


def analyse(g, overrides=None, failed=(), model="independent", scale=1.0):
    sc = build_scenario(g, overrides=overrides, failed=failed, correlation_scale=scale)
    ind = compile_model(g, independent_model(g, sc))
    cm = ind if model == "independent" else compile_model(g, correlated_model(g, sc))
    cond = Conditioned(cm, sc.failed)
    cuts = bdd_cut_sets(ind, sc.failed)
    return cond, {r.study: r for r in importance(cond, cuts, study_space=ind)}, sc


@settings(max_examples=200)
@given(argument_maps(max_studies=10))
def test_birnbaum_is_difference_of_two_separate_bdd_evaluations(m):
    g = compile_graph(m)
    cond, imp, _ = analyse(g)
    cm = cond.cm
    for s in g.studies:
        lv = cm.level[s]
        p1 = cm.prob(cm.bdd.restrict(cm.conclusion, {lv: True}))
        p0 = cm.prob(cm.bdd.restrict(cm.conclusion, {lv: False}))
        assert imp[s].birnbaum == pytest.approx(p1 - p0, abs=1e-12)
        assert imp[s].p_if_holds == pytest.approx(p1, abs=1e-12)
        assert imp[s].p_if_fails == pytest.approx(p0, abs=1e-12)


@settings(max_examples=200)
@given(argument_maps(max_studies=10))
def test_replication_value_is_expected_absolute_change(m):
    g = compile_graph(m)
    cond, imp, sc = analyse(g)
    P = cond.p_holds()
    for s in g.studies:
        p = sc.p[s]
        p1 = oracle.independent_probability(g, {**sc.p, s: 1.0})
        p0 = oracle.independent_probability(g, {**sc.p, s: 0.0})
        direct = p * abs(p1 - P) + (1 - p) * abs(p0 - P)
        assert imp[s].replication_value == pytest.approx(direct, abs=1e-12)


@settings(max_examples=150)
@given(argument_maps(max_studies=9, p_min=0.05, p_max=0.95))
def test_measures_against_brute_force(m):
    g = compile_graph(m)
    cond, imp, sc = analyse(g)
    P = cond.p_holds()
    Q = 1 - P
    cuts = oracle.minimal_cut_sets(g)
    studies = list(g.studies)
    states = oracle.all_states(len(studies))
    pv = np.array([sc.p[s] for s in studies])
    w = np.prod(np.where(states, pv, 1 - pv), axis=1)
    for s in studies:
        r = imp[s]
        p1 = oracle.independent_probability(g, {**sc.p, s: 1.0})
        p0 = oracle.independent_probability(g, {**sc.p, s: 0.0})
        if Q > 1e-9:
            assert r.criticality == pytest.approx((p1 - p0) * (1 - sc.p[s]) / Q, abs=1e-9)
            assert r.raw == pytest.approx((1 - p0) / Q, rel=1e-9)
            # Fussell–Vesely: P(union of minimal cut sets containing s, all failed) / Q
            col = {x: i for i, x in enumerate(studies)}
            involving = np.zeros(len(w), dtype=bool)
            for c in cuts:
                if s in c:
                    involving |= np.logical_and.reduce([~states[:, col[x]] for x in c])
            assert r.fussell_vesely == pytest.approx(math.fsum(w[involving]) / Q, abs=1e-9)
            if 1 - p1 > 1e-9:
                assert r.rrw == pytest.approx(Q / (1 - p1), rel=1e-9)


@settings(max_examples=100)
@given(argument_maps(max_studies=7, with_groups=True, p_min=0.05, p_max=0.95), st.data())
def test_correlated_conditionals_match_brute_force(m, data):
    """P₁ and P₀ are true conditional probabilities in the shock model, also given failures."""
    g = compile_graph(m)
    failed = data.draw(st.sets(st.sampled_from(g.studies), max_size=1))
    cond, imp, _ = analyse(g, failed=failed, model="correlated")
    model = cond.cm.model
    weights, values, study_vals = oracle.enumerate_model(g, model)
    evidence = np.ones(len(weights), dtype=bool)
    for s in failed:
        evidence &= ~study_vals[s]
    top = values[g.conclusion]
    P = math.fsum(weights[evidence & top]) / math.fsum(weights[evidence])
    assert cond.p_holds() == pytest.approx(P, abs=1e-12)
    for s in g.studies:
        if s in failed:
            continue
        holds = evidence & study_vals[s]
        fails = evidence & ~study_vals[s]
        p = math.fsum(weights[holds]) / math.fsum(weights[evidence])
        assert imp[s].p == pytest.approx(p, abs=1e-12)
        if math.fsum(weights[holds]) > 1e-12:
            assert imp[s].p_if_holds == pytest.approx(
                math.fsum(weights[holds & top]) / math.fsum(weights[holds]), abs=1e-9
            )
        if math.fsum(weights[fails]) > 1e-12:
            assert imp[s].p_if_fails == pytest.approx(
                math.fsum(weights[fails & top]) / math.fsum(weights[fails]), abs=1e-9
            )
        if (
            imp[s].replication_value is not None
            and imp[s].p_if_fails is not None
            and imp[s].p_if_holds is not None
        ):
            direct = p * abs(imp[s].p_if_holds - P) + (1 - p) * abs(imp[s].p_if_fails - P)
            assert imp[s].replication_value == pytest.approx(direct, abs=1e-9)


def test_demo_ranking_and_meanings(demo_graph):
    _, imp, _ = analyse(demo_graph)
    ranks = sorted(imp.values(), key=lambda r: r.rank)
    assert ranks[0].study == "S5"  # the study shared by both lines
    assert [r.rank for r in ranks] == [1, 2, 3, 4, 5]
    assert set(PLAIN_MEANING) == set(MEASURES)


def _single(p):
    data = {
        "version": 1,
        "title": "one",
        "conclusion": {"id": "T", "text": "t", "gate": "OR"},
        "studies": [
            {"id": "A", "text": "a", "p": p, "supports": ["T"]},
            {"id": "B", "text": "b", "p": 1.0, "supports": ["T"]},
        ],
    }
    return compile_graph(map_from_data(data))


def test_division_by_zero_gives_none_with_reason():
    g = _single(0.5)  # B holds surely, so the conclusion can't fail
    cond, imp, _ = analyse(g)
    assert cond.p_holds() == 1.0
    r = imp["A"]
    for m in ("criticality", "raw", "rrw", "fussell_vesely"):
        assert getattr(r, m) is None
        assert "cannot fail" in r.undefined[m]
    assert r.birnbaum == 0.0 and r.replication_value == 0.0
    # B has p = 1: P₀ is still defined by fixing the variable
    assert imp["B"].p_if_fails == pytest.approx(0.5)


def test_rrw_none_when_confirming_makes_certain(demo_graph):
    data = {
        "version": 1,
        "title": "or",
        "conclusion": {"id": "T", "text": "t", "gate": "OR"},
        "studies": [
            {"id": "A", "text": "a", "p": 0.5, "supports": ["T"]},
            {"id": "B", "text": "b", "p": 0.5, "supports": ["T"]},
        ],
    }
    _, imp, _ = analyse(compile_graph(map_from_data(data)))
    assert imp["A"].rrw is None
    assert "certain" in imp["A"].undefined["rrw"]
    assert imp["A"].raw == pytest.approx(2.0)


def test_failed_studies_get_none(demo_graph):
    _, imp, _ = analyse(demo_graph, failed=["S1"])
    assert all(getattr(imp["S1"], m) is None for m in MEASURES)
    assert imp["S1"].rank is None
    assert imp["S1"].undefined["birnbaum"] == "already marked as failed"
    # with L1 gone, only line 2 matters: S1 and S2 now don't matter at all
    assert imp["S2"].birnbaum == pytest.approx(0.0)


def test_study_that_cannot_hold():
    g = _single(0.0)
    _, imp, _ = analyse(g)
    assert imp["A"].p == 0.0
    assert imp["A"].p_if_holds == pytest.approx(1.0)  # intervention fallback


def test_explaining_away_can_make_birnbaum_negative():
    """Hypothesis found this: after S0 fails, S5 holding points the blame at g1, hurting S6."""
    data = {
        "version": 1,
        "title": "explaining away",
        "conclusion": {"id": "T", "text": "t", "gate": "AND"},
        "claims": [
            {"id": "C0", "text": "c0", "gate": "AND", "supports": ["C1"]},
            {"id": "C1", "text": "c1", "gate": "OR", "supports": ["T"]},
        ],
        "studies": [
            {"id": "S0", "text": "s0", "p": 0.28125, "groups": ["g0", "g1"], "supports": ["C0"]},
            {"id": "S1", "text": "s1", "p": 0.5, "supports": ["C1"]},
            {"id": "S2", "text": "s2", "p": 0.5, "supports": ["T"]},
            {"id": "S3", "text": "s3", "p": 0.5, "supports": ["C0"]},
            {"id": "S4", "text": "s4", "p": 0.5, "supports": ["C0"]},
            {"id": "S5", "text": "s5", "p": 0.375, "groups": ["g0"], "supports": ["C0"]},
            {"id": "S6", "text": "s6", "p": 0.375, "groups": ["g1"], "supports": ["C1"]},
        ],
        "groups": {"g0": {"shock": 0.25}, "g1": {"shock": 0.25}},
    }
    g = compile_graph(map_from_data(data))
    _, imp, _ = analyse(g, failed=["S0"], model="correlated")
    assert imp["S5"].birnbaum < 0
    assert imp["S5"].replication_value == pytest.approx(
        2 * imp["S5"].p * (1 - imp["S5"].p) * abs(imp["S5"].birnbaum)
    )
    # without the observation, positive association holds again
    _, imp0, _ = analyse(g, model="correlated")
    assert all(r.birnbaum >= -1e-15 for r in imp0.values())


@settings(max_examples=100)
@given(argument_maps(max_studies=8, with_groups=True, p_min=0.05, p_max=0.95), st.data())
def test_fast_paths_match_general_bdd_paths(m, data):
    """Derivative cofactors and the shock mixture agree with plain restricts and BDD unions."""
    from breakingpoint.importance import conditional_on_study, conditionals, fussell_vesely

    g = compile_graph(m)
    failed = data.draw(st.sets(st.sampled_from(g.studies), max_size=1))
    cond, _, sc = analyse(g, failed=failed, model="correlated")
    ind = compile_model(g, independent_model(g, sc))
    live = [s for s in g.studies if s not in failed]
    fast = conditionals(cond, live)
    for s in live:
        slow = conditional_on_study(cond, s)
        for a, b in zip(fast[s], slow, strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                assert a == pytest.approx(b, abs=1e-9)
    if cond.p_holds() < 1 - 1e-9:
        cuts = bdd_cut_sets(ind, failed)
        quick = fussell_vesely(cond, cuts, live, study_space=ind)
        general = fussell_vesely(cond, cuts, live, study_space=None)
        for s in live:
            assert quick[s] == pytest.approx(general[s], abs=1e-9)
