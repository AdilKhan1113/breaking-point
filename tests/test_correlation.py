from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from breakingpoint.correlation import (
    ScenarioError,
    build_model,
    build_scenario,
    correlated_model,
    independent_model,
    max_correlation_scale,
    max_shock,
    max_trust,
    own_reliability,
    shock_event_id,
)
from breakingpoint.exact import Conditioned, compile_model
from breakingpoint.model import compile_graph
from tests import oracle
from tests.strategies import argument_maps


@settings(max_examples=200)
@given(argument_maps(max_studies=8, with_groups=True))
def test_marginals_are_preserved(m):
    """Spec §8: each study's marginal reliability in the augmented model equals its p_i."""
    g = compile_graph(m)
    sc = build_scenario(g)
    model = correlated_model(g, sc)
    weights, _, studies = oracle.enumerate_model(g, model)
    for s in g.studies:
        assert math.fsum(weights[studies[s]]) == pytest.approx(sc.p[s], abs=1e-12)


@settings(max_examples=200)
@given(argument_maps(max_studies=8, with_groups=True), st.data())
def test_correlated_bdd_equals_brute_force(m, data):
    g = compile_graph(m)
    failed = data.draw(st.sets(st.sampled_from(g.studies), max_size=2))
    sc = build_scenario(g)
    model = correlated_model(g, sc)
    try:
        cond = Conditioned(compile_model(g, model), failed)
    except ValueError:
        return  # observed failures impossible (a study with p = 1)
    for nid in g.topo_order:
        expected = oracle.probability(g, model, nid, failed)
        assert cond.node_probability(nid) == pytest.approx(expected, abs=1e-12)


@settings(max_examples=100)
@given(argument_maps(max_studies=10, with_groups=True))
def test_zero_shocks_give_the_independent_result(m):
    g = compile_graph(m)
    sc = build_scenario(g, correlation_scale=0.0)
    corr = correlated_model(g, sc)
    ind = independent_model(g, sc)
    assert not corr.shock_groups()
    a = Conditioned(compile_model(g, corr)).p_holds()
    b = Conditioned(compile_model(g, ind)).p_holds()
    assert a == pytest.approx(b, abs=1e-12)


def test_shared_lab_worked_example():
    """Two lines, A1 and B1 share a lab: the hand calculation in docs/MATH.md."""
    from breakingpoint.examples import load_textbook_cases

    g = compile_graph(load_textbook_cases()["two-lines-shared-lab"].argument)
    sc = build_scenario(g)
    model = correlated_model(g, sc)
    assert model.events["A1"].p_hold == pytest.approx(0.8 / 0.9)
    assert model.events[shock_event_id("lab:shared")].p_hold == pytest.approx(0.9)
    assert model.study_events["A1"] == ("A1", "shock/lab:shared")
    assert model.study_events["A2"] == ("A2",)
    p = Conditioned(compile_model(g, model)).p_holds()
    assert p == pytest.approx(0.9 * (1 - (1 - 0.8 * 0.8 / 0.9) ** 2), abs=1e-12)
    assert build_model(g, sc, "independent").name == "independent"


def test_failing_a_study_raises_suspicion_of_its_lab(demo_graph):
    sc = build_scenario(demo_graph)
    cm = compile_model(demo_graph, correlated_model(demo_graph, sc))
    prior = Conditioned(cm)
    after = Conditioned(cm, ["S1"])
    shock = shock_event_id("lab:north")
    assert 1 - after.event_probability(shock) > 1 - prior.event_probability(shock)
    assert after.prob(cm.study_holds["S2"]) < prior.prob(cm.study_holds["S2"])
    # under independence S2 is unaffected
    ind = compile_model(demo_graph, independent_model(demo_graph, sc))
    assert Conditioned(ind, ["S1"]).prob(ind.study_holds["S2"]) == pytest.approx(0.8)


def test_calibration_rejection_names_study_and_limits(demo_graph):
    with pytest.raises(ScenarioError) as exc:
        build_scenario(demo_graph, overrides={"S1": 0.95})
    msg = str(exc.value)
    assert "S1 has trust 0.95" in msg
    assert "lab:north at most" in msg and "method:self-report at most" in msg
    # the largest allowed shock is accepted, a hair above is not
    sc = build_scenario(demo_graph)
    limit = max_shock(demo_graph, sc.p, sc.shocks, "lab:north")
    build_scenario(demo_graph, shock_overrides={"lab:north": limit})
    with pytest.raises(ScenarioError):
        build_scenario(demo_graph, shock_overrides={"lab:north": limit + 1e-6})


def test_max_trust_and_scale_limits(demo_graph):
    sc = build_scenario(demo_graph)
    assert max_trust(demo_graph, sc.shocks, "S1") == pytest.approx(0.9 * 0.9)
    base = {g: spec.shock for g, spec in demo_graph.source.groups.items()}
    c = max_correlation_scale(demo_graph, sc.p, base)
    build_scenario(demo_graph, correlation_scale=c)
    with pytest.raises(ScenarioError):
        build_scenario(demo_graph, correlation_scale=c * 1.001)
    # no binding constraint below the search ceiling
    assert max_correlation_scale(demo_graph, sc.p, dict.fromkeys(base, 0.0)) == 10.0
    assert max_correlation_scale(demo_graph, {**sc.p, "S1": 1.0}, base) == pytest.approx(
        0.0, abs=1e-9
    )


def test_scenario_errors(demo_graph):
    with pytest.raises(ScenarioError) as exc:
        build_scenario(
            demo_graph,
            overrides={"nope": 0.5, "S1": 1.5},
            shock_overrides={"lab:nope": 0.1, "lab:north": -0.1},
            failed=["S9"],
            correlation_scale=-1,
        )
    msgs = exc.value.messages
    assert len(msgs) == 6
    assert any("unknown study 'nope'" in m for m in msgs)
    assert any("cannot fail unknown study 'S9'" in m for m in msgs)
    with pytest.raises(ScenarioError, match="above 1"):
        build_scenario(demo_graph, correlation_scale=20)
    with pytest.raises(ScenarioError, match="finite number"):
        build_scenario(demo_graph, correlation_scale=math.inf)


def test_failed_study_with_trust_one_is_forced(demo_graph):
    sc = build_scenario(demo_graph, overrides={"S2": 1.0}, failed=["S2"], correlation_scale=0)
    assert sc.p["S2"] == 0.0
    assert "forced failure" in sc.warnings[0]


def test_own_reliability_edges():
    assert own_reliability(0.0, [1.0]) == 0.0
    assert own_reliability(0.5, []) == 0.5
    assert own_reliability(0.81, [0.1, 0.1]) == pytest.approx(1.0)
    assert np.isclose(own_reliability(0.4, [0.2]), 0.5)
