from __future__ import annotations

import math

import pytest

from breakingpoint import montecarlo
from breakingpoint.correlation import build_scenario, correlated_model, independent_model
from breakingpoint.cutsets import bdd_cut_sets
from breakingpoint.exact import Conditioned, compile_model
from breakingpoint.importance import importance
from breakingpoint.model import compile_graph
from tests.strategies import random_map

#: Fixed before the test was first run (docs/PLAN.md, S8). Do not tune.
COVERAGE_SEEDS = range(100)


def test_wilson_interval_known_values():
    low, high = montecarlo.wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    low, high = montecarlo.wilson_interval(50, 100)
    assert (low + high) / 2 == pytest.approx(0.5)
    assert high - low == pytest.approx(2 * 0.0959, abs=1e-3)
    assert montecarlo.wilson_interval(0, 0) == (0.0, 1.0)
    low, high = montecarlo.wilson_interval(100, 100)
    assert high == 1.0 and low > 0.96


def test_wilson_matches_hand_formula():
    k, n, z = 37, 120, montecarlo.Z95
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    assert montecarlo.wilson_interval(k, n) == pytest.approx((centre - half, centre + half))


def test_monte_carlo_coverage():
    """Spec §2.6: the exact P falls inside the 95% interval in at least 93 of 100 runs."""
    covered = 0
    for seed in COVERAGE_SEEDS:
        g = compile_graph(random_map(seed))
        sc = build_scenario(g)
        model = correlated_model(g, sc)
        exact = Conditioned(compile_model(g, model)).p_holds()
        iv = montecarlo.estimate(g, model, samples=100_000, seed=seed).interval()
        covered += iv.low <= exact <= iv.high
    assert covered >= 93, f"only {covered}/100 intervals covered the exact value"


def test_estimate_is_reproducible_and_close(demo_graph):
    sc = build_scenario(demo_graph)
    model = independent_model(demo_graph, sc)
    a = montecarlo.estimate(demo_graph, model, 50_000, seed=7)
    b = montecarlo.estimate(demo_graph, model, 50_000, seed=7)
    assert a.p_holds == b.p_holds
    iv = a.interval()
    assert iv.low <= 0.7938 <= iv.high
    assert iv.samples == iv.accepted_samples == 50_000 and iv.seed == 7


def test_rejection_sampling_matches_exact_conditioning(demo_graph):
    sc = build_scenario(demo_graph)
    model = correlated_model(demo_graph, sc)
    exact = Conditioned(compile_model(demo_graph, model), ["S1"])
    est = montecarlo.estimate(demo_graph, model, 200_000, seed=3, failed=["S1"])
    assert est.accepted < 200_000
    iv = est.interval()
    assert iv.low <= exact.p_holds() <= iv.high
    post = est.shock_posteriors()["lab:north"]
    exact_post = 1 - exact.event_probability("shock/lab:north")
    assert post == pytest.approx(exact_post, abs=0.01)
    assert est.joint_failure(frozenset({"S3", "S5"})) == pytest.approx(
        exact.prob(
            exact.cm.bdd.and_(
                exact.cm.bdd.not_(exact.cm.study_holds["S3"]),
                exact.cm.bdd.not_(exact.cm.study_holds["S5"]),
            )
        ),
        abs=0.01,
    )


def test_mc_importance_close_to_exact(demo_graph):
    sc = build_scenario(demo_graph)
    model = correlated_model(demo_graph, sc)
    ind = compile_model(demo_graph, independent_model(demo_graph, sc))
    cuts = bdd_cut_sets(ind)
    exact = {r.study: r for r in importance(Conditioned(compile_model(demo_graph, model)), cuts)}
    est = montecarlo.estimate(demo_graph, model, 400_000, seed=11)
    approx = {r.study: r for r in montecarlo.importance(est, demo_graph, set(cuts.sets()))}
    for s in demo_graph.studies:
        for m in ("birnbaum", "criticality", "fussell_vesely", "raw", "replication_value"):
            assert getattr(approx[s], m) == pytest.approx(getattr(exact[s], m), abs=0.02), (s, m)
    assert approx["S5"].rank == 1


def test_mc_importance_degenerate_cases(demo_graph):
    sc = build_scenario(demo_graph)
    model = independent_model(demo_graph, sc)
    est = montecarlo.estimate(demo_graph, model, 5_000, seed=1, failed=["S3", "S5"])
    rows = {r.study: r for r in montecarlo.importance(est, demo_graph, [])}
    assert (
        rows["S3"].birnbaum is None
        and rows["S3"].undefined["birnbaum"] == "already marked as failed"
    )
    assert est.p_holds == 0.0
    # the conclusion has collapsed: nothing about S1 can make it worse or better
    assert rows["S1"].birnbaum == 0.0
    assert rows["S1"].raw == 1.0
