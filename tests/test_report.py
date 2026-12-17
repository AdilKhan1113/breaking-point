from __future__ import annotations

import json
import math

import pytest

from breakingpoint.correlation import ScenarioError
from breakingpoint.examples import get_example
from breakingpoint.report import (
    AnalysisError,
    AnalysisOptions,
    analyze,
    breaking_point_sentence,
    gap_sentence,
)

DEMO = get_example("demo-zentrolin")


def test_exact_demo_result():
    r = analyze(DEMO)
    assert r.method_used == "exact"
    assert r.p_holds_independent == pytest.approx(0.7938, abs=1e-12)
    assert r.p_fails_independent == pytest.approx(1 - 0.7938, abs=1e-12)
    assert r.p_holds_correlated < r.p_holds_independent
    assert r.breaking_point_number == 2
    assert r.min_cut_sets[0].size == 2
    assert [m.id for m in r.min_cut_sets[0].members] == ["S3", "S5"]
    assert r.replicate_next[0].study == "S5"
    assert set(r.node_probabilities) == {"C", "L1", "L2", "S1", "S2", "S3", "S4", "S5"}
    assert r.node_probabilities["C"].independent == r.p_holds_independent
    assert r.bdd_nodes is not None and r.mc_interval is None
    assert not r.truncated and not r.collapsed
    assert {s.group for s in r.shocks} == {"lab:north", "dataset:panel-x", "method:self-report"}
    panel = next(s for s in r.shocks if s.group == "dataset:panel-x")
    assert not panel.active and panel.studies == ["S3", "S4", "S5"]
    assert r.limits.max_shock["dataset:panel-x"] == pytest.approx(1 - 0.7 / 0.9)


def test_result_json_never_contains_inf_or_nan():
    r = analyze(DEMO, AnalysisOptions(failed_studies=["S3"], overrides={"S5": 0.0}))
    text = r.model_dump_json()
    assert "Infinity" not in text and "NaN" not in text
    json.loads(text)


def test_demo_story_step_four_single_point_shock():
    r = analyze(DEMO, AnalysisOptions(shock_overrides={"dataset:panel-x": 0.2}))
    assert r.breaking_point_number == 2
    assert r.breaking_point_number_correlated == 1
    top = r.min_cut_sets_correlated[0]
    assert (
        top.size == 1 and top.members[0].kind == "shock" and top.members[0].id == "dataset:panel-x"
    )
    assert top.probability == pytest.approx(0.2)
    assert "one shared flaw hits dataset:panel-x" in r.breaking_point_sentence


def test_failing_the_top_cut_set_collapses():
    r = analyze(DEMO, AnalysisOptions(failed_studies=["S3", "S5"]))
    assert r.p_holds_independent == 0.0 and r.p_holds_correlated == 0.0
    assert r.collapsed and r.breaking_point_number == 0
    assert "already collapsed" in r.breaking_point_sentence
    assert r.replicate_next == []


def test_fallback_and_exact_error_on_large_map():
    big = _many_lines(14)
    with pytest.raises(AnalysisError, match="too expensive"):
        analyze(big, AnalysisOptions(mode="exact", max_bdd_nodes=100, ordering="declared"))
    r = analyze(
        big, AnalysisOptions(mode="auto", max_bdd_nodes=100, ordering="declared", samples=20_000)
    )
    assert r.method_used == "montecarlo"
    assert any("Monte Carlo estimates" in w for w in r.warnings)
    assert r.mc_interval is not None
    iv = r.mc_interval["independent"]
    exact = analyze(big, AnalysisOptions(mode="exact"))
    assert iv.low <= exact.p_holds_independent <= iv.high
    # MOCUS searched only up to 4 studies; the true breaking point is 14
    assert exact.breaking_point_number == 14
    assert r.breaking_point_number is None
    assert "4 or fewer" in r.breaking_point_sentence
    small = analyze(DEMO, AnalysisOptions(mode="montecarlo", samples=20_000))
    assert small.breaking_point_number == 2


def test_montecarlo_mode_with_failures():
    r = analyze(DEMO, AnalysisOptions(mode="montecarlo", samples=50_000, failed_studies=["S1"]))
    assert r.method_used == "montecarlo"
    assert r.failed_studies == ["S1"]
    exact = analyze(DEMO, AnalysisOptions(failed_studies=["S1"]))
    assert r.p_holds_correlated == pytest.approx(exact.p_holds_correlated, abs=0.02)
    assert {c.size for c in r.min_cut_sets} == {c.size for c in exact.min_cut_sets}
    north = next(s for s in r.shocks if s.group == "lab:north")
    assert north.posterior > north.shock


def test_rare_evidence_warns():
    r = analyze(
        DEMO,
        AnalysisOptions(mode="montecarlo", samples=2_000, failed_studies=["S1", "S2", "S3", "S4"]),
    )
    assert any("rough" in w for w in r.warnings)


def test_scenario_errors_propagate():
    with pytest.raises(ScenarioError):
        analyze(DEMO, AnalysisOptions(overrides={"S1": 0.99}))


def test_sentences():
    assert "agree" in gap_sentence(0.8, 0.8, any_active=False)
    assert "half a point" in gap_sentence(0.8, 0.798, any_active=True)
    assert gap_sentence(0.8, 0.79, True).endswith("overstates confidence by 1 point.")
    assert gap_sentence(0.7, 0.8, True).endswith("understates confidence by 10 points.")
    assert "No combination" in breaking_point_sentence(None, None, [], False)
    assert (
        breaking_point_sentence(1, 1, [], True)
        == "This conclusion collapses if 1 more study fails."
    )
    assert (
        breaking_point_sentence(3, 3, [], False) == "This conclusion collapses if 3 studies fail."
    )


def _many_lines(n: int):
    """OR of n two-study lines, with all X studies first: exponential under 'declared'."""
    from breakingpoint.model import map_from_data

    studies = [{"id": f"X{i}", "text": "x", "p": 0.6, "supports": [f"L{i}"]} for i in range(n)]
    studies += [{"id": f"Y{i}", "text": "y", "p": 0.6, "supports": [f"L{i}"]} for i in range(n)]
    return map_from_data(
        {
            "version": 1,
            "title": "many lines",
            "conclusion": {"id": "T", "text": "t", "gate": "OR"},
            "claims": [
                {"id": f"L{i}", "text": "l", "gate": "AND", "supports": ["T"]} for i in range(n)
            ],
            "studies": studies,
        }
    )


def test_no_inf_in_degenerate_measures():
    from breakingpoint.model import map_from_data

    m = map_from_data(
        {
            "version": 1,
            "title": "certain",
            "conclusion": {"id": "T", "text": "t", "gate": "OR"},
            "studies": [
                {"id": "A", "text": "a", "p": 1.0, "supports": ["T"]},
                {"id": "B", "text": "b", "p": 0.5, "supports": ["T"]},
            ],
        }
    )
    r = analyze(m)
    assert r.p_holds_independent == 1.0
    assert r.breaking_point_number == 2
    row = next(x for x in r.importance if x.study == "B")
    assert row.raw is None and "cannot fail" in row.undefined["raw"]
    for x in r.importance:
        for v in (x.birnbaum, x.criticality, x.raw, x.rrw, x.fussell_vesely):
            assert v is None or math.isfinite(v)
