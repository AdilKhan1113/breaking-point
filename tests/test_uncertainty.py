from __future__ import annotations

import numpy as np
import pytest

from breakingpoint.correlation import build_scenario, correlated_model, independent_model
from breakingpoint.exact import Conditioned, compile_model
from breakingpoint.examples import get_example
from breakingpoint.model import check, compile_graph, map_from_data
from breakingpoint.report import AnalysisOptions, analyze
from breakingpoint.uncertainty import draw_trust, uncertainty


def _single(alpha, beta, p=0.5, groups=None, shock=0.0):
    data = {
        "version": 1,
        "title": "one",
        "conclusion": {"id": "T", "text": "t", "gate": "AND"},
        "studies": [
            {
                "id": "A",
                "text": "a",
                "p": p,
                "beta": {"alpha": alpha, "beta": beta},
                "supports": ["T"],
                "groups": groups or [],
            }
        ],
    }
    if groups:
        data["groups"] = {g: {"shock": shock} for g in groups}
    return compile_graph(map_from_data(data))


def test_single_study_distribution_is_the_prior():
    """With one study, P(conclusion) = p, so the draws are exactly the Beta draws."""
    g = _single(3, 2, p=0.6)
    sc = build_scenario(g)
    cond = Conditioned(compile_model(g, independent_model(g, sc)))
    res = uncertainty(cond, draw_trust(g, sc, 5_000, 9))
    expected = np.random.default_rng(9).beta(3, 2, size=5_000)
    assert res is not None
    assert res.mean == pytest.approx(expected.mean(), abs=1e-12)
    assert res.p05 == pytest.approx(np.percentile(expected, 5), abs=1e-12)
    assert res.p95 == pytest.approx(np.percentile(expected, 95), abs=1e-12)
    assert res.mean == pytest.approx(0.6, abs=0.01)
    assert sum(res.histogram_counts) == 5_000
    assert res.uncertain_studies == ("A",)


def test_each_draw_is_exact():
    """A two-level estimate equals averaging exact BDD results over the same draws."""
    m = get_example("demo-zentrolin")
    g = compile_graph(m)
    sc = build_scenario(g, correlation_scale=0.0)
    cm = compile_model(g, independent_model(g, sc))
    cond = Conditioned(cm)
    res = uncertainty(cond, draw_trust(g, sc, 200, 4))
    rng = np.random.default_rng(4)
    draws = {s.id: rng.beta(s.beta.alpha, s.beta.beta, size=200) for s in m.studies}
    vals = []
    for i in range(200):
        p = [draws[e][i] for e in cm.order]
        vals.append(cm.with_probabilities(p).prob(cm.conclusion))
    assert res is not None
    assert res.mean == pytest.approx(float(np.mean(vals)), abs=1e-12)


def test_priors_are_truncated_to_the_calibration_limit():
    g = _single(9, 1, p=0.8, groups=["lab"], shock=0.15)  # cap 0.85; Beta(9,1) is often above it
    sc = build_scenario(g)
    trust = draw_trust(g, sc, 4_000, 1)
    assert trust.values["A"].max() <= 0.85
    # share of Beta(9, 1) above 0.85 is 1 - 0.85**9 ≈ 0.768
    assert trust.outside["A"] == pytest.approx(1 - 0.85**9, abs=0.03)
    # truncation is conditioning: the kept draws follow Beta(9,1) restricted to [0, 0.85],
    # whose CDF is x**9 / 0.85**9, so the median is 0.85 * 0.5 ** (1 / 9)
    assert float(np.median(trust.values["A"])) == pytest.approx(0.85 * 0.5 ** (1 / 9), abs=0.01)
    cond = Conditioned(compile_model(g, correlated_model(g, sc)))
    res = uncertainty(cond, trust)
    assert res is not None and res.p95 <= 0.85 + 1e-12
    assert res.truncated_priors == {"A": trust.outside["A"]}


def test_none_without_priors_and_report_integration():
    g = compile_graph(get_example("textbook/series"))
    sc = build_scenario(g)
    assert (
        uncertainty(Conditioned(compile_model(g, independent_model(g, sc))), draw_trust(g, sc))
        is None
    )
    r = analyze(get_example("textbook/series"), AnalysisOptions(uncertainty=True))
    assert r.uncertainty is None
    assert any("no uncertainty" in w for w in r.warnings)
    demo = analyze(
        get_example("demo-zentrolin"), AnalysisOptions(uncertainty=True, uncertainty_draws=500)
    )
    assert demo.uncertainty is not None
    u = demo.uncertainty["correlated"]
    assert u.p05 <= u.p50 <= u.p95
    assert u.p05 < demo.p_holds_correlated < u.p95
    mc = analyze(
        get_example("demo-zentrolin"),
        AnalysisOptions(mode="montecarlo", samples=5_000, uncertainty=True),
    )
    assert any("skipped" in w for w in mc.warnings)


def test_beta_mean_mismatch_warns():
    data = map_from_data(
        {
            "version": 1,
            "title": "x",
            "conclusion": {"id": "T", "text": "t", "gate": "AND"},
            "studies": [
                {
                    "id": "A",
                    "text": "a",
                    "p": 0.9,
                    "beta": {"alpha": 1, "beta": 1},
                    "supports": ["T"],
                }
            ],
        }
    )
    report = check(data.model_dump(mode="json"))
    assert [w.code for w in report.warnings] == ["beta_mean"]
