"""Golden tests: textbook cases against closed forms written out by hand (spec §8)."""

from __future__ import annotations

import math

import pytest

from breakingpoint.correlation import build_model, build_scenario
from breakingpoint.exact import Conditioned, compile_model
from breakingpoint.examples import load_textbook_cases
from breakingpoint.model import compile_graph


def q(p: float) -> float:
    return 1.0 - p


def series(p):
    return p["A"] * p["B"] * p["C"]


def parallel(p):
    return 1 - q(p["A"]) * q(p["B"]) * q(p["C"])


def two_of_three(p):
    a, b, c = p["A"], p["B"], p["C"]
    return a * b * q(c) + a * q(b) * c + q(a) * b * c + a * b * c


def two_of_four(p):
    x = p["A"]
    return sum(math.comb(4, i) * x**i * q(x) ** (4 - i) for i in range(2, 5))


def bridge(p):
    a, b, x, d, e = (p[k] for k in "ABXDE")
    return x * (1 - q(a) * q(b)) * (1 - q(d) * q(e)) + q(x) * (1 - (1 - a * d) * (1 - b * e))


def shared(p):
    return p["S"] * (1 - q(p["A"]) * q(p["B"]))


def two_lines(p):
    return 1 - (1 - p["A1"] * p["A2"]) * (1 - p["B1"] * p["B2"])


CLOSED_FORMS = {
    "series": series,
    "parallel": parallel,
    "two-of-three": two_of_three,
    "two-of-four-identical": two_of_four,
    "bridge": bridge,
    "shared-support": shared,
    "two-lines": two_lines,
    "two-lines-shared-lab": two_lines,
}

CASES = load_textbook_cases()


def test_every_case_has_a_closed_form():
    assert set(CASES) == set(CLOSED_FORMS)


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_independent(name):
    case = CASES[name]
    g = compile_graph(case.argument)
    p = {s.id: s.p for s in case.argument.studies}
    expected = CLOSED_FORMS[name](p)
    assert case.expected_p_holds == pytest.approx(expected, abs=1e-12)
    cm = compile_model(g, build_model(g, build_scenario(g), "independent"))
    assert Conditioned(cm).p_holds() == pytest.approx(expected, abs=1e-12)


def test_golden_shared_lab_correlated():
    case = CASES["two-lines-shared-lab"]
    g = compile_graph(case.argument)
    s, p = 0.1, 0.8
    r = p / (1 - s)
    expected = (1 - s) * (1 - (1 - r * p) ** 2)
    assert case.expected_p_holds_correlated == pytest.approx(expected, abs=1e-12)
    cm = compile_model(g, build_model(g, build_scenario(g), "correlated"))
    assert Conditioned(cm).p_holds() == pytest.approx(expected, abs=1e-12)
