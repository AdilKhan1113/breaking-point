from __future__ import annotations

import json

import pytest

from breakingpoint.cli import main
from tests.conftest import EXAMPLES

DEMO = str(EXAMPLES / "demo-zentrolin.yaml")


def test_analyze_demo(capsys):
    assert main(["analyze", DEMO]) == 0
    out = capsys.readouterr().out
    assert "P(conclusion holds)          79.4%" in out
    assert "Breaking point: 2" in out
    assert "S3 + S5" in out
    assert "Replicate next:" in out and "1. S5" in out
    assert "Importance (correlated model)" in out


def test_analyze_with_failures_and_shock(capsys):
    assert (
        main(["analyze", DEMO, "--fail", "S1", "--shock", "dataset:panel-x=0.2", "--set", "S2=0.7"])
        == 0
    )
    out = capsys.readouterr().out
    assert "Observed failures: S1" in out
    assert "[shock dataset:panel-x]" in out


def test_analyze_montecarlo_mode(capsys):
    assert main(["analyze", DEMO, "--mode", "montecarlo", "--samples", "20000"]) == 0
    out = capsys.readouterr().out
    assert "Method: Monte Carlo" in out
    assert "95% Wilson interval (independent)" in out


def test_analyze_json(capsys):
    assert main(["analyze", DEMO, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["breaking_point_number"] == 2
    assert data["p_holds_independent"] == pytest.approx(0.7938)


def test_analyze_textbook_case(capsys):
    assert (
        main(["analyze", str(EXAMPLES / "textbook-cases.yaml"), "--case", "bridge", "--top", "2"])
        == 0
    )
    assert "92.5%" in capsys.readouterr().out


def test_collapsed_and_truncated_output(capsys):
    assert main(["analyze", DEMO, "--fail", "S3,S5", "--cap", "1"]) == 0
    out = capsys.readouterr().out
    assert "already collapsed" in out
    assert "no study would change" in out


def test_bad_options(capsys):
    assert main(["analyze", DEMO, "--set", "S1=2"]) == 2
    assert "between 0 and 1" in capsys.readouterr().err
    assert main(["analyze", DEMO, "--samples", "5"]) == 2
    assert "invalid option" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="ID=VALUE"):
        main(["analyze", DEMO, "--set", "S1"])
    with pytest.raises(SystemExit, match="not a number"):
        main(["analyze", DEMO, "--set", "S1=x"])


def test_unknown_case_is_an_error(capsys):
    assert main(["analyze", str(EXAMPLES / "textbook-cases.yaml"), "--case", "nope"]) == 2
    assert "no case 'nope'" in capsys.readouterr().err


def test_invalid_file(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 1\ntitle: x\nconclusion: {id: C, text: c, gate: AND}\nstudies: []\n")
    assert main(["analyze", str(bad)]) == 2
    assert "error" in capsys.readouterr().err
    assert main(["validate", str(bad)]) == 2


def test_validate_with_warnings(tmp_path, capsys):
    f = tmp_path / "warn.yaml"
    f.write_text(
        "version: 1\ntitle: x\nconclusion: {id: C, text: c, gate: AND, k: 2}\n"
        "studies: [{id: A, text: a, p: 0.5, supports: [C]}]\n"
    )
    assert main(["validate", str(f)]) == 0
    assert "warning" in capsys.readouterr().out


def test_validate_and_schema(capsys):
    assert main(["validate", DEMO]) == 0
    assert "ok" in capsys.readouterr().out
    assert main(["schema"]) == 0
    assert '"ArgumentMap"' in capsys.readouterr().out
