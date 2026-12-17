from __future__ import annotations

from breakingpoint.cli import main
from tests.conftest import EXAMPLES


def test_analyze_demo(capsys):
    assert main(["analyze", str(EXAMPLES / "demo-zentrolin.yaml")]) == 0
    out = capsys.readouterr().out
    assert "P(conclusion holds) = 0.793800" in out


def test_analyze_textbook_case(capsys):
    assert main(["analyze", str(EXAMPLES / "textbook-cases.yaml"), "--case", "bridge"]) == 0
    assert "0.924575" in capsys.readouterr().out


def test_unknown_case_is_an_error(capsys):
    assert main(["analyze", str(EXAMPLES / "textbook-cases.yaml"), "--case", "nope"]) == 2
    assert "no case 'nope'" in capsys.readouterr().err


def test_invalid_file(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 1\ntitle: x\nconclusion: {id: C, text: c, gate: AND}\nstudies: []\n")
    assert main(["analyze", str(bad)]) == 2
    assert "error" in capsys.readouterr().err
    assert main(["validate", str(bad)]) == 2


def test_validate_and_schema(capsys):
    assert main(["validate", str(EXAMPLES / "demo-zentrolin.yaml")]) == 0
    assert "ok" in capsys.readouterr().out
    assert main(["schema"]) == 0
    assert '"ArgumentMap"' in capsys.readouterr().out
