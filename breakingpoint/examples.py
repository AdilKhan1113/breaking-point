"""Bundled example maps: the fictional demo and the textbook cases.

Examples live in the repository's ``examples/`` folder (override with the environment variable
``BREAKINGPOINT_EXAMPLES``). Each example has a stable name: ``demo-zentrolin`` for the demo and
``textbook/<case>`` for each textbook case. The real-case template is not listed, because it
can't be analysed until its TODOs are filled in.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from breakingpoint.model import ArgumentMap, ArgumentMapError, Issue, map_from_data, parse_text

DEMO_NAME = "demo-zentrolin"
TEXTBOOK_FILE = "textbook-cases.yaml"


def examples_dir() -> Path:
    """The folder holding the example files."""
    env = os.environ.get("BREAKINGPOINT_EXAMPLES")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "examples"


@dataclass(frozen=True)
class TextbookCase:
    """A hand-checkable map with its closed-form answer."""

    name: str
    title: str
    closed_form: str
    expected_p_holds: float
    expected_p_holds_correlated: float | None
    argument: ArgumentMap


def load_textbook_cases(path: Path | None = None) -> dict[str, TextbookCase]:
    """Read every case from ``textbook-cases.yaml``, keyed by name."""
    path = path or examples_dir() / TEXTBOOK_FILE
    data: Any = parse_text(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ArgumentMapError(
            [Issue("error", "schema", "expected a top-level 'cases' list", str(path))]
        )
    out: dict[str, TextbookCase] = {}
    for raw in data["cases"]:
        expected_corr = raw.get("expected_p_holds_correlated")
        out[raw["name"]] = TextbookCase(
            name=raw["name"],
            title=raw["title"],
            closed_form=raw["closed_form"],
            expected_p_holds=float(raw["expected_p_holds"]),
            expected_p_holds_correlated=None if expected_corr is None else float(expected_corr),
            argument=map_from_data(raw["argument"]),
        )
    return out


def list_examples() -> list[dict[str, str]]:
    """Name and title of every bundled example, demo first."""
    out: list[dict[str, str]] = []
    demo = examples_dir() / f"{DEMO_NAME}.yaml"
    if demo.exists():
        out.append({"name": DEMO_NAME, "title": get_example(DEMO_NAME).title})
    if (examples_dir() / TEXTBOOK_FILE).exists():
        for case in load_textbook_cases().values():
            out.append({"name": f"textbook/{case.name}", "title": case.title})
    return out


def example_text(name: str) -> str | None:
    """The original file text of a file-based example (keeps its comments), else ``None``."""
    if name.startswith("textbook/"):
        return None
    get_example(name)  # validates the name and the content
    return (examples_dir() / f"{name}.yaml").read_text(encoding="utf-8")


def get_example(name: str) -> ArgumentMap:
    """Load one example by name. Raises ``KeyError`` for an unknown name."""
    if name.startswith("textbook/"):
        cases = load_textbook_cases()
        case = name.removeprefix("textbook/")
        if case not in cases:
            raise KeyError(name)
        return cases[case].argument
    if "/" in name or "\\" in name or name.startswith(".") or name.upper().startswith("TEMPLATE"):
        raise KeyError(name)
    path = examples_dir() / f"{name}.yaml"
    if not path.is_file():
        raise KeyError(name)
    return map_from_data(parse_text(path.read_text(encoding="utf-8")))
