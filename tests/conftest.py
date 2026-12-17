from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import HealthCheck, settings

from breakingpoint.model import ArgumentGraph, compile_graph, load_map

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"

settings.register_profile(
    "default",
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.load_profile("default")


@pytest.fixture
def demo_data() -> dict[str, Any]:
    """The demo map as raw data (a fresh copy per test)."""
    return copy.deepcopy(yaml.safe_load((EXAMPLES / "demo-zentrolin.yaml").read_text()))


@pytest.fixture
def demo_graph() -> ArgumentGraph:
    return compile_graph(load_map(EXAMPLES / "demo-zentrolin.yaml"))


def make_map(**overrides: Any) -> dict[str, Any]:
    """A tiny valid map as raw data, for validation tests."""
    data: dict[str, Any] = {
        "version": 1,
        "title": "tiny",
        "conclusion": {"id": "C", "text": "c", "gate": "AND"},
        "claims": [{"id": "L", "text": "l", "gate": "OR", "supports": ["C"]}],
        "studies": [
            {"id": "A", "text": "a", "p": 0.5, "supports": ["L"]},
            {"id": "B", "text": "b", "p": 0.5, "supports": ["L", "C"]},
        ],
    }
    data.update(overrides)
    return data
