from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from api.main import app
from tests.conftest import EXAMPLES
from tests.strategies import realistic_map

client = TestClient(app)
DEMO_YAML = (EXAMPLES / "demo-zentrolin.yaml").read_text()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_analyze_yaml_body():
    r = client.post("/analyze", json={"yaml": DEMO_YAML})
    assert r.status_code == 200
    body = r.json()
    assert body["p_holds_independent"] == pytest.approx(0.7938)
    assert body["breaking_point_number"] == 2
    assert body["method_used"] == "exact"
    assert set(body["node_probabilities"]["C"]) == {"independent", "correlated"}
    assert body["replicate_next"][0]["study"] == "S5"
    row = body["importance"][0]
    for key in (
        "birnbaum",
        "criticality",
        "fussell_vesely",
        "raw",
        "rrw",
        "replication_value",
        "rank",
    ):
        assert key in row


def test_analyze_json_body_with_options():
    demo = client.get("/examples/demo-zentrolin").json()["argument"]
    r = client.post(
        "/analyze",
        json={
            "argument": demo,
            "options": {
                "failed_studies": ["S3"],
                "overrides": {"S1": 0.7},
                "shock_overrides": {"dataset:panel-x": 0.1},
                "correlation_scale": 0.5,
                "mode": "exact",
            },
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["failed_studies"] == ["S3"]
    assert body["p_holds_independent"] < 0.7938
    shock = next(s for s in body["shocks"] if s["group"] == "dataset:panel-x")
    assert shock["shock"] == pytest.approx(0.05)


def test_analyze_montecarlo_reports_interval():
    r = client.post(
        "/analyze",
        json={"yaml": DEMO_YAML, "options": {"mode": "montecarlo", "samples": 20000, "seed": 5}},
    )
    body = r.json()
    iv = body["mc_interval"]["correlated"]
    assert iv["low"] <= body["p_holds_correlated"] <= iv["high"]
    assert iv["samples"] == 20000 and iv["seed"] == 6


def test_invalid_map_returns_422_with_paths():
    bad = DEMO_YAML.replace("supports: [L1]\n", "supports: [L9]\n", 1)
    r = client.post("/analyze", json={"yaml": bad})
    assert r.status_code == 422
    errors = r.json()["errors"]
    assert errors[0]["code"] == "unknown_id"
    assert errors[0]["path"] == "studies[0].supports[0]"


def test_todo_template_is_refused():
    r = client.post("/analyze", json={"yaml": "version: 1\ntitle: TODO\n"})
    assert r.status_code == 422
    assert r.json()["errors"][0]["code"] == "todo"


def test_yaml_syntax_and_settings_errors():
    assert client.post("/analyze", json={"yaml": "a: [1,"}).status_code == 422
    r = client.post("/analyze", json={"yaml": DEMO_YAML, "options": {"overrides": {"S1": 0.99}}})
    assert r.status_code == 422
    assert r.json()["errors"][0]["code"] == "settings"
    assert "S1 has trust 0.99" in r.json()["errors"][0]["message"]
    r = client.post(
        "/analyze", json={"yaml": DEMO_YAML, "options": {"mode": "exact", "max_bdd_nodes": 100}}
    )
    assert r.status_code in (200, 422)


def test_exact_mode_too_large_is_422():
    from tests.test_report import _many_lines

    data = _many_lines(14).model_dump(mode="json")
    r = client.post(
        "/analyze",
        json={
            "argument": data,
            "options": {"mode": "exact", "max_bdd_nodes": 100, "ordering": "declared"},
        },
    )
    assert r.status_code == 422
    assert r.json()["errors"][0]["code"] == "analysis"


def test_body_must_have_exactly_one_map():
    assert client.post("/analyze", json={}).status_code == 422
    assert client.post("/analyze", json={"yaml": "x", "argument": {}}).status_code == 422
    assert (
        client.post("/analyze", json={"yaml": DEMO_YAML, "options": {"bogus": 1}}).status_code
        == 422
    )


def test_validate_endpoint():
    r = client.post("/validate", json={"yaml": DEMO_YAML})
    assert r.json() == {"ok": True, "errors": [], "warnings": []}
    r = client.post("/validate", json={"yaml": DEMO_YAML.replace("k: 2", "k: 9")})
    body = r.json()
    assert r.status_code == 200 and not body["ok"]
    assert body["errors"][0]["code"] == "kofn_k"
    r = client.post("/validate", json={"yaml": "a: [1,"})
    assert r.json()["errors"][0]["code"] == "yaml"


def test_examples():
    names = [e["name"] for e in client.get("/examples").json()]
    assert names[0] == "demo-zentrolin"
    assert "textbook/bridge" in names
    assert not any("TEMPLATE" in n for n in names)
    demo = client.get("/examples/demo-zentrolin").json()
    assert "fictional" in demo["yaml"] and demo["yaml"].startswith("#")
    case = client.get("/examples/textbook/bridge").json()
    assert case["argument"]["conclusion"]["id"] == "T"
    assert "studies:" in case["yaml"]
    for bad in ("nope", "TEMPLATE-real-case", "../pyproject", "textbook/nope"):
        assert client.get(f"/examples/{bad}").status_code == 404


def test_schema():
    assert client.get("/schema").json()["title"] == "ArgumentMap"


def test_cors_preflight():
    r = client.options(
        "/analyze",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] in ("*", "http://localhost:5173")


@pytest.mark.slow
def test_benchmark_40_studies_under_300ms():
    """Spec §5: under 300 ms for maps of up to 40 studies (through the HTTP layer)."""
    import sys

    if sys.gettrace() is not None:
        pytest.skip("timings are meaningless under coverage tracing; run with -m slow alone")
    timings = []
    for seed in range(10):
        data = realistic_map(seed, 40).model_dump(mode="json")
        client.post("/analyze", json={"argument": data})  # warm-up (imports, caches)
        start = time.perf_counter()
        r = client.post("/analyze", json={"argument": data})
        timings.append(1000 * (time.perf_counter() - start))
        assert r.status_code == 200
        assert r.json()["method_used"] == "exact"
    print("timings (ms):", [round(t) for t in timings])
    assert max(timings) < 300, f"slowest map took {max(timings):.0f} ms"
