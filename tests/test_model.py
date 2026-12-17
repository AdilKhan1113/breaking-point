from __future__ import annotations

import json

import pytest

from breakingpoint.model import (
    ArgumentMapError,
    Gate,
    check,
    compile_graph,
    find_todos,
    json_schema_text,
    load_graph,
    map_from_data,
    parse_text,
)
from tests.conftest import EXAMPLES, ROOT, make_map


def codes(report) -> list[str]:
    return [i.code for i in report.errors]


def test_demo_compiles(demo_graph):
    g = demo_graph
    assert g.conclusion == "C"
    assert g.studies == ("S1", "S2", "S3", "S4", "S5")
    assert g.nodes["L1"].children == ("S1", "S2", "S5")
    assert g.nodes["L2"].threshold == 2
    assert g.nodes["L2"].gate_label() == "2-of-3"
    assert g.nodes["L1"].gate_label() == "AND"
    assert g.nodes["S1"].gate_label() == ""
    assert g.nodes["S5"].parents == ("L2", "L1")
    # children before parents
    pos = {n: i for i, n in enumerate(g.topo_order)}
    for nid, node in g.nodes.items():
        for c in node.children:
            assert pos[c] < pos[nid]
    assert g.relevant_studies == g.studies
    assert g.study_groups("S1") == ("lab:north", "method:self-report")
    with pytest.raises(KeyError):
        g.study("nope")


def test_valid_tiny_map_has_no_issues():
    report = check(make_map())
    assert report.ok and not report.warnings


def test_unknown_and_duplicate_ids():
    data = make_map()
    data["studies"].append({"id": "A", "text": "dup", "p": 0.5, "supports": ["L9"]})
    report = check(data)
    assert "duplicate_id" in codes(report)
    assert "unknown_id" in codes(report)
    msg = next(i for i in report.errors if i.code == "unknown_id")
    assert "L9" in msg.message and msg.path == "studies[2].supports[0]"


def test_duplicate_edge_and_supporting_a_study():
    data = make_map()
    data["studies"][0]["supports"] = ["L", "L", "B"]
    report = check(data)
    assert "duplicate_edge" in codes(report)
    assert "supports_study" in codes(report)


def test_cycle_is_named():
    data = make_map(
        claims=[
            {"id": "L", "text": "l", "gate": "OR", "supports": ["C", "M"]},
            {"id": "M", "text": "m", "gate": "OR", "supports": ["N"]},
            {"id": "N", "text": "n", "gate": "OR", "supports": ["L"]},
        ]
    )
    report = check(data)
    cyc = [i for i in report.errors if i.code == "cycle"]
    assert len(cyc) == 1
    msg = cyc[0].message
    # the cycle reads in support direction and closes on itself
    assert "L → M → N → L" in msg or "M → N → L → M" in msg or "N → L → M → N" in msg


def test_self_loop_is_a_cycle():
    data = make_map(claims=[{"id": "L", "text": "l", "gate": "OR", "supports": ["C", "L"]}])
    assert "cycle" in codes(check(data))


@pytest.mark.parametrize("k", [0, 3, -1])
def test_kofn_invalid_k(k):
    data = make_map(conclusion={"id": "C", "text": "c", "gate": "KOFN", "k": k})
    assert "kofn_k" in codes(check(data))


def test_kofn_missing_k_and_k_ignored_warning():
    data = make_map(conclusion={"id": "C", "text": "c", "gate": "KOFN"})
    assert "kofn_k" in codes(check(data))
    data = make_map(conclusion={"id": "C", "text": "c", "gate": "AND", "k": 1})
    report = check(data)
    assert report.ok and [w.code for w in report.warnings] == ["k_ignored"]


def test_p_out_of_range_has_friendly_message():
    data = make_map()
    data["studies"][0]["p"] = 1.3
    report = check(data)
    assert not report.ok
    assert report.errors[0].path == "studies[0].p"
    assert "between 0 and 1" in report.errors[0].message


def test_schema_errors_are_friendly():
    data = make_map()
    data["studies"][0]["suports"] = ["L"]
    data["studies"][1]["id"] = "bad id"
    data["claims"][0]["gate"] = "XOR"
    del data["title"]
    msgs = {i.path: i.message for i in check(data).errors}
    assert "unknown field" in msgs["studies[0].suports"]
    assert "not a valid id" in msgs["studies[1].id"]
    assert "AND, OR or KOFN" in msgs["claims[0].gate"]
    assert "missing" in msgs["title"]


def test_top_level_must_be_mapping():
    assert not check([1, 2]).ok
    with pytest.raises(ArgumentMapError):
        map_from_data("hello")


def test_undefined_and_unused_groups():
    data = make_map(groups={"lab:x": {"shock": 0.1}})
    data["studies"][0]["groups"] = ["lab:y"]
    report = check(data)
    assert "undefined_group" in codes(report)
    assert "unused_group" in [w.code for w in report.warnings]


def test_gate_with_no_inputs_is_an_error():
    data = make_map()
    data["claims"].append(
        {"id": "Empty", "text": "nothing supports me", "gate": "AND", "supports": ["C"]}
    )
    report = check(data)
    assert "no_inputs" in codes(report)


def test_unreachable_nodes_warn_and_are_excluded():
    data = make_map()
    data["claims"].append({"id": "Orphan", "text": "o", "gate": "AND", "supports": []})
    data["studies"].append({"id": "Z", "text": "z", "p": 0.4, "supports": ["Orphan"]})
    report = check(data)
    assert report.ok
    assert {w.message.split()[0] for w in report.warnings if w.code == "unreachable"} == {
        "Orphan",
        "Z",
    }
    g = compile_graph(map_from_data(data))
    assert "Z" in g.studies and "Z" not in g.relevant_studies
    assert "Orphan" in g.topo_order


def test_compile_raises_with_all_errors():
    data = make_map()
    data["studies"][0]["supports"] = ["nope1"]
    data["studies"][1]["supports"] = ["nope2"]
    with pytest.raises(ArgumentMapError) as exc:
        compile_graph(map_from_data(data))
    assert len(exc.value.issues) >= 2
    assert "nope1" in str(exc.value) and "nope2" in str(exc.value)


def test_todo_guard():
    data = make_map()
    data["studies"][0]["citation"] = "TODO"
    data["studies"][1]["p"] = "TODO"
    report = check(data)
    assert not report.ok
    assert report.errors[0].code == "todo"
    assert "template" in report.errors[0].message
    paths = {i.path for i in report.errors[1:]}
    assert paths == {"studies[0].citation", "studies[1].p"}
    with pytest.raises(ArgumentMapError, match="TODO"):
        map_from_data(data)
    assert find_todos({"TODO_key": 1})[0].message == "key still contains TODO"


def test_template_is_refused():
    template = EXAMPLES / "TEMPLATE-real-case.yaml"
    if not template.exists():
        pytest.skip("template added in a later milestone")
    with pytest.raises(ArgumentMapError, match="TODO"):
        load_graph(template)


def test_yaml_syntax_error():
    with pytest.raises(ArgumentMapError, match="could not parse"):
        parse_text("a: [1, 2\nb: c")


def test_issue_str_and_gate_enum():
    report = check(make_map(title=5))
    assert str(report.errors[0]).startswith("title:")
    assert Gate("KOFN") is Gate.KOFN


def test_committed_schema_matches_models():
    committed = (ROOT / "schema" / "argument.schema.json").read_text()
    assert committed == json_schema_text(), (
        "run `breakingpoint schema > schema/argument.schema.json`"
    )
    schema = json.loads(committed)
    assert schema["title"] == "ArgumentMap"


def test_oracle_is_not_used_by_product_code():
    """Spec §2.5: the brute-force oracle must never be in the product path."""
    for path in (ROOT / "breakingpoint").glob("*.py"):
        text = path.read_text()
        assert "oracle" not in text.replace("Oracle", "").lower() or "brute-force" in text, path
        assert "from tests" not in text and "import tests" not in text, path
