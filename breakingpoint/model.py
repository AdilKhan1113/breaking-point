"""Argument maps: Pydantic models, loading, validation and the compiled DAG.

An argument map is read from YAML (or JSON), checked in three passes, and compiled into an
immutable :class:`ArgumentGraph` that the rest of the engine works on:

1. **TODO guard**: any value that still contains ``TODO`` is refused with a friendly message,
   so the real-world template can't be analysed before the owner fills it in.
2. **Schema**: the Pydantic models below (the JSON Schema in ``schema/`` is generated from them).
3. **Semantics**: unknown or duplicate ids, cycles (named), KOFN thresholds, undefined groups,
   gates with no inputs, and nodes that don't reach the conclusion.

Every gate is normalised to a *threshold gate*: a node holds when at least ``threshold`` of its
children hold. AND is ``threshold = n``, OR is ``threshold = 1`` and KOFN is ``threshold = k``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

NodeId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$",
        description=(
            "Identifier: letters, digits, '_', '.', ':' or '-', starting with a letter or digit."
        ),
    ),
]
GroupName = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$",
        description="Correlation group name, for example 'lab:smith' or 'dataset:mturk-2014'.",
    ),
]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class Gate(StrEnum):
    """How a claim combines its supports."""

    AND = "AND"
    OR = "OR"
    KOFN = "KOFN"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ConclusionSpec(_Strict):
    """The single top node of the argument. It is also a gate."""

    id: NodeId
    text: str
    gate: Gate
    k: int | None = Field(default=None, description="Threshold for KOFN gates: 1 ≤ k ≤ inputs.")


class ClaimSpec(_Strict):
    """An intermediate claim: a gate over the nodes that support it."""

    id: NodeId
    text: str
    gate: Gate
    k: int | None = Field(default=None, description="Threshold for KOFN gates: 1 ≤ k ≤ inputs.")
    supports: list[NodeId] = Field(
        default_factory=list, description="Ids of the claims or conclusion this claim supports."
    )


class BetaPrior(_Strict):
    """Uncertainty about a study's trust score, as a Beta(alpha, beta) distribution."""

    alpha: float = Field(gt=0.0)
    beta: float = Field(gt=0.0)


class StudySpec(_Strict):
    """A basic event: one study whose finding holds with probability ``p``."""

    id: NodeId
    text: str
    p: Probability = Field(description="Probability that the study's finding holds.")
    groups: list[GroupName] = Field(default_factory=list)
    supports: list[NodeId] = Field(default_factory=list)
    citation: str | None = None
    doi: str | None = None
    url: str | None = None
    notes: str | None = None
    beta: BetaPrior | None = None


class GroupSpec(_Strict):
    """A correlation group: studies that can fail together through one shared flaw."""

    shock: Probability = Field(
        description="Probability of a flaw that breaks every study in the group."
    )
    text: str = ""


class ArgumentMap(_Strict):
    """A complete argument map, as written in YAML."""

    version: Literal[1] = 1
    title: str
    description: str = ""
    conclusion: ConclusionSpec
    claims: list[ClaimSpec] = Field(default_factory=list)
    studies: list[StudySpec] = Field(min_length=1)
    groups: dict[GroupName, GroupSpec] = Field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Issues and errors
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Issue:
    """One validation finding. ``path`` points into the input, for example ``studies[2].p``."""

    level: Literal["error", "warning"]
    code: str
    message: str
    path: str = ""

    def __str__(self) -> str:
        where = f"{self.path}: " if self.path else ""
        return f"{where}{self.message}"


@dataclass(frozen=True)
class ValidationReport:
    """All errors and warnings for one input. ``ok`` is true when there are no errors."""

    errors: tuple[Issue, ...] = ()
    warnings: tuple[Issue, ...] = ()

    @property
    def ok(self) -> bool:
        """True when there are no errors (warnings are allowed)."""
        return not self.errors


class ArgumentMapError(ValueError):
    """Raised when an argument map can't be analysed. Carries every error found."""

    def __init__(self, issues: Iterable[Issue]) -> None:
        self.issues = tuple(issues)
        lines = "\n".join(f"  - {issue}" for issue in self.issues)
        super().__init__(f"The argument map has {len(self.issues)} problem(s):\n{lines}")


# ---------------------------------------------------------------------------------------------
# Compiled graph
# ---------------------------------------------------------------------------------------------

NodeKind = Literal["study", "claim", "conclusion"]


@dataclass(frozen=True)
class GraphNode:
    """A node of the compiled DAG. ``children`` are the nodes that support it, in file order."""

    id: str
    kind: NodeKind
    text: str
    gate: Gate | None
    threshold: int
    children: tuple[str, ...]
    parents: tuple[str, ...]

    def gate_label(self) -> str:
        """Short badge text: ``AND``, ``OR`` or ``2-of-3``."""
        if self.gate is None:
            return ""
        if self.gate is Gate.KOFN:
            return f"{self.threshold}-of-{len(self.children)}"
        return self.gate.value


@dataclass(frozen=True)
class ArgumentGraph:
    """An immutable, validated argument DAG.

    ``topo_order`` lists every node with children before parents. ``relevant`` holds the nodes
    that lead to the conclusion; only those affect the structure function φ.
    """

    source: ArgumentMap
    nodes: Mapping[str, GraphNode]
    conclusion: str
    studies: tuple[str, ...]
    claims: tuple[str, ...]
    topo_order: tuple[str, ...]
    relevant: frozenset[str]
    warnings: tuple[Issue, ...] = field(default=())

    @property
    def relevant_studies(self) -> tuple[str, ...]:
        """Studies that reach the conclusion, in file order."""
        return tuple(s for s in self.studies if s in self.relevant)

    def study(self, study_id: str) -> StudySpec:
        """The original spec of a study. O(n)."""
        for s in self.source.studies:
            if s.id == study_id:
                return s
        raise KeyError(study_id)

    def study_groups(self, study_id: str) -> tuple[str, ...]:
        """Correlation groups of a study, in file order, without duplicates."""
        return tuple(dict.fromkeys(self.study(study_id).groups))


# ---------------------------------------------------------------------------------------------
# Pass 1: TODO guard
# ---------------------------------------------------------------------------------------------


def find_todos(data: Any, path: str = "") -> list[Issue]:
    """Find every value (or key) that still contains the text ``TODO``.

    Walks dicts and lists recursively; YAML comments are not values, so they are allowed to
    mention TODO. Runs in O(size of the input).
    """
    issues: list[Issue] = []
    if isinstance(data, str):
        if "TODO" in data:
            issues.append(
                Issue("error", "todo", "still contains a TODO placeholder; fill it in first", path)
            )
    elif isinstance(data, Mapping):
        for key, value in data.items():
            sub = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and "TODO" in key:
                issues.append(Issue("error", "todo", "key still contains TODO", sub))
            issues.extend(find_todos(value, sub))
    elif isinstance(data, list):
        for i, value in enumerate(data):
            issues.extend(find_todos(value, f"{path}[{i}]"))
    return issues


def _todo_error(issues: list[Issue]) -> ArgumentMapError:
    head = Issue(
        "error",
        "todo",
        "This file is a template that still has TODO placeholders. Fill in every TODO with "
        "real values from your sources before analysing it.",
    )
    return ArgumentMapError([head, *issues])


# ---------------------------------------------------------------------------------------------
# Pass 2: schema
# ---------------------------------------------------------------------------------------------


def _loc_to_path(loc: tuple[int | str, ...]) -> str:
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out


def _friendly(err: Mapping[str, Any]) -> str:
    kind = str(err.get("type", ""))
    ctx = err.get("ctx") or {}
    got = err.get("input")
    if (
        kind in {"greater_than_equal", "less_than_equal"}
        and "p" in [str(x) for x in err.get("loc", ())][-1:]
    ):
        return f"p must be between 0 and 1 (got {got!r})"
    if kind == "extra_forbidden":
        return "unknown field (check the spelling)"
    if kind == "missing":
        return "required field is missing"
    if kind == "string_pattern_mismatch":
        return (
            f"{got!r} is not a valid id: use letters, digits, '_', '.', ':' or '-', "
            "starting with a letter or digit"
        )
    if kind == "enum":
        return f"{got!r} is not a gate; use AND, OR or KOFN"
    if kind in {"greater_than_equal", "less_than_equal", "greater_than", "less_than"}:
        bound = next(iter(ctx.values()), None)
        return f"{err.get('msg', 'out of range')} (got {got!r}, limit {bound!r})"
    return str(err.get("msg", "invalid value"))


def parse_map(data: Any) -> tuple[ArgumentMap | None, list[Issue]]:
    """Validate raw data against the schema. Returns the model (or ``None``) and the issues."""
    if not isinstance(data, Mapping):
        return None, [Issue("error", "schema", "the file must contain a mapping at the top level")]
    try:
        return ArgumentMap.model_validate(data), []
    except ValidationError as exc:
        issues = [
            Issue("error", "schema", _friendly(e), _loc_to_path(tuple(e["loc"])))
            for e in exc.errors()
        ]
        return None, issues


# ---------------------------------------------------------------------------------------------
# Pass 3: semantics and compilation
# ---------------------------------------------------------------------------------------------


def _find_cycle(children: Mapping[str, list[str]], start_nodes: Iterable[str]) -> list[str] | None:
    """Return one cycle as a list of node ids in *support* direction, or ``None``.

    ``children[n]`` lists nodes supporting n; a cycle there, reversed, reads "a supports b
    supports … supports a". Iterative DFS with white/grey/black colouring: O(V + E).
    """
    white, grey, black = 0, 1, 2
    colour: dict[str, int] = dict.fromkeys(children, white)
    for root in start_nodes:
        if colour.get(root, black) != white:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        path: list[str] = [root]
        colour[root] = grey
        while stack:
            node, idx = stack[-1]
            kids = children.get(node, [])
            if idx < len(kids):
                stack[-1] = (node, idx + 1)
                kid = kids[idx]
                state = colour.get(kid, black)
                if state == grey:
                    cycle = path[path.index(kid) :]
                    # children-direction cycle: node <- ... ; report in support direction
                    support_dir = list(reversed(cycle))
                    return [*support_dir, support_dir[0]]
                if state == white:
                    colour[kid] = grey
                    stack.append((kid, 0))
                    path.append(kid)
            else:
                colour[node] = black
                stack.pop()
                path.pop()
    return None


def validate_map(m: ArgumentMap) -> ValidationReport:
    """Semantic checks on a schema-valid map. Collects every problem; O(V + E)."""
    errors: list[Issue] = []
    warnings: list[Issue] = []

    kinds: dict[str, NodeKind] = {}
    declared: list[tuple[str, NodeKind, str]] = [(m.conclusion.id, "conclusion", "conclusion.id")]
    declared += [(c.id, "claim", f"claims[{i}].id") for i, c in enumerate(m.claims)]
    declared += [(s.id, "study", f"studies[{i}].id") for i, s in enumerate(m.studies)]
    for node_id, kind, path in declared:
        if node_id in kinds:
            errors.append(
                Issue("error", "duplicate_id", f"id {node_id!r} is used more than once", path)
            )
        else:
            kinds[node_id] = kind

    children: dict[str, list[str]] = {nid: [] for nid in kinds}
    supporters: list[tuple[str, str, list[str]]] = [
        (c.id, f"claims[{i}]", c.supports) for i, c in enumerate(m.claims)
    ] + [(s.id, f"studies[{i}]", s.supports) for i, s in enumerate(m.studies)]
    for node_id, base, supports in supporters:
        seen: set[str] = set()
        for j, target in enumerate(supports):
            path = f"{base}.supports[{j}]"
            if target in seen:
                errors.append(
                    Issue("error", "duplicate_edge", f"{node_id} lists {target!r} twice", path)
                )
                continue
            seen.add(target)
            if target not in kinds:
                errors.append(
                    Issue(
                        "error",
                        "unknown_id",
                        f"{node_id} supports {target!r}, which is not defined",
                        path,
                    )
                )
            elif kinds[target] == "study":
                errors.append(
                    Issue(
                        "error",
                        "supports_study",
                        f"{node_id} supports study {target!r}; studies are basic evidence and "
                        "can't be supported by other nodes",
                        path,
                    )
                )
            else:
                children[target].append(node_id)

    gates: list[tuple[str, str, Gate, int | None]] = [
        (m.conclusion.id, "conclusion", m.conclusion.gate, m.conclusion.k)
    ] + [(c.id, f"claims[{i}]", c.gate, c.k) for i, c in enumerate(m.claims)]
    for node_id, base, gate, k in gates:
        n = len(children.get(node_id, []))
        if n == 0:
            errors.append(
                Issue(
                    "error",
                    "no_inputs",
                    f"nothing supports {node_id}; every claim and the conclusion need at least "
                    "one supporting claim or study",
                    base,
                )
            )
        if gate is Gate.KOFN:
            if k is None:
                errors.append(
                    Issue("error", "kofn_k", f"{node_id} is KOFN but has no k", f"{base}.k")
                )
            elif n > 0 and not 1 <= k <= n:
                errors.append(
                    Issue(
                        "error",
                        "kofn_k",
                        f"{node_id} needs 1 ≤ k ≤ {n} (its number of supports), got k = {k}",
                        f"{base}.k",
                    )
                )
        elif k is not None:
            warnings.append(
                Issue(
                    "warning",
                    "k_ignored",
                    f"{node_id} is {gate.value}; k is only used by KOFN",
                    f"{base}.k",
                )
            )

    for i, s in enumerate(m.studies):
        if s.beta is not None:
            mean = s.beta.alpha / (s.beta.alpha + s.beta.beta)
            if abs(mean - s.p) > 0.05:
                warnings.append(
                    Issue(
                        "warning",
                        "beta_mean",
                        f"{s.id}'s Beta prior has mean {mean:.2f} but p is {s.p:.2f}; the point "
                        "value is used for the main figures and the prior only for uncertainty",
                        f"studies[{i}].beta",
                    )
                )

    used_groups: set[str] = set()
    for i, s in enumerate(m.studies):
        for j, g in enumerate(s.groups):
            used_groups.add(g)
            if g not in m.groups:
                errors.append(
                    Issue(
                        "error",
                        "undefined_group",
                        f"{s.id} uses group {g!r}, which is not defined under 'groups'",
                        f"studies[{i}].groups[{j}]",
                    )
                )
    for g in m.groups:
        if g not in used_groups:
            warnings.append(
                Issue(
                    "warning",
                    "unused_group",
                    f"group {g!r} is not used by any study",
                    f"groups.{g}",
                )
            )

    cycle = _find_cycle(children, [m.conclusion.id, *[c.id for c in m.claims]])
    if cycle:
        errors.append(
            Issue(
                "error",
                "cycle",
                "cycle detected: " + " → ".join(cycle) + " (arguments must be acyclic)",
            )
        )

    if not cycle:
        reach = _reaches(m.conclusion.id, children)
        for node_id, kind, path in declared:
            if node_id not in reach and kinds.get(node_id) == kind:
                warnings.append(
                    Issue(
                        "warning",
                        "unreachable",
                        f"{node_id} does not lead to the conclusion, so it has no effect",
                        path.rsplit(".", 1)[0],
                    )
                )
    return ValidationReport(tuple(errors), tuple(warnings))


def _reaches(root: str, children: Mapping[str, list[str]]) -> set[str]:
    seen = {root}
    todo = [root]
    while todo:
        for kid in children.get(todo.pop(), []):
            if kid not in seen:
                seen.add(kid)
                todo.append(kid)
    return seen


def compile_graph(m: ArgumentMap) -> ArgumentGraph:
    """Validate ``m`` and build the immutable DAG. Raises :class:`ArgumentMapError`. O(V + E)."""
    report = validate_map(m)
    if not report.ok:
        raise ArgumentMapError(report.errors)

    children: dict[str, list[str]] = {m.conclusion.id: []}
    children.update({c.id: [] for c in m.claims})
    parents: dict[str, list[str]] = {nid: [] for nid in children}
    parents.update({s.id: [] for s in m.studies})
    edges = [(c.id, c.supports) for c in m.claims] + [(s.id, s.supports) for s in m.studies]
    for node_id, supports in edges:
        for target in supports:
            children[target].append(node_id)
            parents[node_id].append(target)

    nodes: dict[str, GraphNode] = {}

    def gate_node(nid: str, kind: NodeKind, text: str, gate: Gate, k: int | None) -> GraphNode:
        n = len(children[nid])
        threshold = n if gate is Gate.AND else 1 if gate is Gate.OR else int(k or 0)
        return GraphNode(
            nid, kind, text, gate, threshold, tuple(children[nid]), tuple(parents[nid])
        )

    c = m.conclusion
    nodes[c.id] = gate_node(c.id, "conclusion", c.text, c.gate, c.k)
    for cl in m.claims:
        nodes[cl.id] = gate_node(cl.id, "claim", cl.text, cl.gate, cl.k)
    for s in m.studies:
        nodes[s.id] = GraphNode(s.id, "study", s.text, None, 0, (), tuple(parents[s.id]))

    topo = _topological_order(nodes)
    relevant = frozenset(_reaches(c.id, children))
    return ArgumentGraph(
        source=m,
        nodes=nodes,
        conclusion=c.id,
        studies=tuple(s.id for s in m.studies),
        claims=tuple(cl.id for cl in m.claims),
        topo_order=tuple(topo),
        relevant=relevant,
        warnings=report.warnings,
    )


def _topological_order(nodes: Mapping[str, GraphNode]) -> list[str]:
    """Kahn's algorithm, children before parents, ties broken by file order. O(V + E)."""
    pending = {nid: len(n.children) for nid, n in nodes.items()}
    order_index = {nid: i for i, nid in enumerate(nodes)}
    ready = sorted((nid for nid, d in pending.items() if d == 0), key=order_index.__getitem__)
    out: list[str] = []
    while ready:
        nid = ready.pop(0)
        out.append(nid)
        newly: list[str] = []
        for parent in nodes[nid].parents:
            pending[parent] -= 1
            if pending[parent] == 0:
                newly.append(parent)
        ready = sorted([*ready, *newly], key=order_index.__getitem__)
    return out


# ---------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------


def check(data: Any) -> ValidationReport:
    """Run all three passes on raw data (as parsed from YAML/JSON) without raising."""
    todos = find_todos(data)
    if todos:
        return ValidationReport(tuple(_todo_error(todos).issues), ())
    m, issues = parse_map(data)
    if m is None:
        return ValidationReport(tuple(issues), ())
    return validate_map(m)


def map_from_data(data: Any) -> ArgumentMap:
    """Parse raw data into an :class:`ArgumentMap`, refusing TODOs and schema errors."""
    todos = find_todos(data)
    if todos:
        raise _todo_error(todos)
    m, issues = parse_map(data)
    if m is None:
        raise ArgumentMapError(issues)
    return m


def parse_text(text: str) -> Any:
    """Parse YAML (a superset of JSON) safely. Raises :class:`ArgumentMapError` on syntax errors."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ArgumentMapError(
            [Issue("error", "yaml", f"could not parse the file: {exc}")]
        ) from exc


def load_map(source: str | Path) -> ArgumentMap:
    """Load an argument map from a YAML/JSON file path."""
    return map_from_data(parse_text(Path(source).read_text(encoding="utf-8")))


def load_graph(source: str | Path) -> ArgumentGraph:
    """Load, validate and compile an argument map file in one step."""
    return compile_graph(load_map(source))


def json_schema() -> dict[str, Any]:
    """The JSON Schema for argument maps, generated from the Pydantic models."""
    schema = ArgumentMap.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return schema


def json_schema_text() -> str:
    """The JSON Schema as stable, pretty-printed text (what is committed in ``schema/``)."""
    return json.dumps(json_schema(), indent=2, ensure_ascii=False) + "\n"
