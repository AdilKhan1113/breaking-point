"""Exact probabilities: one BDD per argument node, built bottom-up over the DAG.

The BDD is the single source of truth for every exact number Breaking Point reports.

**Building.** Nodes are visited in topological order (children first). A study's BDD is the
conjunction of its basic events (one variable in the independent model; own event plus
"no shock" events in the correlated model). A gate's BDD is the threshold function of its
children's BDDs. Each node's BDD is built exactly once and stored, so a study or claim that
supports several parents is shared, not duplicated: this is what makes shared evidence exact,
where naive multiplication double-counts it.

**Ordering.** BDD size depends heavily on the variable order. For an OR of n two-study lines,
ordering each line's studies together gives O(n) nodes, while putting all first studies before
all second studies gives O(2ⁿ). The default *depth-first* order from the conclusion keeps the
studies of one sub-argument together. Orders are pluggable (``ORDERINGS``, or an explicit list).

**Conditioning.** Observed failures are an evidence event E = ∧ ¬study_i. Every reported
probability is P(f | E) = P(f ∧ E) / P(E), computed exactly on the BDD.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from breakingpoint.bdd import BDD, DEFAULT_MAX_NODES, FALSE, TRUE
from breakingpoint.correlation import ReliabilityModel
from breakingpoint.model import ArgumentGraph

OrderingFn = Callable[[ArgumentGraph, ReliabilityModel], list[str]]


def _study_visit_order(
    graph: ArgumentGraph, model: ReliabilityModel, studies: Iterable[str]
) -> list[str]:
    """Expand an order of studies into an order of events: each new shock goes just before
    the first study that uses it, then the study's own event. Unvisited events go last."""
    out: list[str] = []
    placed: set[str] = set()
    for s in studies:
        evs = model.study_events[s]
        for e in (*evs[1:], evs[0]):
            if e not in placed:
                placed.add(e)
                out.append(e)
    for s in graph.studies:
        for e in (*model.study_events[s][1:], model.study_events[s][0]):
            if e not in placed:
                placed.add(e)
                out.append(e)
    for e in model.events:
        if e not in placed:
            out.append(e)
    return out


def dfs_order(graph: ArgumentGraph, model: ReliabilityModel) -> list[str]:
    """Depth-first from the conclusion; studies met first get the lowest levels (default)."""
    seen: set[str] = set()
    studies: list[str] = []

    def visit(nid: str) -> None:
        if nid in seen:
            return
        seen.add(nid)
        node = graph.nodes[nid]
        if node.kind == "study":
            studies.append(nid)
        for child in node.children:
            visit(child)

    visit(graph.conclusion)
    return _study_visit_order(graph, model, studies)


def bfs_order(graph: ArgumentGraph, model: ReliabilityModel) -> list[str]:
    """Breadth-first from the conclusion: studies closer to the top come first."""
    seen = {graph.conclusion}
    queue = [graph.conclusion]
    studies: list[str] = []
    while queue:
        nid = queue.pop(0)
        node = graph.nodes[nid]
        if node.kind == "study":
            studies.append(nid)
        for child in node.children:
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return _study_visit_order(graph, model, studies)


def declared_order(graph: ArgumentGraph, model: ReliabilityModel) -> list[str]:
    """Studies in the order they are written in the file."""
    return _study_visit_order(graph, model, graph.studies)


ORDERINGS: dict[str, OrderingFn] = {"dfs": dfs_order, "bfs": bfs_order, "declared": declared_order}


@dataclass
class CompiledModel:
    """BDDs for every node of an argument under one reliability model.

    ``order[level]`` is the basic event at that level and ``p_hold[level]`` its probability.
    ``node[n]`` is the BDD of "node n holds"; ``study_holds[s]`` the BDD of "study s holds".
    """

    graph: ArgumentGraph
    model: ReliabilityModel
    bdd: BDD
    order: tuple[str, ...]
    level: dict[str, int]
    p_hold: list[float]
    node: dict[str, int]
    study_holds: dict[str, int]
    _memo: dict[int, float] = field(default_factory=dict, repr=False)

    def prob(self, f: int) -> float:
        """Unconditional P(f = 1). Shares one memo across calls (same probabilities). O(|f|)."""
        return self.bdd.probability(f, self.p_hold, self._memo)

    @property
    def conclusion(self) -> int:
        """BDD of "the conclusion holds" (the structure function φ)."""
        return self.node[self.graph.conclusion]

    @property
    def conclusion_size(self) -> int:
        """Internal nodes in the conclusion's BDD."""
        return self.bdd.size(self.conclusion)

    def with_probabilities(self, p_hold: Sequence[float]) -> CompiledModel:
        """Same BDDs, different basic-event probabilities (no rebuild)."""
        return CompiledModel(
            self.graph,
            self.model,
            self.bdd,
            self.order,
            self.level,
            list(p_hold),
            self.node,
            self.study_holds,
        )


def compile_model(
    graph: ArgumentGraph,
    model: ReliabilityModel,
    ordering: str | Sequence[str] = "dfs",
    max_nodes: int | None = DEFAULT_MAX_NODES,
) -> CompiledModel:
    """Build the BDD of every node, bottom-up, sharing one unique table.

    ``ordering`` is a name from :data:`ORDERINGS` or an explicit list of every event id.
    Raises :class:`~breakingpoint.bdd.BDDSizeError` past ``max_nodes``. Cost is one threshold
    construction per gate: O(n·k) ``ite`` calls each, on BDDs whose size depends on the order.
    """
    if isinstance(ordering, str):
        try:
            order = ORDERINGS[ordering](graph, model)
        except KeyError:
            raise ValueError(
                f"unknown ordering {ordering!r}; choose from {sorted(ORDERINGS)}"
            ) from None
    else:
        order = list(ordering)
        if sorted(order) != sorted(model.events):
            raise ValueError("an explicit ordering must list every basic event exactly once")
    level = {e: i for i, e in enumerate(order)}
    bdd = BDD(len(order), max_nodes=max_nodes)
    p_hold = [model.events[e].p_hold for e in order]

    node: dict[str, int] = {}
    study_holds: dict[str, int] = {}
    for nid in graph.topo_order:
        gn = graph.nodes[nid]
        if gn.kind == "study":
            levels = sorted(level[e] for e in model.study_events[nid])
            f = TRUE
            for lv in reversed(levels):  # build the chain bottom-up: one mk per variable
                f = bdd.mk(lv, FALSE, f)
            study_holds[nid] = f
            node[nid] = f
        else:
            kids = [node[c] for c in gn.children]
            if gn.threshold == len(kids):
                node[nid] = bdd.and_all(kids)
            elif gn.threshold == 1:
                node[nid] = bdd.or_all(kids)
            else:
                node[nid] = bdd.at_least(kids, gn.threshold)
    return CompiledModel(graph, model, bdd, tuple(order), level, p_hold, node, study_holds)


class EvidenceError(ValueError):
    """The observed failures have probability zero under the model."""


class Conditioned:
    """Exact probabilities given that the ``failed`` studies were observed to fail.

    With no failures this is the unconditional model. Under independence, conditioning on a
    failure is the same as setting that study's ``p`` to 0; under the shock model it also
    raises the probability of the study's group shocks, so related studies become less likely.
    """

    def __init__(self, cm: CompiledModel, failed: Iterable[str] = ()) -> None:
        self.cm = cm
        self.failed = frozenset(failed)
        bdd = cm.bdd
        self.evidence = bdd.and_all(bdd.not_(cm.study_holds[s]) for s in sorted(self.failed))
        self.p_evidence = cm.prob(self.evidence)
        if self.p_evidence <= 0.0:
            raise EvidenceError("the failed studies cannot all fail under the current settings")

    def joint(self, f: int) -> int:
        """BDD of f ∧ E."""
        return f if self.evidence == TRUE else self.cm.bdd.and_(f, self.evidence)

    def prob(self, f: int) -> float:
        """P(f | E). O(|f ∧ E|)."""
        if self.evidence == TRUE:
            return self.cm.prob(f)
        return _clip(self.cm.prob(self.joint(f)) / self.p_evidence)

    def node_probability(self, node_id: str) -> float:
        """P(node holds | E)."""
        return self.prob(self.cm.node[node_id])

    def p_holds(self) -> float:
        """P(conclusion holds | E)."""
        return self.node_probability(self.cm.graph.conclusion)

    def event_probability(self, event_id: str) -> float:
        """P(basic event holds | E), for example the posterior of "no shock in g"."""
        return self.prob(self.cm.bdd.var(self.cm.level[event_id]))


def _clip(x: float) -> float:
    """Clamp tiny floating-point excursions outside [0, 1]."""
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x
