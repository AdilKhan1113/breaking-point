"""Minimal cut sets and minimal path sets, by two independent methods.

* A **cut set** is a set of basic events whose joint failure brings the conclusion down; it is
  **minimal** when no proper subset is also a cut set. The size of the smallest one is the
  argument's **breaking point number**.
* A **path set** is a set of studies whose joint holding guarantees the conclusion; minimal path
  sets are the "minimum evidence needed".

**Method 1: BDD (the product path).** The failure function is the *dual* of the structure
function (:meth:`~breakingpoint.bdd.BDD.dual`). Rauzy's minimal-solutions algorithm turns the
BDD of a monotone function into a ZDD holding exactly its minimal solutions:

    minsol(ite(x, f1, f0)) = minsol(f0)
                             ∪ { {x} ∪ S : S ∈ minsol(f1) without supersets of minsol(f0) }

Minimal cut sets are the minimal solutions of the failure function; minimal path sets are the
minimal solutions of φ itself.

**Method 2: MOCUS** (Method of Obtaining Cut Sets, Fussell and Vesely). Start from the top
gate and repeatedly replace a gate in a candidate set by its inputs: an OR-of-failures gate
splits the set into one set per input, an AND-of-failures gate replaces the gate by all inputs,
and a k-of-n gate *fails* when at least n − k + 1 inputs fail, so it expands to every
(n − k + 1)-combination. Finally, absorption removes non-minimal sets. MOCUS shares no code with
the BDD, so agreement between the two is strong evidence both are right.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from breakingpoint.bdd import BDD, FALSE, TRUE
from breakingpoint.correlation import ReliabilityModel
from breakingpoint.exact import CompiledModel
from breakingpoint.model import ArgumentGraph
from breakingpoint.zdd import BASE, EMPTY, ZDD

#: Default cap on the number of cut sets listed (spec §2.7).
DEFAULT_CAP = 500


def minimal_solutions(bdd: BDD, f: int, zdd: ZDD, memo: dict[int, int] | None = None) -> int:
    """ZDD of the minimal solutions of the *monotone* function ``f`` (Rauzy's algorithm).

    Memoised per BDD node, so the cost is O(|f|) calls to :meth:`ZDD.without`.
    """
    if memo is None:
        memo = {}
    if f == FALSE:
        return EMPTY
    if f == TRUE:
        return BASE
    got = memo.get(f)
    if got is not None:
        return got
    lo = minimal_solutions(bdd, bdd.lo(f), zdd, memo)
    hi = minimal_solutions(bdd, bdd.hi(f), zdd, memo)
    res = zdd.mk(bdd.var_of(f), lo, zdd.without(hi, lo))
    memo[f] = res
    return res


@dataclass
class SetFamilyZDD:
    """A family of minimal sets held in a ZDD, with the level → event-id mapping."""

    zdd: ZDD
    root: int
    names: tuple[str, ...]

    @property
    def total(self) -> int:
        """Exact number of sets."""
        return self.zdd.count(self.root)

    @property
    def min_size(self) -> int | None:
        """Size of the smallest set (``None`` for an empty family)."""
        return self.zdd.min_size(self.root)

    def sets(self, size: int | None = None) -> Iterable[frozenset[str]]:
        """Iterate the sets as frozensets of event ids."""
        for levels in self.zdd.iter_sets(self.root, size):
            yield frozenset(self.names[lv] for lv in levels)


def _restricted_conclusion(cm: CompiledModel, failed: Iterable[str]) -> int:
    """φ with each failed study's own event fixed to "fails" (the structure that is left)."""
    assignment = {cm.level[cm.model.study_events[s][0]]: False for s in failed}
    return cm.bdd.restrict(cm.conclusion, assignment)


def bdd_cut_sets(cm: CompiledModel, failed: Iterable[str] = ()) -> SetFamilyZDD:
    """All minimal cut sets (over basic events) of the conclusion, as a ZDD.

    With ``failed`` studies, returns the cut sets of what remains: what *else* must fail.
    """
    zdd = ZDD(cm.bdd.num_vars)
    phi = _restricted_conclusion(cm, failed)
    root = minimal_solutions(cm.bdd, cm.bdd.dual(phi), zdd)
    return SetFamilyZDD(zdd, root, cm.order)


def bdd_path_sets(cm: CompiledModel, failed: Iterable[str] = ()) -> SetFamilyZDD:
    """All minimal path sets (over basic events) of the conclusion, as a ZDD."""
    zdd = ZDD(cm.bdd.num_vars)
    phi = _restricted_conclusion(cm, failed)
    root = minimal_solutions(cm.bdd, phi, zdd)
    return SetFamilyZDD(zdd, root, cm.order)


@dataclass(frozen=True)
class RankedSets:
    """The listed sets (ranked, capped) and facts about the whole family."""

    sets: tuple[tuple[frozenset[str], float], ...]
    total: int
    min_size: int | None
    truncated: bool


def rank_sets(
    family: SetFamilyZDD,
    probability: Callable[[frozenset[str]], float],
    cap: int = DEFAULT_CAP,
    enumeration_bound: int = 20_000,
) -> RankedSets:
    """Rank sets by size, then by ``probability`` (descending), then by ids; keep ``cap``.

    Size classes are enumerated smallest first. Ranking inside a class needs the whole class,
    so the class that crosses the cap is enumerated up to ``enumeration_bound`` sets; past that
    the ranking inside it is over the first sets found, and ``truncated`` is set as usual.
    """
    counts = family.zdd.count_by_size(family.root)
    out: list[tuple[frozenset[str], float]] = []
    for size, n in enumerate(counts):
        if n == 0:
            continue
        if len(out) >= cap:
            break
        batch: list[frozenset[str]] = []
        for s in family.sets(size):
            batch.append(s)
            if len(batch) >= enumeration_bound:
                break
        scored = sorted(((s, probability(s)) for s in batch), key=lambda t: (-t[1], sorted(t[0])))
        out.extend(scored[: cap - len(out)])
    total = sum(counts)
    return RankedSets(tuple(out), total, family.min_size, total > len(out))


# ---------------------------------------------------------------------------------------------
# MOCUS
# ---------------------------------------------------------------------------------------------

Item = tuple[Literal["node", "event"], str]


@dataclass(frozen=True)
class MocusResult:
    """Minimal sets found by MOCUS. ``complete`` is false if a limit cut the search short."""

    sets: frozenset[frozenset[str]]
    complete: bool


def mocus(
    graph: ArgumentGraph,
    model: ReliabilityModel,
    mode: Literal["cut", "path"] = "cut",
    failed: Iterable[str] = (),
    max_order: int | None = None,
    max_sets: int | None = None,
) -> MocusResult:
    """Minimal cut (or path) sets by top-down gate expansion with absorption.

    Each study is treated as a gate over its basic events (OR of failures for cuts, AND of
    holdings for paths). ``failed`` studies' own events count as already failed. With
    ``max_order``, candidate sets with more events are dropped: event counts only grow during
    expansion, so every minimal set up to that order is still found exactly. ``max_sets`` caps
    the work queue; hitting it makes ``complete`` false. Worst case exponential, as is the
    number of minimal sets itself.
    """
    failed_events = {model.study_events[s][0] for s in failed}
    topo_pos = {nid: i for i, nid in enumerate(graph.topo_order)}

    def expansion(item: Item) -> tuple[list[Item], int]:
        """Inputs of a gate and how many of them must be included per combination."""
        _, name = item
        node = graph.nodes[name]
        if node.kind == "study":
            kids: list[Item] = [("event", e) for e in model.study_events[name]]
            need = 1 if mode == "cut" else len(kids)
        else:
            kids = [("node", c) for c in node.children]
            n = len(kids)
            need = n - node.threshold + 1 if mode == "cut" else node.threshold
        return kids, need

    def add_items(base: frozenset[Item], items: Sequence[Item]) -> frozenset[Item] | None:
        out = set(base)
        for it in items:
            if it[0] == "event" and it[1] in failed_events:
                if mode == "cut":
                    continue  # already failed: contributes nothing more to the cut
                return None  # a failed study can't be part of a path
            out.add(it)
        return frozenset(out)

    def order(s: frozenset[Item]) -> int:
        return sum(1 for it in s if it[0] == "event")

    start: frozenset[Item] = frozenset({("node", graph.conclusion)})
    work = [start]
    seen = {start}
    finals: set[frozenset[str]] = set()
    complete = True
    while work:
        current = work.pop()
        gates = [it for it in current if it[0] == "node"]
        if not gates:
            finals.add(frozenset(name for _, name in current))
            continue
        gate = max(gates, key=lambda it: topo_pos[it[1]])  # expand nearest the top first
        rest = current - {gate}
        kids, need = expansion(gate)
        for combo in combinations(kids, need):
            new = add_items(rest, combo)
            if new is None or new in seen:
                continue
            if max_order is not None and order(new) > max_order:
                continue
            if max_sets is not None and len(seen) >= max_sets:
                complete = False
                break
            seen.add(new)
            work.append(new)
    return MocusResult(minimize(finals), complete)


def minimize(sets: Iterable[frozenset[str]]) -> frozenset[frozenset[str]]:
    """Absorption: keep only sets with no proper subset in the family. O(N² · size)."""
    kept: list[frozenset[str]] = []
    for s in sorted(set(sets), key=len):
        if not any(k <= s for k in kept):
            kept.append(s)
    return frozenset(kept)
