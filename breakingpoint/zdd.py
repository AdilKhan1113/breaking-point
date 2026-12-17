"""Zero-suppressed decision diagrams (ZDDs): compact families of sets.

A ZDD node ``(v, lo, hi)`` stands for the family ``lo ∪ { S ∪ {v} : S ∈ hi }``: the sets
without ``v`` come from ``lo``, the sets with ``v`` from ``hi``. The two leaves are EMPTY (the
empty family ∅) and BASE (the family {∅} holding only the empty set).

ZDDs use a different reduction rule from BDDs (Minato's *zero-suppression*): a node whose
``hi`` child is EMPTY is removed, because "v is in none of the sets" needs no node. This makes
sparse families, such as the minimal cut sets of a fault tree, very small. Counting the sets,
counting them by size and enumerating the smallest ones are all linear in the ZDD's size.

Levels share the meaning they have in the BDD the family was derived from (one per basic event).
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator

EMPTY = 0
BASE = 1


class ZDD:
    """A ZDD manager with a unique table and memoised set operations."""

    def __init__(self, num_vars: int) -> None:
        self.num_vars = num_vars
        self._var: list[int] = [num_vars, num_vars]
        self._lo: list[int] = [EMPTY, BASE]
        self._hi: list[int] = [EMPTY, BASE]
        self._unique: dict[tuple[int, int, int], int] = {}
        self._union: dict[tuple[int, int], int] = {}
        self._without: dict[tuple[int, int], int] = {}
        self._count: dict[int, list[int]] = {EMPTY: [], BASE: [1]}
        needed = 4 * num_vars + 1_000
        if sys.getrecursionlimit() < needed:
            sys.setrecursionlimit(needed)

    def var_of(self, f: int) -> int:
        """Level at the top of ``f`` (``num_vars`` for a leaf)."""
        return self._var[f]

    def lo(self, f: int) -> int:
        """Sub-family of sets that do not contain the top level."""
        return self._lo[f]

    def hi(self, f: int) -> int:
        """Sub-family of sets that contain the top level (with it removed)."""
        return self._hi[f]

    def mk(self, level: int, lo: int, hi: int) -> int:
        """The unique node for ``lo ∪ {S ∪ {level} : S ∈ hi}`` (zero-suppressed). O(1)."""
        if hi == EMPTY:
            return lo
        key = (level, lo, hi)
        node = self._unique.get(key)
        if node is None:
            node = len(self._var)
            self._var.append(level)
            self._lo.append(lo)
            self._hi.append(hi)
            self._unique[key] = node
        return node

    def single(self, levels: Iterable[int]) -> int:
        """The family holding exactly one set."""
        f = BASE
        for lv in sorted(set(levels), reverse=True):
            f = self.mk(lv, EMPTY, f)
        return f

    def union(self, f: int, g: int) -> int:
        """F ∪ G. Memoised; O(|F| · |G|) worst case."""
        if f == EMPTY:
            return g
        if g == EMPTY or f == g:
            return f
        key = (f, g) if f < g else (g, f)
        got = self._union.get(key)
        if got is not None:
            return got
        vf, vg = self._var[f], self._var[g]
        if vf < vg:
            res = self.mk(vf, self.union(self._lo[f], g), self._hi[f])
        elif vf > vg:
            res = self.mk(vg, self.union(f, self._lo[g]), self._hi[g])
        else:
            res = self.mk(
                vf, self.union(self._lo[f], self._lo[g]), self.union(self._hi[f], self._hi[g])
            )
        self._union[key] = res
        return res

    def contains_empty(self, f: int) -> bool:
        """Whether the empty set is in F: follow ``lo`` edges to a leaf. O(depth)."""
        while f > BASE:
            f = self._lo[f]
        return f == BASE

    def without(self, f: int, g: int) -> int:
        """Sets of F that contain no set of G as a subset ("F without supersets of G").

        This is the key step of Rauzy's minimal-solutions algorithm. Memoised.
        """
        if g == EMPTY:
            return f
        if f in (EMPTY, g) or self.contains_empty(g):
            return EMPTY
        if f == BASE:
            return BASE  # ∅ contains only ∅, which G lacks
        key = (f, g)
        got = self._without.get(key)
        if got is not None:
            return got
        vf, vg = self._var[f], self._var[g]
        if vg < vf:
            # G's sets that contain vg can't be inside F's sets, which never contain vg
            res = self.without(f, self._lo[g])
        elif vf < vg:
            res = self.mk(vf, self.without(self._lo[f], g), self.without(self._hi[f], g))
        else:
            g0, g1 = self._lo[g], self._hi[g]
            res = self.mk(
                vf,
                self.without(self._lo[f], g0),
                self.without(self.without(self._hi[f], g1), g0),
            )
        self._without[key] = res
        return res

    def onset(self, f: int, level: int) -> int:
        """Sets of F that contain ``level``, with ``level`` removed. O(|F|)."""
        memo: dict[int, int] = {}

        def go(g: int) -> int:
            v = self._var[g]
            if v > level:
                return EMPTY
            if v == level:
                return self._hi[g]
            got = memo.get(g)
            if got is None:
                got = self.mk(v, go(self._lo[g]), go(self._hi[g]))
                memo[g] = got
            return got

        return go(f)

    def offset(self, f: int, level: int) -> int:
        """Sets of F that do not contain ``level``. O(|F|)."""
        memo: dict[int, int] = {}

        def go(g: int) -> int:
            v = self._var[g]
            if v > level:
                return g
            if v == level:
                return self._lo[g]
            got = memo.get(g)
            if got is None:
                got = self.mk(v, go(self._lo[g]), go(self._hi[g]))
                memo[g] = got
            return got

        return go(f)

    def count_by_size(self, f: int) -> list[int]:
        """``out[k]`` = number of sets of size k in F. Memoised; O(|F| · max size)."""
        got = self._count.get(f)
        if got is not None:
            return got
        lo = self.count_by_size(self._lo[f])
        hi = self.count_by_size(self._hi[f])
        out = [0] * max(len(lo), len(hi) + 1)
        for k, c in enumerate(lo):
            out[k] += c
        for k, c in enumerate(hi):
            out[k + 1] += c
        self._count[f] = out
        return out

    def count(self, f: int) -> int:
        """Number of sets in F (exact, arbitrary precision)."""
        return sum(self.count_by_size(f))

    def min_size(self, f: int) -> int | None:
        """Size of the smallest set in F, or ``None`` if F is empty."""
        for k, c in enumerate(self.count_by_size(f)):
            if c:
                return k
        return None

    def iter_sets(self, f: int, size: int | None = None) -> Iterator[tuple[int, ...]]:
        """Yield the sets of F as sorted tuples of levels, optionally only those of one size.

        Prunes with :meth:`count_by_size`, so time is proportional to the output (times depth).
        """
        path: list[int] = []

        def has(g: int, k: int) -> bool:
            counts = self.count_by_size(g)
            return 0 <= k < len(counts) and counts[k] > 0

        def go(g: int, need: int | None) -> Iterator[tuple[int, ...]]:
            if g == EMPTY:
                return
            if g == BASE:
                if need is None or need == 0:
                    yield tuple(path)
                return
            if need is None or has(self._lo[g], need):
                yield from go(self._lo[g], need)
            nxt = None if need is None else need - 1
            if nxt is None or has(self._hi[g], nxt):
                path.append(self._var[g])
                yield from go(self._hi[g], nxt)
                path.pop()

        if size is None or has(f, size):
            yield from go(f, size)
