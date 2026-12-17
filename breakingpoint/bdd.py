"""A reduced ordered binary decision diagram (ROBDD), written from scratch.

A BDD represents a Boolean function as a DAG. Each internal node tests one variable and has a
``lo`` child (variable = 0) and a ``hi`` child (variable = 1); the leaves are FALSE and TRUE.
Two rules keep it *reduced*, which makes the representation canonical for a fixed variable
order (equal functions get the same node id):

* no node has ``lo == hi`` (the test would be redundant), enforced in :meth:`BDD.mk`;
* no two nodes have the same ``(var, lo, hi)``, enforced by the *unique table* (hash-consing).

All operations are built on :meth:`BDD.ite` ("if-then-else"), memoised in a computed table, so
each distinct sub-problem is solved once. For two BDDs of sizes |f| and |g|, ``ite`` runs in
O(|f| · |g|) time in the worst case and is usually far smaller.

Node ids are plain integers: 0 is FALSE, 1 is TRUE. Variables are *levels* 0 … n−1; a lower
level is closer to the root. The caller maps its own variable names to levels, which is where
the variable ordering is chosen (see :mod:`breakingpoint.exact`).
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

FALSE = 0
TRUE = 1

#: Default limit on the number of internal nodes before giving up (spec §2.4).
DEFAULT_MAX_NODES = 200_000


class BDDSizeError(RuntimeError):
    """Raised when the unique table grows past ``max_nodes``."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(f"BDD exceeded the size limit of {limit:,} nodes")


class BDD:
    """A BDD manager: owns the unique table, the computed table and every node.

    Many functions (one per argument node, for example) live in the same manager, so shared
    sub-functions are stored once.
    """

    def __init__(self, num_vars: int, max_nodes: int | None = DEFAULT_MAX_NODES) -> None:
        if num_vars < 0:
            raise ValueError("num_vars must be non-negative")
        self.num_vars = num_vars
        self.max_nodes = max_nodes
        # Terminals sit at level num_vars, below every variable, so min() picks real variables.
        self._var: list[int] = [num_vars, num_vars]
        self._lo: list[int] = [FALSE, TRUE]
        self._hi: list[int] = [FALSE, TRUE]
        self._unique: dict[tuple[int, int, int], int] = {}
        self._ite_cache: dict[tuple[int, int, int], int] = {}
        self._dual_cache: dict[int, int] = {FALSE: TRUE, TRUE: FALSE}
        # Recursion depth of ite/restrict is bounded by about two frames per variable.
        needed = 4 * num_vars + 1_000
        if sys.getrecursionlimit() < needed:
            sys.setrecursionlimit(needed)

    # -- inspection -------------------------------------------------------------------------

    @property
    def node_count(self) -> int:
        """Internal nodes in the unique table (every function in this manager)."""
        return len(self._unique)

    def var_of(self, f: int) -> int:
        """Level tested by node ``f`` (``num_vars`` for a terminal)."""
        return self._var[f]

    def lo(self, f: int) -> int:
        """The child followed when ``f``'s variable is 0."""
        return self._lo[f]

    def hi(self, f: int) -> int:
        """The child followed when ``f``'s variable is 1."""
        return self._hi[f]

    @staticmethod
    def is_terminal(f: int) -> bool:
        """True for the FALSE and TRUE leaves."""
        return f <= TRUE

    def size(self, roots: int | Iterable[int]) -> int:
        """Number of internal nodes reachable from ``roots``. O(size)."""
        stack = [roots] if isinstance(roots, int) else list(roots)
        seen: set[int] = set()
        while stack:
            f = stack.pop()
            if f <= TRUE or f in seen:
                continue
            seen.add(f)
            stack.append(self._lo[f])
            stack.append(self._hi[f])
        return len(seen)

    def support(self, f: int) -> set[int]:
        """Levels that ``f`` actually depends on. O(|f|)."""
        out: set[int] = set()
        stack, seen = [f], set()
        while stack:
            g = stack.pop()
            if g <= TRUE or g in seen:
                continue
            seen.add(g)
            out.add(self._var[g])
            stack.extend((self._lo[g], self._hi[g]))
        return out

    # -- construction -----------------------------------------------------------------------

    def mk(self, level: int, lo: int, hi: int) -> int:
        """The unique node testing ``level`` with the given children (hash-consing). O(1)."""
        if lo == hi:
            return lo
        key = (level, lo, hi)
        node = self._unique.get(key)
        if node is not None:
            return node
        if self.max_nodes is not None and len(self._unique) >= self.max_nodes:
            raise BDDSizeError(self.max_nodes)
        node = len(self._var)
        self._var.append(level)
        self._lo.append(lo)
        self._hi.append(hi)
        self._unique[key] = node
        return node

    def var(self, level: int) -> int:
        """The function "variable ``level`` is 1"."""
        if not 0 <= level < self.num_vars:
            raise ValueError(f"level {level} out of range 0..{self.num_vars - 1}")
        return self.mk(level, FALSE, TRUE)

    def ite(self, f: int, g: int, h: int) -> int:
        """If ``f`` then ``g`` else ``h``: the universal BDD operation (memoised)."""
        if f == TRUE:
            return g
        if f == FALSE:
            return h
        if g == h:
            return g
        if g == TRUE and h == FALSE:
            return f
        key = (f, g, h)
        cached = self._ite_cache.get(key)
        if cached is not None:
            return cached
        var = self._var
        top = min(var[f], var[g], var[h])
        f0, f1 = (self._lo[f], self._hi[f]) if var[f] == top else (f, f)
        g0, g1 = (self._lo[g], self._hi[g]) if var[g] == top else (g, g)
        h0, h1 = (self._lo[h], self._hi[h]) if var[h] == top else (h, h)
        result = self.mk(top, self.ite(f0, g0, h0), self.ite(f1, g1, h1))
        self._ite_cache[key] = result
        return result

    def and_(self, f: int, g: int) -> int:
        """Conjunction ``f ∧ g``."""
        return self.ite(f, g, FALSE)

    def or_(self, f: int, g: int) -> int:
        """Disjunction ``f ∨ g``."""
        return self.ite(f, TRUE, g)

    def not_(self, f: int) -> int:
        """Negation ``¬f``."""
        return self.ite(f, FALSE, TRUE)

    def and_all(self, fs: Iterable[int]) -> int:
        """Conjunction of any number of functions (TRUE for none)."""
        result = TRUE
        for f in fs:
            result = self.and_(result, f)
            if result == FALSE:
                break
        return result

    def or_all(self, fs: Iterable[int]) -> int:
        """Disjunction of any number of functions (FALSE for none)."""
        result = FALSE
        for f in fs:
            result = self.or_(result, f)
            if result == TRUE:
                break
        return result

    def at_least(self, fs: Sequence[int], k: int) -> int:
        """Threshold function "at least ``k`` of ``fs`` are true".

        Uses the recurrence T(i, k) = ite(f_i, T(i+1, k−1), T(i+1, k)), memoised on (i, k), so
        it makes O(n · k) calls to :meth:`ite`. AND and OR are the cases k = n and k = 1.
        """
        n = len(fs)
        if k <= 0:
            return TRUE
        if k > n:
            return FALSE
        memo: dict[tuple[int, int], int] = {}

        def t(i: int, need: int) -> int:
            if need <= 0:
                return TRUE
            if need > n - i:
                return FALSE
            key = (i, need)
            got = memo.get(key)
            if got is None:
                got = self.ite(fs[i], t(i + 1, need - 1), t(i + 1, need))
                memo[key] = got
            return got

        return t(0, k)

    # -- transformations --------------------------------------------------------------------

    def restrict(self, f: int, assignment: Mapping[int, bool]) -> int:
        """Cofactor: ``f`` with some variables fixed. O(|f|) with a per-call memo."""
        if not assignment:
            return f
        memo: dict[int, int] = {}

        def go(g: int) -> int:
            if g <= TRUE:
                return g
            got = memo.get(g)
            if got is not None:
                return got
            level = self._var[g]
            if level in assignment:
                res = go(self._hi[g] if assignment[level] else self._lo[g])
            else:
                res = self.mk(level, go(self._lo[g]), go(self._hi[g]))
            memo[g] = res
            return res

        return go(f)

    def dual(self, f: int) -> int:
        """The dual function f^D(y) = ¬f(¬y).

        For a structure function φ over "study holds" variables, the dual over "study fails"
        variables is the *failure function*: it is 1 exactly when the set of failed studies
        brings the top down. Swapping each node's children and the two leaves computes it in
        O(|f|). Memoised across calls.
        """
        cache = self._dual_cache
        got = cache.get(f)
        if got is not None:
            return got
        res = self.mk(self._var[f], self.dual(self._hi[f]), self.dual(self._lo[f]))
        cache[f] = res
        return res

    # -- probability ------------------------------------------------------------------------

    def probability(
        self, f: int, p: Sequence[float], memo: dict[int, float] | None = None
    ) -> float:
        """P(f = 1) when variable ``level`` is 1 independently with probability ``p[level]``.

        Shannon expansion, P(node) = p_v · P(hi) + (1 − p_v) · P(lo), memoised per node.
        Pass the same ``memo`` dict to evaluate several functions with the same ``p``; the
        total cost is O(number of distinct nodes visited).
        """
        if memo is None:
            memo = {}
        return self._prob(f, p, memo)

    def _prob(self, f: int, p: Sequence[float], memo: dict[int, float]) -> float:
        if f <= TRUE:
            return float(f)
        got = memo.get(f)
        if got is not None:
            return got
        pv = p[self._var[f]]
        res = pv * self._prob(self._hi[f], p, memo) + (1.0 - pv) * self._prob(self._lo[f], p, memo)
        memo[f] = res
        return res

    def probability_batch(self, f: int, p: NDArray[np.float64]) -> NDArray[np.float64]:
        """P(f = 1) for many probability vectors at once.

        ``p`` has shape ``(num_vars, m)``; the result has shape ``(m,)``. Same recursion as
        :meth:`probability` with NumPy arrays in place of floats: O(|f| · m), with a single
        Python-level pass over the BDD. Used for two-level (Beta) uncertainty sampling and for
        mixtures over shock combinations.
        """
        return self.probability_batch_many([f], p)[f]

    def probability_batch_many(
        self, roots: Iterable[int], p: NDArray[np.float64]
    ) -> dict[int, NDArray[np.float64]]:
        """:meth:`probability_batch` for several roots in one pass, sharing common nodes."""
        roots = list(roots)
        m = p.shape[1]
        memo: dict[int, NDArray[np.float64]] = {
            FALSE: np.zeros(m, dtype=np.float64),
            TRUE: np.ones(m, dtype=np.float64),
        }
        for g in self._postorder(*roots):
            pv = p[self._var[g]]
            memo[g] = pv * memo[self._hi[g]] + (1.0 - pv) * memo[self._lo[g]]
        return {r: memo[r] for r in roots}

    def derivatives(self, f: int, p: Sequence[float]) -> tuple[float, dict[int, float]]:
        """P(f) and its partial derivative ∂P/∂p_v for every level v, in two passes. O(|f|).

        P(f) is multilinear in each p_v, so ∂P/∂p_v = P(f | v = 1) − P(f | v = 0): this is
        Birnbaum importance, and it gives both cofactors at once:
        P(f | v = 1) = P + (1 − p_v)·∂P/∂p_v and P(f | v = 0) = P − p_v·∂P/∂p_v.

        Pass 1 (bottom-up) computes P at every node. Pass 2 (top-down) computes the probability
        R(n) of reaching each node; then ∂P/∂p_v = Σ over nodes n testing v of
        R(n)·(P(hi(n)) − P(lo(n))). Paths that skip v don't depend on p_v and add nothing.
        """
        order = self._postorder(f)
        prob: dict[int, float] = {FALSE: 0.0, TRUE: 1.0}
        for g in order:
            pv = p[self._var[g]]
            prob[g] = pv * prob[self._hi[g]] + (1.0 - pv) * prob[self._lo[g]]
        reach: dict[int, float] = {f: 1.0}
        grad: dict[int, float] = {}
        for g in reversed(order):  # parents before children
            r = reach.get(g, 0.0)
            v = self._var[g]
            pv = p[v]
            lo, hi = self._lo[g], self._hi[g]
            grad[v] = grad.get(v, 0.0) + r * (prob[hi] - prob[lo])
            if lo > TRUE:
                reach[lo] = reach.get(lo, 0.0) + r * (1.0 - pv)
            if hi > TRUE:
                reach[hi] = reach.get(hi, 0.0) + r * pv
        return prob[f], grad

    def _postorder(self, *roots: int) -> list[int]:
        """Internal nodes reachable from ``roots``, children before parents (iterative DFS)."""
        out: list[int] = []
        seen: set[int] = set()
        stack: list[tuple[int, bool]] = [(r, False) for r in reversed(roots)]
        while stack:
            g, expanded = stack.pop()
            if g <= TRUE:
                continue
            if expanded:
                out.append(g)
                continue
            if g in seen:
                continue
            seen.add(g)
            stack.append((g, True))
            stack.append((self._hi[g], False))
            stack.append((self._lo[g], False))
        return out

    # -- export -----------------------------------------------------------------------------

    def to_dot(self, f: int, name: Callable[[int], str] = str) -> str:
        """Graphviz DOT text for ``f`` (dashed edges are ``lo``, solid are ``hi``)."""
        lines = ["digraph BDD {", '  node [shape=circle, fontname="Helvetica"];']
        lines.append('  0 [shape=box, label="0"];')
        lines.append('  1 [shape=box, label="1"];')
        for g in self._postorder(f):
            lines.append(f'  {g} [label="{name(self._var[g])}"];')
            lines.append(f"  {g} -> {self._lo[g]} [style=dashed];")
            lines.append(f"  {g} -> {self._hi[g]};")
        lines.append("}")
        return "\n".join(lines) + "\n"
