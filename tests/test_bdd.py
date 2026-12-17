from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from breakingpoint.bdd import BDD, FALSE, TRUE, BDDSizeError


def truth_table(b: BDD, f: int, n: int) -> list[bool]:
    out = []
    for bits in itertools.product([False, True], repeat=n):
        g = b.restrict(f, dict(enumerate(bits)))
        assert g in (FALSE, TRUE)
        out.append(g == TRUE)
    return out


def test_terminals_and_vars():
    b = BDD(3)
    x = b.var(0)
    assert b.var(0) == x  # hash-consing: same node
    assert b.is_terminal(FALSE) and b.is_terminal(TRUE) and not b.is_terminal(x)
    assert b.lo(x) == FALSE and b.hi(x) == TRUE and b.var_of(x) == 0
    assert b.var_of(TRUE) == 3
    with pytest.raises(ValueError, match="out of range"):
        b.var(3)
    with pytest.raises(ValueError, match="non-negative"):
        BDD(-1)


def test_reduction_rules():
    b = BDD(2)
    assert b.mk(0, TRUE, TRUE) == TRUE  # redundant test removed
    x, y = b.var(0), b.var(1)
    f = b.and_(x, y)
    g = b.and_(y, x)
    assert f == g  # canonical: equal functions share a node
    assert b.or_(x, b.not_(x)) == TRUE
    assert b.and_(x, b.not_(x)) == FALSE
    assert b.not_(b.not_(f)) == f


def test_basic_operations_truth_tables():
    b = BDD(3)
    x, y, z = (b.var(i) for i in range(3))
    f = b.or_(b.and_(x, y), z)
    expected = [(a and c) or d for a, c, d in itertools.product([False, True], repeat=3)]
    assert truth_table(b, f, 3) == expected
    assert b.support(f) == {0, 1, 2}
    assert b.size(f) == 3
    assert b.and_all([]) == TRUE and b.or_all([]) == FALSE
    assert b.and_all([x, FALSE, y]) == FALSE and b.or_all([x, TRUE]) == TRUE


@given(st.integers(1, 6), st.data())
def test_at_least_matches_count(n, data):
    k = data.draw(st.integers(-1, n + 1))
    b = BDD(n)
    f = b.at_least([b.var(i) for i in range(n)], k)
    for bits in itertools.product([False, True], repeat=n):
        g = b.restrict(f, dict(enumerate(bits)))
        assert (g == TRUE) == (sum(bits) >= k)


def test_restrict_partial_and_empty():
    b = BDD(3)
    x, y, z = (b.var(i) for i in range(3))
    f = b.or_(b.and_(x, y), z)
    assert b.restrict(f, {}) == f
    assert b.restrict(f, {2: True}) == TRUE
    assert b.restrict(f, {0: True, 2: False}) == y


def test_dual_is_failure_function():
    b = BDD(3)
    x, y, z = (b.var(i) for i in range(3))
    phi = b.and_(x, b.or_(y, z))  # holds: x and (y or z)
    fail = b.dual(phi)  # over "fails" variables: x fails, or (y fails and z fails)
    expected = b.or_(x, b.and_(y, z))
    assert fail == expected
    assert b.dual(fail) == phi


def test_probability_and_batch():
    b = BDD(2)
    x, y = b.var(0), b.var(1)
    f = b.or_(x, y)
    assert b.probability(f, [0.5, 0.5]) == pytest.approx(0.75)
    assert b.probability(TRUE, [0.1, 0.2]) == 1.0
    memo: dict[int, float] = {}
    assert b.probability(x, [0.3, 0.9], memo) == pytest.approx(0.3)
    batch = b.probability_batch(f, np.array([[0.5, 0.0, 1.0], [0.5, 0.0, 0.0]]))
    assert batch == pytest.approx([0.75, 0.0, 1.0])


def test_size_limit():
    b = BDD(20, max_nodes=10)
    with pytest.raises(BDDSizeError, match="10 nodes") as exc:
        b.and_all(b.var(i) for i in range(20))
    assert exc.value.limit == 10


def test_node_count_and_dot():
    b = BDD(2)
    f = b.and_(b.var(0), b.var(1))
    assert b.node_count >= 2
    dot = b.to_dot(f, name=lambda lv: f"x{lv}")
    assert "digraph" in dot and "x0" in dot and "style=dashed" in dot
