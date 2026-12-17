from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from breakingpoint.zdd import BASE, EMPTY, ZDD

N = 6
families = st.sets(st.frozensets(st.integers(0, N - 1), max_size=N), max_size=12)


def build(z: ZDD, fam) -> int:
    f = EMPTY
    for s in fam:
        f = z.union(f, z.single(s))
    return f


def as_family(z: ZDD, f: int) -> set[frozenset[int]]:
    return {frozenset(s) for s in z.iter_sets(f)}


@given(families, families)
def test_union_and_without(a, b):
    z = ZDD(N)
    fa, fb = build(z, a), build(z, b)
    assert as_family(z, z.union(fa, fb)) == a | b
    expected = {s for s in a if not any(t <= s for t in b)}
    assert as_family(z, z.without(fa, fb)) == expected


@given(families, st.integers(0, N - 1))
def test_onset_offset_counts(a, v):
    z = ZDD(N)
    f = build(z, a)
    assert as_family(z, z.onset(f, v)) == {s - {v} for s in a if v in s}
    assert as_family(z, z.offset(f, v)) == {s for s in a if v not in s}
    assert z.count(f) == len(a)
    sizes = [0] * (max((len(s) for s in a), default=-1) + 1)
    for s in a:
        sizes[len(s)] += 1
    assert list(z.count_by_size(f)) == sizes
    assert z.min_size(f) == (min((len(s) for s in a), default=None))
    for k in range(N + 1):
        assert {frozenset(s) for s in z.iter_sets(f, k)} == {s for s in a if len(s) == k}
    assert z.contains_empty(f) == (frozenset() in a)


def test_leaves():
    z = ZDD(2)
    assert z.count(EMPTY) == 0 and z.count(BASE) == 1
    assert z.min_size(EMPTY) is None
    assert list(z.iter_sets(BASE)) == [()]
    assert z.without(BASE, z.single([0])) == BASE
    f = z.single([0, 1])
    assert z.var_of(f) == 0 and z.lo(f) == EMPTY and z.var_of(z.hi(f)) == 1
