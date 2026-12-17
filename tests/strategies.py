"""Hypothesis strategies: random argument DAGs with mixed gates and shared nodes."""

from __future__ import annotations

import math

from hypothesis import strategies as st

from breakingpoint.model import ArgumentMap


@st.composite
def argument_maps(
    draw: st.DrawFn,
    max_studies: int = 14,
    max_claims: int = 6,
    min_studies: int = 1,
    with_groups: bool = False,
    p_min: float = 0.0,
    p_max: float = 1.0,
) -> ArgumentMap:
    """A random valid argument map.

    Claims only take children declared before them, so the graph is acyclic by construction.
    Children are drawn with replacement across gates, so studies and claims are often shared.
    Every node is then given at least one parent, so (almost) everything reaches the top.
    """
    n = draw(st.integers(min_studies, max_studies))
    m = draw(st.integers(0, max_claims))
    studies = [f"S{i}" for i in range(n)]
    claims = [f"C{i}" for i in range(m)]
    gates = [*claims, "T"]
    children: dict[str, list[str]] = {}
    for i, g in enumerate(gates):
        pool = studies + claims[:i] if g != "T" else studies + claims
        kids = draw(
            st.lists(st.sampled_from(pool), min_size=1, max_size=min(5, len(pool)), unique=True)
        )
        children[g] = kids
    # give every node a parent: attach orphans to a random later gate
    used = {c for kids in children.values() for c in kids}
    for node in studies + claims:
        if node in used:
            continue
        later = [
            g
            for g in gates
            if g == "T"
            or (node in claims and gates.index(g) > gates.index(node))
            or node in studies
        ]
        target = draw(st.sampled_from(later))
        children[target].append(node)
        used.add(node)

    def gate_spec(g: str) -> dict:
        kind = draw(st.sampled_from(["AND", "OR", "KOFN"]))
        spec: dict = {"id": g, "text": f"node {g}", "gate": kind}
        if kind == "KOFN":
            spec["k"] = draw(st.integers(1, len(children[g])))
        return spec

    parents: dict[str, list[str]] = {}
    for g, kids in children.items():
        for c in kids:
            parents.setdefault(c, []).append(g)

    groups: dict[str, dict] = {}
    study_groups: dict[str, list[str]] = {s: [] for s in studies}
    shocks: dict[str, float] = {}
    if with_groups:
        k = draw(st.integers(1, 3))
        for j in range(k):
            name = f"g{j}"
            shocks[name] = draw(st.floats(0.0, 0.4))
            groups[name] = {"shock": shocks[name], "text": f"group {j}"}
        for s in studies:
            study_groups[s] = draw(
                st.lists(st.sampled_from(sorted(groups)), max_size=2, unique=True)
            )

    def p_for(s: str) -> float:
        raw = draw(st.floats(p_min, p_max))
        if with_groups:
            cap = math.prod(1.0 - shocks[g] for g in study_groups[s])
            raw = raw * cap  # keep the calibration constraint satisfied
        return raw

    data = {
        "version": 1,
        "title": "random",
        "conclusion": gate_spec("T"),
        "claims": [{**gate_spec(c), "supports": parents.get(c, [])} for c in claims],
        "studies": [
            {
                "id": s,
                "text": f"study {s}",
                "p": p_for(s),
                "groups": study_groups[s],
                "supports": parents.get(s, []),
            }
            for s in studies
        ],
        "groups": groups,
    }
    return ArgumentMap.model_validate(data)
