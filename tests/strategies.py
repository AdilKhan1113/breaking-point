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


def random_map(
    seed: int, max_studies: int = 12, max_claims: int = 6, with_groups: bool = True
) -> ArgumentMap:
    """A random valid map from a NumPy seed (deterministic, for seed-list tests).

    Same construction as :func:`argument_maps`: claims take earlier nodes as children, every
    orphan gets a later parent, trust values stay inside the shock calibration limit.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, max_studies + 1))
    m = int(rng.integers(0, max_claims + 1))
    studies = [f"S{i}" for i in range(n)]
    claims = [f"C{i}" for i in range(m)]
    gates = [*claims, "T"]
    children: dict[str, list[str]] = {}
    for i, g in enumerate(gates):
        pool = studies + (claims[:i] if g != "T" else claims)
        size = int(rng.integers(1, min(5, len(pool)) + 1))
        children[g] = [str(x) for x in rng.choice(pool, size=size, replace=False)]
    used = {c for kids in children.values() for c in kids}
    for node in studies + claims:
        if node not in used:
            later = gates[gates.index(node) + 1 :] if node in claims else gates
            children[str(rng.choice(later))].append(node)
    parents: dict[str, list[str]] = {}
    for g, kids in children.items():
        for c in kids:
            parents.setdefault(c, []).append(g)

    def gate_spec(g: str) -> dict:
        kind = str(rng.choice(["AND", "OR", "KOFN"]))
        spec: dict = {"id": g, "text": g, "gate": kind}
        if kind == "KOFN":
            spec["k"] = int(rng.integers(1, len(children[g]) + 1))
        return spec

    groups: dict[str, dict] = {}
    member: dict[str, list[str]] = {s: [] for s in studies}
    if with_groups:
        for j in range(int(rng.integers(1, 4))):
            groups[f"g{j}"] = {"shock": float(rng.uniform(0.0, 0.3))}
        for s in studies:
            k = int(rng.integers(0, 3))
            member[s] = sorted({str(x) for x in rng.choice(sorted(groups), size=k)}) if k else []

    def p_for(s: str) -> float:
        cap = math.prod(1.0 - groups[g]["shock"] for g in member[s])
        return float(rng.uniform(0.05, 0.95)) * cap

    data = {
        "version": 1,
        "title": f"random {seed}",
        "conclusion": gate_spec("T"),
        "claims": [{**gate_spec(c), "supports": parents.get(c, [])} for c in claims],
        "studies": [
            {"id": s, "text": s, "p": p_for(s), "groups": member[s], "supports": parents.get(s, [])}
            for s in studies
        ],
        "groups": groups,
    }
    return ArgumentMap.model_validate(data)


def realistic_map(seed: int, n_studies: int = 40) -> ArgumentMap:
    """An argument-shaped map for benchmarks: a few lines of evidence, each with sub-claims.

    Conclusion (OR or 2-of-n over 3–4 lines) → lines (AND or KOFN over 2–3 sub-claims) →
    sub-claims (mostly k-of-n over 3–6 studies). About 15% of studies support two sub-claims,
    and 5 correlation groups (labs, datasets, methods) each cover several studies.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    n_lines = int(rng.integers(3, 5))
    lines = [f"L{i}" for i in range(n_lines)]
    subs: list[tuple[str, str]] = []
    for line in lines:
        for j in range(int(rng.integers(2, 4))):
            subs.append((f"{line}.{j}", line))
    studies = [f"S{i}" for i in range(n_studies)]
    supports: dict[str, list[str]] = {s: [] for s in studies}
    for i, s in enumerate(studies):
        supports[s].append(subs[i % len(subs)][0])
        if rng.random() < 0.15:
            other = subs[int(rng.integers(len(subs)))][0]
            if other not in supports[s]:
                supports[s].append(other)
    kids: dict[str, int] = {}
    for s in studies:
        for t in supports[s]:
            kids[t] = kids.get(t, 0) + 1

    def gate(n: int, kofn_bias: float) -> dict:
        if n >= 3 and rng.random() < kofn_bias:
            return {"gate": "KOFN", "k": int(rng.integers(2, n))}
        return {"gate": str(rng.choice(["AND", "OR"]))}

    groups = {
        f"grp{j}": {"shock": float(rng.uniform(0.02, 0.08)), "text": "shared source"}
        for j in range(5)
    }
    member = {
        s: sorted({str(g) for g in rng.choice(sorted(groups), size=int(rng.integers(0, 3)))})
        for s in studies
    }
    data = {
        "version": 1,
        "title": f"benchmark {seed}",
        "conclusion": {"id": "C", "text": "conclusion", **gate(n_lines, 0.5)},
        "claims": [
            {
                "id": line,
                "text": line,
                "supports": ["C"],
                **gate(sum(1 for _, p in subs if p == line), 0.5),
            }
            for line in lines
        ]
        + [
            {"id": sid, "text": sid, "supports": [parent], **gate(kids.get(sid, 1), 0.7)}
            for sid, parent in subs
        ],
        "studies": [
            {
                "id": s,
                "text": s,
                "p": float(rng.uniform(0.5, 0.9))
                * math.prod(1 - groups[g]["shock"] for g in member[s]),
                "groups": member[s],
                "supports": supports[s],
            }
            for s in studies
        ],
        "groups": groups,
    }
    return ArgumentMap.model_validate(data)
