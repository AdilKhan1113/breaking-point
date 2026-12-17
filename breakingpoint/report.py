"""Assemble one analysis result: the object the CLI prints and the API returns.

:func:`analyze` runs the whole pipeline for one argument map and one set of options:

1. compile and validate the map, apply the user's settings (:mod:`~breakingpoint.correlation`);
2. build both reliability models (independent and correlated) and their BDDs;
3. read every exact figure off the BDDs: P(holds) per node, cut sets, path sets, importance;
4. if a BDD is too large (mode ``auto``) or sampling is requested, use Monte Carlo instead;
5. phrase the headline numbers as plain sentences for the UI.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from breakingpoint import montecarlo
from breakingpoint.bdd import DEFAULT_MAX_NODES, TRUE, BDDSizeError
from breakingpoint.correlation import (
    MAX_MIXTURE_GROUPS,
    SHOCK_PREFIX,
    ReliabilityModel,
    Scenario,
    ShockMixture,
    build_scenario,
    correlated_model,
    independent_model,
    max_correlation_scale,
    max_shock,
    max_trust,
)
from breakingpoint.cutsets import (
    DEFAULT_CAP,
    RankedSets,
    SetWeights,
    bdd_cut_sets,
    bdd_path_sets,
    minimize,
    mocus,
    rank_sets,
    rank_sets_enumerated,
)
from breakingpoint.exact import Conditioned, compile_model
from breakingpoint.importance import StudyImportance, importance
from breakingpoint.model import ArgumentGraph, ArgumentMap, compile_graph
from breakingpoint.structure import phi
from breakingpoint.uncertainty import draw_trust, uncertainty

Mode = Literal["exact", "montecarlo", "auto"]


class AnalysisOptions(BaseModel):
    """Settings for one analysis run (the ``options`` object of ``POST /analyze``)."""

    model_config = ConfigDict(extra="forbid")

    mode: Mode = "auto"
    samples: int = Field(default=100_000, ge=1_000, le=2_000_000)
    seed: int = Field(default=20_240_601, ge=0)
    correlation_scale: float = Field(default=1.0, ge=0.0, le=100.0)
    failed_studies: list[str] = Field(default_factory=list)
    overrides: dict[str, float] = Field(default_factory=dict, description="Study id → trust p.")
    shock_overrides: dict[str, float] = Field(default_factory=dict, description="Group → shock s.")
    cut_set_cap: int = Field(default=DEFAULT_CAP, ge=1, le=5_000)
    max_bdd_nodes: int = Field(default=DEFAULT_MAX_NODES, ge=100, le=5_000_000)
    ordering: Literal["dfs", "bfs", "declared"] = "dfs"
    uncertainty: bool = Field(
        default=False, description="Run two-level sampling over the studies' Beta priors."
    )
    uncertainty_draws: int = Field(default=2_000, ge=100, le=20_000)


class UncertaintyOut(BaseModel):
    """Distribution of P(conclusion holds) over draws of the Beta-distributed trust scores."""

    draws: int
    seed: int
    mean: float
    p05: float
    p50: float
    p95: float
    histogram_edges: list[float]
    histogram_counts: list[int]
    uncertain_studies: list[str]
    truncated_priors: dict[str, float]


class SetMember(BaseModel):
    """One member of a cut or path set: a study, or a shared-flaw shock."""

    id: str
    kind: Literal["study", "shock"]
    label: str


class RankedSet(BaseModel):
    """A minimal cut or path set with its probability."""

    members: list[SetMember]
    size: int
    probability: float


class Interval(BaseModel):
    """A Monte Carlo estimate with its 95% Wilson score interval."""

    estimate: float
    low: float
    high: float
    samples: int
    accepted_samples: int
    seed: int
    confidence: float = 0.95


class ImportanceRow(BaseModel):
    """Every importance measure for one study; ``undefined`` explains each null."""

    study: str
    text: str
    p: float | None
    p_if_holds: float | None
    p_if_fails: float | None
    birnbaum: float | None
    criticality: float | None
    fussell_vesely: float | None
    raw: float | None
    rrw: float | None
    replication_value: float | None
    rank: int | None
    undefined: dict[str, str]


class ReplicateNext(BaseModel):
    """A study worth replicating, with a one-line reason."""

    study: str
    text: str
    replication_value: float
    reason: str


class NodeProbability(BaseModel):
    """P(node holds) under each model, given the observed failures."""

    independent: float
    correlated: float


class GraphNodeOut(BaseModel):
    """The compiled structure, so the UI can draw the graph without re-deriving it."""

    id: str
    kind: Literal["study", "claim", "conclusion"]
    text: str
    gate: str | None
    gate_label: str
    threshold: int
    children: list[str]
    parents: list[str]
    relevant: bool
    groups: list[str]


class ShockOut(BaseModel):
    """A correlation group: its effective shock and posterior given the observed failures."""

    group: str
    text: str
    shock: float
    posterior: float
    studies: list[str]
    active: bool


class Limits(BaseModel):
    """The largest values the sliders may take without breaking the shock calibration."""

    max_trust: dict[str, float]
    max_shock: dict[str, float]
    max_correlation_scale: float


class AnalysisResult(BaseModel):
    """Everything the UI shows, in one object. Never contains ``inf`` or ``NaN``."""

    title: str
    conclusion: str
    method_used: Literal["exact", "montecarlo"]
    p_holds_independent: float
    p_holds_correlated: float
    p_fails_independent: float
    p_fails_correlated: float
    gap_points: float
    gap_sentence: str
    bdd_nodes: dict[str, int] | None
    mc_interval: dict[str, Interval] | None
    breaking_point_number: int | None
    breaking_point_number_correlated: int | None
    breaking_point_sentence: str
    min_cut_sets: list[RankedSet]
    min_cut_sets_correlated: list[RankedSet]
    total_cut_sets: int
    total_cut_sets_correlated: int
    min_path_sets: list[RankedSet]
    total_path_sets: int
    truncated: bool
    truncation: dict[str, bool]
    importance: list[ImportanceRow]
    importance_model: Literal["independent", "correlated"]
    replicate_next: list[ReplicateNext]
    node_probabilities: dict[str, NodeProbability]
    nodes: list[GraphNodeOut]
    shocks: list[ShockOut]
    limits: Limits
    failed_studies: list[str]
    collapsed: bool
    warnings: list[str]
    elapsed_ms: float
    uncertainty: dict[str, UncertaintyOut] | None = None


class AnalysisError(ValueError):
    """The analysis can't run with these options (for example, exact mode on a huge BDD)."""


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _member(graph: ArgumentGraph, event_id: str) -> SetMember:
    # model_construct skips re-validating values the engine produced itself (a hot path:
    # up to three lists of 500 sets)
    if event_id.startswith(SHOCK_PREFIX):
        group = event_id.removeprefix(SHOCK_PREFIX)
        return SetMember.model_construct(id=group, kind="shock", label=f"shared flaw in {group}")
    return SetMember.model_construct(id=event_id, kind="study", label=graph.nodes[event_id].text)


def _ranked(graph: ArgumentGraph, ranked: RankedSets) -> list[RankedSet]:
    members_of: dict[str, SetMember] = {}
    out = []
    for members, prob in ranked.sets:
        ordered = sorted(members, key=lambda e: (e.startswith(SHOCK_PREFIX), _natural(e)))
        for e in ordered:
            if e not in members_of:
                members_of[e] = _member(graph, e)
        out.append(
            RankedSet.model_construct(
                members=[members_of[e] for e in ordered],
                size=len(members),
                probability=_finite(prob),
            )
        )
    return out


def _natural(s: str) -> tuple[str, int, str]:
    head = s.rstrip("0123456789")
    tail = s[len(head) :]
    return (head, int(tail) if tail else -1, s)


def _finite(x: float) -> float:
    if math.isnan(x) or math.isinf(x):  # pragma: no cover - defensive
        raise AnalysisError("internal error: non-finite probability")
    return min(1.0, max(0.0, x))


def _studies(n: int) -> str:
    return "1 study" if n == 1 else f"{n} studies"


def gap_sentence(p_ind: float, p_corr: float, any_active: bool) -> str:
    """Plain-English statement of the independent-versus-correlated gap."""
    if not any_active:
        return "No shared flaws are switched on, so the independent and correlated figures agree."
    gap = 100 * (p_ind - p_corr)
    if abs(gap) < 0.5:
        return "Shared flaws barely matter here: the two figures are within half a point."
    points = round(abs(gap))
    unit = "point" if points == 1 else "points"
    if gap > 0:
        return f"Treating these studies as independent overstates confidence by {points} {unit}."
    return f"Treating these studies as independent understates confidence by {points} {unit}."


def breaking_point_sentence(
    n_ind: int | None,
    n_corr: int | None,
    corr_top: list[RankedSet],
    any_failed: bool,
    searched_up_to: int | None = None,
) -> str:
    """Plain-English statement of the breaking point.

    ``searched_up_to`` is set when cut sets were only searched up to that size (Monte Carlo
    fallback); finding none then means "more than that", not "none at all".
    """
    if n_ind == 0:
        return "The conclusion has already collapsed: the studies marked as failed bring it down."
    if n_ind is None and searched_up_to is not None:
        return (
            f"No set of {searched_up_to} or fewer studies brings this conclusion down; "
            "the exact breaking point is larger (the map was too big to count it exactly)."
        )
    if n_ind is None:
        return "No combination of study failures can bring this conclusion down."
    more = " more" if any_failed else ""
    count = _studies(n_ind).replace(" ", f"{more} ", 1)
    verb = "fails" if n_ind == 1 else "fail"
    base = f"This conclusion collapses if {count} {verb}"
    shock_sets = [c for c in corr_top if any(m.kind == "shock" for m in c.members)]
    if n_corr is not None and n_corr < n_ind and shock_sets:
        smallest = min(shock_sets, key=lambda c: (c.size, -c.probability))
        if smallest.size == 1:
            return f"{base}, or if one shared flaw hits {smallest.members[0].id}."
        return (
            f"{base}, or if just {smallest.size} events happen together, including a shared flaw."
        )
    return base + "."


def _replication_reason(
    graph: ArgumentGraph, row: StudyImportance, smallest_cuts: list[RankedSet]
) -> str:
    node = graph.nodes[row.study]
    parts = []
    if row.p_if_holds is not None and row.p_if_fails is not None:
        parts.append(
            f"confidence would move to {_pct(row.p_if_holds)} if it holds "
            f"or {_pct(row.p_if_fails)} if it fails"
        )
    relevant_parents = [p for p in node.parents if p in graph.relevant]
    in_smallest = sum(1 for c in smallest_cuts if any(m.id == row.study for m in c.members))
    if len(relevant_parents) > 1:
        parts.append(f"it supports {len(relevant_parents)} claims at once")
    elif in_smallest:
        parts.append(f"it is in {in_smallest} of the smallest ways the argument breaks")
    groups = graph.study_groups(row.study)
    if groups and len(parts) < 2:
        parts.append(f"it shares {groups[0]} with other studies")
    sentence = "; ".join(parts) if parts else "it has the largest expected effect on confidence"
    return sentence[0].upper() + sentence[1:] + "."


def _joint_failure_probability(cond: Conditioned, members: Iterable[str]) -> float:
    """P(every member fails | E): a study member fails for any reason; a shock happens.

    Without active shocks the members are independent (also given the evidence, which only
    involves other studies), so the probability is a plain product; otherwise it is read off a
    small BDD conjunction.
    """
    cm = cond.cm
    if not cm.model.shock_groups():
        return _independent_product(cm.model, members, hold=False)
    bdd = cm.bdd
    f = TRUE
    for e in members:
        holds = cm.study_holds[e] if e in cm.study_holds else bdd.var(cm.level[e])
        f = bdd.and_(f, bdd.not_(holds))
    return cond.prob(f)


def _cut_scores(cond: Conditioned) -> SetWeights | None:
    """Scorer for correlated cut sets: P(all members fail | E) through the shock mixture.

    Returns ``None`` when there are too many active groups for the mixture.
    """
    if len(cond.cm.model.shock_groups()) > MAX_MIXTURE_GROUPS:
        return None
    mixture = ShockMixture(cond.cm.graph, cond.cm.model)
    weights = np.array(mixture.weights, copy=True)
    for f in cond.failed:
        weights = weights * mixture.fail[f]
    weights = weights / weights.sum()
    return SetWeights(weights, {**mixture.fail, **mixture.shock})


def _independent_product(model: ReliabilityModel, members: Iterable[str], hold: bool) -> float:
    out = 1.0
    for e in members:
        out *= model.events[e].p_hold if hold else model.events[e].p_fail
    return out


# ---------------------------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------------------------


def analyze(
    argument: ArgumentMap | ArgumentGraph, options: AnalysisOptions | None = None
) -> AnalysisResult:
    """Run the full analysis. Raises ``ArgumentMapError``, ``ScenarioError`` or ``AnalysisError``.

    Exact mode costs a few BDD constructions and O(studies) cofactors; see the module docs of
    :mod:`~breakingpoint.exact`, :mod:`~breakingpoint.cutsets` and :mod:`~breakingpoint.importance`.
    """
    started = time.perf_counter()
    options = options or AnalysisOptions()
    graph = argument if isinstance(argument, ArgumentGraph) else compile_graph(argument)
    scenario = build_scenario(
        graph,
        overrides=options.overrides,
        shock_overrides=options.shock_overrides,
        correlation_scale=options.correlation_scale,
        failed=options.failed_studies,
    )
    warnings = [str(w) for w in graph.warnings] + list(scenario.warnings)
    ind_model = independent_model(graph, scenario)
    corr_model = correlated_model(graph, scenario)

    result: AnalysisResult | None = None
    if options.mode in ("exact", "auto"):
        try:
            result = _analyze_exact(graph, scenario, ind_model, corr_model, options, warnings)
        except BDDSizeError as exc:
            if options.mode == "exact":
                raise AnalysisError(
                    f"{exc}; the exact method is too expensive for this map. "
                    "Use mode 'auto' or 'montecarlo'."
                ) from exc
            warnings.append(
                f"The exact BDD grew past {exc.limit:,} nodes, so these figures are Monte Carlo "
                f"estimates from {options.samples:,} samples."
            )
    if result is None:
        result = _analyze_montecarlo(graph, scenario, ind_model, corr_model, options, warnings)
        if options.uncertainty:
            result.warnings.append(
                "Uncertainty sampling needs the exact engine and was skipped for this map."
            )
    result.elapsed_ms = round(1000 * (time.perf_counter() - started), 2)
    return result


def _common(
    graph: ArgumentGraph,
    scenario: Scenario,
    corr_model: ReliabilityModel,
) -> tuple[list[GraphNodeOut], Limits, bool]:
    nodes = [
        GraphNodeOut(
            id=n.id,
            kind=n.kind,
            text=n.text,
            gate=n.gate.value if n.gate else None,
            gate_label=n.gate_label(),
            threshold=n.threshold,
            children=list(n.children),
            parents=list(n.parents),
            relevant=n.id in graph.relevant,
            groups=list(graph.study_groups(n.id)) if n.kind == "study" else [],
        )
        for n in (graph.nodes[i] for i in graph.topo_order)
    ]
    base_shocks = {g: spec.shock for g, spec in graph.source.groups.items()}
    limits = Limits(
        max_trust={s: max_trust(graph, scenario.shocks, s) for s in graph.studies},
        max_shock={
            g: max_shock(graph, scenario.p, scenario.shocks, g) for g in graph.source.groups
        },
        max_correlation_scale=max_correlation_scale(graph, scenario.p, base_shocks),
    )
    return nodes, limits, bool(corr_model.shock_groups())


def _importance_rows(graph: ArgumentGraph, rows: list[StudyImportance]) -> list[ImportanceRow]:
    return [
        ImportanceRow(text=graph.nodes[r.study].text, undefined=dict(r.undefined), **_measures(r))
        for r in rows
    ]


def _measures(r: StudyImportance) -> dict[str, float | int | str | None]:
    return {
        "study": r.study,
        "p": r.p,
        "p_if_holds": r.p_if_holds,
        "p_if_fails": r.p_if_fails,
        "birnbaum": r.birnbaum,
        "criticality": r.criticality,
        "fussell_vesely": r.fussell_vesely,
        "raw": r.raw,
        "rrw": r.rrw,
        "replication_value": r.replication_value,
        "rank": r.rank,
    }


def _replicate_next(
    graph: ArgumentGraph, rows: list[StudyImportance], smallest_cuts: list[RankedSet]
) -> list[ReplicateNext]:
    ranked = sorted((r for r in rows if r.rank is not None), key=lambda r: r.rank or 0)
    out = []
    for r in ranked:
        if r.replication_value is None or r.replication_value <= 1e-9:
            continue
        out.append(
            ReplicateNext(
                study=r.study,
                text=graph.nodes[r.study].text,
                replication_value=r.replication_value,
                reason=_replication_reason(graph, r, smallest_cuts),
            )
        )
        if len(out) == 3:
            break
    return out


def _shocks_out(
    graph: ArgumentGraph, scenario: Scenario, posterior: Mapping[str, float]
) -> list[ShockOut]:
    out = []
    for g, spec in graph.source.groups.items():
        members = [s for s in graph.studies if g in graph.study_groups(s)]
        s = scenario.shocks[g]
        out.append(
            ShockOut(
                group=g,
                text=spec.text,
                shock=s,
                posterior=posterior.get(g, s),
                studies=members,
                active=s > 0.0,
            )
        )
    return out


def _analyze_exact(
    graph: ArgumentGraph,
    scenario: Scenario,
    ind_model: ReliabilityModel,
    corr_model: ReliabilityModel,
    options: AnalysisOptions,
    warnings: list[str],
) -> AnalysisResult:
    cm_ind = compile_model(graph, ind_model, options.ordering, options.max_bdd_nodes)
    cm_corr = compile_model(graph, corr_model, options.ordering, options.max_bdd_nodes)
    failed = scenario.failed
    cond_ind = Conditioned(cm_ind, failed)
    cond_corr = Conditioned(cm_corr, failed)
    p_ind, p_corr = cond_ind.p_holds(), cond_corr.p_holds()

    node_probs = {
        n: NodeProbability(
            independent=_finite(cond_ind.node_probability(n)),
            correlated=_finite(cond_corr.node_probability(n)),
        )
        for n in graph.topo_order
    }
    posterior = {
        g: _finite(1.0 - cond_corr.event_probability(SHOCK_PREFIX + g))
        for g in corr_model.shock_groups()
    }

    cap = options.cut_set_cap
    cut_ind_family = bdd_cut_sets(cm_ind, failed)
    fail_p = {e.id: e.p_fail for e in ind_model.events.values()}
    hold_p = {e.id: e.p_hold for e in ind_model.events.values()}
    cut_ind_family_ranked = rank_sets(cut_ind_family, SetWeights.independent(fail_p), cap)
    cut_ind = _ranked(graph, cut_ind_family_ranked)
    if corr_model.shock_groups():
        cut_corr_family = bdd_cut_sets(cm_corr, failed)
        scores = _cut_scores(cond_corr)
        if scores is not None:
            cut_corr_ranked = rank_sets(cut_corr_family, scores, cap)
        else:
            cut_corr_ranked = rank_sets_enumerated(
                cut_corr_family, lambda c: _joint_failure_probability(cond_corr, c), cap
            )
        cut_corr = _ranked(graph, cut_corr_ranked)
    else:  # no active shocks: the correlated model is the independent one
        cut_corr_ranked, cut_corr = cut_ind_family_ranked, cut_ind
    path_family = bdd_path_sets(cm_ind, failed)
    path_ranked = rank_sets(path_family, SetWeights.independent(hold_p), cap)

    rows = importance(cond_corr, cut_ind_family, study_space=cm_ind)
    spread: dict[str, UncertaintyOut] | None = None
    if options.uncertainty:
        spread = {}
        trust = draw_trust(graph, scenario, options.uncertainty_draws, options.seed)
        for name, cond in (("independent", cond_ind), ("correlated", cond_corr)):
            summary = uncertainty(cond, trust)
            if summary is not None:
                spread[name] = UncertaintyOut(**asdict(summary))
        if not spread:
            spread = None
            warnings.append("No study has a Beta prior, so there is no uncertainty to sample.")
        for study, share in trust.outside.items():
            limit = max_trust(graph, scenario.shocks, study)
            warnings.append(
                f"{study}'s prior puts {100 * share:.0f}% of its weight above {100 * limit:.0f}%, "
                "the most its shared-flaw shocks allow, so its draws were restricted to that range."
            )
    nodes, limits, any_active = _common(graph, scenario, corr_model)
    n_ind = cut_ind_family_ranked.min_size
    n_corr = cut_corr_ranked.min_size
    smallest = [c for c in cut_ind if n_ind is not None and c.size == n_ind]
    truncation = {
        "cut_sets": cut_ind_family_ranked.truncated,
        "cut_sets_correlated": cut_corr_ranked.truncated,
        "path_sets": path_ranked.truncated,
    }
    return AnalysisResult(
        title=graph.source.title,
        conclusion=graph.conclusion,
        method_used="exact",
        p_holds_independent=_finite(p_ind),
        p_holds_correlated=_finite(p_corr),
        p_fails_independent=_finite(1.0 - p_ind),
        p_fails_correlated=_finite(1.0 - p_corr),
        gap_points=round(100 * (p_ind - p_corr), 6),
        gap_sentence=gap_sentence(p_ind, p_corr, any_active),
        bdd_nodes={"independent": cm_ind.conclusion_size, "correlated": cm_corr.conclusion_size},
        mc_interval=None,
        breaking_point_number=n_ind,
        breaking_point_number_correlated=n_corr,
        breaking_point_sentence=breaking_point_sentence(n_ind, n_corr, cut_corr, bool(failed)),
        min_cut_sets=cut_ind,
        min_cut_sets_correlated=cut_corr,
        total_cut_sets=cut_ind_family_ranked.total,
        total_cut_sets_correlated=cut_corr_ranked.total,
        min_path_sets=_ranked(graph, path_ranked),
        total_path_sets=path_ranked.total,
        truncated=any(truncation.values()),
        truncation=truncation,
        importance=_importance_rows(graph, rows),
        importance_model="correlated",
        replicate_next=_replicate_next(graph, rows, smallest),
        node_probabilities=node_probs,
        nodes=nodes,
        shocks=_shocks_out(graph, scenario, posterior),
        limits=limits,
        failed_studies=sorted(failed),
        collapsed=p_corr <= 0.0 and n_ind == 0,
        warnings=warnings,
        elapsed_ms=0.0,
        uncertainty=spread,
    )


def _analyze_montecarlo(
    graph: ArgumentGraph,
    scenario: Scenario,
    ind_model: ReliabilityModel,
    corr_model: ReliabilityModel,
    options: AnalysisOptions,
    warnings: list[str],
) -> AnalysisResult:
    failed = scenario.failed
    est_ind = montecarlo.estimate(graph, ind_model, options.samples, options.seed, failed)
    est_corr = montecarlo.estimate(graph, corr_model, options.samples, options.seed + 1, failed)
    for est, label in ((est_ind, "independent"), (est_corr, "correlated")):
        if est.accepted < 1_000:
            warnings.append(
                f"Only {est.accepted:,} of {est.samples:,} {label} samples matched the observed "
                "failures, so that estimate is rough."
            )

    max_order = 4
    # if φ holds even with every study failed, there is no cut set of any size
    never_fails = phi(graph, dict.fromkeys(graph.studies, False))
    cut_ind_m = mocus(graph, ind_model, "cut", failed, max_order=max_order, max_sets=200_000)
    cut_corr_m = mocus(graph, corr_model, "cut", failed, max_order=max_order, max_sets=200_000)
    path_m = mocus(graph, ind_model, "path", failed, max_order=8, max_sets=200_000)
    warnings.append(
        f"Cut sets were found by MOCUS up to {max_order} events each, so larger cut sets are not "
        "listed and the totals count only what was found."
    )

    def listed(sets: frozenset[frozenset[str]], prob: montecarlo.SetProbability) -> RankedSets:
        ordered = sorted(sets, key=lambda c: (len(c), -prob(c), sorted(c)))
        top = ordered[: options.cut_set_cap]
        sizes = [len(c) for c in sets]
        return RankedSets(
            tuple((c, prob(c)) for c in top),
            len(sets),
            min(sizes) if sizes else None,
            len(sets) > len(top),
        )

    cut_ind_r = listed(cut_ind_m.sets, lambda c: _independent_product(ind_model, c, False))
    cut_corr_r = listed(cut_corr_m.sets, est_corr.joint_failure)
    path_r = listed(path_m.sets, lambda c: _independent_product(ind_model, c, True))
    cut_ind = _ranked(graph, cut_ind_r)
    cut_corr = _ranked(graph, cut_corr_r)

    study_cuts = minimize(cut_ind_m.sets)
    rows = montecarlo.importance(est_corr, graph, study_cuts)
    nodes, limits, any_active = _common(graph, scenario, corr_model)
    n_ind, n_corr = cut_ind_r.min_size, cut_corr_r.min_size
    smallest = [c for c in cut_ind if n_ind is not None and c.size == n_ind]
    truncation = {
        "cut_sets": True if not cut_ind_m.complete else cut_ind_r.truncated,
        "cut_sets_correlated": True if not cut_corr_m.complete else cut_corr_r.truncated,
        "path_sets": True if not path_m.complete else path_r.truncated,
    }
    p_ind, p_corr = est_ind.p_holds, est_corr.p_holds
    return AnalysisResult(
        title=graph.source.title,
        conclusion=graph.conclusion,
        method_used="montecarlo",
        p_holds_independent=_finite(p_ind),
        p_holds_correlated=_finite(p_corr),
        p_fails_independent=_finite(1.0 - p_ind),
        p_fails_correlated=_finite(1.0 - p_corr),
        gap_points=round(100 * (p_ind - p_corr), 6),
        gap_sentence=gap_sentence(p_ind, p_corr, any_active),
        bdd_nodes=None,
        mc_interval={
            "independent": Interval(**asdict(est_ind.interval())),
            "correlated": Interval(**asdict(est_corr.interval())),
        },
        breaking_point_number=n_ind,
        breaking_point_number_correlated=n_corr,
        breaking_point_sentence=breaking_point_sentence(
            n_ind, n_corr, cut_corr, bool(failed), searched_up_to=None if never_fails else max_order
        ),
        min_cut_sets=cut_ind,
        min_cut_sets_correlated=cut_corr,
        total_cut_sets=cut_ind_r.total,
        total_cut_sets_correlated=cut_corr_r.total,
        min_path_sets=_ranked(graph, path_r),
        total_path_sets=path_r.total,
        truncated=any(truncation.values()),
        truncation=truncation,
        importance=_importance_rows(graph, rows),
        importance_model="correlated",
        replicate_next=_replicate_next(graph, rows, smallest),
        node_probabilities={
            n: NodeProbability(independent=est_ind.node_p(n), correlated=est_corr.node_p(n))
            for n in graph.topo_order
        },
        nodes=nodes,
        shocks=_shocks_out(graph, scenario, est_corr.shock_posteriors()),
        limits=limits,
        failed_studies=sorted(failed),
        collapsed=p_corr <= 0.0 and n_ind == 0,
        warnings=warnings,
        elapsed_ms=0.0,
    )
