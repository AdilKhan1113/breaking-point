"""Basic events: the independent model and the common-cause shock model (spec §2.9).

Every probability in Breaking Point is computed over a set of *independent basic events*. This
module decides what those events are.

**Independent model.** One basic event per study; it holds with probability ``p_i``.

**Correlated (common-cause shock) model.** Each correlation group ``g`` gets one extra basic
event, "no shock in g", which holds with probability ``1 − s_g``. Study i holds when its *own*
event holds and none of its groups is shocked::

    study_i  =  own_i  ∧  noshock_g1  ∧  noshock_g2  ∧ …

The own reliability ``r_i`` is calibrated so the study's overall reliability is unchanged::

    r_i · ∏_{g ∋ i} (1 − s_g) = p_i     ⇒     r_i = p_i / ∏_{g ∋ i} (1 − s_g)

which is only possible when ``∏(1 − s_g) ≥ p_i``. The model stays *monotone* (no NOT), so the
BDD, cut-set and importance algorithms apply unchanged; the shocks simply appear as extra
variables, and as members of cut sets ("one flaw in dataset X brings the conclusion down").
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from breakingpoint.model import ArgumentGraph

#: Prefix of shock event ids. '/' can't appear in node ids, so these never collide with studies.
SHOCK_PREFIX = "shock/"

ModelName = Literal["independent", "correlated"]


def shock_event_id(group: str) -> str:
    """Event id of the "no shock in ``group``" basic event."""
    return SHOCK_PREFIX + group


class ScenarioError(ValueError):
    """Invalid analysis settings (unknown ids, out-of-range values, impossible calibration)."""

    def __init__(self, messages: Iterable[str]) -> None:
        self.messages = tuple(messages)
        super().__init__("; ".join(self.messages))


@dataclass(frozen=True)
class Scenario:
    """Effective parameters for one analysis run.

    ``p`` is every study's trust after overrides; ``shocks`` is every group's shock after
    overrides and the global correlation scale; ``failed`` holds the studies observed to fail.
    """

    p: Mapping[str, float]
    shocks: Mapping[str, float]
    failed: frozenset[str]
    warnings: tuple[str, ...] = ()


def max_trust(graph: ArgumentGraph, shocks: Mapping[str, float], study: str) -> float:
    """Largest trust value study ``study`` can have under the given shocks: ∏(1 − s_g)."""
    return math.prod(1.0 - shocks.get(g, 0.0) for g in graph.study_groups(study))


def max_shock(
    graph: ArgumentGraph, p: Mapping[str, float], shocks: Mapping[str, float], group: str
) -> float:
    """Largest shock group ``group`` can have, other groups fixed.

    For every study i in the group: s_g ≤ 1 − p_i / ∏_{h ∋ i, h ≠ g}(1 − s_h). O(studies).
    """
    limit = 1.0
    for s in graph.studies:
        groups = graph.study_groups(s)
        if group not in groups:
            continue
        rest = math.prod(1.0 - shocks.get(h, 0.0) for h in groups if h != group)
        cap = 0.0 if rest <= 0.0 else 1.0 - p[s] / rest
        limit = min(limit, max(cap, 0.0))
    return limit


def max_correlation_scale(
    graph: ArgumentGraph, p: Mapping[str, float], base_shocks: Mapping[str, float], hi: float = 10.0
) -> float:
    """Largest global scale c such that every study satisfies ∏(1 − c·s_g) ≥ p_i and c·s_g ≤ 1.

    The left side decreases in c, so bisection finds the limit to 1e-9. Returns ``hi`` when the
    constraint never binds below it. O(studies · 60).
    """

    def ok(c: float) -> bool:
        if any(c * s > 1.0 for s in base_shocks.values()):
            return False
        for st in graph.studies:
            prod = math.prod(1.0 - c * base_shocks.get(g, 0.0) for g in graph.study_groups(st))
            if prod < p[st] - 1e-12:
                return False
        return True

    if ok(hi):
        return hi
    lo = 0.0
    if not ok(lo):
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def build_scenario(
    graph: ArgumentGraph,
    overrides: Mapping[str, float] | None = None,
    shock_overrides: Mapping[str, float] | None = None,
    correlation_scale: float = 1.0,
    failed: Iterable[str] = (),
) -> Scenario:
    """Apply user settings to the map's values and check they are usable.

    Raises :class:`ScenarioError` listing every problem: unknown ids, values outside [0, 1], a
    scaled shock above 1, or a study whose trust exceeds what its groups' shocks allow (the
    message names the study and the largest allowed values). O(studies · groups).
    """
    overrides = dict(overrides or {})
    shock_overrides = dict(shock_overrides or {})
    failed_set = frozenset(failed)
    errors: list[str] = []
    warnings: list[str] = []

    studies = set(graph.studies)
    groups = graph.source.groups
    for sid, val in overrides.items():
        if sid not in studies:
            errors.append(f"override for unknown study {sid!r}")
        elif not 0.0 <= val <= 1.0 or math.isnan(val):
            errors.append(f"override for {sid} must be between 0 and 1 (got {val})")
    for gid, val in shock_overrides.items():
        if gid not in groups:
            errors.append(f"shock override for unknown group {gid!r}")
        elif not 0.0 <= val <= 1.0 or math.isnan(val):
            errors.append(f"shock for {gid} must be between 0 and 1 (got {val})")
    for sid in failed_set:
        if sid not in studies:
            errors.append(f"cannot fail unknown study {sid!r}")
    if not correlation_scale >= 0.0 or math.isinf(correlation_scale):
        errors.append(f"correlation scale must be a finite number ≥ 0 (got {correlation_scale})")
    if errors:
        raise ScenarioError(errors)

    p = {s.id: overrides.get(s.id, s.p) for s in graph.source.studies}
    base = {g: shock_overrides.get(g, spec.shock) for g, spec in groups.items()}
    shocks = {g: correlation_scale * s for g, s in base.items()}

    for g, s in shocks.items():
        if s > 1.0:
            limit = 1.0 / base[g] if base[g] > 0 else math.inf
            errors.append(
                f"correlation scale {correlation_scale:g} pushes the {g} shock to {s:.3g}, "
                f"above 1; the largest scale for this group is {limit:.4g}"
            )
    if errors:
        raise ScenarioError(errors)

    for sid in graph.studies:
        if sid in failed_set and p[sid] >= 1.0:
            p[sid] = 0.0
            warnings.append(
                f"{sid} was marked failed but has trust 1, so that observation is impossible; "
                "it is treated as a forced failure instead"
            )

    for sid in graph.studies:
        cap = max_trust(graph, shocks, sid)
        if p[sid] > cap + 1e-12:
            parts = []
            for g in graph.study_groups(sid):
                rest = math.prod(1.0 - shocks[h] for h in graph.study_groups(sid) if h != g)
                allowed = max(0.0, 1.0 - p[sid] / rest) if rest > 0 else 0.0
                parts.append(f"{g} at most {allowed:.4g}")
            errors.append(
                f"{sid} has trust {p[sid]:.4g}, but its groups' shocks only allow up to {cap:.4g} "
                f"(the shock can't be more likely than the study failing). Lower {sid}'s trust to "
                f"{cap:.4g} or less, or lower the shock: " + ", ".join(parts)
            )
    if errors:
        raise ScenarioError(errors)
    return Scenario(p=p, shocks=shocks, failed=failed_set, warnings=tuple(warnings))


# ---------------------------------------------------------------------------------------------
# Reliability models
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BasicEvent:
    """An independent basic event. ``p_hold`` is the probability it holds (does not fail)."""

    id: str
    kind: Literal["study", "shock"]
    ref: str
    p_hold: float

    @property
    def p_fail(self) -> float:
        """Probability the event fails: a study's own flaw, or a shock happening."""
        return 1.0 - self.p_hold


@dataclass(frozen=True)
class ReliabilityModel:
    """A set of independent basic events and which of them each study needs.

    ``study_events[s]`` lists the events whose conjunction is "study s holds": the study's own
    event first, then the "no shock" event of each of its active groups.
    """

    name: ModelName
    events: Mapping[str, BasicEvent]
    study_events: Mapping[str, tuple[str, ...]]

    def shock_groups(self) -> list[str]:
        """Groups whose shock is an active basic event in this model."""
        return [e.ref for e in self.events.values() if e.kind == "shock"]


def independent_model(graph: ArgumentGraph, scenario: Scenario) -> ReliabilityModel:
    """One basic event per study, holding with probability ``p_i``."""
    events = {s: BasicEvent(s, "study", s, scenario.p[s]) for s in graph.studies}
    return ReliabilityModel("independent", events, {s: (s,) for s in graph.studies})


def own_reliability(p: float, shocks: Iterable[float]) -> float:
    """Calibrated own reliability r = p / ∏(1 − s). Returns 0 when ∏(1 − s) = 0 (then p = 0)."""
    survive = math.prod(1.0 - s for s in shocks)
    if survive <= 0.0:
        return 0.0
    return min(1.0, p / survive)


def correlated_model(graph: ArgumentGraph, scenario: Scenario) -> ReliabilityModel:
    """The common-cause shock model with calibrated own reliabilities.

    Groups with an effective shock of 0 are left out: an impossible event never changes a
    probability, and leaving it out makes this model identical to the independent one when
    every shock is 0. O(studies · groups).
    """
    active = [g for g, s in scenario.shocks.items() if s > 0.0]
    events: dict[str, BasicEvent] = {}
    study_events: dict[str, tuple[str, ...]] = {}
    for g in active:
        events[shock_event_id(g)] = BasicEvent(
            shock_event_id(g), "shock", g, 1.0 - scenario.shocks[g]
        )
    for s in graph.studies:
        gs = [g for g in graph.study_groups(s) if scenario.shocks.get(g, 0.0) > 0.0]
        r = own_reliability(scenario.p[s], (scenario.shocks[g] for g in gs))
        events[s] = BasicEvent(s, "study", s, r)
        study_events[s] = (s, *(shock_event_id(g) for g in gs))
    return ReliabilityModel("correlated", events, study_events)


def build_model(graph: ArgumentGraph, scenario: Scenario, name: ModelName) -> ReliabilityModel:
    """Build the named reliability model."""
    if name == "independent":
        return independent_model(graph, scenario)
    return correlated_model(graph, scenario)


#: Above this many active groups the 2^k mixture is not used (callers fall back to BDDs).
MAX_MIXTURE_GROUPS = 16


class ShockMixture:
    """Condition on which shocks happened; given that, every study fails independently.

    This is the classical way to solve a common-cause shock model analytically. With k active
    groups there are 2^k shock combinations σ, each with weight w_σ = ∏ s_g or (1 − s_g). Given
    σ, study j fails with probability 1 if one of its groups was shocked, else 1 − r_j. Any
    probability that is easy under independence is then a weighted sum over σ, computed as one
    NumPy dot product over the 2^k combinations.

    The engine's headline figures still come from the augmented BDD; the mixture is used for
    quantities defined through study-level sets (Fussell–Vesely, joint failure of a cut set),
    and tests check it against the BDD and brute force.
    """

    def __init__(self, graph: ArgumentGraph, model: ReliabilityModel) -> None:
        groups = model.shock_groups()
        if len(groups) > MAX_MIXTURE_GROUPS:
            raise ValueError(f"too many active groups for the mixture ({len(groups)})")
        self.groups = groups
        k = len(groups)
        configs = ((np.arange(2**k)[:, None] >> np.arange(k)) & 1).astype(bool)  # (2^k, k)
        s = np.array([model.events[shock_event_id(g)].p_fail for g in groups])
        self.weights = np.prod(np.where(configs, s, 1.0 - s), axis=1) if k else np.ones(1)
        self.configs = configs
        col = {g: i for i, g in enumerate(groups)}
        self.fail: dict[str, NDArray[np.float64]] = {}
        for st in graph.studies:
            own_fail = model.events[st].p_fail
            hit = np.zeros(len(self.weights), dtype=bool)
            for ev in model.study_events[st][1:]:
                hit |= configs[:, col[model.events[ev].ref]]
            self.fail[st] = np.where(hit, 1.0, own_fail)
        self.shock: dict[str, NDArray[np.float64]] = {
            shock_event_id(g): configs[:, col[g]].astype(float) for g in groups
        }

    def joint_failure(self, members: Iterable[str], failed: Iterable[str] = ()) -> float:
        """P(every member fails and every ``failed`` study fails), unconditional.

        A member is a study id (fails for any reason) or a shock event id (the shock happens).
        O(|members| · 2^k).
        """
        vec = np.array(self.weights, copy=True)
        for m in set(members) | set(failed):
            vec *= self.shock[m] if m in self.shock else self.fail[m]
        return float(vec.sum())
