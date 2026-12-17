"""Importance measures for every study (spec §2.8).

Notation, for study i, given the observed failures E (often none):

* ``P  = P(conclusion holds | E)`` and ``Q = 1 − P``;
* ``p  = P(study i holds | E)`` and ``q = 1 − p``;
* ``P₁ = P(conclusion holds | E, i holds)`` and ``P₀ = P(conclusion holds | E, i fails)``.

Under independence and with no failures observed, P₁ and P₀ are just the BDD with i's variable
fixed to 1 and 0. In general they are conditional probabilities; that keeps the identity
``P = p·P₁ + q·P₀`` true in the correlated model too (see docs/PLAN.md, S3).

| Measure | Formula |
|---|---|
| Birnbaum | I_B = P₁ − P₀ |
| Criticality | I_C = I_B · q / Q |
| Fussell–Vesely | P(some minimal cut set containing i has failed) / Q |
| Risk Achievement Worth | (1 − P₀) / Q |
| Risk Reduction Worth | Q / (1 − P₁) |
| Replication value | 2 · p · q · I_B |

The replication value is the expected absolute change in P from learning whether i holds:
``P₁ − P = q·I_B`` and ``P₀ − P = −p·I_B``, so ``E|ΔP| = p·q·|I_B| + q·p·|I_B| = 2pq·|I_B|``.
Without observed failures the model is positively associated (every event is an increasing
function of independent basic events), so I_B ≥ 0 and the absolute value changes nothing. Once
a failure is observed in the correlated model, "explaining away" can make I_B negative: if S0
(groups g0 and g1) failed and S5 (g0 only) turns out to hold, the g1 shock becomes the likelier
cause, which drags down the other g1 studies. Hence the |I_B|.

A measure whose formula divides by zero is reported as ``None`` with a reason, never as
``inf`` or ``NaN``.

**How P₁ and P₀ are computed.** Study i holds exactly when all its basic events hold: its own
event ``o`` and the "no shock" events of its groups, S. Basic events are independent, so:

1. Fix the shock events of S to "no shock" with one cofactor (``restrict``) of F = φ ∧ E and
   of E. Studies with the same groups share this step.
2. P is multilinear in p_o, so one top-down pass (:meth:`~breakingpoint.bdd.BDD.derivatives`)
   gives ∂P/∂p_o for *every* own event at once, and P(F | o = 1) = P + (1 − p_o)·∂P/∂p_o.
3. P₀ comes from P(F ∧ ¬X) = P(F) − P(F ∧ X). For a single-variable study this is
   (1 − p_o)·P(F | o = 0) and the (1 − p_o) cancels, so there is no division by a small q. For
   multi-variable studies with q < 10⁻³ the exact sum of cofactors in
   :func:`conditional_on_study` is used instead, to avoid cancellation.

**Fussell–Vesely** needs P(⋃ cut sets containing i have failed), a union of overlapping events.
The union's BDD is built in the *study-space* model (one variable per study), where it is cheap:
a ZDD node (v, lo, hi) becomes the BDD node (v, lo: f(hi) ∨ f(lo), hi: f(lo)). Under the shock
model, conditioning on which shocks happened makes the studies independent again
(:class:`~breakingpoint.correlation.ShockMixture`), so the same BDD is evaluated once per shock
combination, vectorised with NumPy, and the results are weighted and summed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from breakingpoint.bdd import FALSE, TRUE, BDDSizeError
from breakingpoint.correlation import MAX_MIXTURE_GROUPS, ShockMixture
from breakingpoint.cutsets import SetFamilyZDD
from breakingpoint.exact import CompiledModel, Conditioned
from breakingpoint.zdd import BASE, EMPTY

MEASURES = ("birnbaum", "criticality", "fussell_vesely", "raw", "rrw", "replication_value")

PLAIN_MEANING: dict[str, str] = {
    "birnbaum": "How much the conclusion swings on this study",
    "criticality": "Given the conclusion failed, how likely this study was the reason",
    "fussell_vesely": "Share of failure risk involving this study",
    "raw": "How much worse things get if this study is proven wrong",
    "rrw": "How much better things get if this study is confirmed",
    "replication_value": (
        "Expected change in our confidence from finding out whether this study holds"
    ),
}

_EPS = 1e-15


@dataclass(frozen=True)
class StudyImportance:
    """Every measure for one study. ``undefined[m]`` explains each ``None`` value."""

    study: str
    p: float | None
    p_if_holds: float | None
    p_if_fails: float | None
    birnbaum: float | None
    criticality: float | None
    fussell_vesely: float | None
    raw: float | None
    rrw: float | None
    replication_value: float | None
    rank: int | None = None
    undefined: Mapping[str, str] = field(default_factory=dict)


def _ratio(num: float, den: float) -> float | None:
    if den <= _EPS:
        return None
    return num / den


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def conditional_on_study(
    cond: Conditioned, study: str
) -> tuple[float | None, float | None, float | None]:
    """Return (p, P₁, P₀) for one study, conditional on the evidence. O(m · |φ ∧ E|).

    ``None`` means the conditioning event has probability zero *and* no fallback applies.
    When P(i holds) = 0 a priori, P₁ falls back to "fix i's events to hold" (an intervention);
    when P(i fails | E) = 0, P₀ falls back to "fix i's own event to fail".
    """
    cm = cond.cm
    bdd = cm.bdd
    joint = cond.joint(cm.conclusion)  # F = φ ∧ E
    evidence = cond.evidence
    levels = sorted(cm.level[e] for e in cm.model.study_events[study])
    p_of = cm.p_hold

    def pr(f: int, fixed: Mapping[int, bool]) -> float:
        return cm.prob(bdd.restrict(f, fixed))

    all_hold = dict.fromkeys(levels, True)
    w_hold = math.prod(p_of[lv] for lv in levels)
    e_hold = pr(evidence, all_hold)
    f_hold = pr(joint, all_hold)
    p_i = _clip01(w_hold * e_hold / cond.p_evidence)
    p1 = _ratio(f_hold, e_hold)

    num0 = den0 = 0.0
    prefix: dict[int, bool] = {}
    w = 1.0
    for lv in levels:
        fixed = {**prefix, lv: False}
        weight = w * (1.0 - p_of[lv])
        if weight > 0.0:
            num0 += weight * pr(joint, fixed)
            den0 += weight * pr(evidence, fixed)
        prefix[lv] = True
        w *= p_of[lv]
    p0 = _ratio(num0, den0)
    if p0 is None:
        own = {cm.level[cm.model.study_events[study][0]]: False}
        p0 = _ratio(pr(joint, own), pr(evidence, own))
    return (
        p_i,
        None if p1 is None else _clip01(p1),
        None if p0 is None else _clip01(p0),
    )


class _FailureConverter:
    """Turns a ZDD family of study sets into the BDD "some set in the family has fully failed".

    For a ZDD node (v, lo, hi) the function is (fail_v ∧ f(hi)) ∨ f(lo); memoised per ZDD node
    so the work is shared across all studies.
    """

    def __init__(self, cond: Conditioned, family: SetFamilyZDD) -> None:
        self.cond = cond
        self.family = family
        self.memo: dict[int, int] = {EMPTY: FALSE, BASE: TRUE}
        self.fail: dict[str, int] = {}

    def fail_bdd(self, study: str) -> int:
        got = self.fail.get(study)
        if got is None:
            got = self.cond.cm.bdd.not_(self.cond.cm.study_holds[study])
            self.fail[study] = got
        return got

    def convert(self, z: int) -> int:
        got = self.memo.get(z)
        if got is not None:
            return got
        zdd, bdd = self.family.zdd, self.cond.cm.bdd
        study = self.family.names[zdd.var_of(z)]
        hi = bdd.and_(self.fail_bdd(study), self.convert(zdd.hi(z)))
        res = bdd.or_(hi, self.convert(zdd.lo(z)))
        self.memo[z] = res
        return res


def conditionals(
    cond: Conditioned, studies: Iterable[str]
) -> dict[str, tuple[float | None, float | None, float | None]]:
    """(p, P₁, P₀) for many studies, sharing work (see the module docs). O(groups-sets · |F|)."""
    cm = cond.cm
    bdd = cm.bdd
    joint = cond.joint(cm.conclusion)
    evidence = cond.evidence
    p_e = cond.p_evidence
    p_f = cm.prob(joint)
    by_shocks: dict[tuple[int, ...], list[str]] = {}
    for s in studies:
        key = tuple(sorted(cm.level[e] for e in cm.model.study_events[s][1:]))
        by_shocks.setdefault(key, []).append(s)

    out: dict[str, tuple[float | None, float | None, float | None]] = {}
    for key, members in by_shocks.items():
        fixed = dict.fromkeys(key, True)
        f_k = bdd.restrict(joint, fixed)
        e_k = bdd.restrict(evidence, fixed)
        w_k = math.prod(cm.p_hold[lv] for lv in key)
        pf_k, d_f = bdd.derivatives(f_k, cm.p_hold)
        pe_k, d_e = bdd.derivatives(e_k, cm.p_hold)
        for s in members:
            v = cm.level[cm.model.study_events[s][0]]
            pv = cm.p_hold[v]
            f1 = pf_k + (1.0 - pv) * d_f.get(v, 0.0)
            e1 = pe_k + (1.0 - pv) * d_e.get(v, 0.0)
            p_i = _clip01(w_k * pv * e1 / p_e)
            p1 = _ratio(f1, e1)
            p0: float | None
            if not key:  # single-variable study: P₀ = P(F | o = 0) / P(E | o = 0)
                p0 = _ratio(pf_k - pv * d_f.get(v, 0.0), pe_k - pv * d_e.get(v, 0.0))
            elif 1.0 - p_i >= 1e-3:
                p0 = _ratio(p_f - w_k * pv * f1, p_e - w_k * pv * e1)
            else:
                p0 = conditional_on_study(cond, s)[2]
            if p0 is None:  # P(i fails | E) = 0: fall back to "own event fails"
                p0 = conditional_on_study(cond, s)[2]
            out[s] = (
                p_i,
                None if p1 is None else _clip01(p1),
                None if p0 is None else _clip01(p0),
            )
    return out


def _cut_union_bdds(
    study_space: CompiledModel, family: SetFamilyZDD, studies: Iterable[str]
) -> dict[str, int]:
    """For each study i, the study-space BDD of "some cut set containing i, minus i, failed"."""
    bdd = study_space.bdd
    zdd = family.zdd
    memo: dict[int, int] = {EMPTY: FALSE, BASE: TRUE}

    def convert(z: int) -> int:
        got = memo.get(z)
        if got is None:
            lo, hi = convert(zdd.lo(z)), convert(zdd.hi(z))
            level = study_space.level[family.names[zdd.var_of(z)]]
            got = bdd.mk(level, bdd.or_(hi, lo), lo)
            memo[z] = got
        return got

    level_of = {name: lv for lv, name in enumerate(family.names)}
    return {s: convert(zdd.onset(family.root, level_of[s])) for s in studies if s in level_of}


def fussell_vesely(
    cond: Conditioned,
    family: SetFamilyZDD,
    studies: Iterable[str],
    study_space: CompiledModel | None = None,
) -> dict[str, float]:
    """FV numerator P(⋃ cut sets containing i failed | E) / Q for each study (Q > 0 assumed).

    Uses the study-space BDD plus the shock mixture when possible; otherwise converts each
    family into a BDD over the target model's basic events (slower, any number of groups).
    """
    studies = [s for s in studies if s not in cond.failed]
    q_top = 1.0 - cond.p_holds()
    groups = cond.cm.model.shock_groups()
    if study_space is not None and len(groups) <= MAX_MIXTURE_GROUPS:
        unions = _cut_union_bdds(study_space, family, studies)
        mixture = ShockMixture(cond.cm.graph, cond.cm.model)
        hold = np.vstack([1.0 - mixture.fail[name] for name in study_space.order])
        probs = study_space.bdd.probability_batch_many(unions.values(), hold)
        evidence_factor = np.array(mixture.weights, copy=True)
        for f in cond.failed:
            evidence_factor = evidence_factor * mixture.fail[f]
        p_e = float(evidence_factor.sum())
        out = {}
        for s in studies:
            if s not in unions:
                out[s] = 0.0
                continue
            num = float(np.dot(evidence_factor * mixture.fail[s], probs[unions[s]]))
            out[s] = _clip01(num / p_e / q_top)
        return out

    converter = _FailureConverter(cond, family)
    level_of = {name: lv for lv, name in enumerate(family.names)}
    out = {}
    for s in studies:
        if s not in level_of:
            out[s] = 0.0
            continue
        sub = family.zdd.onset(family.root, level_of[s])
        involving = cond.cm.bdd.and_(converter.fail_bdd(s), converter.convert(sub))
        out[s] = _clip01(cond.prob(involving) / q_top)
    return out


def importance(
    cond: Conditioned,
    study_cut_sets: SetFamilyZDD,
    studies: Iterable[str] | None = None,
    study_space: CompiledModel | None = None,
) -> list[StudyImportance]:
    """Every measure for every study, ranked by replication value (1 = replicate first).

    ``study_cut_sets`` are the minimal cut sets *over studies* of the structure that remains
    after the observed failures (used for Fussell–Vesely); ``study_space`` is the independent
    compiled model they came from, which enables the fast Fussell–Vesely path. Studies already
    observed to fail get ``None`` everywhere, with a reason.
    """
    graph = cond.cm.graph
    studies = list(studies if studies is not None else graph.studies)
    P = cond.p_holds()
    Q = 1.0 - P
    live = [s for s in studies if s not in cond.failed]
    cond_values = conditionals(cond, live)
    no_fail = "the conclusion cannot fail under the current settings"
    fv_values: dict[str, float] = {}
    fv_reason = no_fail
    if Q > _EPS:
        try:
            fv_values = fussell_vesely(cond, study_cut_sets, live, study_space)
        except BDDSizeError:
            fv_reason = "too many overlapping cut sets to compute exactly"

    results: list[StudyImportance] = []
    for s in studies:
        if s in cond.failed:
            reason = "already marked as failed"
            results.append(
                StudyImportance(
                    s,
                    0.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    undefined=dict.fromkeys(MEASURES, reason),
                )
            )
            continue
        undefined: dict[str, str] = {}
        p_i, p1, p0 = cond_values[s]
        if p1 is None:
            undefined["p_if_holds"] = "this study cannot hold given the observed failures"
        if p0 is None:
            undefined["p_if_fails"] = "this study cannot fail under the current settings"
        q_i = None if p_i is None else 1.0 - p_i

        ib = None if p1 is None or p0 is None else p1 - p0
        if ib is None:
            for m in ("birnbaum", "criticality", "replication_value"):
                undefined[m] = "needs both P(holds | study holds) and P(holds | study fails)"

        crit = None
        if ib is not None and q_i is not None:
            crit = _ratio(ib * q_i, Q)
            if crit is None:
                undefined["criticality"] = no_fail

        raw = None
        if p0 is not None:
            raw = _ratio(1.0 - p0, Q)
            if raw is None:
                undefined["raw"] = no_fail
        else:
            undefined["raw"] = undefined["p_if_fails"]

        rrw = None
        if p1 is not None:
            if Q <= _EPS:
                undefined["rrw"] = no_fail
            else:
                rrw = _ratio(Q, 1.0 - p1)
                if rrw is None:
                    undefined["rrw"] = "confirming this study would make the conclusion certain"
        else:
            undefined["rrw"] = undefined["p_if_holds"]

        fv = fv_values.get(s)
        if fv is None:
            undefined["fussell_vesely"] = fv_reason

        rv = None if ib is None or p_i is None or q_i is None else 2.0 * p_i * q_i * abs(ib)
        results.append(
            StudyImportance(s, p_i, p1, p0, ib, crit, fv, raw, rrw, rv, undefined=undefined)
        )

    ranked = sorted(
        (r for r in results if r.replication_value is not None),
        key=lambda r: (-(r.replication_value or 0.0), -(r.birnbaum or 0.0), r.study),
    )
    rank_of = {r.study: i + 1 for i, r in enumerate(ranked)}
    return [replace(r, rank=rank_of.get(r.study)) for r in results]
