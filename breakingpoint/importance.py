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

**How P₁ and P₀ are computed without extra BDD products.** Study i holds exactly when all its
basic events L = {ℓ₁ < … < ℓₘ} hold. Because basic events are independent, conditioning on
"all of L hold" is a cofactor (``restrict``) of F = φ ∧ E and of E. "i fails" splits into the
disjoint cases "ℓ₁ fails", "ℓ₁ holds and ℓ₂ fails", …, each also a cofactor. Every quantity is
then a sum of non-negative terms, which avoids the cancellation in (P − p·P₁)/q when q is tiny.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from breakingpoint.bdd import FALSE, TRUE
from breakingpoint.cutsets import SetFamilyZDD
from breakingpoint.exact import Conditioned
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


def importance(
    cond: Conditioned,
    study_cut_sets: SetFamilyZDD,
    studies: Iterable[str] | None = None,
) -> list[StudyImportance]:
    """Every measure for every study, ranked by replication value (1 = replicate first).

    ``study_cut_sets`` are the minimal cut sets *over studies* of the structure that remains
    after the observed failures (used for Fussell–Vesely). Studies already observed to fail get
    ``None`` everywhere, with a reason. Cost per study: a few cofactors of φ ∧ E plus one
    ZDD-to-BDD conversion shared across studies.
    """
    graph = cond.cm.graph
    studies = list(studies if studies is not None else graph.studies)
    P = cond.p_holds()
    Q = 1.0 - P
    converter = _FailureConverter(cond, study_cut_sets)
    level_of = {name: lv for lv, name in enumerate(study_cut_sets.names)}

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
        p_i, p1, p0 = conditional_on_study(cond, s)
        if p1 is None:
            undefined["p_if_holds"] = "this study cannot hold given the observed failures"
        if p0 is None:
            undefined["p_if_fails"] = "this study cannot fail under the current settings"
        q_i = None if p_i is None else 1.0 - p_i

        ib = None if p1 is None or p0 is None else p1 - p0
        if ib is None:
            for m in ("birnbaum", "criticality", "replication_value"):
                undefined[m] = "needs both P(holds | study holds) and P(holds | study fails)"
        no_fail = "the conclusion cannot fail under the current settings"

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

        fv = None
        if Q <= _EPS:
            undefined["fussell_vesely"] = no_fail
        elif s in level_of:
            sub = study_cut_sets.zdd.onset(study_cut_sets.root, level_of[s])
            involving = cond.cm.bdd.and_(converter.fail_bdd(s), converter.convert(sub))
            fv = _clip01(cond.prob(involving) / Q)
        else:
            fv = 0.0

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
