# Plan

This is the working plan for building Breaking Point from `PROMPT.md`. It lists the milestones,
the risks I see, and the places where I think the spec is wrong or ambiguous, with what I did
about each. Small choices are logged one line each in [`DECISIONS.md`](DECISIONS.md).

## Milestones

| # | Scope | Exit check |
|---|---|---|
| M1 | `model.py` (Pydantic models, semantic validation, cycle naming, TODO guard), `structure.py` (scalar and vectorised φ), `bdd.py` (ROBDD from scratch), `exact.py` (BDD per node, size guard, pluggable ordering), brute-force oracle in `tests/`, CLI `analyze`, demo and textbook examples, generated JSON Schema | CLI prints P(holds) for the demo; golden tests pass to 1e-12; "BDD = brute force" passes 500 hypothesis examples |
| M2 | `cutsets.py`: ZDD set families, Rauzy's minimal-solutions algorithm on the failure BDD, MOCUS as an independent second method, path sets, ranking and truncation. `importance.py`: all measures in §2.8 with null-with-reason handling | Cut-set, path-set and importance property tests pass; CLI prints breaking point, top cut sets and "replicate next" |
| M3 | `correlation.py` (shock model rewrite, calibration, limits), `montecarlo.py` (vectorised sampling, Wilson interval, conditioning on failed studies), auto-fallback | Marginal-preservation and MC coverage tests pass; CLI shows both figures side by side |
| M4 | `report.py` result object, `api/main.py` (FastAPI), per-node probabilities, benchmark | API tests pass; benchmark under 300 ms at 40 studies |
| M5 | React + TS + Vite front end: graph, evidence and verdict panels, editor, URL sharing, How it works, Limits | Playwright test of the demo story passes |
| M6 | Beta uncertainty, screen-reader summary, final docs, README GIF, deployment config | README complete; deployment ready for the owner to push (see risk R7) |

Each milestone ends with ruff, mypy `--strict`, the full pytest suite and a commit.

## Architecture in one paragraph

Everything numeric flows through one object: a **reliability model** (a list of independent
basic events with their probabilities, plus a rule saying which basic events make up each
study). The independent model has one basic event per study. The correlated model adds one
"no shock" event per correlation group. The BDD is built once per model over the argument DAG,
memoised per node, so every node gets an exact BDD for free and shared nodes are built once.
Probabilities, conditional probabilities, cut sets, path sets and importance measures are all
read off those BDDs. Monte Carlo and MOCUS exist as an independent fallback and cross-check,
not as alternative sources of truth.

## Where the spec is wrong or ambiguous

**S1. Demo story step 4 cannot happen with the Section 3 demo map.** I enumerated the map's
minimal cut sets by brute force: `{S3,S5}`, `{S4,S5}`, `{S1,S3,S4}`, `{S2,S3,S4}`. A shock on
`dataset:panel-x` knocks out S3 and S4, which kills line L2, but L1 still stands, so the shock is
never a single-point cut set. More generally, cut sets are *structural*: turning a shock up
changes its probability, not whether it is in a cut set (any shock with `s > 0` is in exactly the
cut sets the structure dictates). **Fix:** in `examples/demo-zentrolin.yaml`, S5 (the field study
shared by both lines) also uses `dataset:panel-x`, and that group's shock starts at `0` ("they
share a panel, but no flaw is suspected yet"). Turning it up makes the shock a live basic event
and it immediately appears as a single-point cut set, which is exactly step 4. A shock at
exactly 0 is an impossible event and is left out of the model (see DECISIONS).

**S2. "NOT shock" in §2.9 would break coherence.** The rewrite `own_i AND (NOT shock_g)` uses a
NOT, but every algorithm (Rauzy's minimal solutions, MOCUS, monotonicity tests) assumes a
monotone function. **Fix:** the basic event is "no shock in group g", which *holds* with
probability `1 − s_g`. Then a study is `own_i AND noshock_g1 AND …`, which is monotone, and in
failure terms the shock event *occurring* is the failure of `noshock_g`. Same model, no NOT.

**S3. "Fixing the variable" (§2.8) is not defined under correlation.** In the correlated model a
study is a conjunction of basic events, not a variable. I define `P₁ = P(holds | study holds)` and
`P₀ = P(holds | study fails)` by **conditioning**. Under independence this is exactly "fix the
variable", so the spec is unchanged there; under correlation it is the only reading that keeps
`P = p·P₁ + (1−p)·P₀`, which the replication-value derivation depends on. It also gives the
honest answer to "what happens if a replication finds S1 is wrong?": P(lab:north shock) goes up,
so S2 becomes more suspect too.

**S4. "Failed studies" needs a meaning under correlation.** Same reasoning: marking a study
failed means *observing* that its finding does not hold, so the engine conditions on that event.
Under independence this is identical to setting `p = 0`. Under correlation it also raises the
posterior probability of the study's group shocks, which the UI can show on the dashed shock
nodes. If a failed study has `p = 1` the observation has probability zero; the engine then treats
it as a forced failure (intervention) and says so in `warnings`.

**S5. Cut-set probability under correlation.** §2.7 says "the probability that all of them fail
jointly", while §2.9 says shocks appear in cut sets "on their own". Both hold if correlated cut
sets are computed on the augmented model (members are studies or shocks) and each is reported
with the joint probability that all its members fail, where a study member means "the study
fails for any reason". I compute that probability exactly with a small BDD per cut set.

**S6. Fussell–Vesely under correlation.** "Cut sets containing i" is ambiguous once shocks are
basic events. I use the study-level minimal cut sets (the structure is the same in both models)
and evaluate `P(some cut set containing i has failed)` under each model's distribution. Under
independence this is the textbook definition.

**S7. "A claim with no supports (error)".** In the YAML, `supports` lists the nodes a node
*supports* (its parents). A claim whose `supports` list is empty simply doesn't reach the
conclusion, which the spec separately calls a warning. I read the error case as "a claim (or the
conclusion) that nothing supports", i.e. a gate with no inputs, which has no defined value.

**S8. The Monte Carlo coverage bar is tight.** With a nominal 95% interval, the number of covered
runs out of 100 is roughly Binomial(100, 0.95), and P(X ≤ 92) ≈ 13% (exact binomial tail: 0.128). A fixed seed list makes the
test deterministic, but whether a given list passes is luck, and tuning seeds until it passes
would be p-hacking. I fix seeds 0–99 before running the test and report the result honestly.

**S9. A trust slider at 1.0 is invalid for a study in a shocked group** (calibration needs
`∏(1−s_g) ≥ p_i`). The API rejects it as specified; the UI caps each slider at the largest valid
value and says why, and caps the global correlation slider the same way.

**S10. Ranking cut sets by probability needs the whole size class.** Sorting "by size, then by
probability" means enumerating every cut set of a given size. The ZDD gives exact counts per size
cheaply, so I enumerate size classes in order and stop once the cap is filled, finishing (up to a
bound) the class that crosses the cap. `truncated` and the exact total are always reported.

**S11. Beta uncertainty with correlation (§2.10).** A drawn `p_i` can exceed `∏(1−s_g)`. I cap
such draws at the limit and report how many were capped, rather than silently changing the prior.

**S12. The calibration bounds how big the "independence gap" can be, and the gap can be
negative.** Because each study's overall reliability is held at `p_i`, a group's shock can be at
most `1 − p_i` for its most trusted member. With the demo's trust values (0.6–0.8) the correlated
figure moves by a few points, not the "9 points" the demo story uses for illustration. And
correlation is not always bad news: inside an AND line, studies that fail together also *hold*
together, which raises P(line holds). Correlation hurts *redundancy*: it bites when a shared flaw
reaches across lines that were supposed to back each other up. I kept the engine honest and
adjusted the fictional demo so one group (self-report) spans both lines; the UI phrases the gap
with its sign ("overstates" / "understates"). The worked example in How it works (two lines,
one shared lab) shows a 4.6-point drop, and a map with many redundant lines from one lab shows
how large the gap can get.

## Risks

| ID | Risk | Mitigation |
|---|---|---|
| R1 | Pure-Python BDD too slow for 300 ms at 40 studies | Depth-first ordering keeps argument-shaped BDDs small; importance uses cofactors (`restrict`) instead of full `apply` where the maths allows; benchmark from M4 on |
| R2 | BDD blow-up on adversarial graphs | Size guard (200k nodes) with fallback to Monte Carlo plus order-truncated MOCUS for cut sets |
| R3 | Floating-point drift in conditional measures | Compute `P₀` directly, not as `(P − pP₁)/(1−p)`; null-with-reason whenever a denominator is 0 |
| R4 | Recursion depth in BDD operations | Depth is bounded by the number of variables, not nodes; a guard raises the limit modestly |
| R5 | Hypothesis tests too slow for CI | Vectorised brute-force oracle (NumPy over all 2ⁿ states); shared DAG strategy |
| R6 | Front-end and API drift | JSON Schema generated from the Pydantic models and checked in a test; TS types mirror the result model |
| R7 | Deployment needs the owner's accounts | I add Vercel/Netlify and Render/Fly config and document the steps; the owner presses deploy |
| R8 | Inventing facts in the real-case template | Template contains only structure, `TODO` fields and guidance comments; the loader refuses any `TODO` value |

## Status

| Milestone | State | Notes |
|---|---|---|
| M1 | Done | CLI prints P(holds); golden tests to 1e-12; BDD = brute force on 500 DAGs |
| M2 | Done | Both cut-set methods agree with brute force; importance tests; CLI shows breaking point and "replicate next" |
| M3 | Done | Marginal preservation; MC coverage 94/100 on seeds 0–99; auto fallback |
| M4 | Done | API tests; benchmark 59–226 ms at 40 studies on the CI runner (target 300 ms) |
| M5 | Done | Playwright demo-story tests pass; the five steps of §10 work in the browser |
| M6 | Done except deployment | Beta uncertainty, text summary, docs, GIF, CI and deployment configs are in place. CI passes on GitHub (all three jobs). Deploying needs the owner's Render and Vercel/Netlify accounts (R7), so there is no live URL yet; the Dockerfile was not built here (no Docker daemon in the build environment), though the same `uv sync --frozen --no-dev --extra api` install was run and imports cleanly. |
