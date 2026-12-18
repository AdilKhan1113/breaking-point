# Decisions

One line each: the decision, then the reason. Larger issues with the spec are in [PLAN.md](PLAN.md).

- **Package manager `uv`, build backend `hatchling`.** Spec asks for uv; hatchling is the smallest standard backend.
- **Brute-force oracle lives in `tests/oracle.py`, not in `breakingpoint/`.** Keeps it physically out of the product path.
- **Oracle evaluates φ with the vectorised evaluator over all 2ⁿ rows.** Fast enough for 500 hypothesis examples; the vectorised evaluator is itself tested against a plain scalar evaluator.
- **BDD nodes are integers in flat lists (`var`, `lo`, `hi`); 0 = FALSE, 1 = TRUE.** Cheap hashing and no per-node objects; easy to count.
- **ZDDs for families of cut sets** (Minato's zero-suppressed rule). Rauzy's minimal-solutions algorithm needs a set-family representation; ZDDs give exact counts and per-size enumeration cheaply.
- **Shock events are "no shock in group g" variables holding with probability `1 − s_g`.** Keeps the augmented model monotone (PLAN S2).
- **Shocks with an effective probability of 0 are dropped from the model.** An impossible event can't contribute to any probability, and keeping it would clutter cut sets with zero-probability entries; with every shock at 0 the correlated model is then identical to the independent one.
- **Correlated variable order: a group's shock variable is placed immediately before the first study (in depth-first order) that uses it.** Variables that interact sit close together, which keeps the BDD small.
- **Importance and failed studies use conditioning, not intervention** (PLAN S3, S4).
- **Importance measures are reported for the correlated model** (equal to the independent model when no shocks are active), because that is the headline figure the UI shows.
- **`overrides` holds study trust values; `shock_overrides` holds group shocks.** One map keyed by mixed ids would be ambiguous if a study and a group shared a name.
- **Correlation scale multiplies every group shock; a scaled shock above 1 is a validation error.** The UI caps the slider at the largest valid value.
- **Textbook cases live in one YAML file with a `cases:` list, each with a name, the closed form as text, the expected value and an argument map.** Keeps the hand-checkable graphs and their answers together.
- **Validation collects every error before failing** rather than stopping at the first. Users fixing a YAML file want the whole list.
- **Pydantic models use `extra="forbid"`.** A misspelt key (`suports`) is caught instead of silently ignored.
- **The TODO guard scans parsed YAML values, not comments.** Comments may legitimately explain how to fill a TODO.
- **Path sets are reported in study space only.** Under correlation, a path set just adds "and none of its shocks happen", which adds no information.
- **Replication value uses |I_B|.** With an observed failure in the correlated model, explaining away can make Birnbaum importance negative (found by the hypothesis test against brute force); 2pq·|I_B| is the expected absolute change in every case.
- **Monte Carlo coverage on the pre-fixed seeds 0–99: 94 of 100 intervals covered the exact value** (bar 93, nominal 95). Seeds were not tuned.
- **Cut-set ranking ties broken by member ids.** Makes output deterministic for golden tests and the UI.
- **P₁ for every study in one pass: `BDD.derivatives`.** P is multilinear in each p_v, so one reach-probability pass gives ∂P/∂p_v for all variables and P(F | v = 1) = P + (1 − p_v)·∂P/∂p_v. Replaced 2–6 `restrict` calls per study.
- **Fussell–Vesely and cut-set joint probabilities via `ShockMixture`.** Conditioning on which shocks happened makes studies independent again, so the union-of-cut-sets BDD is built once in study space and evaluated for all 2^k shock combinations with NumPy. Took the worst 40-study benchmark map from 1.8 s to under 0.4 s. Used up to 16 active groups; above that the general BDD path still works.
- **Cut sets ranked by best-first search over the ZDD** with an admissible bound (max reachable product per shock combination), so the top 500 are exact without enumerating whole size classes (one benchmark map has 443,768 correlated cut sets). The old enumerate-and-sort ranking remains for > 16 groups.
- **Pruning in best-first search is structural (ZDD counts), not by bound.** Hypothesis found a minimal cut set with probability 0 (a study with trust 1) that a bound-based prune dropped.
- **Result objects for cut sets are built with `model_construct`.** They are produced by the engine itself; re-validating ~13,000 small objects cost a quarter of the response time.
- **The benchmark skips itself under coverage tracing.** CI runs it in a separate step without `--cov`.
- **Benchmark maps come from `tests/strategies.realistic_map`**: 3–4 lines of evidence, 2–3 sub-claims each, mostly k-of-n gates, ~15% shared studies and 5 correlation groups. Measured per request through the HTTP layer for 40 studies (seeds 0–9): 59–226 ms on GitHub's CI runner, 64–246 ms across local runs.
- **CI builds and smoke-tests the Docker image** rather than only the Python package: the image is what Render runs, and the build environment for this project had no Docker daemon. A standard-library script posts the demo map and checks the answer, so the job needs no project install.
- **GitHub Actions pinned to majors that run on Node 24** (checkout v7, setup-node v7); setup-uv has no floating major tag, so it is pinned to v10.4.2. The inputs used were checked against each release's `action.yml`.
