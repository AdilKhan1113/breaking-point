# Architecture

## One picture

```mermaid
flowchart LR
    subgraph Input
        Y[YAML / JSON map] --> V[model.py<br/>TODO guard · schema · semantics]
        V --> G[ArgumentGraph<br/>threshold gates, topo order]
    end
    subgraph Engine["breakingpoint/ (pure Python + NumPy)"]
        G --> S[correlation.py<br/>Scenario: overrides, shocks, failures]
        S --> M1[independent model]
        S --> M2[shock model<br/>own events + no-shock events]
        M1 --> B[exact.py<br/>one BDD per node]
        M2 --> B
        B --> P[P holds per node<br/>conditioned on failures]
        B --> C[cutsets.py<br/>minsol → ZDD, ranking]
        B --> I[importance.py<br/>derivatives, FV]
        B --> U[uncertainty.py<br/>Beta draws, batched]
        G --> MC[montecarlo.py<br/>fallback & cross-check]
        G --> MO[MOCUS<br/>cross-check & fallback]
    end
    P --> R[report.py<br/>AnalysisResult]
    C --> R
    I --> R
    U --> R
    MC --> R
    MO --> R
    R --> CLI[cli.py]
    R --> API[api/main.py<br/>FastAPI]
    API --> WEB[web/ React + Cytoscape]
```

## Modules

| Module | Responsibility |
|---|---|
| `breakingpoint/model.py` | Pydantic v2 models (the JSON Schema is generated from them), three-pass validation with paths into the input, named cycles, compilation into an immutable `ArgumentGraph` where every gate is a threshold gate. |
| `breakingpoint/structure.py` | The structure function φ: a scalar evaluator written to be obviously correct, and a NumPy evaluator over many states (Monte Carlo, the test oracle). Tests check they agree. |
| `breakingpoint/bdd.py` | The ROBDD: unique table, memoised `ite`, threshold builder, `restrict`, `dual`, scalar and batched probability, one-pass derivatives, size guard. No BDD library. |
| `breakingpoint/zdd.py` | Zero-suppressed decision diagrams for families of sets: union, "without supersets", onset/offset, counts by size, enumeration by size. |
| `breakingpoint/correlation.py` | The scenario (user overrides, scaled shocks, observed failures, calibration limits) and the two reliability models; the shock mixture. |
| `breakingpoint/exact.py` | Builds every node's BDD bottom-up under a pluggable variable order; exact conditioning on observed failures. |
| `breakingpoint/cutsets.py` | Minimal cut and path sets from the BDD (Rauzy), MOCUS as an independent method, best-first ranking. |
| `breakingpoint/importance.py` | Birnbaum, criticality, Fussell–Vesely, RAW, RRW and the replication value, with null-with-reason. |
| `breakingpoint/montecarlo.py` | Vectorised sampling, rejection on observed failures, Wilson intervals, sampled importance (fallback). |
| `breakingpoint/uncertainty.py` | Two-level sampling over Beta priors, truncated to the calibration limits. |
| `breakingpoint/report.py` | Runs the pipeline and phrases the results; the `AnalysisResult` model is the API contract. |
| `breakingpoint/cli.py` | `breakingpoint analyze | validate | schema`. |
| `api/main.py` | FastAPI: `/analyze`, `/validate`, `/examples`, `/schema`, `/health`. |
| `web/` | React + TypeScript + Vite front end (see below). |

## Why the BDD is the single source of truth

Every exact number the app shows is read off one set of BDDs per model: the probability of every
node, the cut and path sets (via the dual and Rauzy's algorithm), every importance measure (via
cofactors and derivatives), and the uncertainty distribution (via batched evaluation). That has
three consequences:

1. **Consistency.** The verdict, the node colours, the cut-set chips and the importance table can't
   disagree with each other, because they come from the same diagram.
2. **Exactness with shared evidence.** Shared studies and claims are shared sub-diagrams, so they
   are never double-counted, which is the error naive multiplication makes.
3. **Testability.** There is one thing to verify. Brute force, MOCUS and Monte Carlo are kept
   deliberately separate (`tests/oracle.py`, `cutsets.mocus`, `montecarlo.py`) and agree with it on
   hundreds of random DAGs, including shared nodes, k-of-n gates, correlation groups and observed
   failures.

The shock model is added *inside* this design rather than beside it: shocks are ordinary basic
events, so nothing downstream needs to know about correlation. The one place a second method is
used for speed (the shock mixture for Fussell–Vesely and cut-set probabilities) is checked against
the BDD in the tests.

## Data flow for one request

1. `POST /analyze` receives a map (JSON or YAML text) and options.
2. `model.check` runs the TODO guard, the schema and the semantic checks; errors return 422 with a
   path for each problem.
3. `correlation.build_scenario` applies overrides, scales shocks and checks the calibration.
4. `exact.compile_model` builds both models' BDDs (falling back to Monte Carlo past 200,000 nodes in
   `auto` mode).
5. `report.analyze` computes everything and phrases the sentences; FastAPI serialises the result.
6. The front end colours the graph, fills the panels and writes the state into the URL hash.

## Performance

Target: under 300 ms per request for maps of up to 40 studies (`tests/test_api.py`, marked
`slow`, run in CI without coverage tracing). Measured through the HTTP layer on ten generated
argument-shaped maps (`tests/strategies.realistic_map`): **59–226 ms** on GitHub's CI runner
(64–246 ms across local runs). Getting there took
algorithmic changes, not micro-tuning (details in `DECISIONS.md`):

* one-pass BDD derivatives give every study's cofactor at once;
* the shock mixture evaluates Fussell–Vesely and cut-set probabilities as NumPy dot products;
* best-first search over the ZDD ranks the top cut sets without enumerating whole size classes.

## Front end

* `src/App.tsx` owns the state: the active map text, the user's settings (trust overrides, shocks,
  correlation scale, failed studies) and the latest result. Requests are debounced and stale ones
  aborted, so dragging a slider stays smooth.
* `components/GraphView.tsx` wraps Cytoscape with the dagre layout (conclusion on top). The layout
  only reruns when the structure changes; probability changes only restyle nodes, so they animate
  in place (unless the user prefers reduced motion).
* `colors.ts` holds the sequential scale: one hue, ten bins, each with a label ink that clears
  WCAG AA (unit-tested). "Collapsed" is a separate status (red ring, ✕ and a label), never a colour
  on the scale.
* `share.ts` compresses the map and settings into the URL hash with lz-string, so a link
  reproduces the exact view; localStorage is a convenience inside try/catch.
* The editor (CodeMirror) and the How it works page (KaTeX) are code-split and load on demand.

## Testing strategy

| Layer | What | Where |
|---|---|---|
| Golden | Textbook closed forms to 1e-12 | `tests/test_golden.py` |
| Property (hypothesis) | BDD = brute force (500 DAGs); monotonicity; bounds; cut sets = brute force = MOCUS; minimality; path ∩ cut; Birnbaum and replication value against direct calculation; marginal preservation; zero shocks = independent; fast paths = general paths; best-first = full sort | `tests/test_*.py` |
| Statistical | Monte Carlo coverage on fixed seeds | `tests/test_montecarlo.py` |
| API | Every endpoint, error shapes, CORS, the 300 ms benchmark | `tests/test_api.py` |
| Front end | Colour contrast, formatting, sharing, map edits, interaction logic | `web/src/logic.test.ts` |
| End to end | The demo story in a real browser | `web/e2e/demo.spec.ts` |
