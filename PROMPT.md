# Build prompt: Breaking Point

> Paste everything below into your coding agent, or save it as `PROMPT.md` at the root of an empty repository. It is written to be followed as-is.

---

## 0. Your role and how to work

You are a senior software engineer with a strong background in probability, graph algorithms and reliability engineering. You are building a **portfolio-grade** open-source project from an empty repository. The owner is a recent IT graduate who will present the project to employers, so the code, tests, docs and demo all need to show careful thinking. Clever-but-unexplained code is not wanted.

Working rules:

1. **Read this whole document before writing any code.** Then write `docs/PLAN.md`: your milestone plan, the risks you see, and any part of this spec you think is wrong, with your reasoning. After that, start Milestone 1. Don't wait for approval unless something in this spec makes a milestone impossible.
2. **Work one milestone at a time** (Section 9). Finish each milestone's acceptance criteria, run the full test suite, and make a commit before moving on. Never leave the main branch with failing tests.
3. **Correctness first.** Write the mathematical core in pure Python with no clever shortcuts. Every formula must have a test that checks it against an independent method (brute force or hand calculation).
4. **Never invent facts.** Do not make up study titles, authors, DOIs, effect sizes or replication results. Real-world data goes only into clearly marked template files with `TODO` fields for the owner to fill in (Section 7).
5. **Ask only when blocked.** For small choices, pick the sensible option, record it in `docs/DECISIONS.md` (one line: decision and reason), and carry on.
6. Use clear commit messages: `core: add BDD probability evaluation`, `ui: study toggle panel`, and so on.

---

## 1. What we are building

**Breaking Point** answers one question about any argument:

> *"What is the smallest set of studies that would have to be wrong for this conclusion to collapse, and how confident should we be in the conclusion overall?"*

The user maps an argument as a graph:

- A **Conclusion** at the top.
- **Claims** in the middle, combined with logic gates: a claim needs *all* its supports (AND), *any one* of them (OR), or *at least k of n* (k-of-n).
- **Studies** at the bottom. Each study has a probability that its finding holds, plus metadata (lab, dataset, method) that shows which studies might fail together.

The app then:

1. Computes the **probability that the conclusion holds**, exactly where possible.
2. Finds every **minimal cut set**: the smallest groups of studies whose failure brings the conclusion down. The size of the smallest one is the argument's **breaking point number**.
3. Ranks studies by **importance**: which study matters most, and which one is most worth replicating next.
4. Models **correlated failures**: studies from the same lab or dataset can fail together, and naive multiplication overstates confidence. Showing the gap between the independent and correlated results is the centrepiece of the project.
5. Lets users **switch studies off** and drag trust sliders, with the whole graph updating live.

The core idea is to apply **fault-tree analysis** (the reliability engineering used for aircraft, nuclear plants and power grids) to scientific arguments. Say this clearly in the README.

---

## 2. Formal model (implement exactly this)

### 2.1 Structure

- The argument is a **directed acyclic graph** (DAG). Reject cycles with a clear error that names the cycle.
- Node types:
  - `study`: a basic event. Field `p` is in [0, 1] and is the probability the finding **holds**.
  - `claim`: a gate with `gate ∈ {AND, OR, KOFN}` and, for KOFN, an integer `k` with 1 ≤ k ≤ number of children.
  - `conclusion`: exactly one node; it is also a gate.
- Edges point from a supporting node to the node it supports.
- A node may support several parents. **Shared nodes are normal and are the main reason naive multiplication is wrong.** The engine must handle them exactly.
- The model is **coherent** (monotone): no NOT gates and no "this study contradicts that claim" edges. A study holding can never make the conclusion less likely. Write this limitation down in `docs/MATH.md` and in the app's "Limits" panel.

### 2.2 Structure function

Let `x_i ∈ {0, 1}` be 1 if study i holds. Each gate gives a Boolean:

- AND = all children hold
- OR = at least one child holds
- KOFN = at least k children hold

The conclusion's value `φ(x)` is the **structure function**. Everything else is a calculation on `φ`.

### 2.3 Failure view

Reliability engineering usually reasons about failures, so do the same. Study i **fails** with probability `q_i = 1 − p_i`. The **top event** is "the conclusion fails". Report both P(conclusion holds) and P(conclusion fails); the UI shows "holds".

### 2.4 Exact probability: Binary Decision Diagram (implement from scratch)

- Implement a **reduced ordered BDD** with a unique table (hash-consing) and memoised `apply`/`ite`. Do not use a BDD library. Writing it yourself is a key portfolio point.
- Build the BDD for `φ` bottom-up through the DAG, memoising per node so shared subgraphs are built once.
- Compute probability by recursion over the BDD with memoisation: `P(node) = p_v · P(high) + (1 − p_v) · P(low)`.
- Variable ordering: default to a depth-first order from the conclusion (studies first met get lower indices). Make the ordering pluggable, and document why ordering matters for BDD size.
- Report the BDD's node count in the API response. Over a size limit (default 200,000 nodes), stop and fall back to Monte Carlo with a clear message.

### 2.5 Brute-force oracle (tests only)

- Enumerate all 2^n study states for n ≤ 16 and sum the probabilities of the states where `φ = 1`.
- Use it in tests to check the BDD on random DAGs. **It must never be used in the product path.**

### 2.6 Monte Carlo

- Sample study states, evaluate `φ`, and estimate the probability.
- Report a **95% Wilson score interval**, the number of samples and the seed. Default 100,000 samples and a fixed seed, so results are reproducible.
- Vectorise with NumPy: evaluate gates over arrays of samples, not one sample at a time.
- Test: on random DAGs, the exact result must fall inside the Monte Carlo interval in at least 93 of 100 runs. Use a fixed seed list so the test is deterministic.

### 2.7 Minimal cut sets and path sets

- **Cut set**: a set of studies whose joint failure makes the conclusion fail. **Minimal**: no proper subset is a cut set.
- **Path set**: a set of studies whose joint holding guarantees the conclusion. Minimal path sets are the "minimum evidence needed".
- Compute minimal cut sets from the BDD (the standard minimal-solutions algorithm on the failure BDD). Also implement **MOCUS** (top-down gate expansion with absorption) as an independent second method, and test that both agree.
- KOFN gates expand to the OR of AND-combinations of failures: a KOFN gate **fails** when at least `n − k + 1` children fail.
- **Breaking point number** = size of the smallest minimal cut set.
- Rank cut sets by size, then by probability (the product of failure probabilities under independence; under the correlated model, the probability that all of them fail jointly).
- Cap the list (default 500) and report if it was truncated.

### 2.8 Importance measures

For each study i, with `P = P(conclusion holds)`, `P₁ = P(holds | i holds)` and `P₀ = P(holds | i fails)` (both from the BDD by fixing the variable):

| Measure | Formula | Plain meaning shown in the UI |
|---|---|---|
| Birnbaum | `I_B = P₁ − P₀` | How much the conclusion swings on this study |
| Criticality | `I_C = I_B · q_i / (1 − P)` | Given the conclusion failed, how likely this study was the reason |
| Fussell–Vesely | P(some cut set containing i has failed) / P(conclusion fails) | Share of failure risk involving this study |
| Risk Achievement Worth | `(1 − P₀) / (1 − P)` | How much worse things get if this study is proven wrong |
| Risk Reduction Worth | `(1 − P) / (1 − P₁)` | How much better things get if this study is confirmed |
| **Replication value** | `2 · p_i · (1 − p_i) · I_B` | Expected change in our confidence from finding out whether this study holds |

The replication value is the expected absolute change in P from learning study i's true state. Derive it in `docs/MATH.md`:
P = p·P₁ + (1−p)·P₀, so P₁ − P = (1−p)·I_B and P₀ − P = −p·I_B. The expected absolute change is therefore p(1−p)·I_B + (1−p)p·I_B = 2p(1−p)·I_B.
Test it against direct calculation. This measure drives the app's **"Replicate next"** recommendation.

Handle division by zero (for example P = 1) by returning `null` with a reason, never `inf` or `NaN` in the JSON.

### 2.9 Correlated failures: common-cause shocks

This is the centrepiece. Use a **common-cause shock model**, because it keeps every algorithm above exact and unchanged:

- Studies can belong to one or more **correlation groups** (for example `lab:smith`, `dataset:mturk-2014`, `method:self-report`).
- Each group g has a **shock probability** `s_g`: the chance of a flaw that breaks every study in the group at once (a bad dataset, a lab-wide analysis error).
- Study i fails if its **own** independent failure happens **or** any of its groups' shocks happens.
- **Keep the study's overall reliability unchanged**, so that comparing the independent and correlated results is fair. Choose the own-reliability `r_i` so that
  `r_i · ∏_{g ∋ i} (1 − s_g) = p_i`, which gives `r_i = p_i / ∏_{g ∋ i} (1 − s_g)`.
  This requires `∏(1 − s_g) ≥ p_i`. If a shock setting breaks that, reject it with a message naming the study and the largest allowed shock.
- Implementation: add each shock as an extra basic event (variable) and rewrite each study as `own_i AND (NOT shock for every group)`. In failure terms, the study fails = own fails OR any shock happens. Shocks then appear in cut sets on their own, as in "one flaw in dataset X brings the conclusion down". Shock events are shown in the UI as dashed nodes.
- The API and UI always show **both** numbers side by side: P(holds) assuming independence, and P(holds) with correlation. The UI states the gap in plain words, for example: *"Treating these studies as independent overstates confidence by 11 points."*
- Provide one global "correlation strength" slider that scales all `s_g` together, plus a slider per group.

### 2.10 Uncertainty about the trust scores (stretch goal, Milestone 6)

Users rarely know `p_i` exactly. Optionally let each study carry a **Beta(α, β)** distribution instead of a point value. Then run two-level sampling: draw every `p_i`, compute the exact P with the BDD, and repeat 2,000 times. Show a histogram and the 5th–95th percentile band of P(conclusion holds).

---

## 3. Input format

Argument maps are YAML files validated by a JSON Schema (`schema/argument.schema.json`). Use Pydantic v2 models in Python and generate the JSON Schema from them, so the two can't drift apart.

```yaml
version: 1
title: "Demo: Does the fictional compound Zentrolin improve memory?"
description: "Fictional example for demonstrating the engine. Not real research."
conclusion:
  id: C
  text: "Zentrolin improves short-term memory in adults"
  gate: OR            # either line of evidence is enough
claims:
  - id: L1
    text: "Lab experiments show the effect"
    gate: AND
    supports: [C]
  - id: L2
    text: "Field data show the effect"
    gate: KOFN
    k: 2
    supports: [C]
studies:
  - id: S1
    text: "Lab study A (fictional)"
    p: 0.8
    groups: [lab:north, method:self-report]
    supports: [L1]
  - id: S2
    text: "Lab study B (fictional)"
    p: 0.8
    groups: [lab:north]
    supports: [L1]
  - id: S3
    text: "Field study C (fictional)"
    p: 0.7
    groups: [dataset:panel-x]
    supports: [L2]
  - id: S4
    text: "Field study D (fictional)"
    p: 0.75
    groups: [dataset:panel-x]
    supports: [L2]
  - id: S5
    text: "Field study E (fictional)"
    p: 0.6
    groups: []
    supports: [L2, L1]   # shared: supports both lines
groups:
  lab:north: { shock: 0.10, text: "Same lab, same analysis pipeline" }
  dataset:panel-x: { shock: 0.15, text: "Same survey panel" }
  method:self-report: { shock: 0.05, text: "Self-reported memory measures" }
```

Optional study fields: `citation` (free text), `doi`, `url`, `notes`, `beta: {alpha, beta}`. Validation must catch: unknown ids, duplicate ids, cycles, KOFN with an invalid k, p outside [0, 1], a group used but not defined, a node that doesn't lead to the conclusion (warning), and a claim with no supports (error).

---

## 4. Tech stack and repository layout

- **Core engine:** Python 3.12, pure Python plus NumPy, fully type-hinted. No heavy dependencies, so it could later run in the browser through Pyodide.
- **API:** FastAPI with Pydantic v2.
- **Frontend:** React + TypeScript + Vite. Use **Cytoscape.js** with the `dagre` layout for the graph, and **KaTeX** for formulas on the "How it works" page. Use plain CSS modules or Tailwind; no component-library bloat.
- **Tooling:** `uv` for Python dependencies; `ruff` (lint and format); `mypy --strict` on `breakingpoint/`; `pytest` with `hypothesis`; `vitest` and Playwright for the frontend; GitHub Actions CI running everything on each push.
- **Package name:** `breakingpoint` (not `breakpoint`, which clashes with Python's built-in `breakpoint()`).

```
breaking-point/
├── breakingpoint/              # core library, no web code
│   ├── model.py                # Pydantic models, validation, DAG checks
│   ├── structure.py            # structure function φ, vectorised evaluation
│   ├── bdd.py                  # ROBDD: unique table, ite/apply, probability
│   ├── exact.py                # BDD-based P, conditional P, size guard
│   ├── montecarlo.py           # sampling and Wilson intervals
│   ├── cutsets.py              # minimal cut/path sets: BDD method and MOCUS
│   ├── importance.py           # all measures in 2.8
│   ├── correlation.py          # shock model rewrite (2.9)
│   ├── uncertainty.py          # Beta two-level sampling (stretch)
│   ├── report.py               # assemble one analysis result object
│   └── cli.py                  # `breakingpoint analyze file.yaml`
├── api/main.py                 # FastAPI app
├── web/                        # React app
├── examples/
│   ├── demo-zentrolin.yaml     # fictional, fully filled
│   ├── textbook-cases.yaml     # small hand-checkable graphs used in docs
│   └── TEMPLATE-real-case.yaml # real-world template with TODOs (Section 7)
├── tests/                      # unit, property-based and golden tests
├── schema/argument.schema.json
├── docs/
│   ├── PLAN.md  DECISIONS.md  MATH.md  ARCHITECTURE.md
│   └── images/                 # screenshots and GIF for the README
├── .github/workflows/ci.yml
└── README.md
```

---

## 5. API

- `POST /analyze`: body is an argument map (JSON) plus options `{mode: "exact"|"montecarlo"|"auto", samples, seed, correlation_scale, failed_studies: [ids], overrides: {id: p}}`. It returns one result object:
  - `p_holds_independent`, `p_holds_correlated`, `method_used`, `bdd_nodes`, `mc_interval` (when sampled)
  - `breaking_point_number`, `min_cut_sets` (each with members, size and probability), `min_path_sets`, `truncated`
  - `importance`: per study, every measure in 2.8, plus the rank by replication value
  - `node_probabilities`: P(holds) for **every** node, so the UI can colour the whole graph. Compute it with one BDD per node root, reusing the shared unique table.
  - `warnings`: a list of plain-English strings
- `POST /validate`: returns the validation errors and warnings only.
- `GET /examples` and `GET /examples/{name}`.
- Target response time is under 300 ms for maps of up to 40 studies on a laptop. Add a benchmark test that checks it (marked `slow`).

---

## 6. Frontend: what the user sees

Design principles: calm, legible, explanatory. Someone with no reliability background should understand the main screen within 30 seconds.

**Main view (three regions):**

1. **Graph (centre).** Layout runs top-down, with the conclusion at the top. Nodes are coloured on a single sequential scale by P(holds), with the number printed on each node; don't rely on colour alone. Gate type shows as a small badge (AND / OR / 2-of-3). Shock events are dashed nodes linked to their studies. Clicking a study toggles it "failed": it turns grey and struck through, and everything recomputes and animates. Hovering a node highlights its path to the conclusion.
2. **Left panel: the evidence.** A list of studies with a trust slider each (0–1, step 0.01), a "fail this study" switch, and group chips. Below that sit the correlation groups, each with a shock slider, and the global correlation-strength slider.
3. **Right panel: the verdict.**
   - Large: **P(conclusion holds)**, with the correlated figure, the independent figure and the gap sentence.
   - **Breaking point:** "This conclusion collapses if **2** studies fail", followed by the top five minimal cut sets as clickable chips. Clicking one fails those studies in the graph so the user sees the collapse.
   - **Replicate next:** the top three studies by replication value, each with a one-line plain-English reason generated from the measures.
   - An expandable table of every importance measure, with tooltips that use the plain meanings from 2.8.

**Other pages and features:**
- **"How it works"**: an explanation of the maths with KaTeX formulas, built around one small worked example the reader can check by hand. Use the two-lines-of-evidence example: two independent lines, each needing two studies at 0.8. Each line holds at 0.64, and the conclusion holds at 1 − 0.36² = 0.8704. Then show how adding a shared lab shock lowers it.
- **"Limits"**: honest caveats. The outputs are only as good as the trust scores entered; the model is coherent only (no contradicting evidence); the shock model is one choice among several; this is "what if" analysis, not a truth meter.
- **Editor**: edit the YAML in a side panel (Monaco or CodeMirror) with live validation, plus the option to add, remove and reconnect nodes in the graph. Import and export YAML. Save to `localStorage` as a convenience only, inside try/catch.
- **Shareable state**: the current map compressed into the URL hash (lz-string), so a link reproduces the exact view.
- **Accessibility**: full keyboard navigation for the panels, WCAG AA contrast, `prefers-reduced-motion` respected, and a text summary of the graph for screen readers.
- Responsive down to tablet width. On phones, show the verdict panel and a simplified list view instead of the graph.

---

## 7. Data and honesty

- `examples/demo-zentrolin.yaml` is **fictional** and labelled as such in its title, description and every study name. It is the default example.
- `examples/textbook-cases.yaml` holds tiny graphs (a series system, a parallel system, a 2-of-3 system, a bridge network) whose answers are known in closed form. Use them in docs and golden tests.
- `examples/TEMPLATE-real-case.yaml` is a real-world template **with no invented content**. Structure it for a real debate such as the ego-depletion literature in psychology: claim placeholders, study entries with `citation: TODO`, `doi: TODO`, `p: TODO`, and comments explaining how the owner should choose trust scores (for example from pre-registration status, sample size, whether a replication was attempted and its outcome). The owner fills this in by hand from real sources. The app must refuse to load a file that still contains `TODO` values, with a friendly message.
- Never ship real names or real papers that you generated yourself.

---

## 8. Testing (the quality bar)

- **Unit tests** for every module.
- **Golden tests**: every case in `textbook-cases.yaml` matches its closed-form answer to 1e-12.
- **Property-based tests (hypothesis)** on randomly generated DAGs (up to 14 studies, mixed gates, shared nodes, random groups):
  - BDD probability = brute-force oracle (to 1e-12).
  - Monotonicity: raising any `p_i` never lowers P(holds).
  - Bounds: 0 ≤ P ≤ 1; with every `p_i = 1`, P = 1; with every `p_i = 0`, P = 0.
  - Every reported cut set is a cut set, and is minimal (removing any member breaks it). The BDD method and MOCUS return the same sets.
  - Every minimal path set intersects every minimal cut set.
  - Birnbaum importance equals `P₁ − P₀` computed by two separate BDD evaluations.
  - The replication value matches a direct expected-absolute-change calculation.
  - Shock model: each study's marginal reliability equals its `p_i` (check by brute force on the augmented model); with all shocks at 0, the correlated result equals the independent one.
  - Monte Carlo coverage, as in 2.6.
- **API tests** with FastAPI's TestClient. **Frontend**: vitest for logic, plus one Playwright end-to-end test that loads the demo, fails a cut set and checks that the conclusion drops.
- Coverage of at least 90% on `breakingpoint/`. CI fails below that.

---

## 9. Milestones and acceptance criteria

**M1 — Model and exact engine.** Models, validation, DAG checks, the structure function, the BDD, exact probability, the brute-force oracle and the CLI. *Done when:* `breakingpoint analyze examples/demo-zentrolin.yaml` prints P(holds), golden tests pass, and the property test "BDD = brute force" passes 500 examples.

**M2 — Cut sets, path sets, importance.** Both cut-set methods, path sets, all measures in 2.8 and the replication value. *Done when:* all related property tests pass and the CLI prints the breaking point number, the top cut sets and a "replicate next" list.

**M3 — Correlation and Monte Carlo.** The shock model and the vectorised Monte Carlo with Wilson intervals, plus the auto-fallback. *Done when:* marginal preservation and the coverage tests pass, and the CLI shows the independent and correlated figures side by side.

**M4 — API.** FastAPI endpoints, per-node probabilities and the performance benchmark. *Done when:* API tests pass and the benchmark meets 300 ms at 40 studies.

**M5 — Frontend.** The main view, the editor, toggling studies, sliders, clickable cut sets, URL sharing, and the How it works and Limits pages. *Done when:* the Playwright test passes and a new user can run the demo story in Section 10 without instructions.

**M6 — Polish and stretch.** Beta uncertainty (2.10), the screen-reader summary, final docs, README GIF and deployment (frontend on Vercel or Netlify, API on Render or Fly.io; document free-tier cold starts in the README). *Done when:* the live URL works and the README is complete.

---

## 10. The 60-second demo story (design the UI around this)

1. The page opens on the fictional demo: *"78% confident."*
2. The verdict says: *"Breaking point: 2 studies. Treating them as independent overstates confidence by 9 points."* (Numbers are illustrative; use whatever the engine computes.)
3. The user clicks the top cut set, two studies fail, and the conclusion drops to red.
4. The user resets, turns the "dataset:panel-x" shock up and watches one dashed shock node become a **single-point cut set**.
5. "Replicate next" names one study and explains why in one sentence.

If those five steps aren't obvious and satisfying, the UI isn't finished.

---

## 11. Documentation

- **README.md**: a one-line pitch, a GIF of the demo story, why this matters (a short paragraph on replication problems and how fault-tree analysis helps), quick start (`uv sync`, `uv run breakingpoint analyze …`, `npm run dev`), a feature list, the Limits section, architecture in one diagram, and the test and CI badges.
- **docs/MATH.md**: every definition and formula from Section 2, with short derivations (the replication value and the shock-model calibration in full), the worked example, BDD ordering notes, and references to standard reliability texts by name only. Do not fabricate specific page numbers or quotes.
- **docs/ARCHITECTURE.md**: modules, data flow, and why the BDD is the single source of truth.
- Docstrings on every public function, stating its inputs, outputs and complexity.

---

## 12. Out of scope (don't build these)

- Automatic extraction of claims and studies from papers or PDFs.
- User accounts, databases, collaboration, payments.
- Non-coherent logic (contradicting evidence, NOT gates). Mention it as future work only.
- Any claim in the UI that the app measures "truth". It measures how fragile an argument is, given the trust you put in.

---

## 13. Final deliverables checklist

- [ ] All milestones complete, CI green, coverage ≥ 90% on the core
- [ ] The demo story in Section 10 works on the live URL
- [ ] README with GIF, MATH.md, ARCHITECTURE.md, DECISIONS.md
- [ ] Fictional demo, textbook cases and a TODO-only real-case template
- [ ] No invented citations anywhere in the repository
- [ ] A short `docs/INTERVIEW-NOTES.md`: five talking points the owner can use to explain the project's hardest technical decisions (BDD vs enumeration, why the shock model keeps algorithms exact, the replication-value derivation, MOCUS as a cross-check, handling shared nodes)
