# Breaking Point

[![CI](https://github.com/AdilKhan1113/breaking-point/actions/workflows/ci.yml/badge.svg)](https://github.com/AdilKhan1113/breaking-point/actions/workflows/ci.yml)
![tests](https://img.shields.io/badge/tests-hypothesis%20%2B%20golden%20%2B%20e2e-blue)
![coverage](https://img.shields.io/badge/coverage-%E2%89%A590%25%20enforced-brightgreen)

**How many studies would have to be wrong for this conclusion to collapse, and how confident
should we be in it overall?**

Breaking Point maps an argument as a graph of studies, claims and logic gates, then applies
**fault-tree analysis**, the reliability engineering used for aircraft, nuclear plants and power
grids, to compute the exact probability the conclusion holds, its smallest failure scenarios, which
study matters most, and how much shared labs, datasets and methods should lower our confidence.

![The 60-second demo: the fictional demo opens at 79%, failing the top cut set collapses the conclusion, and turning up a shared-dataset flaw makes it a single-point cut set](docs/images/demo.gif)

> The demo map is **fictional**: Zentrolin, its studies, labs and panels do not exist.

## Why this matters

Many published findings fail to replicate, and conclusions often rest on several studies at once.
Two questions follow that intuition handles badly. *How fragile is this conclusion?* If one study
supports two lines of evidence, or several studies share a lab or a dataset, the argument can be
far less redundant than it looks. *Which study should we replicate next?* Not necessarily the
weakest one, but the one whose outcome would move our confidence most. Fault-tree analysis was
built for exactly these questions about engineered systems: which combinations of component
failures bring the system down (minimal cut sets), how likely that is when failures share a cause
(common-cause failures), and which component matters most (importance measures). Breaking Point
applies the same tools to evidence.

It measures how fragile an argument is **given the trust you put in**. It is not a truth meter.

## Quick start

Requirements: Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 22.

```bash
uv sync
```

```bash
uv run breakingpoint analyze examples/demo-zentrolin.yaml
```

```bash
uv run uvicorn api.main:app --reload
```

```bash
cd web && npm install && npm run dev
```

Then open http://localhost:5173 (the dev server proxies `/api` to the API on port 8000).

More from the command line:

```bash
uv run breakingpoint analyze examples/demo-zentrolin.yaml --fail S3 --shock dataset:panel-x=0.2
```

```bash
uv run breakingpoint analyze examples/textbook-cases.yaml --case bridge --json
```

```bash
uv run breakingpoint validate my-argument.yaml
```

## What it does

* **Exact probability** that the conclusion holds, from a reduced ordered **binary decision
  diagram** written from scratch: shared studies are counted once, never twice.
* **Breaking point**: every **minimal cut set** (the smallest groups of studies whose failure
  collapses the conclusion), found by two independent methods (the BDD and MOCUS), ranked by size
  and probability. Plus minimal path sets: the least evidence that would guarantee it.
* **Importance measures** per study (Birnbaum, criticality, Fussell–Vesely, risk achievement and
  reduction worth) and a **replication value**, the expected change in confidence from finding out
  whether the study holds, which drives **Replicate next**.
* **Correlated failures** as a common-cause shock model: studies from the same lab, dataset or
  method can fail together. The app always shows the independent and correlated figures side by
  side and states the gap in plain words.
* **What-if**: drag trust sliders, switch studies off (an observation: under correlation it also
  raises suspicion of their group-mates), click a cut set to watch the conclusion collapse.
* **Uncertainty**: give studies Beta priors and see the distribution of P(conclusion holds).
* **Editor**: edit the YAML with live validation, or add, remove and reconnect nodes; import and
  export; share the exact view as a link.
* Monte Carlo with Wilson intervals as an automatic fallback for maps too large for exact analysis.

## Writing an argument map

```yaml
version: 1
title: "Demo: Does the fictional compound Zentrolin improve memory?"
conclusion: { id: C, text: "…", gate: OR }        # either line is enough
claims:
  - { id: L1, text: "Lab experiments", gate: AND, supports: [C] }
  - { id: L2, text: "Field data", gate: KOFN, k: 2, supports: [C] }
studies:
  - { id: S1, text: "Lab study A", p: 0.8, groups: [lab:north], supports: [L1] }
  - { id: S5, text: "Field study E", p: 0.6, supports: [L2, L1] }   # shared by both lines
  # …
groups:
  lab:north: { shock: 0.10, text: "Same lab, same analysis pipeline" }
```

The format is defined by `schema/argument.schema.json`, generated from the Pydantic models.
`examples/` holds the fictional demo, small textbook cases with closed-form answers, and
`TEMPLATE-real-case.yaml`, a template for a real debate (the ego-depletion literature is suggested)
that contains only structure, guidance on choosing trust scores, and `TODO` values. The app
refuses to load it until you fill every value in from real sources.

## Limits

* Outputs are only as good as the trust scores entered.
* Coherent logic only: evidence can support, never contradict (no NOT gates).
* The shock model is one choice among several ways to model dependence, and its calibration caps
  how large a shock can be.
* Structure (which claims need which studies) is your judgement.
* This is "what if" analysis, not a truth meter.

See the Limits page in the app and [`docs/MATH.md`](docs/MATH.md).

## Architecture

```mermaid
flowchart LR
    Y[YAML map] --> M[model.py<br/>validate & compile]
    M --> C[correlation.py<br/>scenario & shock model]
    C --> B[exact.py + bdd.py<br/>one BDD per node]
    B --> K[cutsets.py<br/>Rauzy + ZDD · MOCUS]
    B --> I[importance.py]
    B --> U[uncertainty.py]
    M --> MC[montecarlo.py<br/>fallback]
    K & I & U & MC --> R[report.py]
    R --> CLI[CLI]
    R --> API[FastAPI] --> WEB[React + Cytoscape]
```

The BDD is the single source of truth for every exact number; brute force, MOCUS and Monte Carlo
exist to check it. Details in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the maths, with
derivations, in [`docs/MATH.md`](docs/MATH.md); design decisions in
[`docs/DECISIONS.md`](docs/DECISIONS.md) and [`docs/PLAN.md`](docs/PLAN.md).

## Tests

```bash
uv run pytest -m "not slow" --cov=breakingpoint
```

```bash
uv run pytest -m slow -s
```

```bash
cd web && npx vitest run && npx playwright test
```

* Golden tests against hand-derived closed forms (series, parallel, k-of-n, bridge network,
  shared support, the worked example) to 1e-12.
* Property-based tests (hypothesis) on random DAGs with shared nodes and mixed gates: BDD equals
  brute force on 500 graphs; monotonicity and bounds; cut sets equal brute force and MOCUS and are
  minimal; path sets intersect cut sets; importance measures against direct calculation;
  marginal preservation under the shock model; Monte Carlo coverage.
* API tests, a benchmark (40 studies in 59–226 ms through the HTTP layer on GitHub's CI runner;
  target 300 ms), front-end
  unit tests and a Playwright test of the demo story.
* CI (`.github/workflows/ci.yml`) runs ruff, `mypy --strict`, all of the above, and fails below
  90% coverage on `breakingpoint/`. It also builds the API's Docker image, starts it and analyses
  the demo map through it, so the deployment image is tested on every push.

## Deployment

The front end and the API deploy separately.

* **API on Render** (free tier): create a Blueprint from this repository; `render.yaml` builds the
  `Dockerfile`. Set `BREAKINGPOINT_CORS_ORIGINS` to the front end's URL.
* **Front end on Vercel or Netlify**: set the project root to `web/` (configs:
  `web/vercel.json`, `web/netlify.toml`) and the environment variable `VITE_API_URL` to the API's
  URL.

**Cold starts:** free instances on Render spin down after a period of inactivity, so the first
request after a quiet spell can take up to a minute while the service wakes. The app shows a
"waking up the analysis server" notice during that time; later requests are fast.

## Project layout

```
breakingpoint/   core library (no web code)       api/        FastAPI app
web/             React + TypeScript + Vite         examples/   demo, textbook cases, template
tests/           unit, property, golden, API       schema/     generated JSON Schema
docs/            PLAN, DECISIONS, MATH, ARCHITECTURE, INTERVIEW-NOTES, images
```

## Licence

MIT.
