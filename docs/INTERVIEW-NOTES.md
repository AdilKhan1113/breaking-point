# Interview notes

Five talking points on the hardest technical decisions, each with the one-sentence version, the
detail, and the evidence in the repository.

## 1. Why a BDD instead of enumerating states

**One sentence:** enumerating every combination of study outcomes is exact but costs 2ⁿ, while a
reduced ordered BDD is exact too and, for argument-shaped graphs, stays small enough to answer in
milliseconds.

* Forty studies means 2⁴⁰ ≈ 10¹² states; enumeration is only usable as a test oracle (n ≤ 18).
* A BDD shares every repeated sub-argument and reads off P with one Shannon-expansion step per
  node. The same diagram yields per-node probabilities, cut sets, path sets and importance.
* The catch is variable order: an OR of n two-study lines has 2n nodes under depth-first order and
  2ⁿ⁺¹ − 2 under the "all first studies, then all second studies" order. On the 40-study benchmark
  maps, depth-first stays under ~2,100 nodes while file order passes 400,000. Hence a pluggable
  order with depth-first as the default, a size guard, and a Monte Carlo fallback.
* Evidence: `breakingpoint/bdd.py` (written from scratch), `tests/test_exact.py` (BDD = brute force
  on 500 random DAGs; the ordering test).

## 2. Why the shock model keeps every algorithm exact

**One sentence:** instead of bolting a correlation matrix onto the maths, each shared flaw becomes
one more independent basic event, so the correlated model is just a bigger instance of the same
problem.

* Study i holds iff its own event holds and no group it belongs to was shocked:
  `X_i = O_i ∧ N_g1 ∧ N_g2 …`. All events are independent, so the BDD, cut-set and importance
  algorithms apply unchanged, and a shock can appear in a cut set on its own ("one bad dataset
  brings it down").
* I used "no shock" events rather than the spec's `NOT shock`, which keeps φ monotone; Rauzy's
  algorithm and MOCUS both require that.
* Calibration `r_i = p_i / ∏(1 − s_g)` keeps each study's overall trust fixed so the comparison is
  fair. It also *bounds* the effect: a shock can't exceed 1 − p, so with trust values of 0.6–0.8 the
  gap is a few points. I left the engine honest and adjusted the fictional demo rather than inflate
  the number (PLAN.md, S12).
* Correlation isn't always bad news: inside an AND line, studies that fail together also hold
  together, so P can go *up*. The UI phrases the gap with its sign.
* Evidence: `breakingpoint/correlation.py`; marginal preservation and BDD = brute force on the
  augmented model in `tests/test_correlation.py`.

## 3. The replication-value derivation, and the bug the tests found in it

**One sentence:** the expected absolute change in confidence from learning whether a study holds is
2·p·(1 − p)·|I_B|, which rewards studies that are both uncertain and pivotal.

* From P = p·P₁ + (1 − p)·P₀: confirming moves P by (1 − p)·I_B, refuting by −p·I_B; weighting by
  their probabilities gives 2p(1 − p)·|I_B|.
* The spec wrote 2p(1 − p)·I_B, assuming I_B ≥ 0. That holds without observations (positive
  association), but hypothesis found a counterexample once a failure is observed under the shock
  model: *explaining away*. If S0 (groups g0, g1) failed and S5 (g0 only) holds, the g1 shock
  becomes the likelier culprit, so S5 holding *lowers* P. Hence |I_B|, and a regression test.
* Under correlation, "P given the study holds" has to be a conditional probability, not "fix the
  variable" (a study is several variables). Conditioning keeps the derivation valid and gives the
  honest answer: refuting one lab's study makes its other studies more suspect.
* Evidence: `breakingpoint/importance.py`, `docs/MATH.md` §4.1,
  `tests/test_importance.py::test_explaining_away_can_make_birnbaum_negative`.

## 4. MOCUS as a cross-check

**One sentence:** the BDD path for cut sets is clever, so I implemented the textbook method too and
made the tests demand that both, and brute force, agree.

* BDD path: dualise φ, run Rauzy's minimal-solutions algorithm, store the family as a ZDD.
* MOCUS: expand gates top-down; a k-of-n gate *fails* when n − k + 1 children fail, so it expands
  into every (n − k + 1)-combination; absorb non-minimal sets at the end.
* They share no code. Property tests compare them on random DAGs with shared nodes and mixed gates,
  under correlation and after observed failures; brute force adds a third opinion on small graphs.
* MOCUS earns its keep twice: order-truncated MOCUS lists cut sets in the Monte Carlo fallback,
  where it is exact up to the order (tested).
* The cross-checking culture paid off elsewhere too: hypothesis found a zero-probability cut set
  that my best-first ranking pruned (now pruned structurally, not by bound).
* Evidence: `breakingpoint/cutsets.py`, `tests/test_cutsets.py`.

## 5. Handling shared nodes

**One sentence:** a study that supports two claims must count once, not twice, and getting that
right is the whole point of the tool.

* Naive multiplication treats the two paths through a shared study as independent. In the textbook
  "shared support" case it reports 0.7448 when the truth is 0.644.
* The engine builds each node's BDD once, bottom-up in topological order, and reuses it wherever the
  node is referenced. Shared studies become shared sub-diagrams, which is exact by construction.
* The front end, the importance measures and the cut sets inherit this, because they all read the
  same diagrams.
* Performance on realistic maps came from algorithms rather than micro-optimisation: one-pass BDD
  derivatives for all cofactors, conditioning on the common causes (a 2ᵏ mixture in NumPy), and
  best-first search over the ZDD for exact top-k cut sets. That took the worst 40-study map from
  1.8 s to under 0.25 s.
* Evidence: `breakingpoint/exact.py`, `examples/textbook-cases.yaml` (shared-support and bridge
  cases), `tests/test_api.py::test_benchmark_40_studies_under_300ms`.
