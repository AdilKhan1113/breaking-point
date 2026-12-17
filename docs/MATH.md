# The mathematics of Breaking Point

This document defines every quantity the engine reports, derives the non-obvious ones, and
explains the algorithms. Section numbers in brackets (§2.4) refer to `PROMPT.md`.

## 1. The model

An argument map is a **directed acyclic graph** (DAG). Edges point from a supporting node to
the node it supports.

* A **study** is a *basic event*. Its trust score $p_i \in [0, 1]$ is the probability that its
  finding holds.
* A **claim** (and the single **conclusion**) is a *gate*. Every gate is a **threshold gate**:
  it holds when at least $t$ of its $n$ children hold, with $t = n$ for AND, $t = 1$ for OR and
  $t = k$ for k-of-n.
* A node may support several parents. Such **shared nodes** are why naive multiplication is
  wrong: it treats the two paths through a shared study as independent, counting it twice.

Write $x_i = 1$ if study $i$ holds. Evaluating the gates bottom-up gives one Boolean function of
the study states, the **structure function** $\varphi(x)$: 1 when the conclusion holds.

**Coherence.** Every gate is monotone (making a child hold never makes the gate fail), so
$\varphi$ is monotone: a study holding can never make the conclusion less likely. This rules out
NOT gates and "this study contradicts that claim" links. It is a real limitation: arguments that
weigh evidence for and against are out of scope (see the Limits page). Monotonicity is what
makes minimal cut and path sets well defined and is assumed by every algorithm below.

**Failure view.** Reliability engineering reasons about failures. Study $i$ fails with
probability $q_i = 1 - p_i$; the **top event** is "the conclusion fails". With $y_i = 1 - x_i$
meaning "study $i$ failed", the **failure function** is the *dual* of $\varphi$:

$$\psi(y) = 1 - \varphi(1 - y).$$

It is also monotone, and the engine reports both $P = P(\varphi = 1)$ and $Q = 1 - P$.

## 2. Exact probability with a binary decision diagram (§2.4)

### 2.1 ROBDD

A **binary decision diagram** represents a Boolean function as a DAG whose internal nodes test
one variable and branch to a `lo` child (variable = 0) and a `hi` child (variable = 1); the
leaves are 0 and 1. With a fixed variable order and two reduction rules,

1. no node has `lo == hi` (the test would be redundant), and
2. no two nodes have the same `(var, lo, hi)` (enforced by a hash table, the *unique table*),

the diagram is **canonical**: equal functions get the same node. `breakingpoint/bdd.py`
implements this from scratch. Every operation is built on `ite(f, g, h)` ("if f then g else h"),
computed by recursion on the top variable and memoised in a computed table, so each distinct
sub-problem is solved once (Bryant's algorithm). AND, OR and NOT are `ite(f, g, 0)`,
`ite(f, 1, g)` and `ite(f, 0, 1)`. A k-of-n gate uses the recurrence

$$T(i, k) = \text{ite}\big(f_i,\ T(i+1, k-1),\ T(i+1, k)\big),\qquad T(\cdot, 0) = 1,\quad T(i, k) = 0 \text{ if } k > n - i,$$

memoised on $(i, k)$: $O(nk)$ calls to `ite`.

### 2.2 Building bottom-up

Nodes are visited in topological order (children first). A study's BDD is its variable; a
gate's BDD is the threshold function of its children's BDDs. Each node's BDD is built once and
kept, so a shared study or claim is not duplicated, and every node of the argument gets an exact
BDD (used for the per-node probabilities that colour the graph).

### 2.3 Probability

Variables are independent, so Shannon expansion gives

$$P(f) = p_v\, P(f \mid x_v = 1) + (1 - p_v)\, P(f \mid x_v = 0),$$

evaluated by recursion over the BDD with one memo entry per node: $O(|f|)$.

### 2.4 Why the variable order matters

The same function can have BDDs of very different sizes under different orders. The classic
example is an OR of $n$ two-study lines, $(x_1 \wedge y_1) \vee \dots \vee (x_n \wedge y_n)$:

| Order | BDD size (measured, $n = 8$) | Growth |
|---|---|---|
| $x_1, y_1, x_2, y_2, \dots$ (depth-first from the conclusion) | 16 | $2n$ |
| $x_1, \dots, x_n, y_1, \dots, y_n$ (file order in this example) | 510 | $2^{n+1} - 2$ |

The second order forces the diagram to remember which $x$'s held before it sees any $y$.
`tests/test_exact.py::test_variable_order_changes_bdd_size` checks both sizes. The default is a
**depth-first order from the conclusion**, which keeps the studies of one sub-argument together;
`bfs` and `declared` are the pluggable alternatives (`--ordering`). On the 40-study benchmark
maps, depth-first BDDs have at most about 2,100 nodes, while file order exceeds 400,000 on some.

**Size guard.** If the unique table passes 200,000 nodes the engine stops; in `auto` mode it
falls back to Monte Carlo (§7) and says so.

### 2.5 The brute-force oracle (§2.5)

`tests/oracle.py` enumerates all $2^n$ study states for $n \le 18$ and sums the probabilities of
those with $\varphi = 1$. It lives in `tests/`, is never imported by `breakingpoint/` (a test
checks this), and checks the BDD on 500 random DAGs to $10^{-12}$.

### 2.6 Observed failures

Marking studies as failed is an *observation*: the evidence $E = \bigwedge_{i \in F} \neg X_i$.
Every reported probability is then $P(f \mid E) = P(f \wedge E)/P(E)$, computed exactly with one
BDD conjunction. Under independence this equals setting those $p_i$ to 0. Under the shock model
it also raises the probability of the failed studies' shared flaws (§5.4).

## 3. Minimal cut sets and path sets (§2.7)

A **cut set** is a set of studies whose joint failure brings the conclusion down; it is
**minimal** if no proper subset is a cut set. A **path set** is a set of studies whose joint
holding guarantees the conclusion. Minimal cut sets are the minimal solutions of $\psi$; minimal
path sets are the minimal solutions of $\varphi$. Every minimal path set intersects every minimal
cut set (otherwise some state would make the conclusion both hold and fail).

The **breaking point number** is the size of the smallest minimal cut set.

### 3.1 From the BDD: Rauzy's minimal-solutions algorithm

The failure BDD is the dual of $\varphi$'s, obtained in $O(|\varphi|)$ by swapping each node's
children and the two leaves. For a monotone $f = \text{ite}(x, f_1, f_0)$ (so $f_0 \le f_1$):

* minimal solutions without $x$ are exactly the minimal solutions of $f_0$;
* $S \cup \{x\}$ is a minimal solution iff $S$ is a minimal solution of $f_1$ and $S$ contains
  no minimal solution of $f_0$ (otherwise $x$ would be unnecessary).

$$\text{minsol}(f) = \text{minsol}(f_0)\ \cup\ \big\{\{x\} \cup S : S \in \text{minsol}(f_1) \setminus^{\supseteq} \text{minsol}(f_0)\big\}$$

where $A \setminus^{\supseteq} B$ keeps the sets of $A$ that contain no set of $B$. The result is
stored as a **ZDD** (zero-suppressed decision diagram, Minato), a BDD variant for families of
sets in which a node whose `hi` child is the empty family is removed. ZDDs give exact counts,
counts per size, and enumeration of the sets of one size in time proportional to the output.

**After observed failures**, the reported cut sets are those of what remains: $\varphi$ with the
failed studies fixed to "failed". They answer "what else must fail?"; a cut set of size 0 means
the conclusion has already collapsed.

### 3.2 Independent check: MOCUS

MOCUS (Fussell and Vesely) expands gates top-down. In failure terms an AND gate (needs all) fails
when *any* child fails, so it splits a candidate set into one set per child; an OR gate fails
when *all* children fail, so it replaces itself by all children; a k-of-n gate **fails when at
least $n - k + 1$ children fail**, so it expands into every $(n-k+1)$-combination of its children.
Absorption then removes non-minimal sets. MOCUS shares no code with the BDD path; tests check
that both, and brute force, give identical families on random DAGs, also under correlation and
after observed failures.

**Order truncation** (used in the Monte Carlo fallback): drop candidates with more than $m$
basic events. Expansion never removes events from a candidate, so every minimal cut set of size
$\le m$ is still found exactly (tested).

### 3.3 Ranking and truncation

Cut sets are ranked by size, then by probability (the probability that *all* members fail), then
by id. The top 500 are found by **best-first search over the ZDD**: a dynamic programme gives,
for each ZDD node and remaining size $k$, an upper bound on the product of failure probabilities
any completion can reach, $M(z, k) = \max\big(M(\text{lo}, k),\ q_v M(\text{hi}, k-1)\big)$. A search
state's priority is (product so far) × $M$, which never underestimates, so the first finished
set popped from the max-heap is the most probable one left (the A* argument with an admissible
heuristic). Ranking is exact without enumerating whole size classes; one benchmark map has
443,768 correlated cut sets. The exact total and a `truncated` flag are always reported.

## 4. Importance measures (§2.8)

For study $i$, given observed failures $E$ (often none):

* $P = P(\varphi \mid E)$ and $Q = 1 - P$;
* $p = P(X_i \mid E)$ and $q = 1 - p$;
* $P_1 = P(\varphi \mid E, X_i)$ and $P_0 = P(\varphi \mid E, \neg X_i)$.

Under independence with nothing observed, $P_1$ and $P_0$ are the BDD with $x_i$ fixed to 1 and
0. In general they are conditional probabilities, which keeps the law of total probability

$$P = p\,P_1 + q\,P_0$$

true under correlation as well (docs/PLAN.md, S3).

| Measure | Formula | Plain meaning |
|---|---|---|
| Birnbaum | $I_B = P_1 - P_0$ | How much the conclusion swings on this study |
| Criticality | $I_C = I_B\, q / Q$ | Given the conclusion failed, how likely this study was the reason |
| Fussell–Vesely | $P\big(\bigcup_{C \ni i} \{\text{all of } C \text{ failed}\}\big) / Q$ | Share of failure risk involving this study |
| Risk Achievement Worth | $(1 - P_0)/Q$ | How much worse things get if this study is proven wrong |
| Risk Reduction Worth | $Q/(1 - P_1)$ | How much better things get if this study is confirmed |
| Replication value | $2\,p\,q\,\lvert I_B \rvert$ | Expected change in our confidence from finding out whether this study holds |

A measure whose denominator is 0 (for example $Q = 0$, a conclusion that cannot fail) is returned
as `null` with a reason, never as `inf` or `NaN`.

### 4.1 The replication value, derived

Suppose a replication would reveal whether study $i$ holds. Afterwards our confidence is $P_1$
(with probability $p$) or $P_0$ (with probability $q$). From $P = pP_1 + qP_0$:

$$P_1 - P = P_1 - pP_1 - qP_0 = q\,(P_1 - P_0) = q\,I_B,$$
$$P_0 - P = P_0 - pP_1 - qP_0 = -p\,(P_1 - P_0) = -p\,I_B.$$

The expected absolute change in confidence is therefore

$$\mathbb{E}\,\lvert\Delta P\rvert = p\,\lvert q\,I_B\rvert + q\,\lvert {-p}\,I_B\rvert = 2\,p\,q\,\lvert I_B\rvert.$$

It is largest for studies that are both uncertain ($p$ near ½) and pivotal (large $I_B$). The
app's **Replicate next** list ranks studies by this value. It assumes a replication settles the
question cleanly; it is a value-of-information proxy, not a full decision analysis.

**Why the absolute value.** With nothing observed, every event here is an increasing function of
independent basic events, so the model is positively associated (Harris's inequality) and
$I_B \ge 0$. Once a failure is observed under the shock model, **explaining away** can make
$I_B$ negative. Example found by the property tests: S0 belongs to groups g0 and g1 and is
observed to fail. If S5 (g0 only) turns out to hold, the g0 shock didn't happen, so the g1 shock
becomes the likelier cause of S0's failure, which drags down the other g1 studies. Learning that
S5 holds *lowers* $P$. The spec's formula $2pq\,I_B$ silently assumed $I_B \ge 0$; $2pq\,\lvert I_B\rvert$
is the expected absolute change in every case.

### 4.2 Computing $P_1$ and $P_0$ efficiently

Study $i$ holds exactly when all its basic events hold (its own event $o$ and, under correlation,
the "no shock" events of its groups $S$). Basic events are independent, so:

1. fix the events of $S$ to "hold" with one cofactor (`restrict`) of $F = \varphi \wedge E$ and of
   $E$; studies with the same groups share this step;
2. $P(F)$ is multilinear in $p_o$, so $\partial P/\partial p_o = P(F \mid o = 1) - P(F \mid o = 0)$,
   and **one** top-down pass computes this derivative for every variable at once:
   $\partial P/\partial p_v = \sum_{n:\,\text{var}(n) = v} R(n)\,\big(P(\text{hi}(n)) - P(\text{lo}(n))\big)$,
   where $R(n)$ is the probability of reaching node $n$ from the root;
3. then $P(F \mid o = 1) = P + (1 - p_o)\,\partial P/\partial p_o$, and $P_1$ is a ratio of two
   such values; $P_0$ comes from $P(F \wedge \neg X_i) = P(F) - P(F \wedge X_i)$, using exact
   cofactors when $q$ is tiny to avoid cancellation.

### 4.3 Fussell–Vesely

$A_i = \bigcup_{C \ni i} \{\text{all of } C \text{ failed}\}$ is a union of overlapping events, so
its probability needs a BDD. The minimal cut sets containing $i$, with $i$ removed, are the ZDD
`onset` of the cut-set family; the BDD of "some such set has fully failed" is built in the cheap
*study-space* model (one variable per study), where a ZDD node $(v, \text{lo}, \text{hi})$
becomes the BDD node $(v,\ \text{lo}: f(\text{hi}) \vee f(\text{lo}),\ \text{hi}: f(\text{lo}))$.
Then $P(A_i) = P(\neg X_i)\,P(G_i)$ by independence, or, under the shock model, a mixture over
shock combinations (§5.5).

## 5. Correlated failures: the common-cause shock model (§2.9)

### 5.1 Definition

Studies belong to correlation groups (`lab:north`, `dataset:panel-x`, `method:self-report`).
Group $g$ has a **shock probability** $s_g$: the chance of one flaw that breaks every study in the
group at once. Study $i$ fails if its *own* finding fails or **any** of its groups is shocked:

$$X_i = O_i \wedge \bigwedge_{g \ni i} N_g,$$

where $O_i$ (own event) holds with probability $r_i$ and $N_g$ ("no shock in $g$") holds with
probability $1 - s_g$, all independent. This is a common-cause shock model in the tradition of
Marshall and Olkin.

Using "no shock" events keeps the model **monotone**: the spec's `own_i AND (NOT shock)` would
introduce a NOT, but $\neg\text{shock}_g$ *is* the event $N_g$. In failure terms, $N_g$ failing
means the shock happened, so shocks appear in cut sets on their own: "one flaw in dataset X
brings the conclusion down".

### 5.2 Calibration, derived

To compare the independent and correlated results fairly, each study's overall reliability must
stay at $p_i$. Because $O_i$ and the $N_g$ are independent,

$$P(X_i) = P(O_i)\prod_{g \ni i} P(N_g) = r_i \prod_{g \ni i}(1 - s_g).$$

Setting this equal to $p_i$:

$$r_i = \frac{p_i}{\prod_{g \ni i}(1 - s_g)}.$$

Since $r_i$ is a probability, this requires $\prod_{g \ni i}(1 - s_g) \ge p_i$. The engine rejects
settings that break it and names the study and the largest allowed values:

* largest trust for study $i$: $\prod_{g \ni i}(1 - s_g)$;
* largest shock for group $g$ (others fixed): $\min_{i \in g}\ 1 - p_i \big/ \prod_{h \ni i,\, h \ne g}(1 - s_h)$;
* largest global scale $c$ (all shocks multiplied by $c$): found by bisection on
  $\prod_g (1 - c\,s_g) \ge p_i$, which decreases in $c$.

The UI caps its sliders at these values. Marginal preservation, $P(X_i) = p_i$, is checked by
brute force on the augmented model in `tests/test_correlation.py`. A shock of exactly 0 is an
impossible event and is left out, so with every shock at 0 the correlated model is identical to
the independent one.

### 5.3 What correlation does and doesn't do

* **It hurts redundancy.** If a shared flaw reaches across lines that were meant to back each
  other up, the lines fail together and P drops.
* **It can help inside an AND line.** Studies that fail together also *hold* together, which
  raises P(all hold). For an AND of two studies from one lab:
  $P = (1-s)\,r_1 r_2 = p_1 p_2/(1-s) > p_1 p_2$. The app therefore phrases the gap with its sign
  ("overstates" or "understates").
* **The calibration bounds the gap.** A group's shock is at most $1 - p_i$ for its most trusted
  member, so with trust values of 0.6–0.8 the correlated figure moves by a few points. Large gaps
  need many redundant lines sharing one flaw.

### 5.4 Conditioning on failures under correlation

Observing that study $i$ failed raises the posterior of each of its shocks. For a study in one
group $g$: $P(\text{shock}_g \mid \neg X_i) = s_g / (1 - p_i)$. Its group-mates become more suspect.
The dashed shock nodes in the graph show this posterior.

### 5.5 The shock mixture

Given *which* shocks happened (a combination $\sigma$ of the $k$ active groups), every study fails
independently: with probability 1 if one of its groups was shocked, otherwise $1 - r_i$. So any
probability that is easy under independence becomes a weighted sum over the $2^k$ combinations,

$$P(A) = \sum_\sigma \Big(\prod_{g \in \sigma} s_g \prod_{g \notin \sigma}(1 - s_g)\Big)\, P(A \mid \sigma),$$

computed as one NumPy dot product. The engine uses this for Fussell–Vesely and for the joint
failure probability of each correlated cut set (used up to 16 active groups; the general BDD path
handles more). The headline figures still come from the augmented BDD.

## 6. Worked example (the "How it works" page)

**Two independent lines**, each needing both of its studies; every study trusted at 0.8; either
line suffices.

$$P(\text{line}) = 0.8^2 = 0.64,\qquad P = 1 - (1 - 0.64)^2 = 1 - 0.36^2 = 0.8704.$$

Minimal cut sets: $\{A_1,B_1\}, \{A_1,B_2\}, \{A_2,B_1\}, \{A_2,B_2\}$; breaking point 2.

**With a shared lab** (A1 and B1, shock $s = 0.1$): $r = 0.8/0.9 \approx 0.889$ keeps each study's
trust at 0.8. With probability 0.1 the shock breaks both lines. Otherwise each line holds with
$0.8\,r \approx 0.711$:

$$P = 0.9\,\big[1 - (1 - 0.8\,r)^2\big] = 0.9\,\Big[1 - \big(\tfrac{0.26}{0.9}\big)^2\Big] = 0.9 - \frac{0.0676}{0.9} \approx 0.82489.$$

Confidence drops by 4.6 points and the lab shock alone becomes a cut set: the breaking point falls
from 2 to 1. Both values are golden tests (`examples/textbook-cases.yaml`), as are a series, a
parallel, a 2-of-3, a 2-of-4 and the five-component **bridge network**, whose closed form comes
from pivoting on the bridge study X:

$$P = p_X\,(1 - q_A q_B)(1 - q_D q_E) + q_X\,\big[1 - (1 - p_A p_D)(1 - p_B p_E)\big].$$

## 7. Monte Carlo (§2.6)

Sample every basic event $N$ times (default 100,000, fixed seed, NumPy's PCG64), form study states
as conjunctions, and evaluate every gate as one NumPy reduction over the sample axis. Observed
failures are handled by rejection: keep only samples where every failed study fails, which is
exactly conditioning; the number kept is reported.

The 95% **Wilson score interval** for $\hat p = k/N$, with $z = 1.96$:

$$\frac{\hat p + \frac{z^2}{2N}}{1 + \frac{z^2}{N}} \ \pm\ \frac{z}{1 + \frac{z^2}{N}}\sqrt{\frac{\hat p(1-\hat p)}{N} + \frac{z^2}{4N^2}}.$$

Unlike the normal (Wald) interval it stays inside [0, 1] and keeps close to nominal coverage when
$\hat p$ is near 0 or 1, which is common here.

**Coverage test.** Over 100 random DAGs with seeds 0–99 (fixed before the test was first run, and
not tuned), the exact value fell inside the interval in **94 of 100** runs (required: 93; nominal:
95). With a nominal 95% interval, P(at most 92 of 100) ≈ 13% (exact binomial: 0.128), so a fixed seed list passes or fails
partly by luck; tuning the seeds until it passed would have been p-hacking.

## 8. Uncertainty about the trust scores (§2.10)

A study may carry a prior $p_i \sim \text{Beta}(\alpha, \beta)$. Two-level sampling draws every
uncertain $p_i$, computes $P$ **exactly** with the BDD for that draw, and repeats 2,000 times,
reporting the mean, the 5th/50th/95th percentiles and a histogram. The BDD is built once; all
draws are evaluated in one vectorised pass over it.

Under the shock model a drawn $p_i$ may exceed $\prod_{g \ni i}(1 - s_g)$. The prior is then
**truncated** to the allowed range by rejection sampling (equivalent to conditioning the prior on
the constraint), and the share of prior mass that lay outside is reported. The same draws feed
both models so their distributions are comparable.

## 9. References

Standard sources for the methods used here, by name only:

* R. E. Bryant, *Graph-Based Algorithms for Boolean Function Manipulation* (ROBDDs, `ite`).
* A. Rauzy, *New Algorithms for Fault Trees Analysis* (BDD-based fault-tree analysis, minimal
  solutions).
* S. Minato, *Zero-Suppressed BDDs for Set Manipulation in Combinatorial Problems* (ZDDs).
* W. E. Vesely et al., *Fault Tree Handbook* (NUREG-0492) (fault trees, cut sets, MOCUS,
  importance measures).
* J. B. Fussell and W. E. Vesely, the MOCUS algorithm for obtaining cut sets.
* Z. W. Birnbaum, on the importance of components in a multicomponent system.
* M. Rausand and A. Høyland, *System Reliability Theory* (structure functions, importance
  measures, common-cause failures).
* A. W. Marshall and I. Olkin, the multivariate exponential (shock) model.
* E. B. Wilson, *Probable Inference, the Law of Succession, and Statistical Inference* (the score
  interval).
