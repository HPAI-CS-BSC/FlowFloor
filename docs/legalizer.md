# The floorset legalizer used by `FlowFloor_legalize.py`

`FlowFloor_legalize.py` is an optional post-processing step: it legalizes the
candidates a `FlowFloor_inference.py` run saved. Every FlowFloor number reported
by inference, and in the paper, is raw model output, before this step.

The legalizer itself, `cpupc_legalizer/floorset_legalizer.py`, was written by
the authors of CPUPC and is included with credit to them (see `NOTICE`). This
note describes the optimization problem it builds (`setup_model`) and solves
with IPOPT (`solve_casadi`), and how `FlowFloor_legalize.py` drives it.

The input is a layout predicted by the network: an initial position and size for every block. The output is a new layout that satisfies the placement rules (no overlaps, blocks inside the die, areas and aspect ratios respected, and so on) while keeping the total wirelength small.

The process has **three stages**:

1. **Preprocessing** (§2). The initial layout is used to decide the relative order of blocks, for example "block $a$ stays to the left of block $b$". After this step these decisions are fixed.
2. **Optimization problem** (§3–§5). Positions, sizes, die size and slacks are chosen to minimize wirelength subject to constraints.
3. **Solver** (§7). IPOPT, started from the initial layout.

---

## 0. How `FlowFloor_legalize.py` uses it

The saved candidates (`saved_layouts/<model>/sample_XXXX/cand_XXXXX_label.pth`)
are legalized per sample: a sample's **set** is the union of every model's
saved candidates for it, as inference pools them.

1. **Input files.** For every candidate of the set, `cpupc_legalizer/floorset_io.py` writes the candidate as
   the legalizer's YAML input: a netlist and a die file. Every block starts as
   the bounding box of its predicted polygon.
   - FloorSet's *fixed-shape* blocks become `hard` (shape kept, position free).
   - *Preplaced* blocks become `fixed` (shape and position kept).
   - Every other block is soft, with its target `area`.
   - MIB and cluster group ids become `mib` / `adj_cluster` labels.
   - Boundary codes become `boundary` sides (`left`, `top_right`, …).
   - The test case's pins become fixed terminals.
   - The b2b and p2b connectivity become weighted two-pin nets.
2. **Die-size search, per sample set.** The die file gives the lower bound
   $W_0, H_0$ on the die (§1.4). `legalizer.n_die_scales` die scales are tried
   in ascending order, from each candidate's block bounding box (scale 0) to the
   frame spanned by the blocks and the pins (scale 1), each die capped at the
   pin extent. At each scale, every candidate of the set is legalized at its own
   die for that scale (in parallel); a candidate whose die equals the one it
   already failed at is skipped. As soon as **any** candidate of the set returns
   a usable solution at a scale, the search stops for the whole set: only the
   candidates that succeeded at that scale count as legalized. The others stay
   unlegalized, even though some might succeed at a larger die. If no candidate
   succeeds at any scale, the sample has no legalized candidate and the run
   continues.
3. **Scoring.** The legalized candidates of the set are scored and one is
   selected with the same rule as inference (`select_best_by`), then evaluated
   with FloorSet's `estimate_cost`.

The parameters below ($\alpha$, $\gamma$, $\lambda$, `max_iter`, the soft
aspect-ratio range) are the `legalizer:` block of `configs/FlowFloor_legalize.yml`.

---

## 1. Notation

### 1.1 Sets

| Symbol | Meaning |
|---|---|
| $\mathcal{M}$ | movable blocks (the legalizer moves them) |
| $\mathcal{S} \subseteq \mathcal{M}$ | **soft** movable blocks: position **and** shape can change |
| $\mathcal{R} = \mathcal{M} \setminus \mathcal{S}$ | **hard** movable blocks: position can change, shape $w_i, h_i$ fixed |
| $\mathcal{F}$ | **fixed** blocks: position and shape fixed (constants) |
| $\mathcal{N}$ | nets (groups of pins that must be wired together) |

### 1.2 Decision variables (what the solver chooses)

| Variable | For | Meaning |
|---|---|---|
| $x_i,\ y_i$ | $i \in \mathcal{M}$ | coordinates of the **center** of block $i$ |
| $u_i,\ v_i$ | $i \in \mathcal{S}$ | **logarithm** of the width and height of soft block $i$: $u_i = \ln w_i$, $v_i = \ln h_i$ |
| $W,\ H$ | – | die width and height (the die is the rectangle $[0, W] \times [0, H]$) |
| $s_k \ge 0$ | $k \in \mathcal{K}$ | **slack** variables (§4) |

We write $z$ for the vector of all decision variables.

### 1.3 Widths and heights as functions of the variables

Every constraint below uses the width $w_i$ and height $h_i$ of a block. What these are depends on the block type:

$$
w_i =
\begin{cases}
e^{u_i} & i \in \mathcal{S} \quad \text{(soft: depends on the variable } u_i\text{)} \\
\text{constant} & i \in \mathcal{R} \cup \mathcal{F} \quad \text{(hard or fixed)}
\end{cases}
\qquad
h_i =
\begin{cases}
e^{v_i} & i \in \mathcal{S} \\
\text{constant} & i \in \mathcal{R} \cup \mathcal{F}
\end{cases}
$$

For fixed blocks $k \in \mathcal{F}$, the center $(x_k, y_k)$ is also a constant.

**Why use logarithms for soft sizes?** The area rule $w_i h_i = A_i$ is non-linear in $(w_i, h_i)$, but in log variables it becomes linear: $u_i + v_i = \ln A_i$. The price is that every constraint that is linear in $w_i$ (containment, non-overlap, edge pins) now contains $e^{u_i}$.

### 1.4 Data (constants)

| Symbol | Meaning |
|---|---|
| $A_i$ | target area of soft block $i$ |
| $[r_i^{\min}, r_i^{\max}]$ | allowed aspect ratio $w_i / h_i$ of soft block $i$ (`min_aspect_ratio`, `max_ratio`: 0.3 and 3.0) |
| $W_0,\ H_0$ | die size from the die file (written by `cpupc_legalizer/floorset_io.py`, §0) |
| $\overline{W},\ \overline{H}$ | largest terminal x / y coordinate (the pin frame): $\overline{W} = \max(W_0,\ \max_t p^x_t)$ |
| $\omega_e \ge 0$ | weight of net $e$ (1 unless the netlist gives one) |
| $\mathcal{M}_e \subseteq \mathcal{M}$ | movable blocks on net $e$ |
| $\mathcal{T}_e$ | fixed pins on net $e$: terminals and centers of fixed blocks |
| $(p^x_t, p^y_t)$ | coordinates of fixed pin $t$ (constants) |
| $x_i^0, y_i^0, w_i^0, h_i^0$ | the **initial** layout (network prediction) |
| $\alpha, \gamma, \lambda$ | parameters `alpha` (2.0), `gamma` (1e6), `slack_lambda` (1e6) |

---

## 2. Preprocessing: what the initial layout fixes

These steps run **before** the optimization. They use only the initial layout $(x^0, y^0, w^0, h^0)$, and their results are constants in the problem.

**(a) Clamping** (`optimize_floorplan`). Each initial center is moved inside $[\tfrac{w_i}{2} + 0.01,\ W_0 - \tfrac{w_i}{2} - 0.01]$, and likewise in $y$.

**(b) Horizontal / vertical constraint graphs** $E_H, E_V$ (`build_constraint_graphs`). For each pair of blocks $(a, b)$, except pairs where both are fixed, compute the signed gaps in the initial layout:

$$
d_x = |x_a^0 - x_b^0| - \tfrac{1}{2}(w_a^0 + w_b^0),
\qquad
d_y = |y_a^0 - y_b^0| - \tfrac{1}{2}(h_a^0 + h_b^0).
$$

If $d_x > d_y$, the pair is separated horizontally: add $(a, b)$ to $E_H$, oriented so that $a$ is the block with the smaller $x^0$. Otherwise, separate them vertically by adding $(a, b)$ to $E_V$, with $a$ the lower one. Cycles are then removed (`break_cycles`) and redundant edges dropped (transitive reduction).

**(c) Group abutment pairs** $P$ (`build_group_mst_abut_pairs`). For each `adj_cluster` group, build a minimum spanning tree on the initial center distances. Each tree edge $(a, b)$ becomes an abutment pair with an axis ($h$ or $v$, chosen by the same rule as in (b)) and an orientation ($a$ left of or below $b$ in the initial layout).

**(d) Starting point.** $z^{(0)}$ is the initial layout: $x_i^{(0)} = x_i^0$, $u_i^{(0)} = \ln w_i^0$, and so on. For the die, $W^{(0)} = \overline{W}$ and $H^{(0)} = \overline{H}$. All slacks start at $0$.

---

## 3. Objective function

### 3.1 Smooth approximation of the maximum

The half-perimeter wirelength (HPWL) of a net uses $\max$ and $\min$, which are not differentiable. The legalizer replaces $\max$ with the **log-sum-exp** function:

$$
\operatorname{LSE}_\alpha(a_1, \dots, a_m) = \alpha \ln\left( \sum_{k=1}^{m} e^{a_k / \alpha} \right).
$$

It satisfies $\max_k a_k \le \operatorname{LSE}_\alpha(a) \le \max_k a_k + \alpha \ln m$, so it approaches the true maximum as $\alpha \to 0$. The minimum uses $\min_k a_k = -\max_k(-a_k)$.

### 3.2 Smoothed wirelength of one net

For net $e$, collect the x-coordinates of all its pins: the movable ones (variables) and the fixed ones (constants):

$$
X_e = \{x_i : i \in \mathcal{M}_e\} \cup \{p^x_t : t \in \mathcal{T}_e\},
\qquad
Y_e = \{y_i : i \in \mathcal{M}_e\} \cup \{p^y_t : t \in \mathcal{T}_e\}.
$$

The exact HPWL is $(\max X_e - \min X_e) + (\max Y_e - \min Y_e)$. Its smooth version is

$$
\widetilde{\mathrm{HPWL}}_e(x, y)
= \operatorname{LSE}_\alpha(X_e) + \operatorname{LSE}_\alpha(-X_e)
+ \operatorname{LSE}_\alpha(Y_e) + \operatorname{LSE}_\alpha(-Y_e),
$$

where $-X_e$ is the set with every element negated. Pins are placed at block **centers**, with no pin offsets. Only nets with at least two pins are included.

### 3.3 Full objective

$$
\boxed{
f(z) =
\underbrace{\sum_{e \in \mathcal{N}} \omega_e \, \widetilde{\mathrm{HPWL}}_e(x, y)}_{\text{wirelength}}
+ \underbrace{\gamma \, (W + H)}_{\text{die size}}
+ \underbrace{\lambda \sum_{k \in \mathcal{K}} s_k}_{\text{constraint violation}}
}
$$

The soft-block sizes $u, v$ do **not** appear in $f$. They only enter through the constraints.

---

## 4. Constraints

To keep the formulas short, define the **left, right, bottom and top edges** of block $i$:

$$
L_i = x_i - \tfrac{1}{2} w_i, \qquad
R_i = x_i + \tfrac{1}{2} w_i, \qquad
B_i = y_i - \tfrac{1}{2} h_i, \qquad
T_i = y_i + \tfrac{1}{2} h_i.
$$

Remember that for a soft block $w_i = e^{u_i}$, so for example $L_i = x_i - \tfrac{1}{2}e^{u_i}$.

### 4.1 Hard constraints (must hold exactly)

**(C1) Area**, for $i \in \mathcal{S}$ with $A_i > 0$:
$$
\ln(0.99\,A_i) \le u_i + v_i \le \ln(1.01\,A_i).
$$
This is equivalent to $0.99 A_i \le w_i h_i \le 1.01 A_i$.

**(C2) Aspect ratio**, for $i \in \mathcal{S}$:
$$
\ln r_i^{\min} \le u_i - v_i \le \ln r_i^{\max}.
$$
This is equivalent to $r_i^{\min} \le w_i / h_i \le r_i^{\max}$.

**(C3) Die containment**, for $i \in \mathcal{M}$:
$$
L_i \ge 0, \qquad B_i \ge 0, \qquad R_i \le W, \qquad T_i \le H.
$$

**(C4) Non-overlap**, one constraint per edge of the constraint graphs from §2(b):
$$
R_a \le L_b \quad \text{for } (a, b) \in E_H \qquad (\text{"}a\text{ is left of }b\text{"}),
$$
$$
T_a \le B_b \quad \text{for } (a, b) \in E_V \qquad (\text{"}a\text{ is below }b\text{"}).
$$
If $a$ or $b$ is fixed, its edges are constants.

**(C5) MIB groups** (same-size blocks). Soft blocks with the same MIB label must have identical sizes. If the group contains a hard block with size $(\bar w, \bar h)$:
$$
u_i = \ln \bar w, \qquad v_i = \ln \bar h \qquad \text{for every soft } i \text{ in the group}.
$$
Otherwise, taking $i_0$ as the first soft block of the group:
$$
u_i = u_{i_0}, \qquad v_i = v_{i_0}.
$$

**(C6) Variable bounds**:
$$
0 \le x_i \le \max(2W_0,\ W_0 + 1), \qquad 0 \le y_i \le \max(2H_0,\ H_0 + 1),
$$
$$
\ln\sqrt{A_i r_i^{\min}} \le u_i \le \ln\sqrt{A_i r_i^{\max}}, \qquad
\ln\sqrt{A_i / r_i^{\max}} \le v_i \le \ln\sqrt{A_i / r_i^{\min}},
$$
$$
W_0 \le W \le \overline{W}, \qquad H_0 \le H \le \overline{H}, \qquad s_k \ge 0.
$$

### 4.2 Soft constraints (may be violated, at a cost)

The remaining rules are **not** required to hold exactly. Each gets one or two slack variables $s \ge 0$ that measure how much it is violated, and every unit of violation costs $\lambda$ in the objective.

**Pattern A: relaxed equality.** The rule is "$\rho(z) = 0$" for some expression $\rho$. The code (`_add_two_sided_slack` in `setup_model`) introduces two slacks $s^-, s^+ \ge 0$ and requires

$$
-s^- \le \rho(z) \le s^+.
$$

If $\rho(z) = 0$ is possible, both slacks can be $0$. If not, the solver must set $s^- + s^+ \ge |\rho(z)|$ and pays $\lambda(s^- + s^+)$.

**Pattern B: relaxed inequality.** The rule is "$\rho(z) \le 0$". The code (`_add_upper_slack` in `setup_model`) introduces one slack $s \ge 0$ and requires

$$
\rho(z) \le s.
$$

**(C7) Edge pins** (Pattern A). A block whose netlist `boundary` field says it must touch a die side:

| `boundary` includes | Rule $\rho(z) = 0$ with |
|---|---|
| left | $\rho = L_i = x_i - \tfrac{1}{2}w_i$ |
| right | $\rho = R_i - W = x_i + \tfrac{1}{2}w_i - W$ |
| bottom | $\rho = B_i = y_i - \tfrac{1}{2}h_i$ |
| top | $\rho = T_i - H = y_i + \tfrac{1}{2}h_i - H$ |

A corner (e.g. `bottom_left`) produces two rules.

**(C8) Group abutment**. For each pair $(a, b) \in P$ with axis $h$ and $a$ initially left of $b$:

- **Touch** (Pattern A): $\rho = R_a - L_b$, so the right edge of $a$ should equal the left edge of $b$.
- **Vertical overlap** (Pattern B, twice): $\rho_1 = B_a - T_b$ and $\rho_2 = B_b - T_a$. Together, $B_a \le T_b$ and $B_b \le T_a$ say that the $y$-intervals $[B_a, T_a]$ and $[B_b, T_b]$ intersect. They may touch at a single point, so a full shared edge is **not** enforced.

For axis $v$, swap the roles: $\rho = T_a - B_b$ for the touch, and x-interval overlap in place of y-interval overlap.

---

## 5. The complete problem

$$
\begin{aligned}
\min_{x,\, y,\, u,\, v,\, W,\, H,\, s} \quad
& \sum_{e \in \mathcal{N}} \omega_e \, \widetilde{\mathrm{HPWL}}_e(x, y) + \gamma (W + H) + \lambda \sum_{k} s_k \\[4pt]
\text{subject to} \quad
& \text{(C1)–(C6)} && \text{hard: area, aspect ratio, containment, non-overlap, MIB, bounds} \\
& -s_k^- \le \rho_k(z) \le s_k^+ && \text{edge pins and abutment touch (C7, C8)} \\
& \rho_k(z) \le s_k && \text{abutment overlap (C8)} \\
& s \ge 0
\end{aligned}
$$

### 5.1 Equivalent form without slack variables

At the optimum, a slack is never larger than it has to be, because a smaller slack lowers the objective. So $s_k^- + s_k^+ = |\rho_k(z)|$ and $s_k = \max(0, \rho_k(z))$. Substituting gives the same problem written as a penalty:

$$
\min_{z} \quad
\sum_{e} \omega_e \, \widetilde{\mathrm{HPWL}}_e
+ \gamma (W + H)
+ \lambda \left( \sum_{\text{C7, C8 touch}} |\rho_k(z)| + \sum_{\text{C8 overlap}} \max\big(0, \rho_k(z)\big) \right)
\quad \text{s.t. (C1)–(C6)}.
$$

This is an **L1 exact penalty**. When $\lambda$ is large enough, which $10^6$ is in practice, the solver violates (C7)/(C8) only if they cannot all hold together with (C1)–(C6). The slacks exist so that such conflicts don't make the whole problem infeasible. Typical conflicts:

- two blocks pinned to the left edge that $E_H$ orders one to the left of the other;
- a right-pinned block that cannot reach $W \le \overline{W}$;
- an abutment pair with another block between them in $E_H$.

Note that $\gamma = \lambda = 10^6$. Enlarging the die by one unit costs the same as violating a pin by one unit, and both dwarf the wirelength term.

---

## 6. Convexity

A problem is **convex** when the objective is convex and every constraint has one of these forms:

- $g(z) \le 0$ with $g$ convex;
- $g(z) \ge 0$ with $g$ concave;
- $g(z) = 0$ with $g$ affine (an equality counts as both $\le$ and $\ge$).

For a convex problem, every local minimum is a global minimum.

| Part | Form | Convex? |
|---|---|---|
| Objective $f$ | $\operatorname{LSE}$ of affine functions (convex) + linear terms | **yes** |
| C1, C2, C5, C6 | linear in $u, v$ | **yes** |
| C3, C4 | $x_i + \tfrac{1}{2}e^{u_i} + \dots \le \dots$, i.e. convex $\le$ | **yes** |
| C7, C8 touch (soft block) | e.g. $x_i - \tfrac{1}{2}e^{u_i} \le s^+$: the left side is **concave**, and concave $\le$ is non-convex | **no** |
| C8 overlap (soft block) | $y_a - \tfrac{1}{2}e^{v_a} - y_b - \tfrac{1}{2}e^{v_b} \le s$: concave $\le$ | **no** |

If every block in C7/C8 is hard, all $e^{u}$ terms are constants and the whole problem is convex. With soft blocks in C7/C8 it is not, so IPOPT finds a **local** optimum, and the starting point $z^{(0)}$ (the network's layout) can affect the result.

**Why exactly one side of each relaxed equality is non-convex.** Take the left pin, $\rho = x_i - \tfrac{1}{2}e^{u_i}$. As a function of $(x_i, u_i)$, $\rho$ is concave.

- The constraint $\rho \ge -s^-$ is concave $\ge$, which is convex. (It repeats the containment constraint $L_i \ge 0$.)
- The constraint $\rho \le s^+$ is concave $\le$, which is non-convex.

For a concrete check with $s^+ = 0$, both $(u, x) = (0, 0.5)$ and $(2, 3.69)$ satisfy $x \le \tfrac{1}{2}e^u$, but their midpoint $(1, 2.10)$ does not, since $\tfrac{1}{2}e^1 = 1.36 < 2.10$.

---

## 7. Solver

IPOPT through CasADi (`solve_casadi`):

- **Hessian:** limited-memory quasi-Newton (L-BFGS).
- **Tolerances:** `tol` and `constr_viol_tol` $= 10^{-6}$.
- **Iterations:** at most `max_iter` (`legalizer.max_iter`, 500 in the shipped config).
- **Linear solver:** MUMPS.
- **Barrier strategy:** adaptive barrier parameter.
- **Start:** warm start at $z^{(0)}$.

The solution is also accepted when IPOPT stops on `Maximum_Iterations_Exceeded`, `Search_Direction_Becomes_Too_Small` or `Feasible_Point_Found`, in which case it may not be a local optimum. `FlowFloor_legalize.py` reports the resulting overlap and containment for every candidate (`records.jsonl`), so such a solution is never silently counted as legal.
