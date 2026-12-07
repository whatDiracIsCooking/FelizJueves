"""The three-center DF Hessian kernel: `Target.ERI3` at `derivative_order
= 2`.

    build_d2eri3_kernel(spec | (la, lb, lP), max_dens=1)
                                             -> Kernel        one per class
    d2eri3_name(spec | (la, lb, lP), max_dens=1)
                                             -> str     (ss)d2eri3_{la}{lb}{lP}[_dN]
    d2eri3_spec(la, lb, lP)                  -> Spec          the class's d2 key
    d2eri3_plan(spec | (la, lb, lP))         -> (dag, order)  the tower two up
    launch_shape(n_cell, threads)            -> (grid, block)

Per cell (an AO shell pair crossed with an aux shell) of one class, staged
as `kernel_eri3` stages it (`eri.density_fit.eri3.eri3_classes`), the
cell's contribution to

    H[X, k, Y, l] += SUM_mnP Gam_mnP d2(mn|P) / dR_{X,k} dR_{Y,l}

(`felizjueves.hessian`; `hessian.host_eri3.eri3_hessian` is the reference,
by another route on the aux side). `Gam` is any `[n_ao, n_ao, n_aux]`
tensor (`eri3`'s layout); a DF-J skeleton Hessian passes `D (x) d`. The
name is `d2eri3_`, not `heri3_`: that is the HGP `(mn|P)`'s
(`eri.density_fit.kernel_hgp`).

THREE CENTRES, TWO RULES, each applied twice (`kernel_geri3`'s, one order
up):

- the AO pair's centres `A` and `B` by the Cartesian rule on the per-axis
  `E` tables TWO indices above the class (`axis_tables_fragment(la + 2,
  lb + 2)`), an operator per axis (`kernel_h1e.axis_ops` /
  `kernel_h1e.operated`: `dA`, `dB`, `dA dA`, `dA dB`, `dB dB`);
- the aux centre `C` by the Hermite shift: its single-center `E` does not
  depend on `C`, and `[r]^(0)` reads `P - C`, so `d/dC_l [r]^(0) =
  -[r + 1_l]^(0)` and `d2/dC_k dC_l [r]^(0) = +[r + 1_k + 1_l]^(0)`.

Per bra record, the weighted Hermite densities at each aux row `q`, for
every operator triple `ops` a component needs (the plain one, the six
first derivatives, the 21 bra-bra second derivatives):

    H^{ops}_q,t = SUM_r w_rq PROD_d (op_d E)^{a_d b_d}_{t_d}
                                              |t| <= la + lb + n_ops

then per aux record `u_t,q = SUM_tau [t + tau]^(0) Eket[q, tau]` (the d0
kernel's inner sum, `|t| <= la + lb + 2`) and, with `w = s_ij s_k` and the
class's sign `sigma = (-1)^{lP}`:

    hXY_kl += sigma w SUM_q SUM_t H^{XY,kl}_q,t u_t,q          X, Y in A, B
    hXC_kl -= sigma w SUM_q SUM_t H^{X_k}_q,t   u_{t + 1_l},q  X in A, B
    hCC_kl += sigma w SUM_q SUM_t H^{0}_q,t     u_{t + 1_k + 1_l},q

45 accumulators per lane (`AA`, `BB`, `CC` with `k <= l`; `AB`, `AC`,
`BC` all nine), summed over the cell's warp (45 `WarpReduce`s), and once
per cell lane 0's 81 `AtomicAdd`s: each value into
`H[X, k, Y, l]` and its mirror `H[Y, l, X, k]` (once on the diagonal of a
same-centre block). `H` is ZEROED BY THE CALLER. No centre is inferred from
the others, so `SUM_A H[A, k, B, l] = 0` is a check.

THE TOWER is the plan of the `Target.J` quartet `(la + 2, lb | lP, 0)` at
`L + 2` (`d2eri3_plan`), its targets no `u` reads dropped by
`kernel_gmetric.live_body`.

THE THREAD MAPPING (#632) is ONE WARP PER CELL, blockDim `(1, lanes)`
(`launch_shape`, `kernel_k`'s and `hkx_`'s), `cell = BLOCK_X`, the lanes
on `THREAD_Y`. Until #632 it was `kernel_geri3`'s one thread per cell,
and a water cc-pVTZ / cc-pVTZ-acCD-6-6 build took 40.4 s of `d2eri3` on
the RTX 3080, its heavy classes a handful of cells each with millions of
serial flops a thread; one warp a cell took it to about 3 s. In the
unrolled form the lanes stride over the cell's bra records (the aux
records inner, as before); in the low-stack form over the cell's ITEMS,
(bra record, aux record, aux row q, bra row a) with `a` fastest, each
item forming its own bra tables, tower and `U` (the lanes on one record
pair form the same ones in step, so the repeat costs no latency) and
adding its rows' terms. Either way each lane holds the 45 sums and the
warp reduces them once per cell. The weights and the parameter block
are `kernel_geri3`'s, `G[n_atom, 3]` replaced by `H[n_atom, 3, n_atom,
3]`. A cell staged SWAPPED needs no flag (`kernel_geri3`'s reason). The arrays are
`Eri3Class.arrays()`' (`s` as `s_aux`) plus `gradient.host_df.eri3_records`'
exponents and atoms, unchanged from d1.

ROUND-OFF, NOT BITWISE, against `hessian.host_eri3` (another route on `C`,
the plan's MILD DAG against `reference.pq`, the per-axis factors against
moved 3-D Cartesians). The interpreted test states its bound
(test/test_kernel_d2eri3.py).

THE TEXT of the form above is straight-line, as `kernel_geri3`'s: every
operator triple times every aux row times every Hermite index, unrolled
(504 KB at (pp|p), 1.25 MB at (pd|p)).

THE LOW-STACK FORM (#694), the default from `L = la + lb + lP >=
LOWSTACK_MIN_L = 3` (`d2eri3_lowstack`; `lowstack=` forces either form,
the name, parameters, launch and `H` contract the same). It holds no
weighted density and no weight, and is `kernel_geri3`'s low-stack form
with the low-stack `d2v`'s operated factors (`kernel_h1e.operated_value`,
`contractions`, `rolled`):

    per lane:    45 accumulators q = 0;  R[n_t(L + 2)], U[n_t(la + lb + 2)],
                 F{op}[3 (la + lb + 3)] for op in "" A B AA AB BB   local
    per item (bra record, aux record, aux row q, bra row a), strided:
                 Ex Ey Ez = e_fragment.axis_tables_fragment(la + 2, lb + 2)
                 the tower, each read [r]^(0) stored into R as it forms;
                 Cx Cy Cz = e_fragment.center_tables_fragment(lP)
                 U[t] = SUM_tau R[t + tau] E^q_tau
                 for each b of the row (a, b):  wr = w wt, wt from M
                     F{op}[d, t] = (op E)^{a_d b_d}_t, by loops
                     q += wr SUM_t PROD_d F{o_d}[d, t_d] U[t + up]
                          for the 28 operator triples and their shifts
    per cell:    the q summed over the warp; hXY = s qXY, hXC = -s qX,
                 hCC = s qC (s = (-1)^{lP}), then lane 0's 81 atomics

The sums are regrouped by element, so the two forms agree to rounding. The
floor is measured (data/measured/d2_df_lowstack.json, `devtools/measure.sh
d2-df-lowstack-compile`, its rule declared before any row): every unrolled
class at `L <= 2` is within #606's 14,000 B of `sm_86` stack, and at `L =
3` (sp|d), (sd|p), (pp|p) and (pd|s) are not. The low-stack frames are
RECORDED, not gated: the bra tables two indices up are 9.5 KB alone at
(ff|.), and the (ff|i) unit is 24,544 B of `sm_86` stack (8 KB of it
spill), 293 KB of text, 23 s of nvcc.

COMPACT TABLES (#1263), opt-in (`compact=True`, the low-stack form only;
the unrolled one refuses it): the bra tables hold only the reachable
`E^{ij}_t`, `t <= i + j`, at `kernel_gk.compact_offset(i, j, lb + 2) + t`
(`kernel_gk.tables_fragment`, read by `operated_value` at
`kernel_gk.compact_index`), 216 doubles a side at (ff|.) against 396.
Only where an entry lives moves, never a value or a sum's order, so the
two low-stack forms agree BITWISE (test/test_kernel_d2_df_ladder.py).
Read off a FreeBreakfast build (`sm_86`, nvcc 13.0, device-linked):
(ff|i) 22,560 -> 18,912 B, (df|i) 18,128 -> 15,280 B, (dd|f) 11,264 ->
9,360 B. What is left at (ff|i) is mostly the per-lane tower `R` (680
doubles) and `U` (165), which this form keeps.

THE WARP-SHARED TOWER (#1265), opt-in (`shared=True`, the low-stack form
only): the bra tables and `R` move into SHARED memory, formed once instead
of once per item. Per bra record lane 0 forms the tables; the aux records
go in PHASES of `shared_slots(...)` records (enough for `SHARED_ITEMS` = 64
items a phase, within `SHARED_DOUBLES` = 2,048 doubles with the tables),
each lane of the phase forming one pair's tower into its slot of `R`;
then, between two `Barrier`s, the lanes take the phase's items at exactly
the places #632's global stride gives them (`_shared_pairs`). Each lane
forms the same values by the same statements and adds the same items in
the same order, so the form is BITWISE the per-item one
(test/test_kernel_d2_df_ladder.py: all 70 ladder classes, and contracted
cells at several warp widths with a partial last phase). A lane keeps `U`,
the six operated factors, the aux tables and the Boys array: standalone
nvcc 13.0, `sm_86`, (ff|i) 18,880 -> 9,896 B of stack (10,624 B of shared),
(dd|f) 9,232 -> 4,416 B. ITS SPEED depends on the class: on the RX 9060 XT
(compact tables both ways, median of 15) it is 0.80-0.92x the per-item
form's time at (dd|s..f) on CH2O cc-pVDZ / cc-pVDZ-JKFIT, and on CH2O
cc-pVTZ / cc-pVTZ-acCD-6-6 0.80-1.01x for most classes from lP = 3 up but
1.4-2.1x at lP <= 2 of (pf), (dd), (df), where a cell has many short aux
records and the phases' shared memory costs occupancy. The caller picks
the classes (FreeBreakfast's tools/emit/lowstack.py).

THE SPANNING WINDOWS (#1346), opt-in (`span=True`, over compact tables;
not with `shared`): the warp-shared tower's split -- the bra tables and
`R` in SHARED memory, a lane keeping `U`, the operated factors, the aux
tables and the Boys array -- with the phases taken in ITEM space instead
of per bra record. The cell's items, #632's global order, go in WINDOWS
of `window` (`SPAN_ITEMS` = 32, one round of a 32-lane warp) consecutive
items, cut at the end of the cell and at the end of the `bra_slots`th
(`SPAN_BRA_SLOTS` = 2) bra record from the window's first; a window so
spans at most `span_slots(...)` record pairs and `bra_slots` bra records,
across bra records as well as aux records. Per window the lanes take, as
one strided set of units, the spanned bra records' tables -- AN AXIS A
LANE, each axis's recurrence (`e_fragment.axis_fragment`) reading only
that axis's `X_PA`, `X_PB`, bound at run time, so three lanes form a
record's tables in step -- and the spanned pairs' towers, into the shared
slots; a `Barrier`; then each lane takes the window's items at exactly
the places #632's stride gives it, reading its pair's `R` slot and its
bra record's table slot; a closing `Barrier`. Same statements, same items,
same order: BITWISE the per-item form (test/test_kernel_d2_df_ladder.py,
all 70 ladder classes, and contracted cells with windows that straddle
pairs and bra records, are cut, or hold the whole cell). What it fixes is
the warp-shared tower's two serial steps -- lane 0 forming the tables
alone, and a phase that never spans bra records, so a cell whose bra
records hold few items leaves most of a phase idle. What it does not fix
is the shared memory: at aux `l <= 2` the per-item form repeats a pair's
tower only `n_q n_a` (3 to 36) times, sharing saves little, and the
slots cost occupancy (a 16-item window, half a round, was 1.5-3x the
per-item time everywhere; 64 items slower than 32 wherever `n_q n_a` is
small). ITS SPEED, on the RX 9060 XT (FreeBreakfast#1346, CH2O, compact
tables throughout, the median over 9 alternated rounds of each round's
ratio of medians of 31 launches; 5 rounds of 11 at lP <= 2): against the
per-item form 0.75-0.99x at (sf|h,i), every (ff) class and from lP = 3
up on cc-pVTZ / cc-pVTZ-acCD-6-6, but for (pd|g), 1.14x, and (pf|f),
1.09x; 0.80-0.89x at (dd|s..f) on cc-pVDZ / cc-pVDZ-JKFIT; and
1.13-1.65x at lP <= 2 of (pf), (dd), (df) on cc-pVTZ / acCD. Against the
warp-shared tower it is faster at (sf|h,i), (pd|i), (pf|i), (dd|i),
(df|f,g,i) and every (ff) class, slower at (pd|h), (pf|f,g,h),
(dd|f,g,h), (df|h). The caller picks the classes (FreeBreakfast's
tools/emit/lowstack.py).

A RECORD PAIR A LANE (FreeBreakfast#2541), the per-item form's own, by
class (`d2eri3_pair_lane`: `la >= 1` or `lb = 0`): a cell of at least a
warp's worth of (bra record, aux record) pairs, `BLOCK_DIM_Y` at run time,
gives each lane whole pairs, strided, and the lane forms the pair's bra
tables, tower and aux tables ONCE, then loops its `n_q` aux rows (each its
`U`) and `n_a` bra rows; the per-item form repeats them in each of the
pair's `n_q n_a` items. A cell of fewer pairs takes the per-item items, so
no lane idles where the cells are shallow. The same terms in another
order: the per-item form to rounding (test/test_kernel_eri3_deriv_spherical.py).
ITS SPEED, on the RTX 3080 (FreeBreakfast#2541, its `deep_contractions`
probe, every launch whole and split at 3,125 cells, one run a system): the
split pass 25.7 -> 18.1 s on ZnH2 cc-pVDZ / cc-pVDZ-acCD-6-6, 152.7 ->
103.1 s on Zn(gly)2, 17.7 -> 17.1 s on gly5 cc-pVDZ / cc-pVDZ-JKFIT; deep
classes halve ((pd|f) 1.79 -> 0.82 s, Zn(gly)2's (pp|d) 13.3 -> 6.5 s),
(ss|.) gains (gly5's (ss|d) 0.76 -> 0.50 s). THE RULE's other side, `la =
0 < lb`, keeps the per-item form: with every per-item class paired it ran
1.20-1.25x at gly5's (sp|p..f) and 1.16-1.33x at ZnH2's (sf|p), (sf|d),
(sf|i), where a pair has only `n_q` items to save, and gly5's pass was
18.0 s; the Zn systems' (sp|.) gained there (Zn(gly)2's (sp|d) 9.1 -> 7.6
s, its pass 93.3 s), which the rule gives up. Both forms sit in one
kernel: 1.3-1.7x the per-item stack (`sm_86`, (pd|d) 7,680 -> 13,120 B,
the largest of FreeBreakfast's 135 units 16,208 -> 16,816 B). A register
cap instead (`-maxrregcount` 192, 168, 128 against 255) was 1-14% slower
split: the kernel already spills at 255.

THE SPHERICAL-GAMMA INPUT (`spherical=True`, `ssd2eri3_{la}{lb}{lP}`, the
low-stack form only, at every class, with any of `compact`, `shared`,
`span`): `M` in real solid harmonics on all three indices at spherical
`off_a`, `off_b`, `off_p`, `n_ao`, `n_aux` (FreeBreakfast's DF Hessian over
the fully spherical `ssperi3_` fit), carried per Cartesian aux row to a
local `(2la+1)(2lb+1)` block and per element to its Cartesian weight by
`kernel_geri3.SphericalGamma` -- `ssgeri3_`'s low-stack machinery, the
weights being `geri3`'s -- so the operated factors, contractions,
reduction and scatter are the Cartesian kernel's text. Interpreted against
this kernel over `U Ms Uᵀ` on every index, every class at `la + lb + lP
<= 3` and the three variants at (sd|p), within 0.03 eps of the host's
absolute twin over `|U| |Ms| |U|ᵀ` (gate 16;
test/test_kernel_eri3_deriv_spherical.py); up the ladder (#761) at (ff|i)
and two seeded-drawn classes, (sf|f) and (dd|f), on one-primitive bases,
and on the RTX 3080 at (pd|f) against the interpreter, each within 1e-12
of that twin (test/test_kernel_ssd2eri3.py). No unrolled spherical form, by
decision: FreeBreakfast emits the low-stack forms (#761).

SEVERAL DENSITIES (`max_dens > 1`, `ssd2eri3_{la}{lb}{lP}_d{max_dens}`,
FreeBreakfast#2840, this repo's #792): THE SPHERICAL-GAMMA INPUT over
`n_dens` densities a launch, `1 <= n_dens <= max_dens` a parameter after
`n_atom`, `M[n_dens, n_ao, n_ao, n_aux]` in and `H[n_dens, n_atom, 3,
n_atom, 3]` out (each slab zeroed by the caller), `H[d]` the
one-density kernel's over `M[d]`, as `kernel_geri3`'s SEVERAL DENSITIES
(#788) is at d1. A consumer whose densities share the second-derivative
integrals, FreeBreakfast's cubic force constants contracting each
coordinate's first-order Gamma, pays for the bra tables, the tower, `U`,
each element's operated factors and its 28 contractions once instead of
once a density. Per element the contractions are formed with the record
weight `w` alone into 45 element sums `tq..`; each density keeps its block
`Mq{d}`, its element weight `wd{d}` and 45 accumulators `q.._{d}`, and adds
`wd{d}` times each sum. The densities are unrolled to `max_dens`, so the
accumulators stay scalars; a density `d >= 1` past the launch's count is
skipped behind a uniform `d < n_dens` branch (its block not filled, its
weight not read, its sums not added, its `H` slab not touched); density 0
is unconditional. Every low-stack variant takes it (compact, `shared`,
`span`, a record pair a lane), since they share the element's body; the
Cartesian `M` refuses it. NOT BITWISE the one-density kernel: there the
weight `w wt` multiplies each contraction's first factor, here `wd{d}`
multiplies the element's sum, so the two agree to rounding
(test/test_kernel_eri3_deriv_spherical.py, at the module's bound, each
density alone, in every variant). `max_dens = 1` emits the one-density
kernel byte for byte.

A builder: vendor-neutral IR. It imports neither `ao/` nor
`hessian.host_eri3` (its witness) nor the interpreter nor `reference/`.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace

from felizjueves.eri.density_fit.kernel_metric import S_AUX
from felizjueves.gradient.kernel_g1e import Locals, axis_reader
from felizjueves.gradient.kernel_geri3 import SphericalGamma, cell_weights
from felizjueves.gradient.kernel_gk import (
    compact_extent,
    compact_index,
    compact_offset,
    tables_fragment,
)
from felizjueves.gradient.kernel_gmetric import (
    center_binds,
    center_cols,
    reads,
    tower,
)
from felizjueves.hessian.kernel_h1e import (
    ATOMIC_REASON,
    COMPONENTS,
    OPS,
    ZEROED_H,
    axis_ops,
    contractions,
    f_array,
    operated,
    operated_value,
    rolled,
)
from felizjueves.ir import (
    Assign,
    AtomicAdd,
    Barrier,
    Call,
    Decl,
    Expr,
    Factor,
    Fn,
    For,
    Fragment,
    If,
    Index,
    Inline,
    Intent,
    Kernel,
    Lit,
    Note,
    Param,
    Scalar,
    Space,
    Stmt,
    Var,
    WarpReduce,
)
from felizjueves.mmd import e_fragment as ef
from felizjueves.mmd.recurrence import (
    PQ_PARAMS,
    THETA,
    node_name,
    store_targets,
)
from felizjueves.plan.dag import BatchDag
from felizjueves.plan.pipeline import plan
from felizjueves.plan.schedule import Order, schedule
from felizjueves.plan.targets import hermite_targets
from felizjueves.spec import Operator, Spec, Target

__all__ = [
    "ACCUMULATORS",
    "LOWSTACK_MIN_L",
    "build_d2eri3_kernel",
    "shared_slots",
    "span_slots",
    "d2eri3_lowstack",
    "d2eri3_pair_lane",
    "d2eri3_name",
    "d2eri3_plan",
    "d2eri3_spec",
    "launch_shape",
]

CELL = "cell"  # one warp per (AO shell pair, aux shell)
BRA = "ib"  # the bra record, serial
KET = "ik"  # the aux record, serial inside the bra

Ops = tuple[str, str, str]
Ang = tuple[int, int, int]

# The cell's centre-centre components `(X, k, Y, l)`: `kernel_h1e`'s 21
# bra-bra ones, then the 18 bra-aux ones and the six aux-aux ones `k <= l`.
ACCUMULATORS: tuple[tuple[str, int, str, int], ...] = (
    *COMPONENTS,
    *((x, k, "C", l) for x in "AB" for k in range(3)
      for l in range(3)),  # noqa: E741
    *(("C", k, "C", l) for k in range(3) for l in range(k, 3)),  # noqa: E741
)


def d2eri3_spec(la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)` at derivative order 2, `Target.ERI3`."""
    return Spec(Operator.COULOMB, 2, (la, lb, lP), Target.ERI3)


def _class(cls: Spec | tuple[int, int, int]) -> tuple[int, int, int]:
    spec = cls if isinstance(cls, Spec) else d2eri3_spec(*cls)
    if spec.target is not Target.ERI3 or spec.derivative_order != 2:
        raise ValueError(f"{spec.key()} is not a d2 Target.ERI3 key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the hessian kernels take no levers")
    la, lb, lP = spec.am
    return la, lb, lP


def d2eri3_name(cls: Spec | tuple[int, int, int], *,
                spherical: bool = False, max_dens: int = 1) -> str:
    """The kernel name: `d2eri3_` and the three `l`s, `_`-separated once
    any is two digits (`kernel_eri3.eri3_name`'s rule); `ssd2eri3_` for
    THE SPHERICAL-GAMMA INPUT; `_d{max_dens}` after it for SEVERAL
    DENSITIES."""
    am = _class(cls)
    sep = "_" if max(am) > 9 else ""
    stem = ("ssd2eri3_" if spherical else "d2eri3_") + sep.join(map(str, am))
    return stem if max_dens == 1 else f"{stem}_d{max_dens}"


def d2eri3_plan(cls: Spec | tuple[int, int, int]) -> tuple[BatchDag, Order]:
    """The plan of the quartet `(la + 2, lb | lP, 0)`: the tower at
    `L + 2`."""
    la, lb, lP = _class(cls)
    (dag,) = plan(Spec(Operator.COULOMB, 0, (la + 2, lb, lP, 0),
                       Target.J)).dags
    return dag, schedule(dag)


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _fold(terms: list[Expr]) -> Expr:
    out = terms[0]
    for t in terms[1:]:
        out = _c(Fn.ADD, out, t)
    return out


def _prod(f: list[Expr]) -> Expr:
    return _mul(_mul(f[0], f[1]), f[2])


def _plus(*vs: tuple[int, ...]) -> Ang:
    return tuple(sum(v[d] for v in vs) for d in range(3))  # type: ignore[return-value]


def _units(*axes: int) -> Ang:
    return tuple(sum(a == d for a in axes) for d in range(3))  # type: ignore[return-value]


def _h(x: str, k: int, y: str, l: int) -> str:  # noqa: E741
    return f"h{x}{y}_{k}{l}"


def _density_name(ops: Ops, q: int, n: int) -> str:
    return "H_" + "_".join(o or "n" for o in ops) + f"_q{q}_{n}"


def build_d2eri3_kernel(cls: Spec | tuple[int, int, int], *,
                        name: str | None = None,
                        lowstack: bool | None = None,
                        compact: bool = False,
                        shared: bool = False,
                        span: bool = False,
                        window: int | None = None,
                        bra_slots: int | None = None,
                        spherical: bool = False,
                        pair_lane: bool | None = None,
                        max_dens: int = 1) -> Kernel:
    """The three-center Hessian kernel of one class (module docstring).

    `cls` is a d2 `Target.ERI3` `Spec` or `(la, lb, lP)`. `lowstack` picks
    the form: `None` (the default) is `d2eri3_lowstack(cls)` (THE
    LOW-STACK FORM), `True` / `False` force it. The name, parameters,
    launch and `H` contract are the same in both. `compact=True` stores
    the low-stack form's bra tables COMPACT (#1263, module docstring);
    the unrolled form refuses it. `shared=True` forms the bra tables and
    the tower once per record pair in SHARED memory (#1265, module
    docstring, THE WARP-SHARED TOWER); the unrolled form refuses it too.
    `span=True` is that tower over windows of `window` items that span
    record pairs AND bra records, the bra tables formed per axis by
    several lanes into `bra_slots` shared slots (#1346, module docstring,
    THE SPANNING WINDOWS); it needs `compact=True` and excludes
    `shared`. `spherical=True` reads `M` in real solid harmonics on all
    three indices (module docstring, THE SPHERICAL-GAMMA INPUT,
    `ssd2eri3_`), in the low-stack form only, at every class: `lowstack`
    `None` means it, `False` is refused. `pair_lane` gives a lane a record
    pair in a cell of a warp's worth of pairs (module docstring, A RECORD
    PAIR A LANE): `None` (the default) is `d2eri3_pair_lane(cls)`, `True` /
    `False` force it; the per-item low-stack form's alone, so `shared`,
    `span` and the unrolled form take it only as `None` or `False`.
    `max_dens > 1` is SEVERAL DENSITIES (module docstring): the kernel
    takes `n_dens`, from 1 to `max_dens`, densities `M[d]` into as many
    `H[d]`, with the spherical-Gamma input alone, in any low-stack
    variant."""
    la, lb, lP = _class(cls)
    if max_dens < 1:
        raise ValueError(f"{d2eri3_name((la, lb, lP))}: max_dens is at "
                         f"least 1, not {max_dens}")
    if max_dens > 1 and not spherical:
        raise ValueError(f"{d2eri3_name((la, lb, lP))}: several densities "
                         "are the spherical-Gamma input's alone")
    if spherical:
        if lowstack is False:
            raise ValueError(f"{d2eri3_name((la, lb, lP), spherical=True)}"
                             ": the spherical-Gamma input is the low-stack "
                             "form's alone")
        lowstack = True
    if lowstack is None:
        lowstack = d2eri3_lowstack((la, lb, lP))
    for flag, what in ((compact, "compact tables"),
                       (shared, "the warp-shared tower"),
                       (span, "spanning windows")):
        if flag and not lowstack:
            raise ValueError(f"{d2eri3_name((la, lb, lP))}: {what} are "
                             "the low-stack form's alone")
    if span and (shared or not compact):
        raise ValueError(f"{d2eri3_name((la, lb, lP))}: spanning windows "
                         "take compact tables and not `shared`")
    if not span and (window is not None or bra_slots is not None):
        raise ValueError(f"{d2eri3_name((la, lb, lP))}: `window` and "
                         "`bra_slots` are the spanning windows' alone")
    if pair_lane and (shared or span or not lowstack):
        raise ValueError(f"{d2eri3_name((la, lb, lP))}: a record pair a "
                         "lane is the per-item low-stack form's alone")
    if pair_lane is None:
        pair_lane = d2eri3_pair_lane((la, lb, lP)) and not (shared or span)
    if lowstack:
        return _build_lowstack((la, lb, lP), name, compact, shared,
                               span, window, bra_slots, spherical,
                               pair_lane, max_dens)
    Lab = la + lb
    dag, order = d2eri3_plan((la, lb, lP))
    fP = ef.center_fragment(lP)
    rowsB, rowsP = ef.block_rows(la, lb), ef.cartesians(lP)
    nP = len(rowsP)
    odd = lP % 2 == 1  # (-1)^{|tau|}, one sign for the class
    ib, ik, cell = Var(BRA), Var(KET), Var(CELL)
    ts2 = hermite_targets(Lab + 2)
    index2 = {t: n for n, t in enumerate(ts2)}

    # --- the bra side: per-axis E two up, the weighted densities -----------
    pool = Locals()
    F = operated(axis_reader(la + 2, lb + 2), pool, "")
    plain: Ops = ("", "", "")
    first = {(x, k): axis_ops(x, k, "", k) for x in "AB" for k in range(3)}
    triples: list[Ops] = [plain, *first.values(),
                          *(axis_ops(*c) for c in COMPONENTS)]
    dens: list[Stmt] = []
    names: dict[tuple[Ops, int, Ang], str] = {}  # (ops, q, t) -> name
    for ops in dict.fromkeys(triples):
        top = Lab + sum(map(len, ops))
        for q in range(nP):
            for n, t in enumerate(hermite_targets(top)):
                terms = [_mul(Var(f"w{r}_{q}"),
                              _prod([F(ops[d], d, a[d], b[d], t[d])
                                     for d in range(3)]))
                         for r, (a, b) in enumerate(rowsB)
                         if all(t[d] <= a[d] + b[d] + len(ops[d])
                                for d in range(3))]
                if terms:
                    names[ops, q, t] = _density_name(ops, q, n)
                    dens.append(Decl(names[ops, q, t], Scalar.F64,
                                     init=_fold(terms)))

    # --- the aux side: u_t,q and the 45 sums -------------------------------
    def contract(ops: Ops, up: Ang) -> list[tuple[str, Ang, int]]:
        """`(density, t + up, q)` of every live term of `SUM_q SUM_t
        H^{ops}_q,t u_{t + up},q`."""
        return [(nm, _plus(t, up), q) for (o, q, t), nm in names.items()
                if o == ops]

    sums: list[tuple[str, Fn, list[tuple[str, Ang, int]]]] = []
    plus_s, minus_s = (Fn.SUB, Fn.ADD) if odd else (Fn.ADD, Fn.SUB)
    for comp in COMPONENTS:
        sums.append((_h(*comp), plus_s, contract(axis_ops(*comp), (0, 0, 0))))
    for x in "AB":
        for k in range(3):
            for l in range(3):  # noqa: E741
                sums.append((_h(x, k, "C", l), minus_s,
                             contract(first[x, k], _units(l))))
    for k in range(3):
        for l in range(k, 3):  # noqa: E741
            sums.append((_h("C", k, "C", l), plus_s,
                         contract(plain, _units(k, l))))
    need = sorted({(index2[t], q) for _, _, terms in sums
                   for _, t, q in terms}, key=lambda x: (x[1], x[0]))
    inner: list[Stmt] = [Decl(f"u{n}_{q}", Scalar.F64, init=_fold([
        _mul(Var(node_name((_plus(ts2[n], tau), 0))),
             Index("Eket", (Lit(q), Lit(j))))
        for j, tau in center_cols(rowsP[q], lP)])) for n, q in need]
    wanted: set[str] = set()
    for st in inner:
        wanted |= reads(st.init)
    contracted: list[Stmt] = []
    for acc, fn, terms in sums:
        g = Var(acc)
        body = _fold([_mul(Var(nm), Var(f"u{index2[t]}_{q}"))
                      for nm, t, q in terms])
        contracted.append(Assign(g, _c(fn, g, _mul(Var("w"), body))))

    ket_body: tuple[Stmt, ...] = (
        Decl("aq", Scalar.F64, init=Index("alpha", (ik,))),
        *(Decl(nm, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                       Index("A", (ik, Lit(d)))))
          for d, nm in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var(ef.ZETA), Var("aq")),
            _c(Fn.ADD, Var(ef.ZETA), Var("aq"))))),
        Note(f"[t+tau]^(0) by the plan's DAG for the quartet ({la + 2},{lb}|"
             f"{lP},0) at L + 2 = {Lab + lP + 2}, the targets no u reads "
             "dropped with everything only they read"),
        *tower(order, dag, wanted),
        Decl("Eket", Scalar.F64, (Lit(nP), Lit(len(hermite_targets(lP))))),
        Inline(fP, center_binds(fP, Var("aq"), "Eket")),
        Note("u_t,q = SUM_tau [t+tau] Eket_q,tau over the live tau"),
        *inner,
        Decl("w", Scalar.F64, init=_mul(Var("sb"), Index(S_AUX, (ik,)))),
        Note(f"hXY {'-' if odd else '+'}= w SUM H^XY_t u_t (the Cartesian "
             f"rule twice); hXC {'+' if odd else '-'}= w SUM H^X_t "
             f"u_(t+1_l) (rule and shift); hCC {'-' if odd else '+'}= w SUM "
             f"H0_t u_(t+1_k+1_l) (the shift twice); (-1)^|tau| = "
             f"(-1)^{lP} on every live tau"),
        *contracted,
    )
    binds: dict[str, Expr] = {ef.ZETA: Var(ef.ZETA),
                              ef.HALF_INV_ZETA: Var("hiz")}
    for d in range(3):
        binds[Factor.pa(d).name_in_kernel] = Index("XPA", (ib, Lit(d)))
        binds[Factor.pb(d).name_in_kernel] = Index("XPB", (ib, Lit(d)))
    for arr in ef.AXIS_ARRAYS:
        binds[arr] = Var(arr)
    n_tab = ef.axis_table_extent(la + 2, lb + 2)
    bra_body: tuple[Stmt, ...] = (
        Decl(ef.ZETA, Scalar.F64, init=Index("zeta_ab", (ib,))),
        Note("hiz = 1/(2 zeta), not `half_inv_zeta`: the aux fragment binds "
             "that name"),
        Decl("hiz", Scalar.F64, init=_c(Fn.DIV, Lit(0.5), Var(ef.ZETA))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        Decl("sb", Scalar.F64, init=Index("s_ab", (ib,))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_bra", (ib,)))),
        Decl("eb2", Scalar.F64, init=_mul(Lit(2.0), Index("eb_ket", (ib,)))),
        Note(f"the undressed per-axis E^{{ij}}_t, i <= {la + 2}, j <= "
             f"{lb + 2}: two indices above the class on each side, for the "
             "derivative rule applied twice"),
        *(Decl(arr, Scalar.F64, (Lit(n_tab),)) for arr in ef.AXIS_ARRAYS),
        Inline(ef.axis_tables_fragment(la + 2, lb + 2), binds),
        Note("the operated factors, each declared where first read"),
        *pool.decls,
        Note("the weighted Hermite densities of this bra record, per "
             "operator triple and aux row"),
        *dens,
        For(KET, Var("p0"), Var("p1"), Lit(1), ket_body),
    )
    atom = {"A": Var("aa"), "B": Var("ab"), "C": Var("ap")}

    def at(x: str, k: int, y: str, l: int) -> Index:  # noqa: E741
        return Index("H", (atom[x], Lit(k), atom[y], Lit(l)))

    scatter: list[Stmt] = [Note(ATOMIC_REASON)]
    for x, k, y, l in ACCUMULATORS:  # noqa: E741
        h = Var(_h(x, k, y, l))
        scatter.append(AtomicAdd(at(x, k, y, l), h))
        if (x, k) != (y, l):
            scatter.append(AtomicAdd(at(y, l, x, k), h))
    per_cell: tuple[Stmt, ...] = (
        Decl("b0", Scalar.I32, init=Index("ab_rec0", (cell,))),
        Decl("b1", Scalar.I32, init=Index("ab_rec1", (cell,))),
        Decl("p0", Scalar.I32, init=Index("p_rec0", (cell,))),
        Decl("p1", Scalar.I32, init=Index("p_rec1", (cell,))),
        Decl("oa", Scalar.I32, init=Index("off_a", (cell,))),
        Decl("ob", Scalar.I32, init=Index("off_b", (cell,))),
        Decl("op", Scalar.I32, init=Index("off_p", (cell,))),
        Decl("aa", Scalar.I32, init=Index("atom_a", (cell,))),
        Decl("ab", Scalar.I32, init=Index("atom_b", (cell,))),
        Decl("ap", Scalar.I32, init=Index("atom_p", (cell,))),
        *cell_weights(la, lb, lP),
        *(Decl(_h(*c), Scalar.F64, init=Lit(0.0)) for c in ACCUMULATORS),
        Note("the bra records of the cell's shell pair, strided over the "
             "warp's lanes (#632)"),
        For(BRA, _c(Fn.ADD, Var("b0"), Call(Fn.THREAD_Y)), Var("b1"),
            Call(Fn.BLOCK_DIM_Y), bra_body),
        *_reduced([_h(*c) for c in ACCUMULATORS]),
        If(_c(Fn.LT, Call(Fn.THREAD_Y), Lit(1)), tuple(scatter)),
    )
    body: tuple[Stmt, ...] = (
        Note(f"Hessian of the three-center DF integral, class (la, lb, lP) "
             f"= ({la}, {lb}, {lP}): H[X, k, Y, l] += SUM_mnP M_mnP "
             "d2(mn|P)/dR_{X,k} dR_{Y,l} (felizjueves.hessian)"),
        Note(ZEROED_H),
        Note(LAUNCH_NOTE),
        Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
    )
    return Kernel(name or d2eri3_name((la, lb, lP)), _params(), body)


def launch_shape(n_cell: int, lanes: int) -> tuple[int, tuple[int, int]]:
    """`(n_cell, (1, lanes))`: one warp of `lanes` per cell (#632), the
    shape of `kernel_hkx`'s one warp per bra record."""
    for name, v in (("n_cell", n_cell), ("lanes", lanes)):
        if type(v) is not int or v < 1:
            raise ValueError(f"{name} = {v!r} is not a positive int")
    return n_cell, (1, lanes)


def _params(max_dens: int = 1) -> tuple[Param, ...]:
    """The parameter list, the same in both forms (module docstring); with
    `max_dens > 1` (SEVERAL DENSITIES) `n_dens` after `n_atom`, and `M` and
    `H` one slab a density."""

    def f64(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.I32, array=True, shape=shape)

    ncell, nbra, naux_rec = Var("n_cell"), Var("n_bra_rec"), Var("n_aux_rec")
    nao, naux, nat = Var("n_ao"), Var("n_aux"), Var("n_atom")
    many = max_dens > 1
    nd = Var("n_dens")
    return (
        Param("n_cell", Scalar.I32),
        Param("n_bra_rec", Scalar.I32),
        Param("n_aux_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        Param("n_aux", Scalar.I32),
        Param("n_atom", Scalar.I32),
        *((Param("n_dens", Scalar.I32),) if many else ()),
        f64("zeta_ab", (nbra,)),
        f64("P", (nbra, Lit(3))),
        f64("XPA", (nbra, Lit(3))),
        f64("XPB", (nbra, Lit(3))),
        f64("s_ab", (nbra,)),
        f64("ea_bra", (nbra,)),
        f64("eb_ket", (nbra,)),
        f64("A", (naux_rec, Lit(3))),
        f64("alpha", (naux_rec,)),
        f64(S_AUX, (naux_rec,)),
        *(i32(n, (ncell,)) for n in ("ab_rec0", "ab_rec1", "p_rec0",
                                     "p_rec1", "off_a", "off_b", "off_p",
                                     "atom_a", "atom_b", "atom_p")),
        f64("M", (nd, nao, nao, naux) if many else (nao, nao, naux)),
        Param("H", Scalar.F64, array=True, intent=Intent.OUT,
              shape=((nd,) if many else ()) + (nat, Lit(3), nat, Lit(3))),
    )



# ---------------------------------------------------------------------------
# The low-stack form (#694)
# ---------------------------------------------------------------------------

# every class from L = la + lb + lP = 3 (#694): the smallest L with an
# inadmissible unrolled class (data/measured/d2_df_lowstack.json)
LOWSTACK_MIN_L = 3
R_ARRAY = "R"  # [r]^(0) of one (bra, aux) pair, hermite_targets(L + 2) order
U_ARRAY = "U"  # SUM_tau [t+tau] E^q_tau of one aux row q, |t| <= la + lb + 2
AUX_TABLES = ("Cx", "Cy", "Cz")  # the aux record's single-center tables

LOWSTACK_NOTE = (
    "LOW-STACK (#694): no weighted densities and no per-cell weights; per "
    "aux record [r]^(0) into a local R as it forms, per aux row U[t] = "
    "SUM_tau R[t + tau] E^q_tau, and per element (a, b, q) its weight from "
    "M, the operated per-axis factors F{op}[d, t] and the 28 contractions "
    "against U[t + up] as loops (the low-stack d2v's, kernel_h1e)")


def d2eri3_pair_lane(cls: Spec | tuple[int, int, int]) -> bool:
    """Whether the per-item form of `cls` gives a lane a record pair in a
    cell of a warp's worth of pairs (module docstring, A RECORD PAIR A
    LANE): `la >= 1` or `lb = 0`, where it was measured to pay."""
    la, lb, _ = _class(cls)
    return la >= 1 or lb == 0


def d2eri3_lowstack(cls: Spec | tuple[int, int, int]) -> bool:
    """THE SELECTION RULE (#694): True when `la + lb + lP >=
    LOWSTACK_MIN_L`; there `build_d2eri3_kernel` emits the low-stack form
    by default. False below, where the unrolled text is unchanged."""
    return sum(_class(cls)) >= LOWSTACK_MIN_L


def _iadd(x: Expr, y: Expr) -> Expr:
    return _c(Fn.ADD, x, y)


def _q_name(x: str, k: int, y: str, l: int) -> str:  # noqa: E741
    """The accumulator `kernel_h1e.contractions` names for the component
    `(x, k, y, l)`: `qXY_kl`, `qX_kl` (`y` the aux centre), `qC_kl`."""
    if x == y == "C":
        return f"qC_{k}{l}"
    if y == "C":
        return f"q{x}_{k}{l}"
    return "q" + _h(x, k, y, l)[1:]


def _build_lowstack(am: tuple[int, int, int], name: str | None,
                    compact: bool = False, shared: bool = False,
                    span: bool = False, window: int | None = None,
                    bra_slots: int | None = None,
                    spherical: bool = False,
                    pair_lane: bool = False,
                    max_dens: int = 1) -> Kernel:
    """`build_d2eri3_kernel`'s kernel with no density and no weight held
    (module docstring, THE LOW-STACK FORM): the same parameters, launch and
    `H` contract. `compact` stores the bra tables compact (#1263); `shared`
    forms them and the tower once per record pair in shared memory
    (#1265); `max_dens > 1` is SEVERAL DENSITIES."""
    la, lb, lP = am
    Lab = la + lb
    L2 = Lab + lP + 2  # the tower's order
    dag, order = d2eri3_plan(am)
    if compact:
        fB = tables_fragment(la + 2, lb + 2, ef.AXIS_ARRAYS)
        n_tab = compact_extent(la + 2, lb + 2)

        def index(i: Expr, j: Expr, t: Expr) -> Expr:
            at = compact_index(i, j, t, lb + 2)
            return _iadd(Var(B_SLOT), at) if span else at
    else:
        fB = ef.axis_tables_fragment(la + 2, lb + 2)
        n_tab = ef.axis_table_extent(la + 2, lb + 2)
        index = None
    fP = ef.center_tables_fragment(lP)
    odd = lP % 2 == 1  # (-1)^{|tau|}, one sign for the class
    cell, ib, ik = Var(CELL), Var(BRA), Var(KET)
    targets = frozenset(_plus(t, tau) for t in hermite_targets(Lab + 2)
                        for q in ef.cartesians(lP)
                        for _, tau in center_cols(q, lP))
    tw = store_targets(tower(order, dag, {node_name((r, 0)) for r in targets}),
                       targets, L2, R_ARRAY)
    lb_t, L_t = lb + 2, Lab + 4  # the bra record's tables
    width = Lab + 3  # one axis's operated factor, t <= a_d + b_d + 2
    contracted = contractions(la, lb)
    n_r = len(hermite_targets(L2))
    n_qa = len(ef.cartesians(lP)) * len(ef.cartesians(la))
    n_slot = (shared_slots(n_qa, n_r, 3 * n_tab) if shared else 1)
    if span:
        window = SPAN_ITEMS if window is None else window
        bra_slots = SPAN_BRA_SLOTS if bra_slots is None else bra_slots
        for what, v in (("window", window), ("bra_slots", bra_slots)):
            if type(v) is not int or v < 1:
                raise ValueError(f"{what} = {v!r} is not a positive int")
        n_slot = span_slots(n_qa, window)

    name = name or d2eri3_name(am, spherical=spherical, max_dens=max_dens)
    sg = SphericalGamma(name, la, lb, lP) if spherical else None
    many = max_dens > 1
    sgs = ([SphericalGamma(name, la, lb, lP, d, sg.tabs)
            for d in range(max_dens)] if many and sg is not None else [])

    def live(d: int, stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        """`stmts` of density `d`, behind `d < n_dens` past the first,
        which every launch has (SEVERAL DENSITIES)."""
        if d == 0:
            return stmts
        return (If(_c(Fn.LT, Lit(d), Var("n_dens")), stmts),)

    def acc(q: str, d: int) -> str:
        """Density `d`'s accumulator of the sum `q`."""
        return f"{q}_{d}" if many else q

    dens = range(max_dens) if many else range(1)
    sums = [q for _, ups in contractions(la, lb) for _, q in ups]

    def m_at(i: Expr, j: Expr) -> Index:
        return Index("M", (i, j, _iadd(Var("op"), Var("rq"))))

    def per_q(q: tuple[Expr, Expr, Expr],
              a_loop: bool = False) -> tuple[Stmt, ...]:
        def u_of(t: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def r_at(tau: tuple[Expr, Expr, Expr]) -> Expr:
                h = ef.hermite_index(tuple(_iadd(t[d], tau[d])
                                           for d in range(3)))
                return Index(R_ARRAY, (_iadd(Var(R_SLOT), h)
                                       if shared or span else h,))
            return (*ef.rolled_center_sum(lP, q, r_at, "u", tag="c",
                                          arrays=AUX_TABLES),
                    Assign(Index(U_ARRAY, (ef.hermite_index(t),)), Var("u")))

        def row(a: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def elem(b: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
                m, n = _iadd(Var("oa"), Var("ra")), _iadd(Var("ob"), Var("rb"))
                off = _iadd(m_at(m, n), m_at(n, m))
                if many:
                    weight: tuple[Stmt, ...] = tuple(
                        st for d, g_ in enumerate(sgs)
                        for st in (
                            (*g_.weight(), Decl(f"wd{d}", Scalar.F64,
                                                init=Var(g_.wt)))
                            if d == 0 else
                            (Decl(f"wd{d}", Scalar.F64, init=Lit(0.0)),
                             *live(d, (*g_.weight(), Assign(
                                 Var(f"wd{d}"), Var(g_.wt)))))))
                elif sg is not None:
                    weight = sg.weight()
                elif la != lb:
                    weight = (Decl("wt", Scalar.F64, init=off),)
                else:
                    weight = (
                        Decl("wt", Scalar.F64, init=Lit(0.0)),
                        If(Var("differ"), (Assign(Var("wt"), off),),
                           (Assign(Var("wt"), m_at(m, _iadd(
                               Var("oa"), Var("rb")))),)),
                    )
                out: list[Stmt] = [
                    Decl("rb", Scalar.I32, init=ef.cartesian_index("b")),
                    *weight,
                    Decl("wr", Scalar.F64, init=Var("w") if many
                         else _mul(Var("w"), Var("wt"))),
                    Note("F{op}[d, t] = (op E)^{a_d b_d}_t on each axis, "
                         "kernel_h1e.operated's rule with the element's "
                         "indices at run time"),
                ]
                for op in OPS:
                    for d in range(3):
                        top = _iadd(_iadd(a[d], b[d]), Lit(len(op) + 1))
                        out.append(For("q_t", Lit(0), top, Lit(1), (
                            *operated_value(op, d, a[d], b[d], Var("q_t"),
                                            "o", lb_t, L_t, index=index),
                            Assign(Index(f_array(op), (_iadd(
                                Lit(d * width), Var("q_t")),)), Var("o")),
                        )))
                if not many:
                    out.append(Note("q += wr SUM_t PROD_d F{o_d}[d, t_d] "
                                    "U[t + up], rolled over t per axis"))
                    out += [rolled(ops, ups, a, b, width, src=U_ARRAY)
                            for ops, ups in contracted]
                    return tuple(out)
                out.append(Note("SEVERAL DENSITIES: tq = w SUM_t PROD_d "
                                "F{o_d}[d, t_d] U[t + up] once, then each "
                                "density's q_d += wd{d} tq"))
                out += [Decl(f"t{q}", Scalar.F64, init=Lit(0.0))
                        for q in sums]
                out += [rolled(ops, [(up, f"t{q}") for up, q in ups], a, b,
                               width, src=U_ARRAY)
                        for ops, ups in contracted]
                for d in dens:
                    out += live(d, tuple(
                        Assign(Var(acc(q, d)), _iadd(Var(acc(q, d)), _mul(
                            Var(f"wd{d}"), Var(f"t{q}"))))
                        for q in sums))
                return tuple(out)
            return (Decl("ra", Scalar.I32, init=ef.cartesian_index("a")),
                    ef.cartesian_loops(lb, ("bx", "by", "bz"), elem, tag="b"))

        return (
            Decl("rq", Scalar.I32, init=ef.cartesian_index("q")),
            *((st for d, g_ in enumerate(sgs) for st in live(d, g_.fill()))
              if many else sg.fill() if sg is not None else ()),
            Note("U[t] = SUM_tau [t+tau]^(0) E^q_tau over the live tau of "
                 "this aux row, for every |t| <= la + lb + 2"),
            ef.hermite_loops(Lab + 2, u_of, tag="h"),
            *((For(ITEM_A, Lit(0), Lit(len(ef.cartesians(la))), Lit(1), (
                *_cartesian_of("a", la, Var(ITEM_A), ("ax", "ay", "az")),
                *row((Var("ax"), Var("ay"), Var("az"))))),)
              if a_loop else
              (*_cartesian_of("a", la, Var(ITEM_A), ("ax", "ay", "az")),
               *row((Var("ax"), Var("ay"), Var("az"))))),
        )

    aux_binds: dict[str, Expr] = {n: Var(n) for n in AUX_TABLES}
    if ef.HALF_INV_ZETA in fP.binds:
        aux_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("aq"))
    aq = Decl("aq", Scalar.F64, init=Index("alpha", (ik,)))
    pair_tower: tuple[Stmt, ...] = (
        *(Decl(nm, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                       Index("A", (ik, Lit(d)))))
          for d, nm in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("aq")),
            _c(Fn.ADD, Var("ze"), Var("aq"))))),
        Note(f"[t+tau]^(0) by the plan's DAG for the quartet ({la + 2},{lb}|"
             f"{lP},0) at L + 2 = {L2}, the targets no U reads dropped, each "
             "live one stored into R as it forms"),
        *tw,
    )
    aux_tables: tuple[Stmt, ...] = (
        Note("the aux record's single-center E, per axis: "
             "e_fragment.center_tables_fragment, inlined"),
        *(Decl(n, Scalar.F64, (Lit(ef.center_table_extent(lP)),))
          for n in AUX_TABLES),
        Inline(fP, aux_binds),
        Decl("w", Scalar.F64, init=_mul(Var("sb"), Index(S_AUX, (ik,)))),
    )
    item: tuple[Stmt, ...] = (
        *_cartesian_of("q", lP, Var(ITEM_Q), ("qx", "qy", "qz")),
        *per_q((Var("qx"), Var("qy"), Var("qz"))),
    )
    ket_body = (aq, *pair_tower, *aux_tables, *item)
    pair_item: tuple[Stmt, ...] = (
        For(ITEM_Q, Lit(0), Lit(len(ef.cartesians(lP))), Lit(1), (
            *_cartesian_of("q", lP, Var(ITEM_Q), ("qx", "qy", "qz")),
            *per_q((Var("qx"), Var("qy"), Var("qz")), a_loop=True))),)
    bra_binds: dict[str, Expr] = {ef.ZETA: Var("ze"),
                                  **{n: Var(n) for n in ef.AXIS_ARRAYS}}
    if ef.HALF_INV_ZETA in fB.binds:
        bra_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("ze"))
    for d in range(3):
        bra_binds[Factor.pa(d).name_in_kernel] = Index("XPA", (ib, Lit(d)))
        bra_binds[Factor.pb(d).name_in_kernel] = Index("XPB", (ib, Lit(d)))
    bra_head: tuple[Stmt, ...] = (
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
    )
    bra_weights: tuple[Stmt, ...] = (
        Decl("sb", Scalar.F64, init=Index("s_ab", (ib,))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_bra", (ib,)))),
        Decl("eb2", Scalar.F64, init=_mul(Lit(2.0), Index("eb_ket", (ib,)))),
    )
    tables_note = Note(f"the undressed per-axis E^{{ij}}_t, i <= {la + 2}, "
                       f"j <= {lb + 2}: two indices above the class on each "
                       "side, for the derivative rule applied twice")
    table_decls = tuple(
        Decl(n, Scalar.F64, (Lit(n_tab),),
             Space.SHARED if shared else Space.LOCAL)
        for n in ef.AXIS_ARRAYS)
    bra_body: tuple[Stmt, ...] = (
        *bra_head, *bra_weights, tables_note,
        *(() if shared else table_decls), Inline(fB, bra_binds),
    )
    atom = {"A": Var("aa"), "B": Var("ab"), "C": Var("ap")}

    def at(x: str, k: int, y: str, l: int,  # noqa: E741
           d: int = 0) -> Index:
        sub = (atom[x], Lit(k), atom[y], Lit(l))
        return Index("H", (Lit(d), *sub) if many else sub)

    plus_s = not odd  # hXY, hCC carry (-1)^{lP}; hXC the opposite
    signed: list[Stmt] = [Note(
        f"hXY = {'-' if odd else '+'}qXY (the Cartesian rule twice), hXC = "
        f"{'+' if odd else '-'}qX (rule and shift), hCC = "
        f"{'-' if odd else '+'}qC (the shift twice): (-1)^|tau| = "
        f"(-1)^{lP} on every live tau")]
    for d in dens:
        for x, k, y, l in ACCUMULATORS:  # noqa: E741
            q = Var(acc(_q_name(x, k, y, l), d))
            pos = plus_s if (y != "C" or x == "C") else not plus_s
            signed.append(Decl(acc(_h(x, k, y, l), d), Scalar.F64,
                               init=q if pos else _c(Fn.SUB, Lit(0.0), q)))
    scatter: list[Stmt] = [Note(ATOMIC_REASON)]
    for d in dens:
        adds: list[Stmt] = []
        for x, k, y, l in ACCUMULATORS:  # noqa: E741
            h = Var(acc(_h(x, k, y, l), d))
            adds.append(AtomicAdd(at(x, k, y, l, d), h))
            if (x, k) != (y, l):
                adds.append(AtomicAdd(at(y, l, x, k, d), h))
        scatter += live(d, tuple(adds)) if many else adds
    differ: tuple[Stmt, ...] = ()
    if sg is not None:
        differ = sg.cell_decls()
    elif la == lb:
        differ = (Decl("differ", Scalar.I32, init=_c(
            Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
            _c(Fn.LT, Var("ob"), Var("oa")))),)
    per_cell: tuple[Stmt, ...] = (
        Decl("b0", Scalar.I32, init=Index("ab_rec0", (cell,))),
        Decl("b1", Scalar.I32, init=Index("ab_rec1", (cell,))),
        Decl("p0", Scalar.I32, init=Index("p_rec0", (cell,))),
        Decl("p1", Scalar.I32, init=Index("p_rec1", (cell,))),
        Decl("oa", Scalar.I32, init=Index("off_a", (cell,))),
        Decl("ob", Scalar.I32, init=Index("off_b", (cell,))),
        Decl("op", Scalar.I32, init=Index("off_p", (cell,))),
        Decl("aa", Scalar.I32, init=Index("atom_a", (cell,))),
        Decl("ab", Scalar.I32, init=Index("atom_b", (cell,))),
        Decl("ap", Scalar.I32, init=Index("atom_p", (cell,))),
        *differ,
        Note(LOWSTACK_NOTE),
        *((g_.mq_decl() for g_ in sgs) if many
          else (sg.mq_decl(),) if sg is not None else ()),
        *(Decl(acc(q, d), Scalar.F64, init=Lit(0.0))
          for d in dens for q in sums),
        *(Decl(n, Scalar.F64, (Lit(k * len(hermite_targets(x))),),
               Space.SHARED if (shared or span) and n == R_ARRAY
               else Space.LOCAL)
          for n, x, k in ((R_ARRAY, L2, n_slot), (U_ARRAY, Lab + 2, 1))),
        *(Decl(f_array(op), Scalar.F64, (Lit(3 * width),)) for op in OPS),
        *((Note(SHARED_NOTE), *table_decls,
           *_shared_pairs(len(ef.cartesians(lP)), len(ef.cartesians(la)),
                          n_slot, n_r,
                          (bra_head[0], tables_note, Inline(fB, bra_binds)),
                          (*bra_head, aq, *_slotted(pair_tower)),
                          (*bra_weights,
                           *((aq,) if ef.HALF_INV_ZETA in fP.binds else ()),
                           *aux_tables), item))
          if shared else
          (Note(SPAN_NOTE),
           Decl(SPAN_TABLES, Scalar.F64, (Lit(3 * bra_slots * n_tab),),
                Space.SHARED),
           *_span_pairs(n_qa, len(ef.cartesians(la)), window, n_r,
                        bra_slots, n_tab,
                        _span_tables(la + 2, lb + 2),
                        (*bra_head, aq, *_slotted(pair_tower)),
                        (*bra_weights,
                         *((aq,) if ef.HALF_INV_ZETA in fP.binds else ()),
                         *aux_tables),
                        _spanned(item, bra_slots * n_tab)))
          if span else
          (Note(ITEM_NOTE),
           *_items(len(ef.cartesians(lP)), len(ef.cartesians(la)),
                   (*bra_body, *ket_body)))
          if not pair_lane else
          (Note(PAIR_NOTE),
           If(_c(Fn.LT, _mul(_c(Fn.SUB, Var("b1"), Var("b0")),
                             _c(Fn.SUB, Var("p1"), Var("p0"))),
                 Call(Fn.BLOCK_DIM_Y)),
              _items(len(ef.cartesians(lP)), len(ef.cartesians(la)),
                     (*bra_body, *ket_body)),
              _items(1, 1, (*bra_body, aq, *pair_tower, *aux_tables,
                            *pair_item), pairs=True)))),
        *_reduced([acc(q, d) for d in dens for q in sums]),
        *signed,
        If(_c(Fn.LT, Call(Fn.THREAD_Y), Lit(1)), tuple(scatter)),
    )
    body: tuple[Stmt, ...] = (
        Note(f"Hessian of the three-center DF integral, class (la, lb, lP) "
             f"= ({la}, {lb}, {lP}), LOW-STACK (#694): H[X, k, Y, l] += "
             "SUM_mnP M_mnP d2(mn|P)/dR_{X,k} dR_{Y,l} (felizjueves.hessian)"),
        Note(ZEROED_H),
        Note(LAUNCH_NOTE),
        Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
    )
    return Kernel(name, _params(max_dens), body,
                  sg.consts() if sg is not None else ())


# ---------------------------------------------------------------------------
# The thread mapping (#632): one warp per cell
# ---------------------------------------------------------------------------

LANES = "lanes"  # a lane's place in its cell's warp is THREAD_Y
ITEM = "it"  # the item a lane is on, strided by the warp's width
ITEM_Q = "it_q"  # the item's aux row, cartesians(lP) order
ITEM_A = "it_a"  # the item's bra row a, cartesians(la) order

LAUNCH_NOTE = ("launch: blockDim = (1, warp width), one warp per (AO shell "
               "pair, aux shell) cell; the lanes stride over the cell's "
               "items (#632)")
PAIR_NOTE = (
    "a record pair a lane (FreeBreakfast#2541): a cell of at least a warp's "
    "worth of (bra record, aux record) pairs gives each lane whole pairs, "
    "its bra tables and tower formed once and its aux rows q and bra rows a "
    "looped in the lane; a cell of fewer takes the per-item items below")
ITEM_NOTE = (
    "#632: the cell's items, (bra record, aux record, aux row q, bra row a) "
    "with a fastest, strided over the warp's lanes; each item forms its own "
    "bra tables, tower and U (the lanes on one record pair form the same ones "
    "in step) and adds its rows' terms into the lane's accumulators, which "
    "are summed over the warp once per cell")


def _cartesian_of(tag: str, l: int, i: Expr,  # noqa: E741
                  names: tuple[str, str, str]) -> tuple[Stmt, ...]:
    """The row at `i` in `cartesians(l)` (`e_fragment.cartesian_loops`'
    order, without the loops): `{tag}_u` the number of `k` in `1..l` with
    `k (k + 1) / 2 <= i`, `{tag}_w = i - u (u + 1) / 2`, and the three
    components `l - u`, `u - w`, `w` as the I32 locals `names`."""
    u, w = Var(f"{tag}_u"), Var(f"{tag}_w")
    count: Expr = Lit(0)
    for k in range(1, l + 1):
        count = _iadd(count, _c(Fn.LT, Lit(k * (k + 1) // 2 - 1), i))
    cx, cy, cz = names
    return (
        Decl(u.name, Scalar.I32, init=count),
        Decl(w.name, Scalar.I32, init=_c(Fn.SUB, i, _c(
            Fn.DIV, _mul(u, _iadd(u, Lit(1))), Lit(2)))),
        Decl(cx, Scalar.I32, init=_c(Fn.SUB, Lit(l), u)),
        Decl(cy, Scalar.I32, init=_c(Fn.SUB, u, w)),
        Decl(cz, Scalar.I32, init=w),
    )


def _items(n_q: int, n_a: int, body: tuple[Stmt, ...],
           pairs: bool = False) -> tuple[Stmt, ...]:
    """The cell's `n_bra n_aux n_q n_a` items, `a` fastest, strided over the
    warp's lanes (`THREAD_Y`, stride `BLOCK_DIM_Y`): each declares its bra
    record `ib`, aux record `ik`, aux row `it_q` and bra row `it_a`, then
    runs `body`. The bounds are warp-uniform; the lanes past the last item
    idle to the reduction. `pairs` makes an item a whole (bra record, aux
    record) pair (A RECORD PAIR A LANE): `ib` and `ik` alone are declared,
    the rows left to `body`'s loops."""
    it = Var(ITEM)

    def mod(x: Expr, n: Expr, quo: str) -> Expr:
        return _c(Fn.SUB, x, _mul(Var(quo), n))

    n_b = _c(Fn.SUB, Var("b1"), Var("b0"))
    n_p = _c(Fn.SUB, Var("p1"), Var("p0"))
    decode: tuple[Stmt, ...] = (
        Decl("it_r", Scalar.I32, init=_c(Fn.DIV, it, Lit(n_a))),
        Decl(ITEM_A, Scalar.I32, init=mod(it, Lit(n_a), "it_r")),
        Decl("it_s", Scalar.I32, init=_c(Fn.DIV, Var("it_r"), Lit(n_q))),
        Decl(ITEM_Q, Scalar.I32, init=mod(Var("it_r"), Lit(n_q), "it_s")),
        Decl("it_b", Scalar.I32, init=_c(Fn.DIV, Var("it_s"), Var("n_p"))),
        Decl(BRA, Scalar.I32, init=_iadd(Var("b0"), Var("it_b"))),
        Decl(KET, Scalar.I32, init=_iadd(Var("p0"), mod(
            Var("it_s"), Var("n_p"), "it_b"))),
    )
    if pairs:
        decode = (
            Decl("it_b", Scalar.I32, init=_c(Fn.DIV, it, Var("n_p"))),
            Decl(BRA, Scalar.I32, init=_iadd(Var("b0"), Var("it_b"))),
            Decl(KET, Scalar.I32, init=_iadd(Var("p0"), mod(
                it, Var("n_p"), "it_b"))),
        )
        return (
            Decl("n_p", Scalar.I32, init=n_p),
            Decl("n_it", Scalar.I32, init=_mul(n_b, Var("n_p"))),
            For(ITEM, Call(Fn.THREAD_Y), Var("n_it"), Call(Fn.BLOCK_DIM_Y),
                (*decode, *body)),
        )
    return (
        Decl("n_p", Scalar.I32, init=n_p),
        Decl("n_it", Scalar.I32, init=_mul(_mul(n_b, Var("n_p")),
                                           Lit(n_q * n_a))),
        For(ITEM, Call(Fn.THREAD_Y), Var("n_it"), Call(Fn.BLOCK_DIM_Y),
            (*decode, *body)),
    )


R_SLOT = "r_off"  # the start of a record pair's slot in the shared R
SHARED_ITEMS = 64  # the items a phase aims at: two warps of 32 lanes
SHARED_DOUBLES = 2048  # the shared budget a warp: 16 KiB


def shared_slots(n_items: int, n_r: int, n_tables: int) -> int:
    """THE WARP-SHARED TOWER's slots (#1265): how many aux records of one
    bra record share a phase, each its own `R` (`n_r` doubles) in shared
    memory beside the bra tables (`n_tables`). Enough that a phase has
    `SHARED_ITEMS` items (`n_items` a pair), within `SHARED_DOUBLES`
    doubles, and at least one."""
    want = -(-SHARED_ITEMS // n_items)
    room = (SHARED_DOUBLES - n_tables) // n_r
    return max(1, min(want, room))


def _slotted(body: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """The tower `body` with each store into `R` moved into its pair's
    slot, `R[r_off + i]` (`store_targets` puts them at the top level)."""
    out: list[Stmt] = []
    for st in body:
        if (isinstance(st, Assign) and isinstance(st.dst, Index)
                and st.dst.array == R_ARRAY):
            (i,) = st.dst.at
            st = Assign(Index(R_ARRAY, (_iadd(Var(R_SLOT), i),)), st.value)
        out.append(st)
    return tuple(out)


SHARED_NOTE = (
    "WARP-SHARED TOWER (#1265): the bra tables (per bra record, by lane 0) "
    "and the tower R (per record pair, a lane each, into its slot) are "
    "formed once into SHARED memory, a phase of aux records at a time; "
    "between two barriers the lanes take the phase's items (pair, aux row "
    "q, bra row a) at the places #632's global stride gives them, so each "
    "lane adds the same terms in the same order as the per-item form")


def _shared_pairs(n_q: int, n_a: int, n_slot: int, n_r: int,
                  tables: tuple[Stmt, ...], tower: tuple[Stmt, ...],
                  per_item: tuple[Stmt, ...],
                  item: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """The cell's record pairs `(ib, ik)`, `ik` inner, in PHASES of up to
    `n_slot` aux records of one bra record (warp-uniform loops). Per bra
    record lane 0 runs `tables` (the shared bra tables). Per phase the
    lanes form the phase's towers, one pair each, into their `R` slots
    (`r_off = g n_r`); a `Barrier`; then every lane takes the phase's
    items `j = (g n_q + q) n_a + a` that #632's mapping (`_items`) hands
    it -- global item `pr0 n_q n_a + j`, `pr0` the phase's first pair,
    strided by the warp's width from the lane, so `j` from `(lane - pr0
    n_q n_a) mod width` -- running `per_item` and `item`. A closing
    `Barrier` keeps the next phase's writes behind every read of this
    one."""
    n_qa = n_q * n_a
    lane, width = Call(Fn.THREAD_Y), Call(Fn.BLOCK_DIM_Y)
    it = Var(ITEM)

    def mod(x: Expr, n: Expr) -> Expr:
        return _c(Fn.SUB, x, _mul(_c(Fn.DIV, x, n), n))

    def slot(g: Expr) -> tuple[Stmt, ...]:
        return (Decl(KET, Scalar.I32, init=_iadd(Var("kb"), g)),
                Decl(R_SLOT, Scalar.I32, init=_mul(g, Lit(n_r))))

    phase: tuple[Stmt, ...] = (
        Decl("n_g", Scalar.I32, init=_c(Fn.SUB, Var("p1"), Var("kb"))),
        If(_c(Fn.LT, Lit(n_slot), Var("n_g")),
           (Assign(Var("n_g"), Lit(n_slot)),)),
        For("tw_g", lane, Var("n_g"), width, (*slot(Var("tw_g")), *tower)),
        Barrier(),
        Decl("it_p", Scalar.I32, init=_mul(_iadd(
            _mul(_c(Fn.SUB, Var(BRA), Var("b0")), Var("n_p")),
            _c(Fn.SUB, Var("kb"), Var("p0"))), Lit(n_qa))),
        Decl("it_0", Scalar.I32, init=mod(_c(Fn.SUB, _iadd(lane, width),
                                              mod(Var("it_p"), width)),
                                          width)),
        For(ITEM, Var("it_0"), _mul(Var("n_g"), Lit(n_qa)), width, (
            Decl("it_g", Scalar.I32, init=_c(Fn.DIV, it, Lit(n_qa))),
            Decl("it_j", Scalar.I32, init=_c(Fn.SUB, it, _mul(
                Var("it_g"), Lit(n_qa)))),
            Decl(ITEM_Q, Scalar.I32, init=_c(Fn.DIV, Var("it_j"), Lit(n_a))),
            Decl(ITEM_A, Scalar.I32, init=_c(Fn.SUB, Var("it_j"), _mul(
                Var(ITEM_Q), Lit(n_a)))),
            *slot(Var("it_g")),
            *per_item,
            *item,
        )),
        Barrier(),
    )
    return (
        Decl("n_p", Scalar.I32, init=_c(Fn.SUB, Var("p1"), Var("p0"))),
        For(BRA, Var("b0"), Var("b1"), Lit(1), (
            If(_c(Fn.LT, lane, Lit(1)), tables),
            For("kb", Var("p0"), Var("p1"), Lit(n_slot), phase),
        )),
    )

# ---------------------------------------------------------------------------
# The spanning windows (#1346)
# ---------------------------------------------------------------------------

B_SLOT = "b_off"  # the start of a bra record's slot in each shared table
T_SLOT = "t_off"  # the start of one (axis, bra slot) table, its writer's
SPAN_TABLES = "Es"  # the shared bra tables, [axis][bra slot][compact entry]
SPAN_ITEMS = 32  # the items a window aims at: one round of 32 lanes
SPAN_BRA_SLOTS = 2  # the bra records a window may span

SPAN_NOTE = (
    "SPANNING WINDOWS (#1346): the cell's items in windows of consecutive "
    "items that span record pairs and bra records; per window the lanes "
    "form, as one strided set of units, each spanned bra record's three "
    "axis tables (one lane an axis) and each spanned pair's tower R into "
    "shared slots; between two barriers each lane takes the window's items "
    "at the places #632's global stride gives it, so each lane adds the "
    "same terms in the same order as the per-item form")


def span_slots(n_items: int, window: int) -> int:
    """THE SPANNING WINDOWS' tower slots (#1346): the most record pairs
    `window` consecutive items can touch, `n_items` a pair."""
    return (window - 1) // n_items + 2


def _span_tables(l1: int, l2: int) -> Fragment:
    """One axis's compact table of `(l1, l2)` into the shared `Es` at
    `t_off`: `e_fragment.axis_fragment(l1, l2, 0)`'s recurrence statement
    for statement, its `PA`, `PB` bound by the host to whichever axis the
    lane forms, then every `E^{ij}_t` stored at `t_off +
    compact_offset(i, j, l2) + t` -- the values `kernel_gk.tables_fragment`
    stores, bitwise, since an axis's recurrence reads only its own axis."""
    frag = ef.axis_fragment(l1, l2, 0)
    stores = tuple(
        Assign(Index(SPAN_TABLES, (_iadd(Var(T_SLOT), Lit(
            compact_offset(i, j, l2) + t)),)), Var(ef.e_name(0, i, j, t)))
        for i in range(l1 + 1) for j in range(l2 + 1)
        for t in range(i + j + 1))
    return Fragment(f"e_span_table_{l1}{l2}",
                    (*frag.binds, T_SLOT, SPAN_TABLES), (*frag.body, *stores))


def _rebased(node, stride: int):
    """`node` with every read of `Ex`, `Ey`, `Ez` moved into the shared
    `Es` at `d stride + ` its index (`d` the axis)."""
    if isinstance(node, tuple):
        return tuple(_rebased(x, stride) for x in node)
    if not is_dataclass(node):
        return node
    out = replace(node, **{f.name: _rebased(getattr(node, f.name), stride)
                           for f in fields(node)})
    if isinstance(out, Index) and out.array in ef.AXIS_ARRAYS:
        d = ef.AXIS_ARRAYS.index(out.array)
        (k,) = out.at
        return Index(SPAN_TABLES, (_iadd(Lit(d * stride), k),))
    return out


def _spanned(item: tuple[Stmt, ...], stride: int) -> tuple[Stmt, ...]:
    return _rebased(item, stride)


def _span_pairs(n_qa: int, n_a: int, window: int, n_r: int, n_bslot: int,
                n_tab: int, tables: Fragment, tower: tuple[Stmt, ...],
                per_item: tuple[Stmt, ...],
                item: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """The cell's items in WINDOWS of consecutive items (warp-uniform
    loops): `window` of them, cut at the end of the cell and at the end of
    the `n_bslot`th bra record from the window's first, so a window spans
    at most `n_bslot` bra records (and at most `n_slot` pairs by
    `span_slots`). Per window, units `u` strided over the
    lanes: the first `3 n_bt` form the spanned bra records' tables, `bs =
    u / 3`, axis `u mod 3`, into `Es` at `(axis n_bslot + bs) n_tab`; the
    rest the spanned pairs' towers into `R` at `g n_r`. A `Barrier`; then
    every lane takes the window's items `it`, `it = lane mod width`, from
    `it_0`, decoding them as `_items` does and reading its pair's slot
    `r_off` and its bra record's `b_off`; a closing `Barrier`."""
    n_slot = span_slots(n_qa, window)
    lane, width = Call(Fn.THREAD_Y), Call(Fn.BLOCK_DIM_Y)
    it = Var(ITEM)

    def div(x: Expr, n: Expr) -> Call:
        return _c(Fn.DIV, x, n)

    def mod(x: Expr, n: Expr) -> Expr:
        return _c(Fn.SUB, x, _mul(div(x, n), n))

    def sub(x: Expr, y: Expr) -> Call:
        return _c(Fn.SUB, x, y)

    nqa = Lit(n_qa)
    binds: dict[str, Expr] = {
        ef.ZETA: Var("ze"), T_SLOT: Var(T_SLOT),
        SPAN_TABLES: Var(SPAN_TABLES),
        Factor.pa(0).name_in_kernel: Var("tb_pa"),
        Factor.pb(0).name_in_kernel: Var("tb_pb"),
    }
    if ef.HALF_INV_ZETA in tables.binds:
        binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("ze"))
    table_unit: tuple[Stmt, ...] = (
        Decl("tb_s", Scalar.I32, init=div(Var("tw_u"), Lit(3))),
        Decl("tb_d", Scalar.I32, init=sub(Var("tw_u"),
                                          _mul(Var("tb_s"), Lit(3)))),
        Decl(BRA, Scalar.I32, init=_iadd(Var("b0"), _iadd(Var("w_bl"),
                                                          Var("tb_s")))),
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (Var(BRA),))),
        Note("the unit's axis picked by value, each record vector read at a "
             "literal axis (FreeBreakfast splits them per axis)"),
        *(Decl(f"tb_{n}", Scalar.F64, init=Index(arr, (Var(BRA), Lit(0))))
          for n, arr in (("pa", "XPA"), ("pb", "XPB"))),
        *(If(_c(Fn.LT, Lit(d - 1), Var("tb_d")), tuple(
            Assign(Var(f"tb_{n}"), Index(arr, (Var(BRA), Lit(d))))
            for n, arr in (("pa", "XPA"), ("pb", "XPB"))))
          for d in (1, 2)),
        Decl(T_SLOT, Scalar.I32, init=_mul(_iadd(
            _mul(Var("tb_d"), Lit(n_bslot)), Var("tb_s")), Lit(n_tab))),
        Inline(tables, binds),
    )

    def pair(pr: Expr) -> tuple[Stmt, ...]:
        return (Decl("pr_b", Scalar.I32, init=div(pr, Var("n_p"))),
                Decl(BRA, Scalar.I32, init=_iadd(Var("b0"), Var("pr_b"))),
                Decl(KET, Scalar.I32, init=_iadd(Var("p0"), sub(
                    pr, _mul(Var("pr_b"), Var("n_p"))))))

    tower_unit: tuple[Stmt, ...] = (
        Decl("tw_g", Scalar.I32, init=sub(Var("tw_u"), Var("w_t"))),
        *pair(_iadd(Var("w_pl"), Var("tw_g"))),
        Decl(R_SLOT, Scalar.I32, init=_mul(Var("tw_g"), Lit(n_r))),
        *tower,
    )
    n_pqa = _mul(Var("n_p"), nqa)

    def cap(bound: Expr) -> If:
        return If(_c(Fn.LT, bound, Var("w_e")), (Assign(Var("w_e"), bound),))

    per_window: tuple[Stmt, ...] = (
        Decl("w_e", Scalar.I32, init=_iadd(Var("w_s"), Lit(window))),
        cap(Var("n_it")),
        cap(_mul(_iadd(div(Var("w_s"), n_pqa), Lit(n_bslot)), n_pqa)),
        Assign(Var("w_len"), sub(Var("w_e"), Var("w_s"))),
        Decl("w_pl", Scalar.I32, init=div(Var("w_s"), nqa)),
        Decl("w_ph", Scalar.I32, init=div(sub(Var("w_e"), Lit(1)), nqa)),
        Decl("w_bl", Scalar.I32, init=div(Var("w_pl"), Var("n_p"))),
        Decl("w_t", Scalar.I32, init=_mul(Lit(3), _iadd(sub(
            div(Var("w_ph"), Var("n_p")), Var("w_bl")), Lit(1)))),
        Decl("w_u", Scalar.I32, init=_iadd(Var("w_t"), _iadd(sub(
            Var("w_ph"), Var("w_pl")), Lit(1)))),
        For("tw_u", lane, Var("w_u"), width, (
            If(_c(Fn.LT, Var("tw_u"), Var("w_t")), table_unit, tower_unit),
        )),
        Barrier(),
        Decl("it_0", Scalar.I32, init=_iadd(Var("w_s"), mod(sub(
            _iadd(lane, width), mod(Var("w_s"), width)), width))),
        For(ITEM, Var("it_0"), Var("w_e"), width, (
            Decl("it_s", Scalar.I32, init=div(it, nqa)),
            Decl("it_j", Scalar.I32, init=sub(it, _mul(Var("it_s"), nqa))),
            Decl(ITEM_Q, Scalar.I32, init=div(Var("it_j"), Lit(n_a))),
            Decl(ITEM_A, Scalar.I32, init=sub(Var("it_j"), _mul(
                Var(ITEM_Q), Lit(n_a)))),
            *pair(Var("it_s")),
            Decl(R_SLOT, Scalar.I32, init=_mul(sub(Var("it_s"), Var("w_pl")),
                                               Lit(n_r))),
            Decl(B_SLOT, Scalar.I32, init=_mul(sub(Var("pr_b"), Var("w_bl")),
                                               Lit(n_tab))),
            *per_item,
            *item,
        )),
        Barrier(),
    )
    return (
        Decl("n_p", Scalar.I32, init=sub(Var("p1"), Var("p0"))),
        Decl("n_it", Scalar.I32, init=_mul(sub(Var("b1"), Var("b0")), n_pqa)),
        Note(f"windows of up to {window} items, cut at the end of the "
             f"{n_bslot}th bra record from the window's first: at most "
             f"{n_slot} pairs and {n_bslot} bra records"),
        Decl("w_len", Scalar.I32, init=Lit(window)),
        For("w_s", Lit(0), Var("n_it"), Var("w_len"), per_window),
    )


def _reduced(accumulators: list[str]) -> tuple[Stmt, ...]:
    """Every lane's accumulators summed over the cell's warp, in place."""
    return (Note("the lanes' partial sums, summed over the warp"),
            *(WarpReduce(Var(q), Var(q)) for q in accumulators))
