"""The three-center DF third- and fourth-derivative kernels: `Target.ERI3`
at `derivative_order = 3` and `4`, LOW-STACK ONLY, any `(la, lb | lP)`.

    build_dneri3_kernel(spec | (n, la, lb, lP)) -> Kernel    one per class
    dneri3_name(spec | (n, la, lb, lP))         -> str       d3eri3_{la}{lb}{lP}
    dneri3_spec(n, la, lb, lP)                  -> Spec      the class's dn key
    dneri3_plan(spec | (n, la, lb, lP))         -> (dag, order)  the tower n up
    components(n)                               -> the canonical slot multisets
    launch_shape(n_cell, lanes)                 -> (grid, block)

Per cell (an AO shell pair crossed with an aux shell) of one class, staged
as `kernel_eri3` stages it (`eri.density_fit.eri3.eri3_classes`), the
cell's contribution to the order-`n` contracted nuclear derivative

    T[X1, k1, ..., Xn, kn] += SUM_mnP Gam_mnP d^n(mn|P) / dR_{X1,k1}...dR_{Xn,kn}

(`hessian.host_dneri3.eri3_derivative` is the reference, by another route
on the aux side). At `n = 3` this is the nuclear derivative of
`kernel_d2eri3`'s Hessian, at `n = 4` of that again. `Gam` is any
`[n_ao, n_ao, n_aux]` tensor (`eri3`'s layout), the weights `kernel_d2eri3`'s.
The builder is written for any `n >= 3` (`dneri3_spec` refuses an order the
`Spec` does not admit, today 3 and 4).

THREE CENTRES, TWO RULES, `kernel_d2eri3`'s, each applied up to `n` times:

- the AO pair's centres `A` and `B` by the Cartesian rule on the per-axis
  `E` tables `n` indices above the class (COMPACT, `kernel_gk.
  tables_fragment(la + n, lb + n)`), an operator per axis, a sorted word
  over `A` and `B` of length up to `n` (`kernel_h1e.operated_value`, whose
  recursion takes any word: `dA f_ij = 2 alpha f_{i+1,j} - i f_{i-1,j}`);
- the aux centre `C` by the Hermite shift: `d/dC_l [r]^(0) = -[r + 1_l]^(0)`,
  so `m` derivatives on `C` read `[r + up]^(0)`, `|up| = m`, sign `(-1)^m`.

A COMPONENT is a sorted multiset of `n` slots `(centre, axis)`, `centre` 0,
1, 2 for `A`, `B`, `C` (`components(n)`: `C(n + 8, n)` of them, 165 at d3,
495 at d4): derivatives commute, so one value serves every ordering of its
slots. Its bra slots spell the per-axis operator triple `ops`, its aux
slots the shift `up`, and per element `(a, b, q)` of weight `wr`

    Q[c] += wr SUM_t PROD_d (o_d E)^{a_d b_d}_{t_d} U[t + up]

with `U[t] = SUM_tau [t + tau]^(0) E^q_tau` (`|t| <= la + lb + n`), the
contractions grouped by `ops` so each operated factor is formed once per
element (`F{op}[3, la + lb + n + 1]`, one array per distinct word). The
value is `(-1)^{lP + m} Q[c]` (`(-1)^|tau| = (-1)^{lP}` on every live tau,
`kernel_d2eri3`'s sign; `m` the component's aux slots).

THE LOW-STACK FORM is the only form: `kernel_d2eri3`'s low-stack form with
the order raised, per item or over spanning windows (below). Per lane

    Q[n_comp]                               the accumulators, local
    R[n_t(L + n)], U[n_t(la + lb + n)]      the tower and the aux contraction
    F{op}[3 (la + lb + n + 1)]              one per operator word
    the bra tables, compact, la + n by lb + n

per item (bra record, aux record, aux row q, bra row a), #632's stride:
the bra tables, the tower (the plan of the `Target.J` quartet `(la + n, lb
| lP, 0)` at `L + n`, `dneri3_plan`, each read `[r]^(0)` stored into `R`
as it forms, the targets no `U` reads dropped), the aux tables, `U`, and per
`b` of the row the weight, the operated factors and every component's
contraction as three loops over `t` (`kernel_h1e.rolled`'s shape). No
weighted density, no weight and no unrolled sum is held.

ONE WARP PER CELL (#632), blockDim `(1, lanes)` (`launch_shape`), `cell =
BLOCK_X`. Per cell the warp sums each `Q[c]` (a loop of `WarpReduce`s, every
lane holding the total), and then THE SCATTER is rolled too: the lanes
stride over the `9^n` ordered slot tuples `e` (729 at d3, 6561 at d4), each
reading its component from the constant table `dn_comp[e]` and its sign
from `dn_sign[c]`, decoding its slots base 9 and adding into `T` at the
cell's atoms. Every ordering of every component is added once, so `T` is
the full tensor, symmetric under any permutation of its `(X, k)` pairs.
`T` is ZEROED BY THE CALLER; no centre is inferred from the others, so
`SUM_X1 T[X1, k1, ...] = 0` is a check.

THE PARAMETER BLOCK is `kernel_d2eri3`'s with `H[n_atom, 3, n_atom, 3]`
replaced by `T[n_atom, 3] * n`; the arrays are `Eri3Class.arrays()`'
(`s` as `s_aux`) plus `gradient.host_df.eri3_records`' exponents and
atoms, unchanged from d1 and d2.

THE SPANNING WINDOWS (FJ#789; `span`, by default `dneri3_span`): the
per-item form's items in `kernel_d2eri3`'s spanning windows (#1346), the
order raised -- the bra tables (compact, `la + n` by `lb + n`) and the
towers `R` in SHARED memory, `bra_slots` bra records and `span_slots`
record pairs a window, the rest of a lane's arrays local. Same statements,
items and order: BITWISE the per-item form (test/test_kernel_dneri3.py).
`span_bra_slots` takes `kernel_d2eri3`'s two bra slots where the block's
static shared memory stays within `SPAN_SHARED_BYTES` (48 KiB, CUDA's
static limit), else one: at (gg|8) two would be 49,216 B, one is 36,928.
WHY: the per-item form's sm_86 stack (nvcc 13.0, the device-linked
spherical-Gamma unit, FJ#789) passes the 41,120 B a thread FreeBreakfast
holds these kernels to (its 4 GiB device margin over the RTX 3080's
104,448 resident threads) at (fg|8) 41,792 B and (gg|1..8) 43,824 to
52,128 B, and nears it at (gg|s) 39,888 B; every other class through
(gg|8) is at most 39,872 B ((fg|7)), every f class at most 30,880 B
((ff|i)). Spanned, (fg|8) is 16,688 B, (gg|7) 17,296 B, (gg|8) 19,424 B.
`dneri3_span` is those classes, `la + lb + lP >= SPAN_MIN_L` or `la + lb
>= SPAN_MIN_LAB`, at d3 only (the d4 ladder stops at (ff|i)).

THE TWO-CENTRE FORM (FJ#789, opt-in, `two_centre=True`; the same name,
parameters, scatter and `T`): only the `bra_components(n)` -- the
components without an aux slot, 56 at d3 -- are contracted into `Q`; the
scatter forms each of the 165 at its ordered tuple as the sum of its
`expansion(n)` terms (`dn_xptr` / `dn_xidx`, CSR), translational
invariance `d/dC_k = -(d/dA_k + d/dB_k)` on every aux slot, `2^m` terms.
Since `Q_c = (-1)^{lP + m} V_c` and `V_c = (-1)^m SUM V_e`, the sum needs
no sign of its own: `dn_sign[c]` applies unchanged. `SUM_X T = 0` in an
aux slot is then exact by construction. FreeBreakfast measures it against
the 165-component form before choosing (its probe, FreeBreakfast#2795:
a hand-patched (ff|g) 0.52x on the RTX 3080).

ROUND-OFF, NOT BITWISE, against `hessian.host_dneri3` (another route on
`C`, the plan's MILD DAG against `reference.pq`, the per-axis factors
against moved 3-D Cartesians). The interpreted test states its bound
(test/test_kernel_dneri3.py).

THE SPHERICAL-GAMMA INPUT (`spherical=True`, `ssd{n}eri3_{la}{lb}{lP}`):
`M` in real solid harmonics on all three indices at spherical `off_a`,
`off_b`, `off_p`, `n_ao`, `n_aux`, carried to the Cartesian weights by
`kernel_geri3.SphericalGamma` (`kernel_d2eri3`'s THE SPHERICAL-GAMMA
INPUT, unchanged), its CSR tables beside `dn_comp` and the rest.
Interpreted against this kernel over `U Ms Uᵀ` on every index at
test_kernel_dneri3.py's scope (every class with an l above 0, `la + lb +
lP <= 3` at d3, `<= 2` at d4), within 0.01 eps of the host's absolute twin
(gate 16; test/test_kernel_eri3_deriv_spherical.py).

A builder: vendor-neutral IR. It imports neither `ao/` nor
`hessian.host_dneri3` (its witness) nor the interpreter nor `reference/`.
"""

from __future__ import annotations

import itertools
from functools import cache

from felizjueves.eri.density_fit.kernel_metric import S_AUX
from felizjueves.gradient.kernel_geri3 import SphericalGamma
from felizjueves.gradient.kernel_gk import (
    compact_extent,
    compact_index,
    tables_fragment,
)
from felizjueves.gradient.kernel_gmetric import center_cols, tower
from felizjueves.hessian.kernel_d2eri3 import (
    AUX_TABLES,
    B_SLOT,
    CELL,
    ITEM_A,
    ITEM_NOTE,
    ITEM_Q,
    LAUNCH_NOTE,
    R_ARRAY,
    R_SLOT,
    SPAN_ITEMS,
    SPAN_NOTE,
    SPAN_TABLES,
    U_ARRAY,
    _cartesian_of,
    _items,
    _slotted,
    _span_pairs,
    _span_tables,
    _spanned,
    span_slots,
)
from felizjueves.hessian.kernel_d2eri3 import (
    BRA as _BRA,
)
from felizjueves.hessian.kernel_d2eri3 import (
    KET as _KET,
)
from felizjueves.hessian.kernel_h1e import ATOMIC_REASON
from felizjueves.ir import (
    Assign,
    AtomicAdd,
    Call,
    Const,
    Decl,
    Expr,
    Factor,
    Fn,
    For,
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
    "COMP_TABLE",
    "Q_ARRAY",
    "SIGN_TABLE",
    "SPAN_MIN_L",
    "SPAN_MIN_LAB",
    "SPAN_SHARED_BYTES",
    "XIDX_TABLE",
    "XPTR_TABLE",
    "bra_components",
    "build_dneri3_kernel",
    "components",
    "dneri3_span",
    "expansion",
    "dneri3_name",
    "dneri3_plan",
    "dneri3_spec",
    "launch_shape",
    "span_bra_slots",
]

Ang = tuple[int, int, int]
Ops = tuple[str, str, str]
Slot = tuple[int, int]  # (centre 0 A / 1 B / 2 C, axis)

Q_ARRAY = "Q"  # the cell's accumulators, components(n) order
COMP_TABLE = "dn_comp"  # [9^n] I32: the component of each ordered slot tuple
SIGN_TABLE = "dn_sign"  # [n_comp] F64: (-1)^{lP + m}
OPS_TABLE = "dn_ops"  # [6 n_comp] I32: per axis the word, then the aux shift
XPTR_TABLE = "dn_xptr"  # [n_comp + 1] I32: THE TWO-CENTRE FORM's CSR rows
XIDX_TABLE = "dn_xidx"  # I32: a component's bra-only terms, CSR
WP_TABLE = "dn_wp"  # [n_words] I32: a word's derivatives on A
WQ_TABLE = "dn_wq"  # [n_words] I32: a word's derivatives on B
F_ARRAY = "F"  # [n_words, 3, width]: the element's operated factors
ATOMS = "atoms"  # [3] I32: the cell's atoms of A, B, C

ZEROED_T = (
    "PRECONDITION: T is zeroed by the caller before the first launch of a "
    "build; this kernel only adds")


def dneri3_spec(n: int, la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)` at derivative order `n`, `Target.ERI3`."""
    return Spec(Operator.COULOMB, n, (la, lb, lP), Target.ERI3)


def _class(cls: Spec | tuple[int, int, int, int]
           ) -> tuple[int, int, int, int]:
    spec = cls if isinstance(cls, Spec) else dneri3_spec(*cls)
    if spec.target is not Target.ERI3 or spec.derivative_order < 3:
        raise ValueError(f"{spec.key()} is not a d3 or higher Target.ERI3 "
                         "key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the derivative kernels take no "
                         "levers")
    la, lb, lP = spec.am
    return spec.derivative_order, la, lb, lP


def dneri3_name(cls: Spec | tuple[int, int, int, int], *,
                spherical: bool = False) -> str:
    """`d{n}eri3_` and the three `l`s, `_`-separated once any is two digits
    (`kernel_eri3.eri3_name`'s rule); `ssd{n}eri3_` for THE SPHERICAL-GAMMA
    INPUT."""
    n, *am = _class(cls)
    sep = "_" if max(am) > 9 else ""
    return f"{'ss' if spherical else ''}d{n}eri3_" + sep.join(map(str, am))


def dneri3_plan(cls: Spec | tuple[int, int, int, int]
                ) -> tuple[BatchDag, Order]:
    """The plan of the quartet `(la + n, lb | lP, 0)`: the tower at
    `L + n`."""
    n, la, lb, lP = _class(cls)
    (dag,) = plan(Spec(Operator.COULOMB, 0, (la + n, lb, lP, 0),
                       Target.J)).dags
    return dag, schedule(dag)


@cache
def components(n: int) -> tuple[tuple[Slot, ...], ...]:
    """Every sorted multiset of `n` slots `(centre, axis)`, lexicographic
    (module docstring): `hessian.host_dneri3.components`' order, restated
    (a builder does not import its witness)."""
    if type(n) is not int or n < 1:
        raise ValueError(f"order {n!r} is not a positive int")
    slots = tuple((c, k) for c in range(3) for k in range(3))
    return tuple(itertools.combinations_with_replacement(slots, n))


def _split(comp: tuple[Slot, ...]) -> tuple[Ops, Ang, int]:
    """A component's operator triple (each word sorted), aux shift and the
    count of its aux slots."""
    ops = ["", "", ""]
    up = [0, 0, 0]
    for c, k in comp:
        if c == 2:
            up[k] += 1
        else:
            ops[k] += "AB"[c]
    return (tuple("".join(sorted(o)) for o in ops),  # type: ignore[return-value]
            tuple(up), sum(up))  # type: ignore[return-value]


def _words(n: int) -> tuple[tuple[int, int], ...]:
    """Every per-axis operator `dA^p dB^q`, `p + q <= n`, by `p + q` then
    `p` descending: `(n + 1)(n + 2) / 2` words (15 at d4)."""
    return tuple((p, m - p) for m in range(n + 1) for p in range(m, -1, -1))


def _word_of(n: int, ops: str) -> int:
    return _words(n).index((ops.count("A"), ops.count("B")))


@cache
def bra_components(n: int) -> tuple[tuple[Slot, ...], ...]:
    """THE TWO-CENTRE FORM's contracted components: `components(n)`'
    without an aux slot, in that order (`C(n + 5, n)`, 56 at d3)."""
    return tuple(c for c in components(n) if all(x < 2 for x, _ in c))


@cache
def expansion(n: int) -> tuple[tuple[int, ...], ...]:
    """Per component of `components(n)`, the `bra_components(n)` indices
    whose sum is its `Q` (THE TWO-CENTRE FORM): each aux slot `(2, k)`
    replaced by `(0, k)` and by `(1, k)`, `2^m` terms, repeats kept."""
    rank = {c: i for i, c in enumerate(bra_components(n))}
    out = []
    for comp in components(n):
        terms = [()]
        for x, k in comp:
            terms = [(*t, (y, k)) for t in terms
                     for y in ((0, 1) if x == 2 else (x,))]
        out.append(tuple(rank[tuple(sorted(t))] for t in terms))
    return tuple(out)


def _tables(n: int, lP: int, spherical: bool,
            two_centre: bool = False) -> tuple[Const, ...]:
    """The constant tables (module docstring), in global memory for the
    spherical-Gamma input as its CSR tables are (`kernel_geri3.ToSpherical`,
    #766), `__constant__` otherwise: `dn_comp[e]`, the component
    of the `e`th ordered slot tuple (base 9, the first slot most
    significant); `dn_sign[c] = (-1)^{lP + m}`; `dn_ops[6 c + 0..5]`, the
    component's word on each axis and its aux shift on each axis; and
    `dn_wp[w]`, `dn_wq[w]`, each word's `p` and `q`. `two_centre`:
    `dn_ops` over `bra_components(n)` alone, and `dn_xptr` / `dn_xidx`,
    `expansion(n)` in CSR."""
    comps = components(n)
    rank = {c: i for i, c in enumerate(comps)}
    slots = [(c, k) for c in range(3) for k in range(3)]
    comp_of = tuple(rank[tuple(sorted(slots[d] for d in digits))]
                    for digits in itertools.product(range(9), repeat=n))
    sign = tuple(-1.0 if (lP + _split(c)[2]) % 2 else 1.0 for c in comps)
    ops: list[int] = []
    for c in (bra_components(n) if two_centre else comps):
        o, up, _ = _split(c)
        ops += [*(_word_of(n, w) for w in o), *up]
    words = _words(n)
    g = spherical
    csr: tuple[Const, ...] = ()
    if two_centre:
        ptr = [0]
        for terms in expansion(n):
            ptr.append(ptr[-1] + len(terms))
        csr = (Const(XPTR_TABLE, Scalar.I32, tuple(ptr), global_memory=g),
               Const(XIDX_TABLE, Scalar.I32,
                     tuple(i for terms in expansion(n) for i in terms),
                     global_memory=g))
    return (*csr,
            Const(COMP_TABLE, Scalar.I32, comp_of, global_memory=g),
            Const(SIGN_TABLE, Scalar.F64, sign, global_memory=g),
            Const(OPS_TABLE, Scalar.I32, tuple(ops), global_memory=g),
            Const(WP_TABLE, Scalar.I32, tuple(p for p, _ in words),
                  global_memory=g),
            Const(WQ_TABLE, Scalar.I32, tuple(q for _, q in words),
                  global_memory=g))


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _iadd(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def _plus(*vs: tuple[int, ...]) -> Ang:
    return tuple(sum(v[d] for v in vs) for d in range(3))  # type: ignore[return-value]


def _coefficients(name: str, expo: str, i: Expr, p: Expr,
                  n: int) -> list[Stmt]:
    """`name[s]`, `s = 0..p`: `(dX)^p g_i = SUM_s name[s] g_{i + p - 2s}`
    for the rule `dX g_i = expo g_{i+1} - i g_{i-1}` (`expo` the doubled
    exponent): from `name = [1, 0, ...]`, `p` times, `s` descending in
    place, `name[s] = expo name[s] - (i + r - 2s + 2) name[s - 1]`."""
    r, s2 = Var("cr"), Var("cs")
    s = _c(Fn.SUB, _iadd(r, Lit(1)), s2)
    idx = _iadd(_c(Fn.SUB, _iadd(i, r), _mul(Lit(2), s)), Lit(2))
    return [
        Decl(name, Scalar.F64, (Lit(n + 1),)),
        Assign(Index(name, (Lit(0),)), Lit(1.0)),
        *(Assign(Index(name, (Lit(k),)), Lit(0.0)) for k in range(1, n + 1)),
        For("cr", Lit(0), p, Lit(1), (
            For("cs", Lit(0), _iadd(r, Lit(1)), Lit(1), (
                Assign(Index(name, (s,)), _c(
                    Fn.SUB, _mul(Var(expo), Index(name, (s,))),
                    _mul(idx, Index(name, (_c(Fn.SUB, s, Lit(1)),))))),)),
            Assign(Index(name, (Lit(0),)), _mul(Var(expo),
                                                Index(name, (Lit(0),)))),
        )),
    ]


def _operated(d: int, a: Expr, b: Expr, n: int, width: int,
              index) -> For:
    """`F[(w 3 + d) width + t] = (dA^p dB^q E)^{a b}_t` on axis `d` for
    every word `w` (module docstring, THE OPERATED FACTORS): the two
    coefficient lists, then per `t` the double sum over the moved table
    entries that exist (`0 <= i'`, `0 <= j'`, `t <= i' + j'`)."""
    w, t, s, m = Var("fw"), Var("ft"), Var("fs"), Var("fm")
    p, q = Var("fp"), Var("fq")
    ii = _c(Fn.SUB, _iadd(a, p), _mul(Lit(2), s))
    jj = _c(Fn.SUB, _iadd(b, q), _mul(Lit(2), m))
    ok = _mul(_mul(_c(Fn.LT, Lit(-1), Var("fi")), _c(Fn.LT, Lit(-1),
                                                     Var("fj"))),
              _c(Fn.LT, t, _iadd(_iadd(Var("fi"), Var("fj")), Lit(1))))
    arr = ef.AXIS_ARRAYS[d]
    return For("fw", Lit(0), Lit(len(_words(n))), Lit(1), (
        Decl("fp", Scalar.I32, init=Index(WP_TABLE, (w,))),
        Decl("fq", Scalar.I32, init=Index(WQ_TABLE, (w,))),
        *_coefficients("ca", "ea2", a, p, n),
        *_coefficients("cb", "eb2", b, q, n),
        For("ft", Lit(0), _iadd(_iadd(_iadd(a, b), _iadd(p, q)), Lit(1)),
            Lit(1), (
                Decl("fv", Scalar.F64, init=Lit(0.0)),
                For("fs", Lit(0), _iadd(p, Lit(1)), Lit(1), (
                    Decl("fi", Scalar.I32, init=ii),
                    For("fm", Lit(0), _iadd(q, Lit(1)), Lit(1), (
                        Decl("fj", Scalar.I32, init=jj),
                        If(ok, (Assign(Var("fv"), _iadd(Var("fv"), _mul(
                            _mul(Index("ca", (s,)), Index("cb", (m,))),
                            Index(arr, (index(Var("fi"), Var("fj"), t),))))),
                            )),
                    )),
                )),
                Assign(Index(F_ARRAY, (_iadd(_mul(_iadd(_mul(w, Lit(3)),
                                                         Lit(d)),
                                                    Lit(width)), t),)),
                       Var("fv")),
            )),
    ))


def _contracted(a: tuple[Expr, Expr, Expr], b: tuple[Expr, Expr, Expr],
                n: int, n_comp: int, width: int) -> For:
    """`Q[c] += wr SUM_t PROD_d F[w_d, d, t_d] U[t + up]` for every
    component `c`, a loop over `c` reading `dn_ops` (module docstring, THE
    CONTRACTIONS), the three `t` loops each bounded by its word's reach."""
    c = Var("cc")
    t = (Var("q_tx"), Var("q_ty"), Var("q_tz"))
    wv = [Var(f"c_w{d}") for d in range(3)]
    uv = [Var(f"c_u{d}") for d in range(3)]

    def f(d: int) -> Index:
        return Index(F_ARRAY, (_iadd(_mul(_iadd(_mul(wv[d], Lit(3)), Lit(d)),
                                          Lit(width)), t[d]),))

    def top(d: int) -> Expr:
        reach = _iadd(Index(WP_TABLE, (wv[d],)), Index(WQ_TABLE, (wv[d],)))
        return _iadd(_iadd(_iadd(a[d], b[d]), reach), Lit(1))

    z = For(t[2].name, Lit(0), top(2), Lit(1), (
        Assign(Var("c_acc"), _iadd(Var("c_acc"), _mul(_mul(
            Var("q_exy"), f(2)), Index(U_ARRAY, (ef.hermite_index(tuple(
                _iadd(t[d], uv[d]) for d in range(3))),))))),))
    y = For(t[1].name, Lit(0), top(1), Lit(1), (
        Decl("q_exy", Scalar.F64, init=_mul(Var("q_ex"), f(1))), z))
    x = For(t[0].name, Lit(0), top(0), Lit(1), (
        Decl("q_ex", Scalar.F64, init=f(0)), y))
    return For("cc", Lit(0), Lit(n_comp), Lit(1), (
        *(Decl(v.name, Scalar.I32, init=Index(OPS_TABLE, (_iadd(
            _mul(c, Lit(6)), Lit(k)),))) for k, v in enumerate((*wv, *uv))),
        Decl("c_acc", Scalar.F64, init=Lit(0.0)),
        x,
        Assign(Index(Q_ARRAY, (c,)), _iadd(Index(Q_ARRAY, (c,)), _mul(
            Var("wr"), Var("c_acc")))),
    ))


def launch_shape(n_cell: int, lanes: int) -> tuple[int, tuple[int, int]]:
    """`(n_cell, (1, lanes))`: one warp of `lanes` per cell (#632)."""
    for name, v in (("n_cell", n_cell), ("lanes", lanes)):
        if type(v) is not int or v < 1:
            raise ValueError(f"{name} = {v!r} is not a positive int")
    return n_cell, (1, lanes)


def _params(n: int) -> tuple[Param, ...]:
    """`kernel_d2eri3`'s parameter list with `T[n_atom, 3] * n` last."""

    def f64(nm: str, shape: tuple[Expr, ...]) -> Param:
        return Param(nm, Scalar.F64, array=True, shape=shape)

    def i32(nm: str, shape: tuple[Expr, ...]) -> Param:
        return Param(nm, Scalar.I32, array=True, shape=shape)

    ncell, nbra, naux_rec = Var("n_cell"), Var("n_bra_rec"), Var("n_aux_rec")
    nao, naux, nat = Var("n_ao"), Var("n_aux"), Var("n_atom")
    return (
        Param("n_cell", Scalar.I32),
        Param("n_bra_rec", Scalar.I32),
        Param("n_aux_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        Param("n_aux", Scalar.I32),
        Param("n_atom", Scalar.I32),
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
        *(i32(nm, (ncell,)) for nm in ("ab_rec0", "ab_rec1", "p_rec0",
                                       "p_rec1", "off_a", "off_b", "off_p",
                                       "atom_a", "atom_b", "atom_p")),
        f64("M", (nao, nao, naux)),
        Param("T", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(nat, Lit(3)) * n),
    )


SPAN_SHARED_BYTES = 48 * 1024  # CUDA's static shared memory a block
SPAN_MIN_L = 15  # la + lb + lP from which a d3 class spans (FJ#789)
SPAN_MIN_LAB = 8  # la + lb from which a d3 class spans: (gg|*) (FJ#789)


def dneri3_span(cls: Spec | tuple[int, int, int, int]) -> bool:
    """Whether `build_dneri3_kernel` emits THE SPANNING WINDOWS by default:
    at d3, every class with `la + lb + lP >= SPAN_MIN_L` or `la + lb >=
    SPAN_MIN_LAB`, `(fg|8)` and every `(gg|*)` -- the classes whose
    per-item form is at or near the stack bar (module docstring, THE
    SPANNING WINDOWS). Never at d4, whose ladder stops at (ff|i)."""
    n, la, lb, lP = _class(cls)
    return n == 3 and (la + lb + lP >= SPAN_MIN_L or la + lb >= SPAN_MIN_LAB)


def span_bra_slots(n_r_shared: int, n_tab: int) -> int:
    """The bra records a window may span (`kernel_d2eri3.SPAN_BRA_SLOTS`,
    2), cut to 1 where the shared tables of two would put the block's
    static shared memory (`n_r_shared` doubles of towers beside them) over
    `SPAN_SHARED_BYTES`."""
    for slots in (2, 1):
        if 8 * (n_r_shared + 3 * slots * n_tab) <= SPAN_SHARED_BYTES:
            return slots
    raise ValueError(f"the towers' {8 * n_r_shared} B and one bra record's "
                     f"tables do not fit {SPAN_SHARED_BYTES} B of shared "
                     "memory")


def build_dneri3_kernel(cls: Spec | tuple[int, int, int, int], *,
                        name: str | None = None,
                        spherical: bool = False,
                        span: bool | None = None,
                        window: int | None = None,
                        bra_slots: int | None = None,
                        two_centre: bool = False) -> Kernel:
    """The order-`n` three-center derivative kernel of one class (module
    docstring). `cls` is a d3-or-higher `Target.ERI3` `Spec` or `(n, la,
    lb, lP)`. `spherical=True` reads `M` in real solid harmonics on all
    three indices (module docstring, THE SPHERICAL-GAMMA INPUT,
    `ssd{n}eri3_`). `span` picks THE SPANNING WINDOWS: `None` (the
    default) is `dneri3_span(cls)`, `True` / `False` force either form;
    `window` (`SPAN_ITEMS`) and `bra_slots` (`span_bra_slots`) are the
    windows' alone. `two_centre=True` is THE TWO-CENTRE FORM (opt-in, the
    same name, parameters and scatter)."""
    n, la, lb, lP = _class(cls)
    if span is None:
        span = dneri3_span((n, la, lb, lP))
    if not span and (window is not None or bra_slots is not None):
        raise ValueError(f"{dneri3_name((n, la, lb, lP))}: `window` and "
                         "`bra_slots` are the spanning windows' alone")
    name = name or dneri3_name((n, la, lb, lP), spherical=spherical)
    sg = SphericalGamma(name, la, lb, lP) if spherical else None
    Lab = la + lb
    Ln = Lab + lP + n  # the tower's order
    dag, order = dneri3_plan((n, la, lb, lP))
    fB = tables_fragment(la + n, lb + n, ef.AXIS_ARRAYS)
    n_tab = compact_extent(la + n, lb + n)
    n_r = len(hermite_targets(Ln))
    n_qa = len(ef.cartesians(lP)) * len(ef.cartesians(la))
    n_slot = 1
    if span:
        window = SPAN_ITEMS if window is None else window
        for what, v in (("window", window), ("bra_slots", bra_slots)):
            if v is not None and (type(v) is not int or v < 1):
                raise ValueError(f"{what} = {v!r} is not a positive int")
        n_slot = span_slots(n_qa, window)
        if bra_slots is None:
            bra_slots = span_bra_slots(n_slot * n_r, n_tab)

    def index(i: Expr, j: Expr, t: Expr) -> Expr:
        at = compact_index(i, j, t, lb + n)
        return _iadd(Var(B_SLOT), at) if span else at

    fP = ef.center_tables_fragment(lP)
    cell, ib, ik = Var(CELL), Var(_BRA), Var(_KET)
    targets = frozenset(_plus(t, tau) for t in hermite_targets(Lab + n)
                        for q in ef.cartesians(lP)
                        for _, tau in center_cols(q, lP))
    tw = store_targets(tower(order, dag, {node_name((r, 0)) for r in targets}),
                       targets, Ln, R_ARRAY)
    width = Lab + n + 1  # one axis's operated factor, t <= a_d + b_d + n
    comps = components(n)
    n_comp = len(comps)
    n_q = len(bra_components(n)) if two_centre else n_comp  # contracted

    def m_at(i: Expr, j: Expr) -> Index:
        return Index("M", (i, j, _iadd(Var("op"), Var("rq"))))

    def per_q(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        def u_of(t: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def r_at(tau: tuple[Expr, Expr, Expr]) -> Expr:
                h = ef.hermite_index(tuple(_iadd(t[d], tau[d])
                                           for d in range(3)))
                return Index(R_ARRAY, (_iadd(Var(R_SLOT), h) if span
                                       else h,))
            return (*ef.rolled_center_sum(lP, q, r_at, "u", tag="c",
                                          arrays=AUX_TABLES),
                    Assign(Index(U_ARRAY, (ef.hermite_index(t),)), Var("u")))

        def row(a: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def elem(b: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
                m, nn = _iadd(Var("oa"), Var("ra")), _iadd(Var("ob"), Var("rb"))
                off = _iadd(m_at(m, nn), m_at(nn, m))
                if sg is not None:
                    weight: tuple[Stmt, ...] = sg.weight()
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
                    Decl("wr", Scalar.F64, init=_mul(Var("w"), Var("wt"))),
                    Note("F[w, d, t] = (dA^p dB^q E)^{a_d b_d}_t on each "
                         f"axis for every word p + q <= {n}: the rule's "
                         "coefficients by recurrence, at run time"),
                    *(_operated(d, a[d], b[d], n, width, index)
                      for d in range(3)),
                    Note("Q[c] += wr SUM_t PROD_d F[w_d, d, t_d] U[t + up] "
                         "for every component c, its words and shift from "
                         "dn_ops"),
                    _contracted(a, b, n, n_q, width),
                ]
                return tuple(out)
            return (Decl("ra", Scalar.I32, init=ef.cartesian_index("a")),
                    ef.cartesian_loops(lb, ("bx", "by", "bz"), elem, tag="b"))

        return (
            Decl("rq", Scalar.I32, init=ef.cartesian_index("q")),
            *(sg.fill() if sg is not None else ()),
            Note(f"U[t] = SUM_tau [t+tau]^(0) E^q_tau over the live tau of "
                 f"this aux row, for every |t| <= la + lb + {n}"),
            ef.hermite_loops(Lab + n, u_of, tag="h"),
            *_cartesian_of("a", la, Var(ITEM_A), ("ax", "ay", "az")),
            *row((Var("ax"), Var("ay"), Var("az"))),
        )

    aux_binds: dict[str, Expr] = {nm: Var(nm) for nm in AUX_TABLES}
    if ef.HALF_INV_ZETA in fP.binds:
        aux_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("aq"))
    bra_binds: dict[str, Expr] = {ef.ZETA: Var("ze"),
                                  **{nm: Var(nm) for nm in ef.AXIS_ARRAYS}}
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
    bra_body: tuple[Stmt, ...] = (
        *bra_head, *bra_weights,
        Note(f"the undressed per-axis E^{{ij}}_t, i <= {la + n}, j <= "
             f"{lb + n}, COMPACT (kernel_gk.tables_fragment): {n} indices "
             f"above the class on each side, for the derivative rule "
             f"applied up to {n} times"),
        *(Decl(nm, Scalar.F64, (Lit(n_tab),)) for nm in ef.AXIS_ARRAYS),
        Inline(fB, bra_binds),
    )
    aq = Decl("aq", Scalar.F64, init=Index("alpha", (ik,)))
    pair_tower: tuple[Stmt, ...] = (
        *(Decl(nm, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                       Index("A", (ik, Lit(d)))))
          for d, nm in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("aq")),
            _c(Fn.ADD, Var("ze"), Var("aq"))))),
        Note(f"[t+tau]^(0) by the plan's DAG for the quartet ({la + n},{lb}|"
             f"{lP},0) at L + {n} = {Ln}, the targets no U reads dropped, "
             "each live one stored into R as it forms"),
        *tw,
    )
    aux_tables: tuple[Stmt, ...] = (
        Note("the aux record's single-center E, per axis: "
             "e_fragment.center_tables_fragment, inlined"),
        *(Decl(nm, Scalar.F64, (Lit(ef.center_table_extent(lP)),))
          for nm in AUX_TABLES),
        Inline(fP, aux_binds),
        Decl("w", Scalar.F64, init=_mul(Var("sb"), Index(S_AUX, (ik,)))),
    )
    item: tuple[Stmt, ...] = (
        *_cartesian_of("q", lP, Var(ITEM_Q), ("qx", "qy", "qz")),
        *per_q((Var("qx"), Var("qy"), Var("qz"))),
    )
    ket_body = (aq, *pair_tower, *aux_tables, *item)
    differ: tuple[Stmt, ...] = ()
    if sg is not None:
        differ = sg.cell_decls()
    elif la == lb:
        differ = (Decl("differ", Scalar.I32, init=_c(
            Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
            _c(Fn.LT, Var("ob"), Var("oa")))),)
    e, ci = Var("e"), Var("ci")
    digits: list[Stmt] = []
    subs: list[Expr] = []
    for j in range(n):
        p = 9 ** (n - 1 - j)
        s = f"e_s{j}"
        div = _c(Fn.DIV, e, Lit(p)) if p > 1 else e
        digits.append(Decl(s, Scalar.I32, init=_c(
            Fn.SUB, div, _mul(_c(Fn.DIV, div, Lit(9)), Lit(9)))))
        cen = _c(Fn.DIV, Var(s), Lit(3))
        subs += [Index(ATOMS, (cen,)),
                 _c(Fn.SUB, Var(s), _mul(cen, Lit(3)))]
    value: Expr = Index(Q_ARRAY, (ci,))
    expand: tuple[Stmt, ...] = ()
    if two_centre:
        value = Var("e_v")
        expand = (
            Decl("e_v", Scalar.F64, init=Lit(0.0)),
            For("e_k", Index(XPTR_TABLE, (ci,)),
                Index(XPTR_TABLE, (_iadd(ci, Lit(1)),)), Lit(1), (
                    Assign(Var("e_v"), _iadd(Var("e_v"), Index(Q_ARRAY, (
                        Index(XIDX_TABLE, (Var("e_k"),)),)))),)),
        )
    scatter = For("e", Call(Fn.THREAD_Y), Lit(9 ** n), Call(Fn.BLOCK_DIM_Y), (
        Decl("ci", Scalar.I32, init=Index(COMP_TABLE, (e,))),
        *digits,
        *expand,
        AtomicAdd(Index("T", tuple(subs)), _mul(
            Index(SIGN_TABLE, (ci,)), value)),
    ))
    per_cell: tuple[Stmt, ...] = (
        Decl("b0", Scalar.I32, init=Index("ab_rec0", (cell,))),
        Decl("b1", Scalar.I32, init=Index("ab_rec1", (cell,))),
        Decl("p0", Scalar.I32, init=Index("p_rec0", (cell,))),
        Decl("p1", Scalar.I32, init=Index("p_rec1", (cell,))),
        Decl("oa", Scalar.I32, init=Index("off_a", (cell,))),
        Decl("ob", Scalar.I32, init=Index("off_b", (cell,))),
        Decl("op", Scalar.I32, init=Index("off_p", (cell,))),
        Decl(ATOMS, Scalar.I32, (Lit(3),)),
        *(Assign(Index(ATOMS, (Lit(d),)), Index(src, (cell,)))
          for d, src in enumerate(("atom_a", "atom_b", "atom_p"))),
        *differ,
        Note(f"TWO-CENTRE FORM: Q holds the {n_q} components without an "
             f"aux slot; the scatter forms each of the {n_comp} as the sum "
             "of its dn_xidx terms, d/dC = -(d/dA + d/dB) on every aux "
             "slot, the sign (-1)^(lP + m) unchanged")
        if two_centre else
        Note(f"LOW-STACK, order {n}: {n_comp} components (sorted multisets "
             f"of {n} (centre, axis) slots) in the local Q; per item the "
             "bra tables, the tower into R, U, and per element the operated "
             "factors and every contraction as loops (kernel_d2eri3's "
             "low-stack form, the order raised)"),
        *((sg.mq_decl(),) if sg is not None else ()),
        Decl(Q_ARRAY, Scalar.F64, (Lit(n_q),)),
        For("c0", Lit(0), Lit(n_q), Lit(1),
            (Assign(Index(Q_ARRAY, (Var("c0"),)), Lit(0.0)),)),
        Decl(R_ARRAY, Scalar.F64, (Lit(n_slot * n_r),),
             Space.SHARED if span else Space.LOCAL),
        Decl(U_ARRAY, Scalar.F64, (Lit(len(hermite_targets(Lab + n))),)),
        Decl(F_ARRAY, Scalar.F64, (Lit(len(_words(n)) * 3 * width),)),
        *((Note(SPAN_NOTE),
           Decl(SPAN_TABLES, Scalar.F64, (Lit(3 * bra_slots * n_tab),),
                Space.SHARED),
           *_span_pairs(n_qa, len(ef.cartesians(la)), window, n_r,
                        bra_slots, n_tab, _span_tables(la + n, lb + n),
                        (*bra_head, aq, *_slotted(pair_tower)),
                        (*bra_weights,
                         *((aq,) if ef.HALF_INV_ZETA in fP.binds else ()),
                         *aux_tables),
                        _spanned(item, bra_slots * n_tab)))
          if span else
          (Note(ITEM_NOTE),
           *_items(len(ef.cartesians(lP)), len(ef.cartesians(la)),
                   (*bra_body, *ket_body)))),
        Note("the lanes' partial sums, summed over the warp; every lane "
             "holds the totals"),
        For("c0", Lit(0), Lit(n_q), Lit(1), (
            WarpReduce(Index(Q_ARRAY, (Var("c0"),)),
                       Index(Q_ARRAY, (Var("c0"),))),)),
        Note(f"T += (-1)^(lP + m) Q[c] at every ordered slot tuple e of the "
             f"{9 ** n}, its component dn_comp[e], its slots base 9: the "
             "lanes stride over e"),
        Note(ATOMIC_REASON),
        scatter,
    )
    idx = ", ".join(f"dR_{{X{j},k{j}}}" for j in range(1, n + 1))
    body: tuple[Stmt, ...] = (
        Note(f"Order-{n} nuclear derivative of the three-center DF "
             f"integral, class (la, lb, lP) = ({la}, {lb}, {lP}), LOW-STACK: "
             f"T[X1, k1, ...] += SUM_mnP M_mnP d{n}(mn|P)/{idx} "
             "(hessian.kernel_dneri3)"),
        Note(ZEROED_T),
        Note(LAUNCH_NOTE),
        Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
    )
    return Kernel(name, _params(n), body,
                  consts=(*_tables(n, lP, sg is not None, two_centre),
                          *(sg.consts() if sg is not None else ())))
