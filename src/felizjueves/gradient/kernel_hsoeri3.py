"""The THREE-CENTER SPIN-ORBIT tensor on the HGP engine: `Target.SOERI3`
with `engine=Engine.HGP` (#821), keyed
``coulomb/d0/(la,lb|lP)/b1/soeri3.hgp/literal``.

    build_hsoeri3_kernel(spec | (la, lb, lP)) -> Kernel       one per class
    hsoeri3_name(spec | (la, lb, lP))         -> str          hsoeri3_{la}{lb}{lP}
    hsoeri3_spec(la, lb, lP)                  -> Spec         the class's key
    shifted_tables(spec | (la, lb, lP))       -> the HRR classes it runs

The HGP sibling of `gradient.kernel_soeri3` (#818): the same quantity,

    X[k, m, n, P - aux0] = W_k(mn|P) = ((nabla m x nabla n)_k | P)
                         = eps_kij (d_i m d_j n | P)

libcint's `int3c2e_pvxp1`, real, in libcint's sign (no `i`, no
`alpha^2/2`), the Cartesian axis `k` outermost, over one AUX BLOCK: the
same output `[3, n_row, n_ao, n_blk]`, row window, `AtomicAdd` scatter
into an `X` THE CALLER ZEROES (so a cell may be launched as sub-cells),
the same thread mapping (one thread per cell, an AO shell pair crossed with
an aux shell) and `kernel_xeri3`'s parameters in its order -- `soeri3_`'s
plus `eb_ket`, which this route needs: both of the bra's gradients act on
their own function. `gradient.host_so.so_eri3` is the reference.

THE ROUTE: FOUR SHIFTED CLASSES. A gradient of a Cartesian Gaussian is one
function a shell up and one a shell down, `d_i phi_x = x_i phi_{x-1_i} -
2 xi phi_{x+1_i}`, so in the built orientation `(x, y) = (max, min)`
(`kernel_hgp.eri3_class`'s: a swapped class reads the record's `XPB` as its
`PA`, `eb_ket` as `xi`, `AB = B - A`)

    T(i, j) = (d_i X d_j Y | q)
            = 4 xi eta (x + 1_i, y + 1_j | q) - y_j 2 xi (x + 1_i, y - 1_j | q)
            - x_i 2 eta (x - 1_i, y + 1_j | q) + x_i y_j (x - 1_i, y - 1_j | q)

and `V_k = T(i, j) - T(j, i)` over the cyclic `(k, i, j)` is `W_k(X Y|q)`
of the built functions, so the store is `X[k, X, Y] += V_k`, `X[k, Y, X]
+= -V_k` (`W_k(nm|P) = -W_k(mn|P)`, exact: no second route), a diagonal
shell pair (`oa == ob`) writing the `(m, n)` slots alone, as `soeri3_`'s.

THE CLASSES (`shifted_tables`), each `hgp.hrr.build`'s DAG of `(x', y' |
lP, 0)` on a contracted boundary:

    uu (x + 1, y + 1 | lP)  weight 4 xi eta     ud (x + 1, y - 1 | lP)  2 xi
    du (x - 1, y + 1 | lP)  weight 2 eta        dd (x - 1, y - 1 | lP)  1

(a lowered class with a negative `l` is absent: its factor is zero).
`xi`, `eta` are PRIMITIVE exponents, so each class is contracted with its
own weight, one accumulator per (weight, boundary value), completed before
any HRR reads it (`kernel_hgeri3`'s rule, milestone 12, pin 5). The VRR
runs ONCE per primitive quartet over the union of every table's boundary
(`kernel_hgeri3._vrr`: the rectangle cut by `hgp.vrr.group_dag`), the aux
side's `QC = 0` terms dropped with everything only they read; the quartet
scalars, prelude and `U_P = s_ab K_AB` are `kernel_hgp`'s. No sign: HGP
produces the integrals themselves.

ROUND-OFF, NOT BITWISE, against `host_so.so_eri3` (McMurchie & Davidson on
`reference.pq`) and against `soeri3_` (another recurrence).

    params  n_cell n_bra_rec n_aux_rec n_ao n_blk aux0 row0 n_row (I32)
            zeta_ab[n_bra_rec]  P XPA XPB[n_bra_rec, 3]  s_ab ea_bra eb_ket
            A[n_aux_rec, 3]  alpha[n_aux_rec]  s_aux[n_aux_rec]
            ab_rec0 ab_rec1 p_rec0 p_rec1 off_a off_b off_p [n_cell]  (I32)
            X[3, n_row, n_ao, n_blk]  (OUT, AtomicAdd-ed into; the caller
                                       zeroes it)

SCOPE. The builder accepts any class the DAGs accept; it is interpreted
against the host every class `la <= lb <= 2`, `lP <= 2`, and the CLI's
`--hgp-so-eri3-l` ladder stops there. Everything unrolled, one form: no
low-stack, shared or spherical variant. Nothing measured.

A builder: vendor-neutral IR. It imports neither `ao/` nor
`gradient.host_so` (its witness), nor the interpreter, nor `reference/`,
nor `plan/`, nor the MMD engine (`kernel_soeri3`'s notes and parameters are
restated, and test/test_kernel_hsoeri3.py holds the parameters equal).
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_hgp import (
    _QC,
    S_AUX,
    _live,
    _quartet_scalars,
    _reads,
    _without,
)
from felizjueves.gradient.kernel_hgeri3 import Table, _acc, _vrr
from felizjueves.hgp import hrr, vrr
from felizjueves.hgp.recurrence import (
    PQ_PARAMS,
    fundamental_prelude,
    hrr_body,
    hrr_name,
    vrr_body,
    vrr_name,
)
from felizjueves.hgp.vrr import ZERO, Cart
from felizjueves.ir import (
    Assign,
    AtomicAdd,
    Call,
    Decl,
    Expr,
    Factor,
    Fn,
    For,
    If,
    Index,
    Intent,
    Kernel,
    Lit,
    Note,
    Param,
    Scalar,
    Stmt,
    Var,
)
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = [
    "build_hsoeri3_kernel",
    "hsoeri3_name",
    "hsoeri3_spec",
    "shifted_tables",
]

CELL, BRA, KET = "cell", "ib", "ik"  # kernel_soeri3's mapping

# `kernel_soeri3`'s notes, restated (it reaches the plan and the MMD engine)
OWNED = ("AtomicAdd: a cell's (m, n) slots, and its (n, m) slots as their "
         "negation, over its aux shell's columns accumulate over its records "
         "in X itself, which the caller zeroes")
WINDOW = ("the row window: a side's slots are written only where its shell "
          "starts in [row0, row0 + n_row), at row m - row0; the caller's "
          "window cuts no shell")
DIAGONAL = ("a diagonal shell pair (oa == ob) writes the (m, n) slots alone: "
            "over every (a, b) of the shell that is every slot")

# The primitive weight of each kind of accumulator, a bra-record local.
_WEIGHT = {"W": "xe4", "X": "xi2", "Y": "eta2", "1": None}

# eps_kij: V_k = T(i, j) - T(j, i) over the cyclic (k, i, j)
_CROSS = tuple(((k + 1) % 3, (k + 2) % 3) for k in range(3))


def hsoeri3_spec(la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)`, `Target.SOERI3`, order 0, on the HGP
    engine: `.../d0/.../soeri3.hgp/...`."""
    return Spec(Operator.COULOMB, 0, (la, lb, lP), Target.SOERI3,
                engine=Engine.HGP)


def _class(cls: Spec | tuple[int, int, int]) -> tuple[int, int, int]:
    spec = cls if isinstance(cls, Spec) else hsoeri3_spec(*cls)
    if (spec.target is not Target.SOERI3 or spec.derivative_order != 0
            or spec.engine is not Engine.HGP):
        raise ValueError(f"{spec.key()} is not an HGP Target.SOERI3 key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the spin-orbit three-center kernel "
                         "takes no levers")
    la, lb, lP = spec.am
    return la, lb, lP


def hsoeri3_name(cls: Spec | tuple[int, int, int]) -> str:
    """`hsoeri3_` and the three `l`s, `_`-separated once any is two digits
    (`kernel_soeri3.soeri3_name`'s rule, `h` for the engine)."""
    am = _class(cls)
    return "hsoeri3_" + ("_" if max(am) > 9 else "").join(map(str, am))


def shifted_tables(cls: Spec | tuple[int, int, int]) -> tuple[Table, ...]:
    """The HRR classes the kernel runs, in the built orientation (module
    docstring, THE CLASSES): the raised pair and each lowered one whose `l`
    is not negative."""
    la, lb, lP = _class(cls)
    x, y = max(la, lb), min(la, lb)
    out = [Table("uu", (x + 1, y + 1, lP, 0), "W")]
    if y:
        out.append(Table("ud", (x + 1, y - 1, lP, 0), "X"))
    if x:
        out.append(Table("du", (x - 1, y + 1, lP, 0), "Y"))
    if x and y:
        out.append(Table("dd", (x - 1, y - 1, lP, 0), "1"))
    return tuple(out)


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _iadd(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def _shift(v: Cart, k: int, by: int) -> Cart:
    return tuple(c + by * (i == k) for i, c in enumerate(v))  # type: ignore[return-value]


def build_hsoeri3_kernel(cls: Spec | tuple[int, int, int], *,
                         name: str | None = None) -> Kernel:
    """The HGP three-center spin-orbit kernel of one class (module
    docstring). `cls` is an HGP `Target.SOERI3` `Spec` or `(la, lb, lP)`."""
    la, lb, lP = _class(cls)
    name = name or hsoeri3_name((la, lb, lP))
    swap = la < lb  # built (b a|P): the record's B is the recurrence's X
    xa, xb = ("XPB", "XPA") if swap else ("XPA", "XPB")
    ex, ey = ("eb_ket", "ea_bra") if swap else ("ea_bra", "eb_ket")
    ox, oy = ("ob", "oa") if swap else ("oa", "ob")  # the built X, Y shells
    ix, iy = ("in_b", "in_a") if swap else ("in_a", "in_b")
    tables = shifted_tables((la, lb, lP))
    dag, bnd = _vrr(tables)
    ib, ik = Var(BRA), Var(KET)

    # --- per aux record: the one VRR and the weighted boundary sums ---------
    top = max(n[2] for n in dag.terms if vrr.is_leaf(n))
    prelude, fundamental = fundamental_prelude(top)
    vrr_stmts: tuple[Stmt, ...] = (
        *(Decl(n, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                      Index("A", (ik, Lit(d)))))
          for d, n in enumerate(PQ_PARAMS)),
        *_quartet_scalars(Var("pe"), Var("aq"), Index(S_AUX, (ik,))),
        *prelude,
        *_without(vrr_body(dag, fundamental), _QC),
    )
    accumulate: list[Stmt] = []
    for kind, vals in bnd.items():
        for e, f in vals:
            v: Expr = Var(vrr_name((e, f, 0)))
            if _WEIGHT[kind] is not None:
                v = _mul(Var(_WEIGHT[kind]), v)
            accumulate.append(Assign(Var(_acc(kind, e, f)), _iadd(
                Var(_acc(kind, e, f)), v)))
    ket_body: tuple[Stmt, ...] = (
        Decl("aq", Scalar.F64, init=Index("alpha", (ik,))),
        Note(f"[e0|f0]^(0) by the HGP VRR ([Fock] eqs 25-26), every boundary "
             f"value of the {len(tables)} shifted HRRs at once; the aux "
             "side's QC terms (exactly zero) dropped with everything only "
             "they read"),
        *_live(vrr_stmts, {vrr_name(n) for n in dag.targets}),
        Note("the boundary sums, each class contracted with its own "
             "primitive weight (4 xi eta, 2 xi, 2 eta, or 1)"),
        *accumulate,
    )

    kdot: Expr | None = None
    for d in range(3):
        t = _mul(Index("XPA", (ib, Lit(d))), Index("XPB", (ib, Lit(d))))
        kdot = t if kdot is None else _iadd(kdot, t)
    assert kdot is not None
    bra_scalars = _live((
        Decl("pe", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        *(Decl(Factor.pa(d).value, Scalar.F64, init=Index(xa, (ib, Lit(d))))
          for d in range(3)),
        Note("U_P = s_ab K_AB, K_AB = exp(p X_PA . X_PB) (kernel_hgp's)"),
        Decl("up", Scalar.F64, init=_mul(Index("s_ab", (ib,)), _c(
            Fn.EXP, _mul(Var("pe"), kdot)))),
        Note("2 xi, 2 eta, 4 xi eta: the built bra's two primitive "
             "exponents" + (" (built swapped: the record's b first)"
                            if swap else "")),
        Decl("xi2", Scalar.F64, init=_mul(Lit(2.0), Index(ex, (ib,)))),
        Decl("eta2", Scalar.F64, init=_mul(Lit(2.0), Index(ey, (ib,)))),
        Decl("xe4", Scalar.F64, init=_mul(Var("xi2"), Var("eta2"))),
    ), _reads(ket_body))
    bra_body: tuple[Stmt, ...] = (
        *bra_scalars,
        Note("the aux records of the cell"),
        For(KET, Var("p0"), Var("p1"), Lit(1), ket_body),
    )

    # --- once per cell: the HRRs, then the curl and the scatter -------------
    def tname(tag: str, node: tuple[Cart, Cart, Cart]) -> str:
        return tag + hrr_name((*node, ZERO))

    hrrs: list[Stmt] = [
        *(Decl(Factor.ab(d).value, Scalar.F64, init=_c(
            Fn.SUB, Index(xb, (Var("b0"), Lit(d))),
            Index(xa, (Var("b0"), Lit(d)))))
          for d in range(3))]
    for t in tables:
        hrrs.append(Note(f"{t.tag}: the bra HRR of {t.am} ([Fock] eq 28) on "
                         "the " + ("unweighted" if t.kind == "1"
                                   else "weighted") + " contracted boundary"))
        hrrs += hrr_body(hrr.build(t.am, "bra"),
                         lambda e, f, k=t.kind: Var(_acc(k, e, f)),
                         name=lambda n, g=t.tag: g + hrr_name(n))

    wanted: set[str] = set()

    def read(tag: str, node: tuple[Cart, Cart, Cart]) -> Var:
        n = tname(tag, node)
        wanted.add(n)
        return Var(n)

    def t_ij(cx: Cart, cy: Cart, cq: Cart, i: int, j: int) -> Expr:
        """`T(i, j)` of the built element (module docstring)."""
        xu, xd = _shift(cx, i, 1), _shift(cx, i, -1)
        yu, yd = _shift(cy, j, 1), _shift(cy, j, -1)
        out: Expr = read("uu", (xu, yu, cq))
        if cy[j]:
            out = _c(Fn.SUB, out, _mul(Lit(float(cy[j])),
                                       read("ud", (xu, yd, cq))))
        if cx[i]:
            out = _c(Fn.SUB, out, _mul(Lit(float(cx[i])),
                                       read("du", (xd, yu, cq))))
        if cx[i] and cy[j]:
            out = _iadd(out, _mul(Lit(float(cx[i] * cy[j])),
                                  read("dd", (xd, yd, cq))))
        return out

    def x_at(k: int, m: Expr, n: Expr, col: Expr) -> Index:
        return Index("X", (Lit(k), _c(Fn.SUB, m, Var("row0")), n, col))

    rows = (vrr.cartesians(max(la, lb)), vrr.cartesians(min(la, lb)),
            vrr.cartesians(lP))
    curl: list[Stmt] = []
    for i, cx in enumerate(rows[0]):
        for j, cy in enumerate(rows[1]):
            for q, cq in enumerate(rows[2]):
                m = _iadd(Var(ox), Lit(i))
                n = _iadd(Var(oy), Lit(j))
                col = _iadd(Var("pc"), Lit(q))
                store_x: list[Stmt] = []
                store_y: list[Stmt] = []
                for k, (a, b) in enumerate(_CROSS):
                    v = f"v{'xyz'[k]}_{i}_{j}_{q}"
                    curl.append(Decl(v, Scalar.F64, init=_c(
                        Fn.SUB, t_ij(cx, cy, cq, a, b),
                        t_ij(cx, cy, cq, b, a))))
                    store_x.append(AtomicAdd(x_at(k, m, n, col), Var(v)))
                    store_y.append(AtomicAdd(x_at(k, n, m, col),
                                             _c(Fn.SUB, Lit(0.0), Var(v))))
                curl.append(If(Var(ix), tuple(store_x)))
                kept_y = If(Var(iy), tuple(store_y))
                curl.append(If(Var("differ"), (kept_y,)) if la == lb
                            else kept_y)

    cell = Var(CELL)
    differ: tuple[Stmt, ...] = ()
    if la == lb:
        differ = (Note(DIAGONAL), Decl("differ", Scalar.I32, init=_iadd(
            _c(Fn.LT, Var("oa"), Var("ob")),
            _c(Fn.LT, Var("ob"), Var("oa")))),)
    per_cell: tuple[Stmt, ...] = (
        *(Decl(n, Scalar.I32, init=Index(arr, (cell,)))
          for n, arr in (("b0", "ab_rec0"), ("b1", "ab_rec1"),
                         ("p0", "p_rec0"), ("p1", "p_rec1"), ("oa", "off_a"),
                         ("ob", "off_b"))),
        Note("the aux shell's first column in the block: off_p - aux0"),
        Decl("pc", Scalar.I32, init=_c(Fn.SUB, Index("off_p", (cell,)),
                                       Var("aux0"))),
        Note(WINDOW),
        *(Decl(f"in_{s}", Scalar.I32, init=_mul(
            _c(Fn.LT, _c(Fn.SUB, Var("row0"), Lit(1)), Var(f"o{s}")),
            _c(Fn.LT, Var(f"o{s}"), _iadd(Var("row0"), Var("n_row")))))
          for s in ("a", "b")),
        *differ,
        *(Decl(_acc(kind, e, f), Scalar.F64, init=Lit(0.0))
          for kind, vals in bnd.items() for e, f in vals),
        Note("the bra records of the cell's shell pair, serially; every "
             "boundary sum completes before an HRR reads it"),
        For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),
        Note("AB = X_PB - X_PA of the cell's first record"
             + (" (built swapped: B - A)" if swap else "")),
    )
    curl_notes: tuple[Stmt, ...] = (
        Note("per built element (x, y, q): V_k = T(i, j) - T(j, i), T(i, j) "
             "= uu - y_j ud - x_i du + x_i y_j dd at the shifted elements; "
             "V_k is W_k of the built (X, Y) functions"
             + (" (built swapped: X is the staged n)" if swap else "")),
        Note(OWNED),
    )
    hrr_kept = _live(tuple(hrrs), wanted)
    body: tuple[Stmt, ...] = (
        Note(f"the three-center spin-orbit tensor on the HGP engine, class "
             f"(la, lb, lP) = ({la}, {lb}, {lP}): X[k, m, n, P - aux0] = "
             "((nabla m x nabla n)_k|P), libcint's int3c2e_pvxp1, over the "
             "cells of one aux block (felizjueves.gradient.kernel_hsoeri3)"),
        Note("both gradients on the bra's own functions: the four shifted "
             "classes (x +- 1, y +- 1|q) of one VRR and their bra HRRs"),
        Note("launch: one thread per (AO shell pair, aux shell) cell"),
        Decl(CELL, Scalar.I32, init=_iadd(Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")),
           (*per_cell, *hrr_kept, *curl_notes, *curl)),
    )
    return Kernel(name, _params(), body)


def _params() -> tuple[Param, ...]:
    """`kernel_xeri3`'s parameters, in its order (restated)."""

    def f64(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.I32, array=True, shape=shape)

    ncell, nbra, naux_rec = Var("n_cell"), Var("n_bra_rec"), Var("n_aux_rec")
    return (
        *(Param(n, Scalar.I32) for n in ("n_cell", "n_bra_rec", "n_aux_rec",
                                          "n_ao", "n_blk", "aux0", "row0",
                                          "n_row")),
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
                                     "p_rec1", "off_a", "off_b", "off_p")),
        Param("X", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(3), Var("n_row"), Var("n_ao"), Var("n_blk"))),
    )
