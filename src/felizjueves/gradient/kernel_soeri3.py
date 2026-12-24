"""The THREE-CENTER SPIN-ORBIT tensor on MMD: `Target.SOERI3` (#818, the
first spin-orbit kernel of milestone 22), keyed
``coulomb/d0/(la,lb|lP)/b1/soeri3/literal``.

    build_soeri3_kernel(spec | (la, lb, lP)) -> Kernel        one per class
    soeri3_name(spec | (la, lb, lP))         -> str           soeri3_{la}{lb}{lP}
    soeri3_spec(la, lb, lP)                  -> Spec          the class's key
    launch_shape(n_cell, threads)            -> (grid, block)

The Breit-Pauli two-electron spin-orbit integral's three-center class,
libcint's `int3c2e_pvxp1`, over one AUX BLOCK of the caller's choosing:

    X[k, m, n, P - aux0] = W_k(mn|P) = ((nabla m x nabla n)_k | P)
                         = eps_kij (d_i m d_j n | P)

real, in libcint's sign (no `i`, no `alpha^2/2`), the Cartesian axis `k`
outermost, `[3, n_row, n_ao, n_blk]`: `kernel_xeri3`'s layout, block, row
window, scatter and staging, unchanged (its module docstring is the
contract; `gradient.host_so.so_eri3` the reference). A DF spin-orbit
Coulomb term is then `SUM_P X c_P` and a DF exchange term a gemm against
the SCF's half-transformed tensor; neither contraction is this kernel's.

THE ROUTE: ONE CENTRE DERIVATIVE AND ONE RAISE. With `d` the electron
coordinate's derivative, `(d_i m)(d_j n) = d_j[(d_i m) n] - (d_j d_i m) n`,
and the second term is symmetric in `i, j`, so the cross product removes
it:

    W_k(mn|P) = eps_kij (d_j [(d_i m) n] | P)

`(d_i m) n = -SUM_t (dA_i E^{ab})_t Lambda_t` (the Cartesian rule, `dA`
the centre derivative `kernel_xeri3` applies, `dA_i E^{ab} = 2 alpha
E^{a+1_i,b} - a_i E^{a-1_i,b}`), and `d_j Lambda_t = -Lambda_{t+1_j}` (a
Hermite Gaussian is a function of `r - P`), so

    W_k(ab|q) = (-1)^{lP} s  eps_kij SUM_t (dA_i E^{ab})_t U[t + 1_j]

`U[t] = SUM_tau [t + tau]^(0) E^q_tau`, `s = s_ab s_aux`: `kernel_xeri3`'s
`U`, read one index up on the axis `j` (`e_fragment.rolled_e_sum`'s `up`).
So the bra tables are `xeri3`'s on the `a` side, `axis_tables_fragment(la +
1, lb)`, `U` runs over `|t| <= la + lb + 2`, and the tower is the plan's
for the quartet `(la + 1, lb + 1 | lP, 0)` at `L + 2`. Per element, the
six ordered pairs `i != j`, each an up sum and (where `a_i > 0`) a down
sum.

THE OTHER SLOT IS THE SAME NUMBER, NEGATED. `W_k(nm|P) = -W_k(mn|P)`
exactly, so a cell's `(n, m)` slots take `-W` of its `(m, n)` ones (where
`n`'s shell is in the row window) and no second route is run; a diagonal
shell pair (`oa == ob`) writes the `(m, n)` slots alone, which over every
`(a, b)` of the shell is every slot. The stores are `AtomicAdd`s into an
`X` the caller zeroes, so a cell may be launched as sub-cells, as
`kernel_xeri3`'s.

The weight `w = s_ab s_aux (-1)^{lP}`, negated exactly (bit for bit the
plain product) when `lP` is odd.

ROUND-OFF, NOT BITWISE, against `host_so.so_eri3` (four shifted-`l` classes
of the host `eri3_block` per triple, `reference.pq`).

    params  n_cell n_bra_rec n_aux_rec n_ao n_blk aux0 row0 n_row (I32)
            zeta_ab[n_bra_rec]  P XPA XPB[n_bra_rec, 3]  s_ab  ea_bra
            A[n_aux_rec, 3]  alpha[n_aux_rec]  s_aux[n_aux_rec]
            ab_rec0 ab_rec1 p_rec0 p_rec1 off_a off_b off_p [n_cell]  (I32)
            X[3, n_row, n_ao, n_blk]  (OUT, AtomicAdd-ed into; the caller
                                       zeroes it)

`kernel_xeri3`'s parameters less `eb_ket` (no derivative lands on `n`'s
exponent). One form at every class: no compact, shared or spherical
variant yet.

A builder: vendor-neutral IR. It imports neither `ao/` nor
`gradient.host_so` (its witness) nor the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_metric import S_AUX
from felizjueves.gradient.kernel_geri3 import (
    AUX_TABLES,
    R_ARRAY,
    U_ARRAY,
    bra_tables,
)
from felizjueves.gradient.kernel_gmetric import center_cols, launch_shape, tower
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
    Inline,
    Intent,
    Kernel,
    Lit,
    Note,
    Param,
    Scalar,
    Stmt,
    Var,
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
    "build_soeri3_kernel",
    "launch_shape",
    "soeri3_name",
    "soeri3_plan",
    "soeri3_spec",
]

CELL = "cell"  # one thread per (AO shell pair, aux shell) of the block
BRA = "ib"  # the bra record, serial
KET = "ik"  # the aux record, serial inside the bra

OWNED = ("AtomicAdd: a cell's (m, n) slots, and its (n, m) slots as their "
         "negation, over its aux shell's columns accumulate over its records "
         "in X itself, which the caller zeroes")
WINDOW = ("the row window: a side's slots are written only where its shell "
          "starts in [row0, row0 + n_row), at row m - row0; the caller's "
          "window cuts no shell")
DIAGONAL = ("a diagonal shell pair (oa == ob) writes the (m, n) slots alone: "
            "over every (a, b) of the shell that is every slot")


def soeri3_spec(la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)`, `Target.SOERI3`, order 0, no levers."""
    return Spec(Operator.COULOMB, 0, (la, lb, lP), Target.SOERI3)


def _class(cls: Spec | tuple[int, int, int]) -> tuple[int, int, int]:
    spec = cls if isinstance(cls, Spec) else soeri3_spec(*cls)
    if spec.target is not Target.SOERI3 or spec.derivative_order != 0:
        raise ValueError(f"{spec.key()} is not a Target.SOERI3 key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the spin-orbit three-center kernel "
                         "takes no levers")
    la, lb, lP = spec.am
    return la, lb, lP


def soeri3_name(cls: Spec | tuple[int, int, int]) -> str:
    """`soeri3_` and the three `l`s, `_`-separated once any is two digits
    (`kernel_eri3.eri3_name`'s rule)."""
    am = _class(cls)
    return "soeri3_" + ("_" if max(am) > 9 else "").join(map(str, am))


def soeri3_plan(cls: Spec | tuple[int, int, int]) -> tuple[BatchDag, Order]:
    """The plan of the quartet `(la + 1, lb + 1 | lP, 0)`: the tower at
    `L + 2`, one centre derivative and one raise."""
    la, lb, lP = _class(cls)
    (dag,) = plan(Spec(Operator.COULOMB, 0, (la + 1, lb + 1, lP, 0),
                       Target.J)).dags
    return dag, schedule(dag)


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _iadd(x: Expr, y: Expr) -> Expr:
    return _c(Fn.ADD, x, y)


def _plus(*vs: tuple[int, ...]) -> tuple[int, int, int]:
    return tuple(sum(v[d] for v in vs) for d in range(3))  # type: ignore[return-value]


# eps_kij: W_k = S(i, j) - S(j, i) over the cyclic (k, i, j)
_CROSS = tuple(((k + 1) % 3, (k + 2) % 3) for k in range(3))


def build_soeri3_kernel(cls: Spec | tuple[int, int, int], *,
                        name: str | None = None) -> Kernel:
    """The three-center spin-orbit kernel of one class (module docstring).
    `cls` is a `Target.SOERI3` `Spec` or `(la, lb, lP)`."""
    la, lb, lP = _class(cls)
    name = name or soeri3_name((la, lb, lP))
    Lab = la + lb
    LU = Lab + 2  # U's order: one derivative and one raise
    L2 = LU + lP  # the tower's order
    dag, order = soeri3_plan((la, lb, lP))
    fB, n_tab, e_sum = bra_tables(la + 1, lb, False)
    fP = ef.center_tables_fragment(lP)
    negate = lP % 2 == 1  # w = s (-1)^lP
    cell, ib, ik = Var(CELL), Var(BRA), Var(KET)
    targets = frozenset(_plus(t, tau) for t in hermite_targets(LU)
                        for q in ef.cartesians(lP)
                        for _, tau in center_cols(q, lP))
    tw = store_targets(tower(order, dag, {node_name((r, 0)) for r in targets}),
                       targets, L2, R_ARRAY)

    def u_read(h: Expr) -> Expr:
        return Index(U_ARRAY, (h,))

    def x_at(k: int, m: Expr, n: Expr, col: Expr) -> Index:
        return Index("X", (Lit(k), _c(Fn.SUB, m, Var("row0")), n, col))

    def u_rows(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        """`rq` and `U` of the aux row `q`."""
        def u_of(t: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def r_at(tau: tuple[Expr, Expr, Expr]) -> Expr:
                return Index(R_ARRAY, (ef.hermite_index(tuple(
                    _iadd(t[d], tau[d]) for d in range(3))),))
            return (*ef.rolled_center_sum(lP, q, r_at, "u", tag="c",
                                          arrays=AUX_TABLES),
                    Assign(Index(U_ARRAY, (ef.hermite_index(t),)), Var("u")))

        return (
            Decl("rq", Scalar.I32, init=ef.cartesian_index("q")),
            Note("U[t] = SUM_tau [t+tau]^(0) E^q_tau over the live tau of "
                 f"this aux row, for every |t| <= la + lb + 2 = {LU}"),
            ef.hermite_loops(LU, u_of, tag="h"),
            Note("per element (a, b, q): W_k = w eps_kij SUM_t (dA_i E^{ab})_t "
                 "U[t + 1_j], dA_i E = 2 alpha E^{a+1_i,b} - a_i E^{a-1_i,b}; "
                 "X[k, m, n] += W_k, X[k, n, m] += -W_k, by AtomicAdd"),
        )

    def s_term(a: tuple[Expr, Expr, Expr], b: tuple[Expr, Expr, Expr],
               i: int, j: int) -> tuple[tuple[Stmt, ...], Expr]:
        """`S(i, j) = SUM_t (dA_i E^{ab})_t U[t + 1_j]`: statements and the
        value."""
        tag = f"{'xyz'[i]}{'xyz'[j]}"
        up = tuple(_iadd(a[d], Lit(1)) if d == i else a[d] for d in range(3))
        lo = tuple(_c(Fn.SUB, a[d], Lit(1)) if d == i else a[d]
                   for d in range(3))
        hi, dn = f"h{tag}", f"l{tag}"
        stmts = (
            *e_sum(la + 1, lb, up, b, u_read, hi, tag=f"p{tag}", up=j),
            Decl(dn, Scalar.F64, init=Lit(0.0)),
            If(_c(Fn.LT, Lit(0), a[i]), (
                *e_sum(la + 1, lb, lo, b, u_read, f"m{tag}",
                       tag=f"q{tag}", up=j),
                Assign(Var(dn), _mul(a[i], Var(f"m{tag}"))),
            )),
            Decl(f"s{tag}", Scalar.F64, init=_c(
                Fn.SUB, _mul(Var("ea2"), Var(hi)), Var(dn))),
        )
        return stmts, Var(f"s{tag}")

    def row(a: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        def elem(b: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            out: list[Stmt] = [
                Decl("rb", Scalar.I32, init=ef.cartesian_index("b"))]
            m, n = _iadd(Var("oa"), Var("ra")), _iadd(Var("ob"), Var("rb"))
            col = _iadd(Var("pc"), Var("rq"))
            store_a: list[Stmt] = []
            store_b: list[Stmt] = []
            for k, (i, j) in enumerate(_CROSS):
                s_ij, v_ij = s_term(a, b, i, j)
                s_ji, v_ji = s_term(a, b, j, i)
                wk = f"w{'xyz'[k]}"
                out += [*s_ij, *s_ji, Decl(wk, Scalar.F64, init=_mul(
                    Var("w"), _c(Fn.SUB, v_ij, v_ji)))]
                store_a.append(AtomicAdd(x_at(k, m, n, col), Var(wk)))
                store_b.append(AtomicAdd(x_at(k, n, m, col),
                                         _c(Fn.SUB, Lit(0.0), Var(wk))))
            out.append(If(Var("in_a"), tuple(store_a)))
            kept_b = If(Var("in_b"), tuple(store_b))
            out.append(If(Var("differ"), (kept_b,)) if la == lb else kept_b)
            return tuple(out)
        return (Decl("ra", Scalar.I32, init=ef.cartesian_index("a")),
                ef.cartesian_loops(lb, ("bx", "by", "bz"), elem, tag="b"))

    def per_q(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        return (*u_rows(q),
                ef.cartesian_loops(la, ("ax", "ay", "az"), row, tag="a"))

    aux_binds: dict[str, Expr] = {n: Var(n) for n in AUX_TABLES}
    if ef.HALF_INV_ZETA in fP.binds:
        aux_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("aq"))
    w_abs = _mul(Var("sb"), Index(S_AUX, (ik,)))
    ket_body: tuple[Stmt, ...] = (
        Decl("aq", Scalar.F64, init=Index("alpha", (ik,))),
        *(Decl(nm, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                       Index("A", (ik, Lit(d)))))
          for d, nm in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("aq")),
            _c(Fn.ADD, Var("ze"), Var("aq"))))),
        Note(f"[t+tau]^(0) by the plan's DAG for the quartet ({la + 1},"
             f"{lb + 1}|{lP},0) at L + 2 = {L2}, the targets no U reads "
             "dropped, each live one stored into R as it forms"),
        *tw,
        Note("the aux record's single-center E, per axis: "
             "e_fragment.center_tables_fragment, inlined"),
        *(Decl(n, Scalar.F64, (Lit(ef.center_table_extent(lP)),))
          for n in AUX_TABLES),
        Inline(fP, aux_binds),
        Note(f"w = s_ab s_aux (-1)^lP, lP = {lP}"),
        Decl("w", Scalar.F64,
             init=_c(Fn.SUB, Lit(0.0), w_abs) if negate else w_abs),
        ef.cartesian_loops(lP, ("qx", "qy", "qz"), per_q, tag="q"),
    )
    bra_binds: dict[str, Expr] = {ef.ZETA: Var("ze"),
                                  **{n: Var(n) for n in ef.AXIS_ARRAYS}}
    if ef.HALF_INV_ZETA in fB.binds:
        bra_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("ze"))
    for d in range(3):
        bra_binds[Factor.pa(d).name_in_kernel] = Index("XPA", (ib, Lit(d)))
        bra_binds[Factor.pb(d).name_in_kernel] = Index("XPB", (ib, Lit(d)))
    bra_body: tuple[Stmt, ...] = (
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        Decl("sb", Scalar.F64, init=Index("s_ab", (ib,))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_bra", (ib,)))),
        Note(f"the undressed per-axis E^{{ij}}_t, i <= {la + 1}, j <= {lb}: "
             "one index above the class on m's side, for the derivative "
             "rule (e_fragment.axis_tables_fragment)"),
        *(Decl(n, Scalar.F64, (Lit(n_tab),)) for n in ef.AXIS_ARRAYS),
        Inline(fB, bra_binds),
        Note("the aux records of the cell"),
        For(KET, Var("p0"), Var("p1"), Lit(1), ket_body),
    )
    differ: tuple[Stmt, ...] = ()
    if la == lb:
        differ = (Note(DIAGONAL), Decl("differ", Scalar.I32, init=_c(
            Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
            _c(Fn.LT, Var("ob"), Var("oa")))),)
    per_cell: tuple[Stmt, ...] = (
        Decl("b0", Scalar.I32, init=Index("ab_rec0", (cell,))),
        Decl("b1", Scalar.I32, init=Index("ab_rec1", (cell,))),
        Decl("p0", Scalar.I32, init=Index("p_rec0", (cell,))),
        Decl("p1", Scalar.I32, init=Index("p_rec1", (cell,))),
        Decl("oa", Scalar.I32, init=Index("off_a", (cell,))),
        Decl("ob", Scalar.I32, init=Index("off_b", (cell,))),
        Note("the aux shell's first column in the block: off_p - aux0"),
        Decl("pc", Scalar.I32, init=_c(Fn.SUB, Index("off_p", (cell,)),
                                       Var("aux0"))),
        Note(WINDOW),
        *(Decl(f"in_{s}", Scalar.I32, init=_mul(
            _c(Fn.LT, _c(Fn.SUB, Var("row0"), Lit(1)), Var(f"o{s}")),
            _c(Fn.LT, Var(f"o{s}"), _iadd(Var("row0"), Var("n_row")))))
          for s in ("a", "b")),
        *differ,
        Note(OWNED),
        *(Decl(n, Scalar.F64, (Lit(len(hermite_targets(x))),))
          for n, x in ((R_ARRAY, L2), (U_ARRAY, LU))),
        Note("the bra records of the cell's shell pair, serially"),
        For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),
    )
    body: tuple[Stmt, ...] = (
        Note(f"the three-center spin-orbit tensor, class (la, lb, lP) = "
             f"({la}, {lb}, {lP}): X[k, m, n, P - aux0] = ((nabla m x "
             "nabla n)_k|P), libcint's int3c2e_pvxp1, over the cells of one "
             "aux block (felizjueves.gradient.kernel_soeri3)"),
        Note("one centre derivative on m and one Hermite raise on the pair: "
             "the term with both gradients on m is symmetric and the cross "
             "product removes it"),
        Note("launch: one thread per (AO shell pair, aux shell) cell"),
        Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
    )
    return Kernel(name, _params(), body)


def _params() -> tuple[Param, ...]:
    """The parameter list (module docstring)."""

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
        f64("A", (naux_rec, Lit(3))),
        f64("alpha", (naux_rec,)),
        f64(S_AUX, (naux_rec,)),
        *(i32(n, (ncell,)) for n in ("ab_rec0", "ab_rec1", "p_rec0",
                                     "p_rec1", "off_a", "off_b", "off_p")),
        Param("X", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(3), Var("n_row"), Var("n_ao"), Var("n_blk"))),
    )
