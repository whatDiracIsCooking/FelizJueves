"""The spin-orbit exchange matrix kernel (#820): `Target.SOK` on MMD,
`kernel_kx`'s rolled form with the curl of the bra record's two functions
in place of its one derivative.

    build_sok_kernel(spec | (la, lc, lb, ld)) -> Kernel   one per K class
    sok_name(spec | am)          -> str     sok_{la}{lc}_{lb}{ld}
    sok_spec(la, lc, lb, ld)     -> Spec    the class's key (d0, COULOMB)
    sok_pq_spec(la, lc, lb, ld)  -> Spec    the d0 K class whose plan it runs
    launch_shape(n_bra, lanes)   -> (grid, (1, lanes))
    params()                     -> the parameter names, in order

THE MATRIX (`gradient.host_so`'s module docstring has the integral). With
`W_k(ab|cd) = ((nabla a x nabla b)_k | cd)` (libcint's `int2e_p1vxp1`,
its sign) and a SYMMETRIC density `D`,

    K_k(ab) = SUM_cd D_cd W_k(ac|db)

in K's pairing: bra record `(a, c)` (both gradients, `a` the output row,
`c` contracted), ket record `(b, d)` (`W` is symmetric in its ket, so
`(db) = (bd)`). The kernel writes `K_k` itself; the caller forms `K_k -
K_k^T` (`host_so.so_k_prime`: `K' = -K^T`).

THE CURL ON THE TABLES. Electron 1's gradient on one primitive, per axis,
is the Cartesian rule `d_m phi_i = i_m phi_{i - 1_m} - 2 alpha phi_{i +
1_m}` -- the centre derivative's negative -- so the product of two (one
on `a`, axis `m`; one on `c`, axis `n != m`) is the product of the two
centre derivatives, and on the bra's undressed per-axis tables

    S_mn(a, c) = SUM_p (d_m^a d_n^c E^{ac})_p I_bd[p]
               = 2 alpha [2 gamma T(a+m, c+n) - c_n T(a+m, c-n)]
                 - a_m [2 gamma T(a-m, c+n) - c_n T(a-m, c-n)]
    T(a', c') = SUM_p E^{a'c'}_p I_bd[p]
    W_k = S_mn - S_nm,   (k, m, n) cyclic

(`alpha`, `gamma` the bra's two exponents; a lowered term only where its
component is nonzero). `m != n` always, so each axis's table is plain,
moved on `a` or moved on `c`, never both: the tables are one index up on
BOTH sides, `(la + 1, lc + 1)`, COMPACT (`kernel_gk.tables_fragment`),
and `I[p]` runs to `|p| <= la + lc + 2`.

THE PLAN IS K's, TWO ORDERS UP: `sok_pq_spec = k_class_spec(la + 1, lc +
1, lb, ld)` (split `(lp + 2, lq)`), its one DAG in `schedule`'s order,
every `[r]^(0)` with `|r| <= L + 2` stored into a local `R` as it forms
(asserted), as `kernel_kx` runs `gk`'s one order up.

THE ROLLED FORM, ONLY (`kernel_kx`'s): per ket record `[r]^(0)` into `R`,
the ket's compact tables with `(-1)^|q|` folded into their odd-`t`
entries, then

    for every b row:  Y[3 n_a] = 0
        for every d row:  I[p] = s_bd SUM_q E^bd_q R[p + q]   |p| <= lp + 2
            for every (a, c) row:  w = M[c, d]
                Y[k, a] += w (S_mn - S_nm)       each T a rolled table sum
        X[k, a, b] += s_ac Y[k, a]        AtomicAdd, every a, every k

THE THREAD MAPPING IS `kernel_k`'s: one warp per bra record, `bra =
THREAD_X + BLOCK_X * BLOCK_DIM_X` with blockDim `(1, lanes)`, the kets
strip-mined over `THREAD_Y`. No screen (`kernel_kx`'s reason: the K bound
is not the curl's), no shared memory, no warp reduction.

    params  n_bra n_ket n_ao (I32)
            P[n_bra, 3]  zeta_ac  XPA[n_bra, 3]  XPC[n_bra, 3]  s_ac
                ea_bra  ec_bra  [n_bra]                          bra side
            off_a  off_c  [n_bra]  (I32)
            Q[n_ket, 3]  eta  XQB[n_ket, 3]  XQD[n_ket, 3]  s_bd  [n_ket]
            off_b  off_d  [n_ket]  (I32)                         ket side
            M[n_ao, n_ao]          the density D, read at AO offsets
            X[3, n_ao, n_ao]       (OUT, read and AtomicAdd-ed)

One launch is one class: every ordered bra record of `exchange_pairs(la,
lc)` against every ordered ket record of `exchange_pairs(lb, ld)`
(`hessian.host_kx.kx_records(..., atom=None)`, both exponents kept), so
the classes' launches over a basis sum to the whole `K_k`. `X` is ZEROED
BY THE CALLER; every launch only adds. Cartesian, row-major; spherical is
the caller's (`U X U^T`).

ROUND-OFF, NOT BITWISE, against `gradient.host_so`, which builds each
gradient as shifted-`l` classes of the host ERI and runs `reference.pq`'s
`[r]`; the bound is in test/test_kernel_sok.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host nor
the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.eri.k_exchange.kernel_k import k_class_spec
from felizjueves.eri.k_exchange.levers.seams import KET, bindings
from felizjueves.gradient.kernel_gk import (
    I_ARRAY,
    KET_TABLES,
    R_ARRAY,
    _ket_signs,
    _table_sum,
    compact_extent,
    tables_fragment,
)
from felizjueves.gradient.kernel_gk import launch_shape as _gk_launch_shape
from felizjueves.ir import (
    Assign,
    AtomicAdd,
    Call,
    Decl,
    Expr,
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
from felizjueves.mmd.kernel import builder_plan
from felizjueves.mmd.recurrence import (
    PQ_PARAMS,
    THETA,
    fundamental_prelude,
    recurrence_body,
    store_targets,
)
from felizjueves.plan.schedule import schedule
from felizjueves.plan.targets import hermite_targets
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = [
    "CYCLIC",
    "build_sok_kernel",
    "launch_shape",
    "params",
    "sok_name",
    "sok_pq_spec",
    "sok_spec",
]

# (k, m, n): W_k = S_mn - S_nm, the curl's three components, k outermost.
CYCLIC: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))

Y_ARRAY = "Y"  # one b row's 3 n_a sums, [k * n_a + a]

ZEROED_X = ("PRECONDITION: X is zeroed by the caller; every launch only "
            "adds")

NO_SCREEN = (
    "no screen: K's bound I_ac I_bd max|D| bounds the integral, not its "
    "curl, so every ordered quartet of the launch is visited")

Am = tuple[int, int, int, int]


def sok_spec(la: int, lc: int, lb: int, ld: int) -> Spec:
    """The K class `(la, lc | lb, ld)`'s spin-orbit exchange key."""
    return Spec(Operator.COULOMB, 0, (la, lc, lb, ld), Target.SOK)


def sok_pq_spec(la: int, lc: int, lb: int, ld: int) -> Spec:
    """The d0 K class whose plan the kernel runs: both bra functions
    raised by one, split `(la + lc + 2, lb + ld)`."""
    return k_class_spec(la + 1, lc + 1, lb, ld)


def _class(cls: Spec | Am) -> Am:
    spec = cls if isinstance(cls, Spec) else sok_spec(*cls)
    if spec.target is not Target.SOK or spec.derivative_order != 0:
        raise ValueError(f"{spec.key()} is not a Target.SOK key")
    if spec.engine is not Engine.MMD:
        raise ValueError(f"{spec.key()}: sok_ is the MMD kernel")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the spin-orbit exchange kernel "
                         "takes no levers")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: the spin-orbit exchange matrix is "
                         "built at one batch only")
    la, lc, lb, ld = spec.am
    return (la, lc, lb, ld)


def sok_name(cls: Spec | Am) -> str:
    """The name `build_sok_kernel(cls)` gives its kernel."""
    la, lc, lb, ld = _class(cls)
    return f"sok_{la}{lc}_{lb}{ld}"


def launch_shape(n_bra: int, lanes: int) -> tuple[int, tuple[int, int]]:
    """`(n_bra, (1, lanes))`: one warp per bra record, `kernel_k`'s."""
    return _gk_launch_shape(n_bra, lanes)


def params() -> tuple[str, ...]:
    """The parameter names of the kernel, in order."""
    return ("n_bra", "n_ket", "n_ao",
            "P", "zeta_ac", "XPA", "XPC", "s_ac", "ea_bra", "ec_bra",
            "off_a", "off_c",
            "Q", "eta", "XQB", "XQD", "s_bd", "off_b", "off_d",
            "M", "X")


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _add(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def _sub(x: Expr, y: Expr) -> Call:
    return _c(Fn.SUB, x, y)


def build_sok_kernel(cls: Spec | Am, *, name: str | None = None) -> Kernel:
    """The spin-orbit exchange kernel of one K class (module docstring).
    `cls` is a `Target.SOK` `Spec`, or `(la, lc, lb, ld)`."""
    la, lc, lb, ld = _class(cls)
    lp, lq = la + lc, lb + ld
    L2 = lp + lq + 2
    na = len(ef.cartesians(la))
    (dag,) = builder_plan(sok_pq_spec(la, lc, lb, ld)).dags
    order = tuple(schedule(dag))
    targets = frozenset(hermite_targets(L2))
    held = {r for (r, m) in order if m == 0}
    assert targets <= held, "the recurrence never forms every [r]^(0)"
    bra, ket = Var("bra"), Var(KET)
    prelude, fundamental = fundamental_prelude(
        [m for (r, m) in order if not any(r)])
    rec = store_targets((*prelude, *recurrence_body(dag, list(order),
                                                    fundamental)),
                        targets, L2, R_ARRAY)

    # the bra tables, one index up on both sides
    t1, t2 = la + 1, lc + 1
    frag_ac = tables_fragment(t1, t2, ef.AXIS_ARRAYS)
    binds_ac = {k: v for k, v in bindings(frag_ac, Var("ze"), "XPA", "XPC",
                                          bra).items() if k in frag_ac.binds}
    for arr in ef.AXIS_ARRAYS:
        binds_ac[arr] = Var(arr)
    frag_bd = tables_fragment(lb, ld, KET_TABLES)
    binds_bd = {k: v for k, v in bindings(frag_bd, Var("et"), "XQB", "XQD",
                                          ket).items() if k in frag_bd.binds}
    for arr in KET_TABLES:
        binds_bd[arr] = Var(arr)

    def i_read(tt: tuple[Expr, Expr, Expr]) -> Expr:
        return Index(I_ARRAY, (ef.hermite_index(tt),))

    def moved(v: tuple[Expr, Expr, Expr], k: int, by: int):
        step = _add(v[k], Lit(1)) if by > 0 else _sub(v[k], Lit(1))
        return tuple(step if d == k else v[d] for d in range(3))

    def stage1(b, d):
        def per_p(p):
            def r_at(q):
                return Index(R_ARRAY, (ef.hermite_index(tuple(
                    _add(p[x], q[x]) for x in range(3))),))
            return (*_table_sum(KET_TABLES, ld, b, d, r_at, "s1", "k"),
                    Assign(Index(I_ARRAY, (ef.hermite_index(p),)),
                           _mul(Var("sq"), Var("s1"))))
        return ef.hermite_loops(lp + 2, per_p, tag="h")

    def s_term(a, c, m: int, n: int) -> tuple[Stmt, ...]:
        """`S_mn` into the local `S{m}{n}` (module docstring)."""
        tag = f"{m}{n}"

        def t_sum(ua, uc, nm):
            return _table_sum(ef.AXIS_ARRAYS, t2, ua, uc, i_read, nm,
                              f"q{nm}")

        def half(ua, side: str) -> tuple[Stmt, ...]:
            # 2 gamma T(ua, c+n) - c_n T(ua, c-n), into `{side}{tag}`
            up, dn = f"{side}u{tag}", f"{side}d{tag}"
            return (
                *t_sum(ua, moved(c, n, 1), up),
                Decl(f"{side}{tag}", Scalar.F64,
                     init=_mul(Var("ec2"), Var(up))),
                If(_c(Fn.LT, Lit(0), c[n]), (
                    *t_sum(ua, moved(c, n, -1), dn),
                    Assign(Var(f"{side}{tag}"), _sub(
                        Var(f"{side}{tag}"), _mul(c[n], Var(dn)))),
                )),
            )
        s = f"S{tag}"
        return (
            *half(moved(a, m, 1), "U"),
            Decl(s, Scalar.F64, init=_mul(Var("ea2"), Var(f"U{tag}"))),
            If(_c(Fn.LT, Lit(0), a[m]), (
                *half(moved(a, m, -1), "D"),
                Assign(Var(s), _sub(Var(s), _mul(a[m], Var(f"D{tag}")))),
            )),
        )

    def row_ac(b, d):
        def row_a(a):
            def elem(c):
                out: list[Stmt] = [
                    Decl("rc", Scalar.I32, init=ef.cartesian_index("c")),
                    Decl("wt", Scalar.F64, init=Index("M", (
                        _add(Var("oc"), Var("rc")),
                        _add(Var("od"), Var("rd"))))),
                ]
                for k, m, n in CYCLIC:
                    out += [*s_term(a, c, m, n), *s_term(a, c, n, m)]
                    slot = Index(Y_ARRAY, (_add(Lit(k * na), Var("ra")),))
                    out.append(Assign(slot, _add(slot, _mul(Var("wt"), _sub(
                        Var(f"S{m}{n}"), Var(f"S{n}{m}"))))))
                return tuple(out)
            return (Decl("ra", Scalar.I32, init=ef.cartesian_index("a")),
                    ef.cartesian_loops(lc, ("cx", "cy", "cz"), elem, tag="c"))
        return ef.cartesian_loops(la, ("ax", "ay", "az"), row_a, tag="a")

    def row_b(b):
        def row_d(d):
            return (
                Decl("rd", Scalar.I32, init=ef.cartesian_index("d")),
                Note(f"stage 1: I[p] = s_bd SUM_q (-1)^|q| E^bd_q [p+q], "
                     f"|p| <= {lp + 2}, the sign in the ket tables"),
                stage1(b, d),
                Note("per (a,c) row, w = D_cd from M: Y[k, a] += w (S_mn - "
                     "S_nm), (k, m, n) cyclic, S_mn = SUM (d_m^a d_n^c E)_p "
                     "I[p], each T a rolled sum over the bra tables"),
                row_ac(b, d),
            )
        scatter = For("sa", Lit(0), Lit(na), Lit(1), tuple(
            AtomicAdd(Index("X", (Lit(k), _add(Var("oa"), Var("sa")),
                                  _add(Var("ob"), Var("rb")))),
                      _mul(Var("sb"), Index(Y_ARRAY, (
                          _add(Lit(k * na), Var("sa")),))))
            for k in range(3)))
        return (
            Decl("rb", Scalar.I32, init=ef.cartesian_index("b")),
            For("zy", Lit(0), Lit(3 * na), Lit(1), (
                Assign(Index(Y_ARRAY, (Var("zy"),)), Lit(0.0)),)),
            ef.cartesian_loops(ld, ("dx", "dy", "dz"), row_d, tag="d"),
            Note("scatter this b row: X[k, a, b] += s_ac Y[k, a], every a"),
            scatter,
        )

    pair: list[Stmt] = [
        *(Decl(n, Scalar.F64,
               init=_sub(Var(f"P{d}"), Index("Q", (ket, Lit(d)))))
          for d, n in enumerate(PQ_PARAMS)),
        Decl("et", Scalar.F64, init=Index("eta", (ket,))),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("et")),
            _add(Var("ze"), Var("et"))))),
        Note(f"[r]^(0) by the plan's DAG for the d0 K class ({la + 1},"
             f"{lc + 1}|{lb},{ld}) at L + 2 = {L2}, each stored into R as "
             "it forms"),
        *rec,
        Note("the undressed per-axis E^bd of this ket record: "
             "e_fragment.axis_tables_fragment(lb, ld), inlined into Fx Fy Fz"),
        Inline(frag_bd, binds_bd),
        Note("the ket sign (-1)^|q|: every odd-t entry negated, per axis"),
        _ket_signs(lb, ld),
        Decl("sq", Scalar.F64, init=Index("s_bd", (ket,))),
        Decl("ob", Scalar.I32, init=Index("off_b", (ket,))),
        Decl("od", Scalar.I32, init=Index("off_d", (ket,))),
        ef.cartesian_loops(lb, ("bx", "by", "bz"), row_b, tag="b"),
    ]
    head: list[Stmt] = [
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (bra, Lit(d))))
          for d in range(3)),
        Decl("ze", Scalar.F64, init=Index("zeta_ac", (bra,))),
        Decl("sb", Scalar.F64, init=Index("s_ac", (bra,))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_bra", (bra,)))),
        Decl("ec2", Scalar.F64, init=_mul(Lit(2.0), Index("ec_bra", (bra,)))),
        Decl("oa", Scalar.I32, init=Index("off_a", (bra,))),
        Decl("oc", Scalar.I32, init=Index("off_c", (bra,))),
        Note(f"the undressed per-axis E^{{ac}}_t, i <= {t1}, j <= {t2}: one "
             "index above the class on both sides, COMPACT"),
        *(Decl(arr, Scalar.F64, (Lit(compact_extent(t1, t2)),))
          for arr in ef.AXIS_ARRAYS),
        Inline(frag_ac, binds_ac),
        Decl(R_ARRAY, Scalar.F64, (Lit(len(targets)),)),
        Decl(I_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lp + 2))),)),
        *(Decl(arr, Scalar.F64, (Lit(compact_extent(lb, ld)),))
          for arr in KET_TABLES),
        Decl(Y_ARRAY, Scalar.F64, (Lit(3 * na),)),
    ]
    per_bra: list[Stmt] = [
        *head,
        Note("kets strip-mined over threadIdx.y, stride blockDim.y"),
        For(KET, Call(Fn.THREAD_Y), Var("n_ket"), Call(Fn.BLOCK_DIM_Y),
            tuple(pair)),
    ]
    body: tuple[Stmt, ...] = (
        Note(f"spin-orbit exchange matrix, K class (la,lc|lb,ld) = "
             f"({la},{lc}|{lb},{ld}), ROLLED: K_k[a, b] += s_ac SUM D_cd "
             "SUM_p ((d^a x d^c)_k E^ac)_p I_bd[p], libcint's int2e_p1vxp1 "
             f"sign; [r] at L = {L2} (felizjueves.gradient.kernel_sok)"),
        Note(ZEROED_X),
        Note(NO_SCREEN),
        Note("launch: blockDim = (1, warp width), one warp per bra record"),
        Decl("bra", Scalar.I32, init=_add(Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, bra, Var("n_bra")), tuple(per_bra)),
    )
    return Kernel(name or sok_name((la, lc, lb, ld)), _params(), body)


def _params() -> tuple[Param, ...]:
    nbr, nk, nao = Var("n_bra"), Var("n_ket"), Var("n_ao")

    def f64(n: str, *shape: Expr) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, ext: Expr) -> Param:
        return Param(n, Scalar.I32, array=True, shape=(ext,))

    out = (
        Param("n_bra", Scalar.I32), Param("n_ket", Scalar.I32),
        Param("n_ao", Scalar.I32),
        f64("P", nbr, Lit(3)), f64("zeta_ac", nbr),
        f64("XPA", nbr, Lit(3)), f64("XPC", nbr, Lit(3)), f64("s_ac", nbr),
        f64("ea_bra", nbr), f64("ec_bra", nbr),
        i32("off_a", nbr), i32("off_c", nbr),
        f64("Q", nk, Lit(3)), f64("eta", nk), f64("XQB", nk, Lit(3)),
        f64("XQD", nk, Lit(3)), f64("s_bd", nk),
        i32("off_b", nk), i32("off_d", nk),
        f64("M", nao, nao),
        Param("X", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(3), nao, nao)),
    )
    assert tuple(p.name for p in out) == params()
    return out
