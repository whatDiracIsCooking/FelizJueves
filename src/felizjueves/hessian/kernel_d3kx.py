"""The exchange energy's third nuclear derivative: `Target.K` at
`derivative_order = 3`, the K kernel differentiated three times (#809).

    build_d3kx_kernel(spec | (la, lc, lb, ld)) -> Kernel  one per K class
    d3kx_name(spec | (la, lc, lb, ld))         -> str     d3kx_{la}{lc}_{lb}{ld}
    d3kx_spec(la, lc, lb, ld)                  -> Spec    the class's d3 key
    d3kx_pq_spec(la, lc, lb, ld)               -> Spec    the d0 K class whose
                                                          plan it runs
    launch_shape(n_bra, lanes)                 -> (grid, (1, lanes))

THE ENERGY AND THE SPLIT. `E_K = 1/2 SUM_abcd D_ab D_cd (ac|bd)` (K's
pairing: bra `(a, c)` on `A`, `C`; ket `(b, d)` on `B`, `D`). For a
symmetric `D` the renaming `(ac) <-> (bd)` maps each of the eight
bra/ket assignments of three derivatives onto its complement, so the half
cancels and the four with the first derivative on the bra remain
(`hessian.host_d3`, THE SPLIT):

    T[x, y, z] = BBB(x, y, z) + BBK(x, y; z) + BBK(x, z; y) + BKK(x; y, z)

`D_ab D_cd` straddles bra and ket, so, as in `kernel_hkx`, every term is
formed inside one (bra, ket) pair and this one kernel writes the whole
skeleton `d3 E_K` of its class. The RHF exchange energy is `-1/2 E_K`:
the factor is the caller's.

THE PLAN IS K's, THREE ORDERS UP: every `[r]^(0)` read has `|r| <= lp + lq
+ 3`, the targets of the d0 K class with the bra raised by three,
`d3kx_pq_spec = k_class_spec(la + 3, lc, lb, ld)` (`hkx_pq_spec`'s move,
once more), its one DAG in `schedule`'s order.

`kernel_hkx`'s ROLLED FORM, one order up (it has no other form):

    per bra:   Ex Ey Ez = the bra's per-axis E, (la + 3, lc + 3), COMPACT
               B3[108] = 0            (kind AAA AAC ACC CCC x k1 k2 k3)
    per segment (one ket atom pair):
               B2K[162] = 0           (kind AA AC CC x k1 k2 x Y x l)
               BK2[162] = 0           (X x k x kind BB BD DD x l1 l2)
      per ket: [r]^(0), |r| <= L + 3, into R;
               Fx Fy Fz = the ket's per-axis E, (lb + 2, ld + 2), COMPACT,
               every odd-t entry negated: (-1)^|q|
        for every (b, d) row:
          I[p] = s_bd SUM_q E^bd_q R[p + q]                    |p| <= lp + 3
            per (a, c) row, W = M[a, b] M[c, d]; per kind, k1, k2, k3
            (run time, every ordered tuple):
              B3 += W SUM_{8 rows} coef SUM E^{a'c'} I
          for Y in B, D; l (run time):
            I[p] = s_bd SUM_q (dY_l E^bd)_q R[p + q]           |p| <= lp + 2
            per (a, c) row; per kind, k1, k2 (run time):
              B2K += W SUM_{4 rows} coef SUM E^{a'c'} I
          for kind in BB, BD, DD; l1, l2 (run time):
            I[p] = s_bd SUM_q (dY_l1 dY'_l2 E^bd)_q R[p + q]   |p| <= lp + 1
            per (a, c) row; X in A, C; k (run time):
              BK2 += W SUM_{2 rows} coef SUM E^{a'c'} I
      the 324 segment values warp-reduced in place (one rolled WarpReduce),
      lane 0's rolled atomics into the bra's and the segment's atoms
    the 108 bra values reduced likewise; lane 0's rolled atomics

Each derivative is the rule `2e [x + 1_k] - x_k [x - 1_k]` composed at
run time on the row the previous one moved (`kernel_hkx`'s `bb_row`, any
number of times): a lowered row is guarded by the component it lowers,
the axes are loop variables whose unit vectors are I32 locals. The ket's
second derivative is the same composition on the ket's rows. EVERY
ordered axis tuple is accumulated, not only the canonical `k1 <= k2` of a
kind whose sides agree (about twice the bra-bra-bra work): then the
scatter is rolled. Per kind, over the axis loops, each value goes once
into each ARRANGEMENT of its kind's letters (`arrangements`: `AAC` ->
`AAC`, `ACA`, `CAA`): `B3` into `T` in that order, `B2K[(s1, s2), z]`
into `T[s1, s2, z]` and `T[s1, z, s2]`, `BK2[x, (z1, z2)]` into `T[x, z1,
z2]`, which reaches every ordered slot tuple of `T` exactly once. A first
draft scattered the canonical components unrolled, ~860 `AtomicAdd`s, and
was 531 KiB of CUDA at (dd|dd), over the repo's 512 KiB cap.

NO SCREEN, as `kernel_hkx`; one launch is one class, every bra record of
`gradient.host.exchange_pairs(la, lc)` against every ket record of
`exchange_pairs(lb, ld)` grouped by atom pair
(`hessian.host.exchange_hessian_records`, unchanged).

    params  kernel_hkx's, with T[n_atom, 3, n_atom, 3, n_atom, 3] (OUT,
            read and AtomicAdd-ed) in H's place

`T` is ZEROED BY THE CALLER; every launch only adds.

ROUND-OFF, NOT BITWISE, against `hessian.host_d3.exchange_cubic`; the
bound is in test/test_kernel_d3kx.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor
`hessian.host_d3` nor the interpreter nor `reference/`.
"""

from __future__ import annotations

import itertools

from felizjueves.eri.k_exchange.kernel_k import k_class_spec
from felizjueves.eri.k_exchange.levers.seams import KET, bindings
from felizjueves.gradient.kernel_gk import (
    KET_TABLES,
    _ket_signs,
    _table_sum,
    compact_extent,
    tables_fragment,
)
from felizjueves.hessian.kernel_d3jab import ZEROED_T
from felizjueves.hessian.kernel_hkx import (
    NO_SCREEN,
    R_ARRAY,
    SEG,
    launch_shape,
)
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
    WarpReduce,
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
from felizjueves.spec import Operator, Spec, Target

__all__ = [
    "B2K_KINDS",
    "B3_KINDS",
    "BK2_KINDS",
    "PARAMS",
    "arrangements",
    "build_d3kx_kernel",
    "d3kx_name",
    "d3kx_pq_spec",
    "d3kx_spec",
    "launch_shape",
]

PARAMS = ("n_bra", "n_ket", "n_seg", "n_ao", "n_atom",
          "P", "zeta_ac", "XPA", "XPC", "s_ac", "ea_bra", "ec_bra",
          "off_a", "off_c", "atom_a", "atom_c",
          "Q", "eta", "XQB", "XQD", "s_bd", "eb_ket", "ed_ket",
          "off_b", "off_d", "seg_start", "seg_b", "seg_d",
          "M", "T")

# The bra's kinds of three and two derivatives, and the ket's of two: the
# sorted words over the bra's centres A, C and the ket's B, D.
B3_KINDS = ("AAA", "AAC", "ACC", "CCC")
B2K_KINDS = ("AA", "AC", "CC")
BK2_KINDS = ("BB", "BD", "DD")
I_ARRAY = "I"  # I[p], |p| <= lp + 3; then each J1, |p| <= lp + 2; each J2

Am = tuple[int, int, int, int]


def d3kx_spec(la: int, lc: int, lb: int, ld: int) -> Spec:
    """The K class `(la, lc | lb, ld)` at derivative order 3."""
    return Spec(Operator.COULOMB, 3, (la, lc, lb, ld), Target.K)


def d3kx_pq_spec(la: int, lc: int, lb: int, ld: int) -> Spec:
    """The d0 K class whose plan the third derivative of `(la, lc | lb,
    ld)` runs: the bra raised by three, split `(la + lc + 3, lb + ld)`."""
    return k_class_spec(la + 3, lc, lb, ld)


def _class(cls: Spec | Am) -> Am:
    spec = cls if isinstance(cls, Spec) else d3kx_spec(*cls)
    if spec.target is not Target.K or spec.derivative_order != 3:
        raise ValueError(f"{spec.key()} is not a d3 Target.K key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the d3 kernels take no levers")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: the exchange third derivative is "
                         "built at one batch only")
    la, lc, lb, ld = spec.am
    return la, lc, lb, ld


def d3kx_name(cls: Spec | Am) -> str:
    """The name `build_d3kx_kernel(cls)` gives its kernel, unbuilt."""
    la, lc, lb, ld = _class(cls)
    return f"d3kx_{la}{lc}_{lb}{ld}"


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _add(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def b3_index(kind: int, k1: Expr, k2: Expr, k3: Expr) -> Expr:
    return _add(Lit(27 * kind), _add(_mul(Lit(9), k1),
                                     _add(_mul(Lit(3), k2), k3)))


def b2k_index(kind: int, k1: Expr, k2: Expr, yi: int, l: Expr  # noqa: E741
              ) -> Expr:
    return _add(Lit(54 * kind + 3 * yi),
                _add(_mul(Lit(18), k1), _add(_mul(Lit(6), k2), l)))


def bk2_index(xi: int, k: Expr, kind: int, l1: Expr, l2: Expr) -> Expr:
    return _add(Lit(81 * xi + 9 * kind),
                _add(_mul(Lit(27), k), _add(_mul(Lit(3), l1), l2)))


def arrangements(word: str) -> list[tuple[int, ...]]:
    """The distinct arrangements of `word`'s letters, each as the positions
    of `word` it reads, letters of one kind kept in their order: with every
    ordered axis tuple accumulated (the axis loops all start at 0), each
    arrangement puts a value into `T` once, and every ordered slot tuple of
    `T` is reached exactly once (`AAC` -> `AAC`, `ACA`, `CAA`)."""
    out = []
    for perm in itertools.permutations(range(len(word))):
        seen = {c: [i for i in perm if word[i] == c] for c in set(word)}
        if all(v == sorted(v) for v in seen.values()):
            out.append(perm)
    return out


def build_d3kx_kernel(cls: Spec | Am, *, name: str | None = None) -> Kernel:
    """The exchange energy's third-derivative kernel of one K class
    (module docstring). `cls` is a d3 `Target.K` `Spec` or `(la, lc, lb,
    ld)`."""
    la, lc, lb, ld = _class(cls)
    kname = name or d3kx_name((la, lc, lb, ld))
    lp, lq = la + lc, lb + ld
    L3 = lp + lq + 3
    (dag,) = builder_plan(d3kx_pq_spec(la, lc, lb, ld)).dags
    order = tuple(schedule(dag))
    targets = frozenset(hermite_targets(L3))
    held = {r for (r, m) in order if m == 0}
    assert targets <= held, "the recurrence never forms every [r]^(0)"
    bra, ket, seg = Var("bra"), Var(KET), Var(SEG)
    prelude, fundamental = fundamental_prelude(
        [m for (r, m) in order if not any(r)])
    rec = store_targets((*prelude, *recurrence_body(dag, list(order),
                                                    fundamental)),
                        targets, L3, R_ARRAY)
    t1, t2 = la + 3, lc + 3  # the bra tables
    u1, u2 = lb + 2, ld + 2  # the ket tables

    frag_ac = tables_fragment(t1, t2, ef.AXIS_ARRAYS)
    binds_ac = {k: v for k, v in bindings(frag_ac, Var("ze"), "XPA", "XPC",
                                          bra).items() if k in frag_ac.binds}
    for arr in ef.AXIS_ARRAYS:
        binds_ac[arr] = Var(arr)
    frag_bd = tables_fragment(u1, u2, KET_TABLES)
    binds_bd = {k: v for k, v in bindings(frag_bd, Var("et"), "XQB", "XQD",
                                          ket).items() if k in frag_bd.binds}
    for arr in KET_TABLES:
        binds_bd[arr] = Var(arr)

    tags = iter(f"t{n}" for n in range(10 ** 6))

    def i_read(t) -> Expr:
        return Index(I_ARRAY, (ef.hermite_index(t),))

    def neg(x: Expr) -> Expr:
        return _c(Fn.SUB, Lit(0), x)

    # --- the rule composed at run time -------------------------------------
    # A term: (rows {side: (x, y, z) I32 exprs}, coef F64 expr | None for 1,
    # guards [I32 exprs that must be positive]). An op: (side, axis var,
    # unit array). `comp_of` gives a side's base component along a run-time
    # axis.

    def compose(base: dict, ops, comps: dict, two: dict):
        terms = [(dict(base), None, [], {s: [] for s in base})]
        for side, axis, unit in ops:
            out = []
            for rows, coef, guards, moved in terms:
                for by in (1, -1):
                    r = dict(rows)
                    fn = Fn.ADD if by > 0 else Fn.SUB
                    r[side] = tuple(_c(fn, rows[side][d],
                                       Index(unit, (Lit(d),)))
                                    for d in range(3))
                    mv = {s: list(v) for s, v in moved.items()}
                    mv[side].append((by, unit))
                    if by > 0:
                        c: Expr = Var(two[side])
                        g = list(guards)
                    else:
                        y: Expr = Index(comps[side], (axis,))
                        for b2, u2_ in moved[side]:
                            y = _c(Fn.ADD if b2 > 0 else Fn.SUB, y,
                                   Index(u2_, (axis,)))
                        c = neg(y)
                        g = [*guards, y]
                    out.append((r, c if coef is None else _mul(coef, c), g,
                                mv))
            terms = out
        return [(r, c, g) for r, c, g, _ in terms]

    def guarded(body: tuple[Stmt, ...], guards) -> tuple[Stmt, ...]:
        for g in reversed(guards):
            body = (If(_c(Fn.LT, Lit(0), g), body),)
        return body

    bra_comps = {"A": "va", "C": "vc"}
    bra_two = {"A": "ea2", "C": "ec2"}
    ket_comps = {"B": "vb", "D": "vd"}
    ket_two = {"B": "eb2", "D": "ed2"}

    def bra_terms(a, c, ops, acc: str) -> list[Stmt]:
        """`acc += SUM_terms coef SUM_t E^{a'c'}_t I(t)`."""
        out: list[Stmt] = [Decl(acc, Scalar.F64, init=Lit(0.0))]
        for rows, coef, guards in compose({"A": a, "C": c}, ops, bra_comps,
                                          bra_two):
            tag = next(tags)
            out += guarded((
                *_table_sum(ef.AXIS_ARRAYS, t2, rows["A"], rows["C"], i_read,
                            f"{tag}_v", tag),
                Assign(Var(acc), _add(Var(acc), _mul(coef, Var(f"{tag}_v")))),
            ), guards)
        return out

    def unit(arr: str, axis: Expr) -> tuple[Stmt, ...]:
        return (*(Assign(Index(arr, (Lit(d),)), Lit(0)) for d in range(3)),
                Assign(Index(arr, (axis,)), Lit(1)))

    def set_rows(names, rows) -> list[Stmt]:
        return [Assign(Index(n, (Lit(d),)), r[d])
                for n, r in zip(names, rows, strict=True) for d in range(3)]

    def ac_loop(per_row) -> For:
        def row_a(a):
            def elem(c):
                w = _mul(
                    Index("M", (_add(Var("oa"), Var("ra")),
                                _add(Var("ob"), Var("rb")))),
                    Index("M", (_add(Var("oc"), Var("rc")),
                                _add(Var("od"), Var("rd")))))
                return (
                    Decl("rc", Scalar.I32, init=ef.cartesian_index("c")),
                    Decl("wt", Scalar.F64, init=w),
                    *set_rows(("va", "vc"), (a, c)),
                    *per_row(a, c),
                )
            return (Decl("ra", Scalar.I32, init=ef.cartesian_index("a")),
                    ef.cartesian_loops(lc, ("cx", "cy", "cz"), elem, tag="c"))
        return ef.cartesian_loops(la, ("ax", "ay", "az"), row_a, tag="a")

    def ket_fold(b, d, Lp: int, ops) -> For:
        """`I[p] = s_bd SUM_terms coef SUM_q (-1)^|q| E^{b'd'}_q R[p + q]`,
        `|p| <= Lp`, the ket rows the rule composed by `ops`."""
        terms = compose({"B": b, "D": d}, ops, ket_comps, ket_two)

        def per_p(p):
            def r_at(q):
                return Index(R_ARRAY, (ef.hermite_index(tuple(
                    _add(p[x], q[x]) for x in range(3))),))
            acc = f"{next(tags)}_k"
            out: list[Stmt] = [Decl(acc, Scalar.F64, init=Lit(0.0))]
            for rows, coef, guards in terms:
                tag = next(tags)
                v = Var(f"{tag}_v")
                out += guarded((
                    *_table_sum(KET_TABLES, u2, rows["B"], rows["D"], r_at,
                                v.name, tag),
                    Assign(Var(acc), _add(Var(acc), v if coef is None
                                          else _mul(coef, v))),
                ), guards)
            out.append(Assign(Index(I_ARRAY, (ef.hermite_index(p),)),
                              _mul(Var("sq"), Var(acc))))
            return tuple(out)
        return ef.hermite_loops(Lp, per_p, tag="h")

    def nested(axes: list[tuple[str, str, Expr]], inner: list[Stmt]
               ) -> tuple[Stmt, ...]:
        """Run-time axis loops `(var, unit array, start)`, each setting its
        unit vector, around `inner`."""
        body: tuple[Stmt, ...] = tuple(inner)
        for var, arr, start in reversed(axes):
            body = (For(var, start, Lit(3), Lit(1),
                        (*unit(arr, Var(var)), *body)),)
        return body

    def starts(kind: str, names: list[str]) -> list[Expr]:
        """Each axis loop's start: 0, every ordered axis tuple (the scatter
        relies on it: `arrangements`)."""
        return [Lit(0)] * len(kind)

    def bbb_row(a, c) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        names, units = ["k1", "k2", "k3"], ["u1", "u2", "u3"]
        for n, kind in enumerate(B3_KINDS):
            ops = [(kind[i], Var(names[i]), units[i]) for i in range(3)]
            slot = Index("B3", (b3_index(n, *map(Var, names)),))
            inner = [*bra_terms(a, c, ops, "vs"),
                     Assign(slot, _add(slot, _mul(Var("wt"), Var("vs"))))]
            out += nested(list(zip(names, units, starts(kind, names),
                                   strict=True)), inner)
        return tuple(out)

    def b2k_row(yi: int):
        def per_row(a, c) -> tuple[Stmt, ...]:
            out: list[Stmt] = []
            names, units = ["k1", "k2"], ["u1", "u2"]
            for n, kind in enumerate(B2K_KINDS):
                ops = [(kind[i], Var(names[i]), units[i]) for i in range(2)]
                slot = Index("B2K", (b2k_index(n, Var("k1"), Var("k2"), yi,
                                               Var("l1")),))
                inner = [*bra_terms(a, c, ops, "vs"),
                         Assign(slot, _add(slot, _mul(Var("wt"),
                                                      Var("vs"))))]
                out += nested(list(zip(names, units, starts(kind, names),
                                       strict=True)), inner)
            return tuple(out)
        return per_row

    def bk2_row(kn: int):
        def per_row(a, c) -> tuple[Stmt, ...]:
            out: list[Stmt] = []
            for xi, side in enumerate("AC"):
                slot = Index("BK2", (bk2_index(xi, Var("k1"), kn, Var("l1"),
                                               Var("l2")),))
                inner = [*bra_terms(a, c, [(side, Var("k1"), "u1")], "vs"),
                         Assign(slot, _add(slot, _mul(Var("wt"),
                                                      Var("vs"))))]
                out += nested([("k1", "u1", Lit(0))], inner)
            return tuple(out)
        return per_row

    def row_b(b):
        def row_d(d):
            out: list[Stmt] = [
                Decl("rd", Scalar.I32, init=ef.cartesian_index("d")),
                *set_rows(("vb", "vd"), (b, d)),
                Note(f"I[p] = s_bd SUM_q (-1)^|q| E^bd_q [p+q], |p| <= "
                     f"{lp + 3}, the sign in the ket tables"),
                ket_fold(b, d, lp + 3, []),
                Note("the bra-bra-bra term: per (a,c) row and kind, the axes "
                     "at run time, the rule three times as eight shifted "
                     "rows against I, into B3"),
                ac_loop(bbb_row),
            ]
            for yi, Y in enumerate("BD"):
                out += nested([("l1", "w1", Lit(0))], [
                    Note(f"J1[p] = s_bd SUM_q (-1)^|q| (d{Y}_l E^bd)_q "
                         f"[p+q], |p| <= {lp + 2}, into I"),
                    ket_fold(b, d, lp + 2, [(Y, Var("l1"), "w1")]),
                    Note(f"the bra-bra-ket term against d{Y}_l: per (a,c) "
                         "row, kind and axes, into B2K"),
                    ac_loop(b2k_row(yi)),
                ])
            for kn, kind in enumerate(BK2_KINDS):
                lnames = ["l1", "l2"]
                out += nested(list(zip(lnames, ["w1", "w2"],
                                       starts(kind, lnames), strict=True)), [
                    Note(f"J2[p] = s_bd SUM_q (-1)^|q| (d{kind[0]}_l1 "
                         f"d{kind[1]}_l2 E^bd)_q [p+q], |p| <= {lp + 1}, "
                         "into I"),
                    ket_fold(b, d, lp + 1, [(kind[0], Var("l1"), "w1"),
                                            (kind[1], Var("l2"), "w2")]),
                    Note(f"the bra-ket-ket term against d{kind}: per (a,c) "
                         "row and bra slot, into BK2"),
                    ac_loop(bk2_row(kn)),
                ])
            return tuple(out)
        return (Decl("rb", Scalar.I32, init=ef.cartesian_index("b")),
                ef.cartesian_loops(ld, ("dx", "dy", "dz"), row_d, tag="d"))

    pair: list[Stmt] = [
        *(Decl(n, Scalar.F64,
               init=_c(Fn.SUB, Var(f"P{d}"), Index("Q", (ket, Lit(d)))))
          for d, n in enumerate(PQ_PARAMS)),
        Decl("et", Scalar.F64, init=Index("eta", (ket,))),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("et")),
            _add(Var("ze"), Var("et"))))),
        Note(f"[r]^(0) by the plan's DAG for the d0 K class ({la + 3},{lc}|"
             f"{lb},{ld}) at L + 3 = {L3}, each stored into R as it forms"),
        *rec,
        Note(f"the undressed per-axis E^bd of this ket record, i <= {u1}, "
             f"j <= {u2}, COMPACT, inlined into Fx Fy Fz"),
        Inline(frag_bd, binds_bd),
        Note("the ket sign (-1)^|q|: every odd-t entry negated, per axis"),
        _ket_signs(u1, u2),
        Decl("sq", Scalar.F64, init=Index("s_bd", (ket,))),
        Decl("eb2", Scalar.F64, init=_mul(Lit(2.0), Index("eb_ket", (ket,)))),
        Decl("ed2", Scalar.F64, init=_mul(Lit(2.0), Index("ed_ket", (ket,)))),
        Decl("ob", Scalar.I32, init=Index("off_b", (ket,))),
        Decl("od", Scalar.I32, init=Index("off_d", (ket,))),
        ef.cartesian_loops(lb, ("bx", "by", "bz"), row_b, tag="b"),
    ]

    atom = {"A": Var("aa"), "C": Var("ac"), "B": Var("yb"), "D": Var("yd")}

    def t_at(*slots) -> Index:
        ix: list[Expr] = []
        for s, k in slots:
            ix += [atom[s], k]
        return Index("T", tuple(ix))

    def reduced(arr: str, n: int) -> For:
        return For("zr", Lit(0), Lit(n), Lit(1), (
            WarpReduce(Index(arr, (Var("zr"),)), Index(arr, (Var("zr"),))),))

    def zero(arr: str, n: int) -> For:
        return For("zz", Lit(0), Lit(n), Lit(1), (
            Assign(Index(arr, (Var("zz"),)), Lit(0.0)),))

    def sb(arr: str, at: Expr) -> Expr:
        return _mul(Var("sb"), Index(arr, (at,)))

    def loops(names: list[str], body: list[Stmt]) -> For:
        out: tuple[Stmt, ...] = tuple(body)
        for nm in reversed(names):
            out = (For(nm, Lit(0), Lit(3), Lit(1), out),)
        return out[0]  # type: ignore[return-value]

    q = [Var(f"q{i}") for i in range(3)]
    seg_adds: list[Stmt] = []
    for n, kind in enumerate(B2K_KINDS):
        for yi, Y in enumerate("BD"):
            v = sb("B2K", b2k_index(n, q[0], q[1], yi, Var("ql")))
            adds: list[Stmt] = []
            for i, j in arrangements(kind):
                x, y = (kind[i], q[i]), (kind[j], q[j])
                adds += [AtomicAdd(t_at(x, y, (Y, Var("ql"))), v),
                         AtomicAdd(t_at(x, (Y, Var("ql")), y), v)]
            seg_adds.append(loops(["q0", "q1", "ql"], adds))
    for kn, kind in enumerate(BK2_KINDS):
        for xi, X in enumerate("AC"):
            v = sb("BK2", bk2_index(xi, Var("qk"), kn, q[0], q[1]))
            adds = [AtomicAdd(t_at((X, Var("qk")), (kind[i], q[i]),
                                   (kind[j], q[j])), v)
                    for i, j in arrangements(kind)]
            seg_adds.append(loops(["qk", "q0", "q1"], adds))

    seg_body: tuple[Stmt, ...] = (
        Decl("yb", Scalar.I32, init=Index("seg_b", (seg,))),
        Decl("yd", Scalar.I32, init=Index("seg_d", (seg,))),
        Note("this segment's accumulators: B2K[kind k1 k2 Y l], BK2[X k "
             "kind l1 l2]"),
        zero("B2K", 162),
        zero("BK2", 162),
        Note("this segment's kets strip-mined over threadIdx.y, stride "
             "blockDim.y"),
        For(KET, _add(Index("seg_start", (seg,)), Call(Fn.THREAD_Y)),
            Index("seg_start", (_add(seg, Lit(1)),)), Call(Fn.BLOCK_DIM_Y),
            tuple(pair)),
        Note("the segment's values reduced across the warp, in place"),
        reduced("B2K", 162),
        reduced("BK2", 162),
        Note("AtomicAdd by lane 0 into the bra's and the segment's atoms, "
             "every ordering the split puts each value in"),
        If(_c(Fn.LT, Call(Fn.THREAD_Y), Lit(1)), tuple(seg_adds)),
    )

    bbb_adds: list[Stmt] = []
    for n, kind in enumerate(B3_KINDS):
        v = sb("B3", b3_index(n, *q))
        adds = [AtomicAdd(t_at(*((kind[i], q[i]) for i in arr)), v)
                for arr in arrangements(kind)]
        bbb_adds.append(loops(["q0", "q1", "q2"], adds))

    head: list[Stmt] = [
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (bra, Lit(d))))
          for d in range(3)),
        Decl("ze", Scalar.F64, init=Index("zeta_ac", (bra,))),
        Decl("sb", Scalar.F64, init=Index("s_ac", (bra,))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_bra", (bra,)))),
        Decl("ec2", Scalar.F64, init=_mul(Lit(2.0), Index("ec_bra", (bra,)))),
        *(Decl(v, Scalar.I32, init=Index(p, (bra,)))
          for v, p in (("oa", "off_a"), ("oc", "off_c"), ("aa", "atom_a"),
                       ("ac", "atom_c"))),
        Note("ROLLED (kernel_hkx's #691 form, one order up): the bra's "
             "per-axis E tables three indices up and the ket's two up, "
             "COMPACT, [r]^(0) into R, per (b,d) row each fold into I, and "
             "every (a,c) row's derivative terms as rolled sums, the axes "
             "run-time loops, the accumulators local arrays"),
        Note(f"the undressed per-axis E^{{ac}}_t, i <= {t1}, j <= {t2}, "
             "COMPACT"),
        *(Decl(arr, Scalar.F64, (Lit(compact_extent(t1, t2)),))
          for arr in ef.AXIS_ARRAYS),
        Inline(frag_ac, binds_ac),
        Decl("B3", Scalar.F64, (Lit(108),)),
        zero("B3", 108),
        Decl("B2K", Scalar.F64, (Lit(162),)),
        Decl("BK2", Scalar.F64, (Lit(162),)),
        Note("the rows' components and the run-time unit vectors"),
        *(Decl(v, Scalar.I32, (Lit(3),))
          for v in ("va", "vc", "vb", "vd", "u1", "u2", "u3", "w1", "w2")),
        Decl(R_ARRAY, Scalar.F64, (Lit(len(targets)),)),
        Decl(I_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lp + 3))),)),
        *(Decl(arr, Scalar.F64, (Lit(compact_extent(u1, u2)),))
          for arr in KET_TABLES),
    ]
    per_bra: list[Stmt] = [
        *head,
        Note("the ket segments, serially: each one atom pair (atom_b, "
             "atom_d), uniform across the warp"),
        For(SEG, Lit(0), Var("n_seg"), Lit(1), seg_body),
        Note("the bra-bra-bra values, reduced across the warp, in place"),
        reduced("B3", 108),
        Note("AtomicAdd by lane 0: every distinct ordering of each "
             "component's slots"),
        If(_c(Fn.LT, Call(Fn.THREAD_Y), Lit(1)), tuple(bbb_adds)),
    ]
    body: tuple[Stmt, ...] = (
        Note(f"third derivative of E_K = 1/2 SUM D_ab D_cd (ac|bd), K class "
             f"(la,lc|lb,ld) = ({la},{lc}|{lb},{ld}), ROLLED: T[X, k, Y, l, "
             "Z, m] += s_ac SUM D_ab D_cd [bbb + bbk + bkb + bkk] (ac|bd), "
             f"[r] at L = {L3} (felizjueves.hessian, #809)"),
        Note(ZEROED_T),
        Note("PRECONDITION: D is symmetric (the four assignments with the "
             "first derivative on the bra are the whole only then)"),
        Note("PRECONDITION: the kets are grouped by (atom_b, atom_d), "
             "seg_start[n_seg] = n_ket (hessian.host."
             "exchange_hessian_records)"),
        Note(NO_SCREEN),
        Note("launch: blockDim = (1, warp width), one warp per bra record"),
        Decl("bra", Scalar.I32, init=_add(Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, bra, Var("n_bra")), tuple(per_bra)),
    )
    return Kernel(kname, _params(), body)


def _params() -> tuple[Param, ...]:
    nbr, nk, ns, nao, nat = (Var("n_bra"), Var("n_ket"), Var("n_seg"),
                             Var("n_ao"), Var("n_atom"))

    def f64(n: str, *shape: Expr) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, ext: Expr) -> Param:
        return Param(n, Scalar.I32, array=True, shape=(ext,))

    out = (
        Param("n_bra", Scalar.I32), Param("n_ket", Scalar.I32),
        Param("n_seg", Scalar.I32), Param("n_ao", Scalar.I32),
        Param("n_atom", Scalar.I32),
        f64("P", nbr, Lit(3)), f64("zeta_ac", nbr),
        f64("XPA", nbr, Lit(3)), f64("XPC", nbr, Lit(3)), f64("s_ac", nbr),
        f64("ea_bra", nbr), f64("ec_bra", nbr),
        i32("off_a", nbr), i32("off_c", nbr), i32("atom_a", nbr),
        i32("atom_c", nbr),
        f64("Q", nk, Lit(3)), f64("eta", nk), f64("XQB", nk, Lit(3)),
        f64("XQD", nk, Lit(3)), f64("s_bd", nk), f64("eb_ket", nk),
        f64("ed_ket", nk),
        i32("off_b", nk), i32("off_d", nk),
        i32("seg_start", _add(ns, Lit(1))), i32("seg_b", ns),
        i32("seg_d", ns),
        f64("M", nao, nao),
        Param("T", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(nat, Lit(3), nat, Lit(3), nat, Lit(3))),
    )
    assert tuple(p.name for p in out) == PARAMS
    return out
