"""The THREE-CENTER SPIN-ORBIT tensor on Rys quadrature: `Target.SOERI3` on
`Engine.RYS` (#824, milestone 22), keyed
``coulomb/d0/(la,lb|lP)/b1/soeri3.rys/literal``.

    build_rsoeri3_kernel(spec | (la, lb, lP)) -> Kernel     one per class
    rsoeri3_name(spec | (la, lb, lP))         -> str        rsoeri3_{la}{lb}{lP}
    rsoeri3_spec(la, lb, lP)                  -> Spec       the class's key
    RSOERI3_L_MAX                             -> 7: `la + lb + lP` the rule reaches
    launch_shape(n_cell, threads)             -> (grid, block)

The Rys twin of `kernel_soeri3` (#818): the same quantity,

    X[k, m, n, P - aux0] = W_k(mn|P) = ((nabla m x nabla n)_k | P)
                         = eps_kij (d_i m d_j n | P)

real, in libcint's sign (`int3c2e_pvxp1`; no `i`, no `alpha^2/2`), the
Cartesian axis `k` outermost, `[3, n_row, n_ao, n_blk]`, with the SAME
PARAMETERS IN THE SAME ORDER, the same staging (`kernel_xeri3`'s, less
`eb_ket`), the same thread mapping (one thread per cell, an AO shell pair
crossed with an aux shell), the same row window, diagonal rule and
`AtomicAdd`s into an `X` the caller zeroes: a caller swaps one builder for
the other and changes nothing else.

THE ROUTE: THE GRADIENTS ON THE 2D INTEGRALS, BEFORE THE QUADRATURE SUM.
A Rys integral factorises per axis and per node: one primitive triple's
`(ab|q)` is `S SUM_n w_n I_x I_y I_z`, `I_d = I_d(a_d, b_d, q_d)` the 2D
integral of `rys.recurrence` (its VRR `I(i, 0, k)` from `A`, single-centre
ket, `QC = 0`, `kernel_reri3`'s rule) moved to the bra pair by the 2D
transfer `I(i, j + 1, k) = I(i + 1, j, k) + AB_d I(i, j, k)`. An electron
gradient of `m` or `n` acts on ONE axis's factor:

    Da_d(i, j, k) = i I(i - 1, j, k) - 2 alpha I(i + 1, j, k)     (d_d m)
    Db_d(i, j, k) = j I(i, j - 1, k) - 2 beta  I(i, j + 1, k)     (d_d n)

and the cross product puts the two on DIFFERENT axes (`i != j`), so per
node, the third axis `o`,

    W_k += I_o (Da_i Db_j - Da_j Db_i),      (k, i, j) cyclic,

the root sum and the record sums one accumulation, as `reri3_`'s are. The
2D tables run `i + j <= la + lb + 1` (one derivative per axis), `k <= lP`;
the RULE is raised for the two extra units of angular momentum: `N = (la +
lb + lP + 2) // 2 + 1` nodes (`quartet_rule(..., n_roots=)`), so `N <=
rys.roots.N_MAX = 5` bounds the class at `la + lb + lP <= 7`
(`RSOERI3_L_MAX`); a class past it is refused.

THE SCALE. `S = U_P U_Q (2/sqrt(pi)) theta`, `U_P = s_ab K_AB`, `K_AB =
exp(p X_PA . X_PB)` (the MMD staging keeps `K_AB` out of `s_ab`,
`kernel_hgp`'s note), `U_Q = s_aux`; `S w_n` rides in the z axis's seed, so
every product holds it once. `alpha = ea_bra`, `beta = zeta_ab - ea_bra`,
`AB = X_PB - X_PA`.

THE OTHER SLOT IS THE SAME NUMBER, NEGATED, as in `kernel_soeri3`:
`W_k(nm|P) = -W_k(mn|P)` exactly, a diagonal shell pair writes its `(m, n)`
slots alone.

Fully unrolled: one accumulator per `(k, a, b, q)`, zeroed per cell, and
one `AtomicAdd` per slot after the cell's records. No compact, shared or
spherical form.

ROUND-OFF, NOT BITWISE, against `gradient.host_so.so_eri3` and
`kernel_soeri3`: another recurrence and a quadrature for the Boys function.

    params  exactly kernel_soeri3's (its module docstring)

A builder: vendor-neutral IR. It imports neither `ao/` nor
`gradient.host_so` (its witness) nor the interpreter nor `reference/` nor
`plan/` nor the MMD engine.
"""

from __future__ import annotations

from collections.abc import Callable

from felizjueves.hgp.vrr import cartesians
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
    Intent,
    Kernel,
    Lit,
    Note,
    Param,
    Scalar,
    Stmt,
    Var,
)
from felizjueves.rys import recurrence as rr
from felizjueves.rys.roots import N_MAX, n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = ["RSOERI3_L_MAX", "build_rsoeri3_kernel", "launch_shape",
           "rsoeri3_name", "rsoeri3_spec"]

RSOERI3_L_MAX = 2 * N_MAX - 3  # la + lb + lP: N = (L + 2)//2 + 1 <= 5

CELL = "cell"  # one thread per (AO shell pair, aux shell) of the block
BRA = "ib"  # the bra record, serial
KET = "ik"  # the aux record, serial inside the bra
_AXES = "xyz"
# eps_kij: W_k = S(i, j) - S(j, i) over the cyclic (k, i, j)
_CROSS = tuple(((k + 1) % 3, (k + 2) % 3) for k in range(3))

OWNED = ("AtomicAdd: a cell's (m, n) slots, and its (n, m) slots as their "
         "negation, over its aux shell's columns, once per cell after its "
         "records, into X itself, which the caller zeroes")
WINDOW = ("the row window: a side's slots are written only where its shell "
          "starts in [row0, row0 + n_row), at row m - row0; the caller's "
          "window cuts no shell")
DIAGONAL = ("a diagonal shell pair (oa == ob) writes the (m, n) slots alone: "
            "over every (a, b) of the shell that is every slot")


def rsoeri3_spec(la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)`, `Target.SOERI3` on the Rys engine, order
    0, no levers: `.../soeri3.rys/...`."""
    return Spec(Operator.COULOMB, 0, (la, lb, lP), Target.SOERI3,
                engine=Engine.RYS)


def _class(cls: Spec | tuple[int, int, int]) -> tuple[int, int, int]:
    spec = cls if isinstance(cls, Spec) else rsoeri3_spec(*cls)
    if (spec.target is not Target.SOERI3 or spec.derivative_order != 0
            or spec.engine is not Engine.RYS):
        raise ValueError(f"{spec.key()} is not a Rys Target.SOERI3 key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the spin-orbit three-center kernel "
                         "takes no levers")
    la, lb, lP = spec.am
    if n_roots(la + lb + lP + 2) > N_MAX:
        raise ValueError(f"{spec.key()}: the two gradients need "
                         f"{n_roots(la + lb + lP + 2)} Rys nodes; rys.roots "
                         f"stops at N = {N_MAX} "
                         f"(la + lb + lP <= {RSOERI3_L_MAX})")
    return la, lb, lP


def rsoeri3_name(cls: Spec | tuple[int, int, int]) -> str:
    """`rsoeri3_` and the three `l`s, `_`-separated once any is two digits
    (`kernel_soeri3.soeri3_name`'s rule, `r` for the engine)."""
    am = _class(cls)
    return "rsoeri3_" + ("_" if max(am) > 9 else "").join(map(str, am))


def launch_shape(n_cell: int, threads: int = 32
                 ) -> tuple[int, tuple[int, int]]:
    """`(grid, (threads, 1))`: one thread per cell, `ceil(n_cell/threads)`
    blocks (`kernel_gmetric.launch_shape`'s rule, which reaches `plan/`)."""
    if type(n_cell) is not int or n_cell < 1:
        raise ValueError(f"n_cell = {n_cell!r} is not a positive int")
    if type(threads) is not int or threads < 1:
        raise ValueError(f"threads = {threads!r} is not a positive int")
    return -(-n_cell // threads), (threads, 1)


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr | None, y: Expr | None) -> Expr | None:
    """`x * y`, where None is the literal 1 (the x and y seeds)."""
    if x is None:
        return y
    if y is None:
        return x
    return _c(Fn.MUL, x, y)


def _one(x: Expr | None) -> Expr:
    return Lit(1.0) if x is None else x


def _acc(k: int, a: int, b: int, q: int) -> str:
    return f"w{_AXES[k]}_{a}_{b}_{q}"


class _Root:
    """One node's straight-line body, formed on demand: every local is
    declared after what it reads and only when something reads it, so a
    class carries no dead 2D entry or coefficient (#92)."""

    def __init__(self, lP: int) -> None:
        self.lP = lP
        self.body: list[Stmt] = []
        self.done: dict[str, Expr | None] = {}

    def _put(self, name: str, init: Expr | None) -> Expr | None:
        if name not in self.done:
            if init is None:
                self.done[name] = None  # the literal 1, never spelled
            else:
                self.body.append(Decl(name, Scalar.F64, init=init))
                self.done[name] = Var(name)
        return self.done[name]

    def coef(self, name: str) -> Expr:
        x = Var("rys_xr")
        if name == "rys_xr":
            init: Expr = Index(rr.NODES, (Var(rr.ROOT),))
        elif name == "rys_wr":
            init = _c(Fn.MUL, Var(rr.WEIGHT_SCALE),
                      Index(rr.WEIGHTS, (Var(rr.ROOT),)))
            return self._put(name, init)  # type: ignore[return-value]
        elif name == "B00":
            self.coef("rys_xr")
            init = _c(Fn.MUL, x, Var("inv2pq"))
        elif name == "B10":
            self.coef("rys_xr")
            init = _c(Fn.MUL, Var("inv2p"), _c(
                Fn.SUB, Lit(1.0), _c(Fn.MUL, x, Var("q_ppq"))))
        elif name == "B01":
            self.coef("rys_xr")
            init = _c(Fn.MUL, Var("inv2q"), _c(
                Fn.SUB, Lit(1.0), _c(Fn.MUL, x, Var("p_ppq"))))
        elif name.startswith("c00_"):
            self.coef("rys_xr")
            ax = name[-1]
            init = _c(Fn.ADD, Var(f"PA_{ax}"),
                      _c(Fn.MUL, x, Var(f"WP_{ax}")))
        elif name.startswith("d00_"):
            self.coef("rys_xr")
            init = _c(Fn.MUL, x, Var(f"WQ_{name[-1]}"))  # QC = 0
        else:
            raise KeyError(name)
        return self._put(name, init)  # type: ignore[return-value]

    def vrr(self, d: int, i: int, k: int) -> Expr | None:
        """`I_d(i, 0, k)`: `rys.recurrence`'s 2D VRR, the weight `S w_r` in
        the z axis's seed."""
        ax = _AXES[d]
        name = f"I{ax}_{i}_0_{k}"
        if name in self.done:
            return self.done[name]
        if i == 0 and k == 0:
            return self._put(name, self.coef("rys_wr") if d == 2 else None)
        if k == 0:
            e = _mul(self.coef(f"c00_{ax}"), self.vrr(d, i - 1, 0))
            if i > 1:
                e = _c(Fn.ADD, _one(e), _c(Fn.MUL, _c(
                    Fn.MUL, Lit(float(i - 1)), self.coef("B10")),
                    _one(self.vrr(d, i - 2, 0))))
        else:
            e = _mul(self.coef(f"d00_{ax}"), self.vrr(d, i, k - 1))
            if k > 1:
                e = _c(Fn.ADD, _one(e), _c(Fn.MUL, _c(
                    Fn.MUL, Lit(float(k - 1)), self.coef("B01")),
                    _one(self.vrr(d, i, k - 2))))
            if i > 0:
                e = _c(Fn.ADD, _one(e), _c(Fn.MUL, _c(
                    Fn.MUL, Lit(float(i)), self.coef("B00")),
                    _one(self.vrr(d, i - 1, k - 1))))
        return self._put(name, e)

    def g(self, d: int, i: int, j: int, k: int) -> Expr | None:
        """`I_d(i, j, k)`, by the 2D transfer onto `B`."""
        if j == 0:
            return self.vrr(d, i, k)
        name = f"I{_AXES[d]}_{i}_{j}_{k}"
        if name in self.done:
            return self.done[name]
        hi = _one(self.g(d, i + 1, j - 1, k))
        lo = self.g(d, i, j - 1, k)
        ab = Var(f"AB_{_AXES[d]}")
        return self._put(name, _c(Fn.ADD, hi, _one(_mul(ab, lo))))

    def da(self, d: int, i: int, j: int, k: int) -> Expr:
        """`Da_d(i, j, k) = i I(i-1) - 2 alpha I(i+1)`: `d_d m`."""
        name = f"Da{_AXES[d]}_{i}_{j}_{k}"
        if name not in self.done:
            up = _c(Fn.MUL, Var("ea2"), _one(self.g(d, i + 1, j, k)))
            e: Expr = _c(Fn.SUB, Lit(0.0), up) if i == 0 else _c(
                Fn.SUB, _c(Fn.MUL, Lit(float(i)),
                           _one(self.g(d, i - 1, j, k))), up)
            self._put(name, e)
        return self.done[name]  # type: ignore[return-value]

    def db(self, d: int, i: int, j: int, k: int) -> Expr:
        """`Db_d(i, j, k) = j I(j-1) - 2 beta I(j+1)`: `d_d n`."""
        name = f"Db{_AXES[d]}_{i}_{j}_{k}"
        if name not in self.done:
            up = _c(Fn.MUL, Var("eb2"), _one(self.g(d, i, j + 1, k)))
            e: Expr = _c(Fn.SUB, Lit(0.0), up) if j == 0 else _c(
                Fn.SUB, _c(Fn.MUL, Lit(float(j)),
                           _one(self.g(d, i, j - 1, k))), up)
            self._put(name, e)
        return self.done[name]  # type: ignore[return-value]


def _root_loop(la: int, lb: int, lP: int, n: int) -> For:
    """The root loop of one (bra record, aux record): every accumulator
    `w{k}_{a}_{b}_{q} += I_o (Da_i Db_j - Da_j Db_i)` (module docstring)."""
    rt = _Root(lP)
    adds: list[Stmt] = []
    for ia, ca in enumerate(cartesians(la)):
        for ib, cb in enumerate(cartesians(lb)):
            for iq, cq in enumerate(cartesians(lP)):
                def at(f: Callable, d: int, ca=ca, cb=cb, cq=cq) -> Expr:
                    return f(d, ca[d], cb[d], cq[d])
                for k, (i, j) in enumerate(_CROSS):
                    go = rt.g(k, ca[k], cb[k], cq[k])
                    cross = _c(Fn.SUB,
                               _c(Fn.MUL, at(rt.da, i), at(rt.db, j)),
                               _c(Fn.MUL, at(rt.da, j), at(rt.db, i)))
                    acc = Var(_acc(k, ia, ib, iq))
                    adds.append(Assign(acc, _c(Fn.ADD, acc,
                                               _one(_mul(go, cross)))))
    return For(rr.ROOT, Lit(0), Lit(n), Lit(1), (
        *rt.body,
        Note("W_k += I_o (Da_i Db_j - Da_j Db_i), (k, i, j) cyclic: the two "
             "gradients on two axes' 2D integrals, the weight in I_z"),
        *adds))


def build_rsoeri3_kernel(cls: Spec | tuple[int, int, int], *,
                         name: str | None = None) -> Kernel:
    """The Rys three-center spin-orbit kernel of one class (module
    docstring); its parameters, launch and `X` contract are
    `kernel_soeri3.build_soeri3_kernel`'s."""
    la, lb, lP = _class(cls)
    name = name or rsoeri3_name((la, lb, lP))
    n = n_roots(la + lb + lP + 2)
    nA, nB, nQ = (len(cartesians(x)) for x in (la, lb, lP))
    cell, ib, ik = Var(CELL), Var(BRA), Var(KET)
    loop = _root_loop(la, lb, lP, n)
    reads = rr.loop_reads((loop,))

    def scalar(nm: str, e: Expr) -> Decl:
        return Decl(nm, Scalar.F64, init=e)

    rect = (la + lb + 1, 0, lP, 0)  # the 2D tables' extent
    ket_body: tuple[Stmt, ...] = (
        Note("the aux record: q = alpha, Q = C = A_k, U_Q = s_aux (an "
             "exponent-0 partner: QC = 0)"),
        Decl("q", Scalar.F64, init=Index("alpha", (ik,))),
        *(Decl(f"Qk{d}", Scalar.F64, init=Index("A", (ik, Lit(d))))
          for d in range(3)),
        Decl("Uq", Scalar.F64, init=Index("s_aux", (ik,))),
        *rr.quartet_rule(rect, scalar, n_roots=n, need=reads),
        Note(f"the Rys root loop: N = {n} nodes for |a| + |b| + |q| + 2 <= "
             f"{la + lb + lP + 2}; per axis the 2D VRR I(i, 0, k), i <= "
             f"{la + lb + 1}, k <= {lP}, the transfer onto B, the two "
             "gradients"),
        loop,
    )
    kdot: Expr | None = None
    for d in range(3):
        t = _c(Fn.MUL, Index("XPA", (ib, Lit(d))), Index("XPB", (ib, Lit(d))))
        kdot = t if kdot is None else _c(Fn.ADD, kdot, t)
    assert kdot is not None
    bra_body: tuple[Stmt, ...] = (
        Decl("p", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"Pb{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        *(Decl(f"PA_{ax}", Scalar.F64, init=Index("XPA", (ib, Lit(d))))
          for d, ax in enumerate(_AXES) if f"PA_{ax}" in reads),
        *(Decl(f"AB_{ax}", Scalar.F64, init=_c(
            Fn.SUB, Index("XPB", (ib, Lit(d))), Index("XPA", (ib, Lit(d)))))
          for d, ax in enumerate(_AXES) if f"AB_{ax}" in reads),
        Note("2 alpha and 2 beta of the record's two primitives: the "
             "gradients' raise"),
        Decl("ea2", Scalar.F64, init=_c(Fn.MUL, Lit(2.0),
                                        Index("ea_bra", (ib,)))),
        Decl("eb2", Scalar.F64, init=_c(Fn.MUL, Lit(2.0), _c(
            Fn.SUB, Var("p"), Index("ea_bra", (ib,))))),
        Note("U_P = s_ab K_AB, K_AB = exp(p X_PA . X_PB): the MMD staging "
             "keeps K_AB out of s_ab (it rides in E's seed there)"),
        Decl("Ub", Scalar.F64, init=_c(Fn.MUL, Index("s_ab", (ib,)), _c(
            Fn.EXP, _c(Fn.MUL, Var("p"), kdot)))),
        Note("the aux records of the cell"),
        For(KET, Var("p0"), Var("p1"), Lit(1), ket_body),
    )

    def x_at(k: int, m: Expr, nn: Expr, col: Expr) -> Index:
        return Index("X", (Lit(k), _c(Fn.SUB, m, Var("row0")), nn, col))

    def plus(v: str, i: int) -> Expr:
        return _c(Fn.ADD, Var(v), Lit(i)) if i else Var(v)

    store_a: list[Stmt] = []
    store_b: list[Stmt] = []
    for ia in range(nA):
        for jb in range(nB):
            for iq in range(nQ):
                m, nn, col = plus("oa", ia), plus("ob", jb), plus("pc", iq)
                for k in range(3):
                    w = Var(_acc(k, ia, jb, iq))
                    store_a.append(AtomicAdd(x_at(k, m, nn, col), w))
                    store_b.append(AtomicAdd(x_at(k, nn, m, col),
                                             _c(Fn.SUB, Lit(0.0), w)))
    kept_b: Stmt = If(Var("in_b"), tuple(store_b))
    differ: tuple[Stmt, ...] = ()
    if la == lb:
        differ = (Note(DIAGONAL), Decl("differ", Scalar.I32, init=_c(
            Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
            _c(Fn.LT, Var("ob"), Var("oa")))),)
        kept_b = If(Var("differ"), (kept_b,))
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
        *(Decl(f"in_{s}", Scalar.I32, init=_c(
            Fn.MUL,
            _c(Fn.LT, _c(Fn.SUB, Var("row0"), Lit(1)), Var(f"o{s}")),
            _c(Fn.LT, Var(f"o{s}"), _c(Fn.ADD, Var("row0"), Var("n_row")))))
          for s in ("a", "b")),
        *differ,
        Note(f"the {3 * nA * nB * nQ} accumulators W_k(ab|q), over the "
             "cell's records and the rule's nodes"),
        *(Decl(_acc(k, ia, jb, iq), Scalar.F64, init=Lit(0.0))
          for ia in range(nA) for jb in range(nB) for iq in range(nQ)
          for k in range(3)),
        Note("the bra records of the cell's shell pair, serially"),
        For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),
        Note(OWNED),
        If(Var("in_a"), tuple(store_a)),
        kept_b,
    )
    body: tuple[Stmt, ...] = (
        Note(f"the three-center spin-orbit tensor by Rys quadrature, class "
             f"(la, lb, lP) = ({la}, {lb}, {lP}): X[k, m, n, P - aux0] = "
             "((nabla m x nabla n)_k|P), libcint's int3c2e_pvxp1, over the "
             "cells of one aux block (felizjueves.gradient.kernel_rsoeri3)"),
        Note("the two gradients act on the 2D integrals before the "
             "quadrature sum, one on each of two axes"),
        Note("launch: one thread per (AO shell pair, aux shell) cell"),
        Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
    )
    return Kernel(name, _params(), body)


def _params() -> tuple[Param, ...]:
    """The parameter list: `kernel_soeri3._params`'s, spelled again (this
    module imports no MMD builder)."""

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
        f64("s_aux", (naux_rec,)),
        *(i32(n, (ncell,)) for n in ("ab_rec0", "ab_rec1", "p_rec0",
                                     "p_rec1", "off_a", "off_b", "off_p")),
        Param("X", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(3), Var("n_row"), Var("n_ao"), Var("n_blk"))),
    )
