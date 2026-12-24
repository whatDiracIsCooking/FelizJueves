"""The spin-orbit exchange matrix on Rys quadrature: `Target.SOK` on
`Engine.RYS` at order 0 (#826, milestone 22), `sok_`'s matrix by the Rys
rule and 2D integrals of the split Rys `K`'s nest (`eri/hjk/kernel_rk.py`,
`rys.recurrence`).

    build_rsok_kernel(spec | (la, lc, lb, ld), *, nodes=) -> Kernel   one per K class
    rsok_spec(la, lc, lb, ld)    -> Spec    the class's key, .../sok.rys/...
    rsok_name(spec | am)         -> str     rsok_{la}{lc}_{lb}{ld}
    n_roots_of(spec | am)        -> int     the rule's size, n_roots(L + 1)
    params()                     -> the parameter names, in order (sok_'s)
    launch_shape(n_bra, lanes)   -> (n_bra, (1, lanes))
    RSOK_L_MAX                   -> 8: the `L` the rule reaches, (dd|dd)

WHAT IT WRITES: `kernel_sok`'s matrix, with `W_k(ab|cd) = ((nabla a x
nabla b)_k | cd)` (libcint's `int2e_p1vxp1`, its sign: no `i`, no
`alpha^2/2`) and a SYMMETRIC density `D`,

    K_k(ab) = SUM_cd D_cd W_k(ac|db)     K's pairing: bra record (a, c),
                                         ket record (b, d), (db) = (bd)

`AtomicAdd`-ed into `X[3, n_ao, n_ao]`, which the CALLER ZEROES; the
caller forms `K_k - K_k^T`. A DROP-IN FOR `sok_`: the same parameters in
the same order, the same records (`hessian.host_kx.kx_records`: every
ordered bra primitive pair of `exchange_pairs(la, lc)` against every
ordered ket primitive pair of `exchange_pairs(lb, ld)`), the same thread
mapping (one warp per bra record, `bra = THREAD_X + BLOCK_X *
BLOCK_DIM_X`, blockDim `(1, lanes)`, the kets strip-mined over
`THREAD_Y`), the same `X`: a caller swaps one builder for the other and
changes nothing else, as `rsoeri3_` is `soeri3_`'s.

THE ROUTE: THE GRADIENTS ON THE 2D INTEGRALS, BEFORE THE QUADRATURE SUM
(`gradient.kernel_rsoeri3`'s rule, #824, with a two-centre ket). One
primitive quartet's `(ac|bd)` is `S SUM_n w_n I_x I_y I_z`, `I_d = I_d(a_d,
c_d, b_d, d_d)` the 2D integral of the rule `kernel_rk` runs
(`rys.recurrence`: its VRR `I(i, 0, k, 0)` from `A` and `B`, `C00 = PA + x
WP`, `D00 = QB + x WQ`), moved onto `C` and `D` by the 2D transfers

    I(i, j + 1, k, l) = I(i + 1, j, k, l) + AC_d I(i, j, k, l)
    I(i, j, k, l + 1) = I(i, j, k + 1, l) + BD_d I(i, j, k, l)

(`AC = A - C = XPC - XPA`, `BD = B - D = XQD - XQB`). Electron 1's
gradient of `a` or `c` acts on ONE axis's factor,

    Da_d = a I(a - 1, ..) - 2 alpha I(a + 1, ..)      (d_d a)
    Dc_d = c I(.., c - 1, ..) - 2 gamma I(.., c + 1, ..)   (d_d c)

and the cross product puts the two on DIFFERENT axes, so per node, the
third axis `o`,

    W_k(ac|bd) += I_o (Da_i Dc_j - Da_j Dc_i),     (k, i, j) cyclic.

The density is contracted INSIDE the root loop: per node, per `(k, a, b)`,

    y_k(a, b) += SUM_cd D[oc + c][od + d] I_o (Da_i Dc_j - Da_j Dc_i)

so a thread holds `3 na nb` accumulators per ket record, never the `3 na nc
nb nd` of the quartet (the root sum and the contraction are one
accumulation). The 2D tables run `i + j <= la + lc + 1` per axis (one
gradient per axis), `k + l <= lb + ld`. The issue's pair-distribution form
(`-eps_kmn d_r,n d_A,m (mn)`) is the same quantity; the per-function form
is the one the 2D integrals take directly.

THE SIZE OF THE RULE: `N = n_roots(L + 1)`, ONE order above the class, not
two (`kernel_rsoj`'s argument, #825, on the bra record here). Each product
`Da_i Dc_j I_o` reaches `L + 2`, but its top-degree part is `4 alpha gamma
(r - A)_i (r - C)_j` times the class's polynomial, and the cross product's
antisymmetry cancels its `r_i r_j` term: `(r - A) x (r - C) = r x (A - C) +
A x C` is linear in `r`. So the integrand per node is a polynomial of
degree `L + 1` in the node, which `N = (L + 1) // 2 + 1` points integrate
exactly (`rys.roots`: `SUM w x^m = F_m` for `m <= 2N - 1`), and `N <=
rys.roots.N_MAX = 5` reaches `L + 1 = 9`: every class through (dd|dd)
(`RSOK_L_MAX = 8`); a class past it is refused. test/test_kernel_rsok.py
holds the rule exact by building a class on the `L + 2` rule (`nodes=`)
as well and comparing.

THE SCALE. `S = U_P U_Q (2/sqrt(pi)) theta`, `U_P = s_ac K_AC`, `U_Q = s_bd
K_BD`, `K_AC = exp(zeta X_PA . X_PC)` and `K_BD = exp(eta X_QB . X_QD)`
(the MMD staging keeps them out of `s_ac` / `s_bd`, `kernel_rsoeri3`'s
note); `S w_n` rides in the z axis's seed. `alpha = ea_bra`, `gamma =
ec_bra`.

THE DEPOSIT: `X[k, oa + a, ob + b] += y_k(a, b)` by `AtomicAdd`, `3 na nb`
per (bra, ket) record pair, after the ket's root loop (`sok_` adds `3 na`
per `b` row of a ket: the same count). No screen (`kernel_kx`'s reason: K's
bound bounds an ERI, not its curl), no shared memory, no warp reduction.

    params  n_bra n_ket n_ao (I32)
            P[n_bra, 3]  zeta_ac  XPA[n_bra, 3]  XPC[n_bra, 3]  s_ac
                ea_bra  ec_bra  [n_bra]                          bra side
            off_a  off_c  [n_bra]  (I32)
            Q[n_ket, 3]  eta  XQB[n_ket, 3]  XQD[n_ket, 3]  s_bd  [n_ket]
            off_b  off_d  [n_ket]  (I32)                         ket side
            M[n_ao, n_ao]          the density D, read at AO offsets
            X[3, n_ao, n_ao]       (OUT, read and AtomicAdd-ed)

Fully unrolled, one form. DEAD CODE IS NEVER EMITTED (#92): every 2D entry,
coefficient and record scalar is declared on demand, after what it reads
and only when something reads it.

ROUND-OFF, NOT BITWISE, against `gradient.host_so` (shifted-`l` classes of
the MMD host ERI) and against `kernel_sok`: another recurrence and a
quadrature for the Boys function; the bounds are in
test/test_kernel_rsok.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host
references nor the interpreter nor `reference/` nor `plan/` nor the MMD
engine (test/test_layering.py, rule `rsok_builder`).
"""

from __future__ import annotations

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

__all__ = [
    "RSOK_L_MAX",
    "ZEROED_X",
    "build_rsok_kernel",
    "launch_shape",
    "n_roots_of",
    "params",
    "rsok_name",
    "rsok_spec",
]

RSOK_L_MAX = 2 * N_MAX - 2  # L + 1 <= 2 N_MAX - 1: (dd|dd)

ZEROED_X = ("PRECONDITION: X is zeroed by the caller; every launch only "
            "adds")

NO_SCREEN = (
    "no screen: K's bound I_ac I_bd max|D| bounds the integral, not its "
    "curl, so every ordered quartet of the launch is visited")

KET = "ik"  # the ket record, strip-mined over threadIdx.y
_AXES = "xyz"
# eps_kij = +1: W_k = (i, j) - (j, i) over the cyclic (k, i, j)
_CROSS = tuple(((k + 1) % 3, (k + 2) % 3) for k in range(3))

Am = tuple[int, int, int, int]


# --- the key -----------------------------------------------------------------


def rsok_spec(la: int, lc: int, lb: int, ld: int) -> Spec:
    """The K class `(la, lc | lb, ld)`, `Target.SOK` on `Engine.RYS`, order
    0, no levers: `.../sok.rys/...`."""
    return Spec(Operator.COULOMB, 0, (la, lc, lb, ld), Target.SOK,
                engine=Engine.RYS)


def _class(cls: Spec | Am) -> Am:
    spec = cls if isinstance(cls, Spec) else rsok_spec(*cls)
    if (spec.target is not Target.SOK or spec.derivative_order != 0
            or spec.engine is not Engine.RYS):
        raise ValueError(f"{spec.key()} is not a Rys Target.SOK key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the Rys spin-orbit exchange kernel "
                         "takes no levers")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: the spin-orbit exchange matrix is "
                         "built at one batch only")
    la, lc, lb, ld = spec.am
    L = la + lc + lb + ld
    if n_roots(L + 1) > N_MAX:
        raise ValueError(f"{spec.key()}: L + 1 = {L + 1} needs "
                         f"{n_roots(L + 1)} Rys nodes; rys.roots stops at "
                         f"N = {N_MAX} (L <= {RSOK_L_MAX}, (dd|dd))")
    return la, lc, lb, ld


def rsok_name(cls: Spec | Am) -> str:
    """`rsok_{la}{lc}_{lb}{ld}`: `kernel_sok.sok_name`'s, `r` for the
    engine."""
    la, lc, lb, ld = _class(cls)
    return f"rsok_{la}{lc}_{lb}{ld}"


def n_roots_of(cls: Spec | Am) -> int:
    """The rule's size: `n_roots(L + 1)` (module docstring, "THE SIZE OF
    THE RULE")."""
    return n_roots(sum(_class(cls)) + 1)


def launch_shape(n_bra: int, lanes: int) -> tuple[int, tuple[int, int]]:
    """`(n_bra, (1, lanes))`: one warp per bra record, `kernel_sok`'s
    (`mmd.kernel.launch_shape`'s, which this module does not reach)."""
    if type(n_bra) is not int or n_bra < 1:
        raise ValueError(f"n_bra = {n_bra!r} is not a positive int")
    if type(lanes) is not int or lanes < 1:
        raise ValueError(f"lanes = {lanes!r} is not a positive int")
    return n_bra, (1, lanes)


def params() -> tuple[str, ...]:
    """The parameter names of the kernel, in order: `kernel_sok.params()`."""
    return ("n_bra", "n_ket", "n_ao",
            "P", "zeta_ac", "XPA", "XPC", "s_ac", "ea_bra", "ec_bra",
            "off_a", "off_c",
            "Q", "eta", "XQB", "XQD", "s_bd", "off_b", "off_d",
            "M", "X")


# --- one node's straight-line body -------------------------------------------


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


class _Root:
    """One node's body, formed on demand: every local is declared after
    what it reads and only when something reads it (#92). Indices `(i, j,
    k, l)` are `(a, c, b, d)`'s components on one axis."""

    def __init__(self) -> None:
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
            ax = name[-1]
            init = _c(Fn.ADD, Var(f"QB_{ax}"),
                      _c(Fn.MUL, x, Var(f"WQ_{ax}")))
        else:
            raise KeyError(name)
        return self._put(name, init)  # type: ignore[return-value]

    def vrr(self, d: int, i: int, k: int) -> Expr | None:
        """`I_d(i, 0, k, 0)`: `rys.recurrence`'s 2D VRR from `A` and `B`,
        the weight `S w_r` in the z axis's seed."""
        ax = _AXES[d]
        name = f"I{ax}_{i}_0_{k}_0"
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

    def g(self, d: int, i: int, j: int, k: int, l: int  # noqa: E741
          ) -> Expr | None:
        """`I_d(i, j, k, l)`, by the 2D transfers onto `D`, then `C`."""
        if j == 0 and l == 0:
            return self.vrr(d, i, k)
        ax = _AXES[d]
        name = f"I{ax}_{i}_{j}_{k}_{l}"
        if name in self.done:
            return self.done[name]
        if l > 0:
            hi = _one(self.g(d, i, j, k + 1, l - 1))
            lo = self.g(d, i, j, k, l - 1)
            sep = Var(f"BD_{ax}")
        else:
            hi = _one(self.g(d, i + 1, j - 1, k, 0))
            lo = self.g(d, i, j - 1, k, 0)
            sep = Var(f"AC_{ax}")
        return self._put(name, _c(Fn.ADD, hi, _one(_mul(sep, lo))))

    def da(self, d: int, i: int, j: int, k: int, l: int  # noqa: E741
           ) -> Expr:
        """`Da_d = i I(i - 1) - 2 alpha I(i + 1)`: `d_d a`."""
        name = f"Da{_AXES[d]}_{i}_{j}_{k}_{l}"
        if name not in self.done:
            up = _c(Fn.MUL, Var("ea2"), _one(self.g(d, i + 1, j, k, l)))
            e: Expr = _c(Fn.SUB, Lit(0.0), up) if i == 0 else _c(
                Fn.SUB, _c(Fn.MUL, Lit(float(i)),
                           _one(self.g(d, i - 1, j, k, l))), up)
            self._put(name, e)
        return self.done[name]  # type: ignore[return-value]

    def dc(self, d: int, i: int, j: int, k: int, l: int  # noqa: E741
           ) -> Expr:
        """`Dc_d = j I(j - 1) - 2 gamma I(j + 1)`: `d_d c`."""
        name = f"Dc{_AXES[d]}_{i}_{j}_{k}_{l}"
        if name not in self.done:
            up = _c(Fn.MUL, Var("ec2"), _one(self.g(d, i, j + 1, k, l)))
            e: Expr = _c(Fn.SUB, Lit(0.0), up) if j == 0 else _c(
                Fn.SUB, _c(Fn.MUL, Lit(float(j)),
                           _one(self.g(d, i, j - 1, k, l))), up)
            self._put(name, e)
        return self.done[name]  # type: ignore[return-value]


def _acc(k: int, a: int, b: int) -> str:
    return f"y{_AXES[k]}_{a}_{b}"


def _dval(c: int, d: int) -> str:
    return f"dcd{c}_{d}"


def _root_loop(am: Am, n: int) -> For:
    """The root loop of one primitive quartet: every accumulator
    `y{k}_{a}_{b} += SUM_cd D_cd I_o (Da_i Dc_j - Da_j Dc_i)` (module
    docstring)."""
    la, lc, lb, ld = am
    rt = _Root()
    adds: list[Stmt] = []
    cs, ds = cartesians(lc), cartesians(ld)
    for ia, ca in enumerate(cartesians(la)):
        for ib, cb in enumerate(cartesians(lb)):
            for k, (i, j) in enumerate(_CROSS):
                total: Expr | None = None
                for ic, cc in enumerate(cs):
                    for id_, cd in enumerate(ds):
                        def at(f, ax: int, ca=ca, cc=cc, cb=cb,
                               cd=cd) -> Expr:
                            return f(ax, ca[ax], cc[ax], cb[ax], cd[ax])
                        go = at(rt.g, k)
                        cross = _c(Fn.SUB,
                                   _c(Fn.MUL, at(rt.da, i), at(rt.dc, j)),
                                   _c(Fn.MUL, at(rt.da, j), at(rt.dc, i)))
                        term = _c(Fn.MUL, Var(_dval(ic, id_)),
                                  _one(_mul(go, cross)))
                        total = term if total is None else _c(
                            Fn.ADD, total, term)
                assert total is not None
                acc = Var(_acc(k, ia, ib))
                adds.append(Assign(acc, _c(Fn.ADD, acc, total)))
    return For(rr.ROOT, Lit(0), Lit(n), Lit(1), (
        *rt.body,
        Note("y_k += SUM_cd D_cd I_o (Da_i Dc_j - Da_j Dc_i), (k, i, j) "
             "cyclic: the two gradients on two axes' 2D integrals, the "
             "weight in I_z, the density contracted per node"),
        *adds))


# --- the kernel --------------------------------------------------------------


def build_rsok_kernel(cls: Spec | Am, *, name: str | None = None,
                      nodes: int | None = None) -> Kernel:
    """The Rys spin-orbit exchange kernel of one K class (module
    docstring). `cls` is a `Target.SOK`, `Engine.RYS` `Spec`, or `(la, lc,
    lb, ld)`. `nodes` overrides the rule's size (`n_roots_of`) -- a test's
    check that the rule is exact, never a unit the ladder emits."""
    am = _class(cls)
    la, lc, lb, ld = am
    n = n_roots_of(am) if nodes is None else nodes
    if type(n) is not int or not n_roots_of(am) <= n <= N_MAX:
        raise ValueError(f"nodes = {n!r} is outside "
                         f"{n_roots_of(am)}..{N_MAX}")
    nA, nC, nB, nD = (len(cartesians(x)) for x in am)
    bra, ket = Var("bra"), Var(KET)
    loop = _root_loop(am, n)
    reads = rr.loop_reads((loop,))
    rect = (la + lc + 1, 0, lb + ld, 0)  # the 2D VRR's extent

    def f64(nm: str, e: Expr) -> Decl:
        return Decl(nm, Scalar.F64, init=e)

    def dot(x: str, y: str, at: Expr) -> Expr:
        out: Expr | None = None
        for d in range(3):
            t = _c(Fn.MUL, Index(x, (at, Lit(d))), Index(y, (at, Lit(d))))
            out = t if out is None else _c(Fn.ADD, out, t)
        assert out is not None
        return out

    deposit: list[Stmt] = [
        Note("the deposit: X[k, oa + a, ob + b] += y_k(a, b), every (a, b) "
             "of this record pair"),
    ]
    for ia in range(nA):
        for ib in range(nB):
            row = _c(Fn.ADD, Var("oa"), Lit(ia)) if ia else Var("oa")
            col = _c(Fn.ADD, Var("ob"), Lit(ib)) if ib else Var("ob")
            deposit += [AtomicAdd(Index("X", (Lit(kk), row, col)),
                                  Var(_acc(kk, ia, ib))) for kk in range(3)]
    per_ket: tuple[Stmt, ...] = (
        Note("the ket record: Q, eta, U_Q = s_bd K_BD"),
        *(f64(f"Qk{d}", Index("Q", (ket, Lit(d)))) for d in range(3)),
        f64("et", Index("eta", (ket,))),
        *(f64(f"QB_{ax}", Index("XQB", (ket, Lit(d))))
          for d, ax in enumerate(_AXES) if f"QB_{ax}" in reads),
        *(f64(f"BD_{ax}", _c(Fn.SUB, Index("XQD", (ket, Lit(d))),
                              Index("XQB", (ket, Lit(d)))))
          for d, ax in enumerate(_AXES) if f"BD_{ax}" in reads),
        f64("Uq", _c(Fn.MUL, Index("s_bd", (ket,)), _c(
            Fn.EXP, _c(Fn.MUL, Var("et"), dot("XQB", "XQD", ket))))),
        Decl("ob", Scalar.I32, init=Index("off_b", (ket,))),
        Decl("od", Scalar.I32, init=Index("off_d", (ket,))),
        Note("the density block D_cd of this quartet, read once"),
        *(f64(_dval(c, d), Index("M", (
            _c(Fn.ADD, Var("oc"), Lit(c)) if c else Var("oc"),
            _c(Fn.ADD, Var("od"), Lit(d)) if d else Var("od"))))
          for c in range(nC) for d in range(nD)),
        Note(f"the {3 * nA * nB} accumulators y_k(a, b), zeroed per ket"),
        *(f64(_acc(kk, ia, ib), Lit(0.0))
          for ia in range(nA) for ib in range(nB) for kk in range(3)),
        *rr.quartet_rule(rect, f64, bra=("ze", "Pb", "Ub"),
                         ket=("et", "Qk", "Uq"), n_roots=n, need=reads),
        Note(f"the Rys root loop: N = {n} nodes for L + 1 = {sum(am) + 1} "
             "(the cross product cancels the L + 2 term); per axis the 2D "
             f"VRR I(i, 0, k, 0), i <= {la + lc + 1}, k <= {lb + ld}, the "
             "transfers onto D and C, the two gradients"),
        loop,
        *deposit,
    )
    per_bra: tuple[Stmt, ...] = (
        *(f64(f"Pb{d}", Index("P", (bra, Lit(d)))) for d in range(3)),
        f64("ze", Index("zeta_ac", (bra,))),
        *(f64(f"PA_{ax}", Index("XPA", (bra, Lit(d))))
          for d, ax in enumerate(_AXES) if f"PA_{ax}" in reads),
        *(f64(f"AC_{ax}", _c(Fn.SUB, Index("XPC", (bra, Lit(d))),
                              Index("XPA", (bra, Lit(d)))))
          for d, ax in enumerate(_AXES) if f"AC_{ax}" in reads),
        Note("2 alpha and 2 gamma of the record's two primitives: the "
             "gradients' raise"),
        f64("ea2", _c(Fn.MUL, Lit(2.0), Index("ea_bra", (bra,)))),
        f64("ec2", _c(Fn.MUL, Lit(2.0), Index("ec_bra", (bra,)))),
        Note("U_P = s_ac K_AC, K_AC = exp(zeta X_PA . X_PC): the MMD staging "
             "keeps K_AC out of s_ac (it rides in E's seed there)"),
        f64("Ub", _c(Fn.MUL, Index("s_ac", (bra,)), _c(
            Fn.EXP, _c(Fn.MUL, Var("ze"), dot("XPA", "XPC", bra))))),
        Decl("oa", Scalar.I32, init=Index("off_a", (bra,))),
        Decl("oc", Scalar.I32, init=Index("off_c", (bra,))),
        Note("kets strip-mined over threadIdx.y, stride blockDim.y"),
        For(KET, Call(Fn.THREAD_Y), Var("n_ket"), Call(Fn.BLOCK_DIM_Y),
            per_ket),
    )
    body: tuple[Stmt, ...] = (
        Note(f"spin-orbit exchange matrix by Rys quadrature, K class "
             f"(la,lc|lb,ld) = ({la},{lc}|{lb},{ld}): the N = {n} point rule "
             "per primitive quartet, the two gradients on the 2D integrals "
             "before the quadrature sum, K_k[a, b] += SUM_cd D_cd ((nabla a "
             "x nabla c)_k|db), libcint's int2e_p1vxp1 sign "
             "(felizjueves.gradient.kernel_rsok)"),
        Note(ZEROED_X),
        Note(NO_SCREEN),
        Note("launch: blockDim = (1, warp width), one warp per bra record"),
        Decl("bra", Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, bra, Var("n_bra")), per_bra),
    )
    return Kernel(name or rsok_name(am), _params(), body)


def _params() -> tuple[Param, ...]:
    """`kernel_sok._params`'s list, spelled again (this module imports no
    MMD builder)."""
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
