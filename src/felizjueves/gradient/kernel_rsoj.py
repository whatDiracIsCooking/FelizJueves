"""The spin-orbit Coulomb matrix on Rys quadrature: `Target.SOJ` on
`Engine.RYS` at order 0 (#825, milestone 22), `soj_`'s matrix on the split
Rys `J`'s nest (`eri/hjk/kernel_rj.py`, `kernel_hj`'s mapping).

    build_rsoj_kernel((la, lb, lc, ld) | spec, ket=) -> Kernel  one per ordered class
    rsoj_spec(la, lb)               -> Spec    the bra pair's SOJ key on Rys
    rsoj_name(class)                -> "rsoj_{la}{lb}{lc}{ld}"
    n_roots_of(class)               -> the rule's size, n_roots(L + 1)
    params_of(class)                -> the parameter names, in order
    launch_shape(n_bra, threads)    -> (n_bra, (threads, 1))
    RSOJ_L_MAX                      -> 8: the `L` the rule reaches, (dd|dd)

WHAT IT WRITES. With `W_k(mn|ls) = ((nabla m x nabla n)_k | ls)`, libcint's
`int2e_p1vxp1` in libcint's sign (no `i`, no `alpha^2/2`;
docs/implementation/spin_orbit.md), and a density `D`,

    J[k, m, n] += SUM_ls D_ls W_k(mn|ls),     k = x, y, z outermost,

over every ORDERED shell quartet of one class `(la lb | lc ld)`, each
visited once (`kernel_hj`'s ordered stream: no pruning, weight 1). Summed
over every ordered class the deposits are the whole `J_k`;
`gradient.host_so.so_j` is its host reference and `gradient.kernel_soj`
its MMD twin.

THE KEY AND THE UNIT. `Target.SOJ`'s class is the output pair `(la, lb)`
(`spec.AM_LENGTH`); the Rys rule and its 2D integrals are unrolled per
quartet, so one key `coulomb/d0/(la,lb)/b1/soj.rys/literal` has one unit
per ket class `(lc, ld)`, the ket a builder argument, not a key field.
`W_k` has no bra-ket symmetry and the gradients break the bra's
within-pair one, so `rj_`'s 8-fold orbits do not carry over: every ordered
class is its own unit (`rj_`'s `ordered` mode, `kernel_ghj`'s one mode).

THE ROUTE: THE GRADIENTS ON THE 2D INTEGRALS, BEFORE THE QUADRATURE SUM.
One primitive quartet's `(ab|cd)` is `S SUM_n w_n I_x I_y I_z`, `I_d =
I_d(a_d, b_d, c_d, d_d)` the 2D integral of `rys.recurrence` (its VRR
`I(i, 0, k, 0)` from `A` and `C`), moved onto `B` and `D` by the 2D
transfers

    I(i, j + 1, k, l) = I(i + 1, j, k, l) + AB_d I(i, j, k, l)
    I(i, j, k, l + 1) = I(i, j, k + 1, l) + CD_d I(i, j, k, l)

(`AB = A - B`, `CD = C - D`, the records' separations). An electron
gradient of `m` or `n` acts on ONE axis's factor,

    Da_d = a I(a - 1, b, ..) - 2 alpha I(a + 1, b, ..)     (d_d m)
    Db_d = b I(a, b - 1, ..) - 2 beta  I(a, b + 1, ..)     (d_d n)

and the cross product puts the two on DIFFERENT axes, so per node, the
third axis `o`,

    W_k += I_o (Da_i Db_j - Da_j Db_i),      (k, i, j) cyclic

(`gradient.kernel_rsoeri3`'s rule, #824, with a two-centre ket). The
density is contracted INSIDE the root loop: per node, per `(k, a, b)`,

    j_k(a, b) += SUM_cd D[c][d] I_o (Da_i Db_j - Da_j Db_i)

so a thread holds `3 na nb` accumulators, never the `3 na nb nc nd` of the
quartet (the root sum, the primitive sums and the contraction are one
accumulation, as `rj_`'s root sum and contraction are). The 2D tables run
`i + j <= la + lb + 1` per axis (one derivative per axis), `k + l <= lc +
ld`.

THE SIZE OF THE RULE: `N = n_roots(L + 1)`, ONE order above the class, not
two. Each product `Da_i Db_j I_o` reaches `L + 2`, but its top-degree part
is `4 alpha beta (r - A)_i (r - B)_j` times the class's polynomial, and the
cross product's antisymmetry cancels its `r_i r_j` term: `(r - A) x (r -
B) = r x (A - B) + A x B` is linear in `r`. The Rys transform is linear
in electron 1's polynomial at every node, so the combined integrand per
node is a polynomial of degree `L + 1` in the node, which `N = (L + 1) // 2
+ 1` points integrate exactly (`rys.roots`: `SUM w x^m = F_m` for `m <=
2N - 1`). So `N <= rys.roots.N_MAX = 5` reaches `L + 1 = 9`: every class
through (dd|dd) (`RSOJ_L_MAX = 8`); a class past it is refused.
test/test_kernel_rsoj.py holds the rule exact by building a class on the
`L + 2` rule (`nodes=`) as well and comparing.

THE SCALE. `S = U_P U_Q (2/sqrt(pi)) theta`, `U` the records' pair factor
(`kernel_f.REC`, `K_AB` inside it), `S w_n` riding in the z axis's seed.
`alpha`, `beta` the staged `bra_exp` columns.

THE DEPOSIT: `J[k, oa + a, ob + b] += j_k(a, b)` by `AtomicAdd`, `3 na nb`
per quartet, after the primitive nest. No mirror: the `(n, m)` element is
written by the ordered quartet whose bra is `(b, a)`, and a diagonal shell
pair writes every `(a, b)` itself. `J` is ZEROED BY THE CALLER.

NO SCREEN, `kernel_ghj`'s position: `kernel_hj`'s bound `G_ab G_cd
max|D_cd|` bounds an ERI, not a doubly-differentiated one, so the kernel
takes no `tau`, `Dsh`, `G_ab` or `G_cd`.

THE NEST, THE RECORD AND THE PARAMETERS are `kernel_ghj`'s (and the HGP
twin `hsoj_`'s, #822, so a caller swaps one builder for the other): one
block per bra shell pair, one thread per contracted quartet, `|ab)` and
its exponents `bra_exp[n_bra, k_ab, 2] = (alpha, beta)` staged in shared
memory (every thread copies them; the IR has no barrier), bra primitives
outer and ket inner, the quartet scalars and the rule by
`rys.recurrence.quartet_rule`.

    n_bra n_ket k_ab k_cd n_ao (I32)
    bra_prim[n_bra, k_ab, REC]  bra_exp[n_bra, k_ab, 2]  AB[n_bra, 3]
    bra_ao[n_bra, 2] (I32)
    ket_prim[n_ket, k_cd, REC]  CD[n_ket, 3] (only when ld > 0)
    ket_ao[n_ket, 2] (I32)
    D[n_ao, n_ao]
    J[3, n_ao, n_ao]            (OUT, read and AtomicAdd-ed)

DEAD CODE IS NEVER EMITTED (#92): every 2D entry, coefficient and record
scalar is declared on demand, after what it reads and only when something
reads it.

ROUND-OFF, NOT BITWISE, against `gradient.host_so` (shifted-`l` classes of
the MMD host ERI) and against `kernel_soj`: another recurrence and a
quadrature for the Boys function; the bounds are in test/test_kernel_rsoj.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host
references nor the interpreter nor `reference/` nor `plan/` nor the MMD
engine (test/test_layering.py, rule `rsoj_builder`).
"""

from __future__ import annotations

from felizjueves.eri.fock.kernel_f import MAX_PRIM_PAIRS, REC
from felizjueves.eri.hjk.kernel_hj import (
    _F,
    _P,
    _U,
    _X,
    _ZETA,
    AB_SH,
    KAB,
    KCD,
    KET,
    STAGE,
    _c,
)
from felizjueves.gradient.kernel_ghj import AB_EX, N_EX, STAGING, launch_shape
from felizjueves.hgp.vrr import AmClass, cartesians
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
    Space,
    Stmt,
    Var,
)
from felizjueves.rys import recurrence as rr
from felizjueves.rys.roots import N_MAX, n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = [
    "ATOMIC_REASON",
    "J_OUT",
    "RSOJ_L_MAX",
    "ZEROED_J",
    "build_rsoj_kernel",
    "launch_shape",
    "n_roots_of",
    "params_of",
    "rsoj_name",
    "rsoj_spec",
]

J_OUT = "J"  # the spin-orbit Coulomb matrix, [3, n_ao, n_ao], AtomicAdd-ed
RSOJ_L_MAX = 2 * N_MAX - 2  # L + 1 <= 2 N_MAX - 1: (dd|dd)

ATOMIC_REASON = (
    "AtomicAdd: every ket of one bra shell pair adds into the same J "
    "elements (kernel_hj's reason)")

ZEROED_J = (
    "PRECONDITION: J is zeroed by the caller before the first SOJ launch of "
    "a build; this kernel only adds")

_AXES = "xyz"
# eps_kij = +1: W_k = (i, j) - (j, i) over the cyclic (k, i, j)
_CROSS = tuple(((k + 1) % 3, (k + 2) % 3) for k in range(3))

AmPair = tuple[int, int]


# --- the key -----------------------------------------------------------------


def rsoj_spec(la: int, lb: int) -> Spec:
    """The bra pair class `(la, lb)`, `Target.SOJ` on `Engine.RYS`, order 0."""
    return Spec(Operator.COULOMB, 0, (la, lb), Target.SOJ, engine=Engine.RYS)


def _class(cls: AmClass | Spec, ket: AmPair | None = None) -> AmClass:
    """The ordered class `(la, lb, lc, ld)` of a 4-tuple, or of an SOJ Rys
    `Spec` (the bra) and `ket = (lc, ld)`."""
    if isinstance(cls, Spec):
        spec = cls
        if ket is None:
            raise TypeError(f"{spec.key()}: the Rys SOJ unit needs its ket "
                            "class, ket=(lc, ld) (the module docstring)")
    elif isinstance(cls, tuple) and len(cls) == 4 and ket is None:
        spec, ket = rsoj_spec(*cls[:2]), (cls[2], cls[3])
    else:
        raise TypeError("build_rsoj_kernel takes (la, lb, lc, ld), or an SOJ "
                        f"Spec and ket=(lc, ld), not {cls!r}, ket={ket!r}")
    if (spec.target is not Target.SOJ or spec.engine is not Engine.RYS
            or spec.derivative_order != 0):
        raise ValueError(f"{spec.key()}: the Rys SOJ kernel builds Target.SOJ "
                         "on Engine.RYS at order 0 only")
    if spec.levers:
        raise ValueError(f"{spec.key()}: lever {spec.levers[0]!r} is not read "
                         "by the Rys SOJ kernel (one class mode, its own)")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: n_batches must be 1")
    lc, ld = ket
    for v in (lc, ld):
        if type(v) is not int or v < 0:
            raise ValueError(f"ket class {ket!r}: each l is a non-negative int")
    la, lb = spec.am
    L = la + lb + lc + ld
    if n_roots(L + 1) > N_MAX:
        raise ValueError(f"{spec.key()} ket {ket}: L + 1 = {L + 1} needs "
                         f"{n_roots(L + 1)} Rys nodes; rys.roots stops at "
                         f"N = {N_MAX} (L <= {RSOJ_L_MAX}, (dd|dd))")
    return la, lb, lc, ld


def rsoj_name(cls: AmClass | Spec, ket: AmPair | None = None) -> str:
    """`rsoj_{la}{lb}{lc}{ld}`, `_`-separated once any `l` is above 9."""
    am = _class(cls, ket)
    sep = "_" if max(am) > 9 else ""
    return "rsoj_" + sep.join(map(str, am))


def n_roots_of(cls: AmClass | Spec, ket: AmPair | None = None) -> int:
    """The rule's size: `n_roots(L + 1)` (module docstring, "THE SIZE OF
    THE RULE")."""
    return n_roots(sum(_class(cls, ket)) + 1)


def params_of(cls: AmClass | Spec, ket: AmPair | None = None
              ) -> tuple[str, ...]:
    """The parameter names, in order; `CD` only when `ld > 0` (the ket's
    transfer reads it)."""
    ld = _class(cls, ket)[3]
    return ("n_bra", "n_ket", "k_ab", "k_cd", "n_ao", "bra_prim", "bra_exp",
            "AB", "bra_ao", "ket_prim", *(("CD",) if ld else ()), "ket_ao",
            "D", J_OUT)


# --- one node's straight-line body -------------------------------------------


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
    what it reads and only when something reads it (#92)."""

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
            init = _c(Fn.ADD, Var(f"QC_{ax}"),
                      _c(Fn.MUL, x, Var(f"WQ_{ax}")))
        else:
            raise KeyError(name)
        return self._put(name, init)  # type: ignore[return-value]

    def vrr(self, d: int, i: int, k: int) -> Expr | None:
        """`I_d(i, 0, k, 0)`: `rys.recurrence`'s 2D VRR, the weight `S w_r`
        in the z axis's seed."""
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
        """`I_d(i, j, k, l)`, by the 2D transfers onto `D`, then `B`."""
        if j == 0 and l == 0:
            return self.vrr(d, i, k)
        ax = _AXES[d]
        name = f"I{ax}_{i}_{j}_{k}_{l}"
        if name in self.done:
            return self.done[name]
        if l > 0:
            hi = _one(self.g(d, i, j, k + 1, l - 1))
            lo = self.g(d, i, j, k, l - 1)
            sep = Var(f"CD_{ax}")
        else:
            hi = _one(self.g(d, i + 1, j - 1, k, 0))
            lo = self.g(d, i, j - 1, k, 0)
            sep = Var(f"AB_{ax}")
        return self._put(name, _c(Fn.ADD, hi, _one(_mul(sep, lo))))

    def da(self, d: int, i: int, j: int, k: int, l: int  # noqa: E741
           ) -> Expr:
        """`Da_d = i I(i - 1) - 2 alpha I(i + 1)`: `d_d m`."""
        name = f"Da{_AXES[d]}_{i}_{j}_{k}_{l}"
        if name not in self.done:
            up = _c(Fn.MUL, Var("ea2"), _one(self.g(d, i + 1, j, k, l)))
            e: Expr = _c(Fn.SUB, Lit(0.0), up) if i == 0 else _c(
                Fn.SUB, _c(Fn.MUL, Lit(float(i)),
                           _one(self.g(d, i - 1, j, k, l))), up)
            self._put(name, e)
        return self.done[name]  # type: ignore[return-value]

    def db(self, d: int, i: int, j: int, k: int, l: int  # noqa: E741
           ) -> Expr:
        """`Db_d = j I(j - 1) - 2 beta I(j + 1)`: `d_d n`."""
        name = f"Db{_AXES[d]}_{i}_{j}_{k}_{l}"
        if name not in self.done:
            up = _c(Fn.MUL, Var("eb2"), _one(self.g(d, i, j + 1, k, l)))
            e: Expr = _c(Fn.SUB, Lit(0.0), up) if j == 0 else _c(
                Fn.SUB, _c(Fn.MUL, Lit(float(j)),
                           _one(self.g(d, i, j - 1, k, l))), up)
            self._put(name, e)
        return self.done[name]  # type: ignore[return-value]


def _acc(k: int, a: int, b: int) -> str:
    return f"j{_AXES[k]}_{a}_{b}"


def _dval(c: int, d: int) -> str:
    return f"dcd{c}_{d}"


def _root_loop(am: AmClass, n: int) -> For:
    """The root loop of one primitive quartet: every accumulator
    `j{k}_{a}_{b} += SUM_cd D_cd I_o (Da_i Db_j - Da_j Db_i)` (module
    docstring)."""
    la, lb, lc, ld = am
    rt = _Root()
    adds: list[Stmt] = []
    cc, dd = cartesians(lc), cartesians(ld)
    for ia, ca in enumerate(cartesians(la)):
        for ib, cb in enumerate(cartesians(lb)):
            for k, (i, j) in enumerate(_CROSS):
                total: Expr | None = None
                for ic, cc_ in enumerate(cc):
                    for id_, cd_ in enumerate(dd):
                        def at(f, ax: int, ca=ca, cb=cb, cc_=cc_,
                               cd_=cd_) -> Expr:
                            return f(ax, ca[ax], cb[ax], cc_[ax], cd_[ax])
                        go = at(rt.g, k)
                        cross = _c(Fn.SUB,
                                   _c(Fn.MUL, at(rt.da, i), at(rt.db, j)),
                                   _c(Fn.MUL, at(rt.da, j), at(rt.db, i)))
                        term = _c(Fn.MUL, Var(_dval(ic, id_)),
                                  _one(_mul(go, cross)))
                        total = term if total is None else _c(
                            Fn.ADD, total, term)
                assert total is not None
                acc = Var(_acc(k, ia, ib))
                adds.append(Assign(acc, _c(Fn.ADD, acc, total)))
    return For(rr.ROOT, Lit(0), Lit(n), Lit(1), (
        *rt.body,
        Note("j_k += SUM_cd D_cd I_o (Da_i Db_j - Da_j Db_i), (k, i, j) "
             "cyclic: the two gradients on two axes' 2D integrals, the "
             "weight in I_z, the density contracted per node"),
        *adds))


# --- the kernel --------------------------------------------------------------


def build_rsoj_kernel(cls: AmClass | Spec, ket: AmPair | None = None, *,
                      name: str | None = None,
                      nodes: int | None = None) -> Kernel:
    """The Rys spin-orbit Coulomb kernel of one ordered class (module
    docstring). `cls` is `(la, lb, lc, ld)`, or a `Target.SOJ`,
    `Engine.RYS` `Spec` (the bra pair) with `ket = (lc, ld)`. `nodes`
    overrides the rule's size (`n_roots_of`) -- a test's check that the
    rule is exact, never a unit the ladder emits."""
    am = _class(cls, ket)
    la, lb, lc, ld = am
    n = n_roots_of(am) if nodes is None else nodes
    if type(n) is not int or not n_roots_of(am) <= n <= N_MAX:
        raise ValueError(f"nodes = {n!r} is outside "
                         f"{n_roots_of(am)}..{N_MAX}")
    nA, nB, nC, nD = (len(cartesians(x)) for x in am)
    bra, k = Var("bra"), Var(KET)
    loop = _root_loop(am, n)
    reads = rr.loop_reads((loop,))
    rect = (la + lb + 1, 0, lc + ld, 0)  # the 2D VRR's extent

    def bra_prim(f: int) -> Expr:
        return Index(AB_SH, (Var(KAB), Lit(f)))

    def ket_prim(f: int) -> Expr:
        return Index("ket_prim", (k, Var(KCD), Lit(f)))

    def ex(col: int) -> Expr:
        return Index(AB_EX, (Var(KAB), Lit(col)))

    per_kcd = (
        Note("the ket primitive pair, from global memory"),
        *(_F(f"Qk{d}", ket_prim(_P + d)) for d in range(3)),
        *(_F(f"QC_{ax}", ket_prim(_X + d)) for d, ax in enumerate(_AXES)
          if f"QC_{ax}" in reads),
        _F("q", ket_prim(_ZETA)),
        _F("Uq", ket_prim(_U)),
        *rr.quartet_rule(rect, _F, n_roots=n, need=reads),
        Note(f"the Rys root loop: N = {n} nodes for L + 1 = {sum(am) + 1} "
             "(the cross product cancels the L + 2 term); per axis the 2D "
             f"VRR I(i, 0, k, 0), i <= {la + lb + 1}, k <= {lc + ld}, the "
             "transfers onto D and B, the two gradients"),
        loop,
    )
    per_kab = (
        Note("the bra primitive pair and its exponents, from shared memory"),
        *(_F(f"Pb{d}", bra_prim(_P + d)) for d in range(3)),
        *(_F(f"PA_{ax}", bra_prim(_X + d)) for d, ax in enumerate(_AXES)
          if f"PA_{ax}" in reads),
        _F("p", bra_prim(_ZETA)),
        _F("Ub", bra_prim(_U)),
        Note("2 alpha and 2 beta of the primitive pair: the gradients' raise"),
        _F("ea2", _c(Fn.MUL, Lit(2.0), ex(0))),
        _F("eb2", _c(Fn.MUL, Lit(2.0), ex(1))),
        For(KCD, Lit(0), Var("k_cd"), Lit(1), per_kcd),
    )
    deposit: list[Stmt] = [
        Note("the deposit: J[k, oa + a, ob + b] += j_k(a, b), no mirror (the "
             "(b, a) bra is its own ordered quartet)"),
        Note(ATOMIC_REASON),
    ]
    for ia in range(nA):
        for ib in range(nB):
            row = _c(Fn.ADD, Var("oa"), Lit(ia))
            col = _c(Fn.ADD, Var("ob"), Lit(ib))
            deposit += [AtomicAdd(Index(J_OUT, (Lit(kk), row, col)),
                                  Var(_acc(kk, ia, ib))) for kk in range(3)]
    per_ket = (
        *(_F(f"CD_{ax}", Index("CD", (k, Lit(d))))
          for d, ax in enumerate(_AXES) if f"CD_{ax}" in reads),
        Decl("oc", Scalar.I32, init=Index("ket_ao", (k, Lit(0)))),
        Decl("od", Scalar.I32, init=Index("ket_ao", (k, Lit(1)))),
        Note("the ket's density block, where the ordered quartet puts it"),
        *(_F(_dval(c, d), Index("D", (_c(Fn.ADD, Var("oc"), Lit(c)),
                                      _c(Fn.ADD, Var("od"), Lit(d)))))
          for c in range(nC) for d in range(nD)),
        Note(f"the {3 * nA * nB} accumulators j_k(a, b), zeroed per ket"),
        *(_F(_acc(kk, ia, ib), Lit(0.0))
          for ia in range(nA) for ib in range(nB) for kk in range(3)),
        Note("the K_AB x K_CD primitive nest: bra outer (shared), ket inner "
             "(global)"),
        For(KAB, Lit(0), Var("k_ab"), Lit(1), per_kab),
        *deposit,
    )
    per_bra = (
        *(_F(f"AB_{ax}", Index("AB", (bra, Lit(d))))
          for d, ax in enumerate(_AXES) if f"AB_{ax}" in reads),
        Decl("oa", Scalar.I32, init=Index("bra_ao", (bra, Lit(0)))),
        Decl("ob", Scalar.I32, init=Index("bra_ao", (bra, Lit(1)))),
        Note(STAGING),
        For(STAGE, Lit(0), Var("k_ab"), Lit(1), (
            *(Assign(Index(AB_SH, (Var(STAGE), Lit(f))),
                     Index("bra_prim", (bra, Var(STAGE), Lit(f))))
              for f in range(len(REC))),
            *(Assign(Index(AB_EX, (Var(STAGE), Lit(f))),
                     Index("bra_exp", (bra, Var(STAGE), Lit(f))))
              for f in range(N_EX)))),
        Note("one thread per contracted quartet: consecutive threads take "
             "consecutive |cd) ([Fock] §3.2)"),
        For(KET, Call(Fn.THREAD_X), Var("n_ket"), Call(Fn.BLOCK_DIM_X),
            per_ket),
    )
    body = (
        Note(f"spin-orbit Coulomb matrix by Rys quadrature, class "
             f"({la}{lb}|{lc}{ld}): the N = {n} point rule per primitive "
             "quartet, the two gradients on the 2D integrals before the "
             "quadrature sum, J[k, m, n] += SUM_cd D_cd ((nabla m x nabla "
             "n)_k|cd), libcint's int2e_p1vxp1 (felizjueves.gradient."
             "kernel_rsoj)"),
        Note(ZEROED_J),
        Note("launch: grid = n_bra, blockDim = (threads, 1); one block per "
             "bra shell pair"),
        Decl("bra", Scalar.I32, init=Call(Fn.BLOCK_X)),
        Decl(AB_SH, Scalar.F64, (Lit(MAX_PRIM_PAIRS), Lit(len(REC))),
             Space.SHARED),
        Decl(AB_EX, Scalar.F64, (Lit(MAX_PRIM_PAIRS), Lit(N_EX)),
             Space.SHARED),
        If(_c(Fn.LT, bra, Var("n_bra")), per_bra),
    )
    return Kernel(name or rsoj_name(am), _params(am), body)


def _params(am: AmClass) -> tuple[Param, ...]:
    ld = am[3]
    nb, nk, kab, kcd = (Var(x) for x in ("n_bra", "n_ket", "k_ab", "k_cd"))
    nao = Var("n_ao")

    def f64(x: str, *shape: Expr, intent: Intent = Intent.IN) -> Param:
        return Param(x, Scalar.F64, array=True, intent=intent, shape=shape)

    def i32(x: str, *shape: Expr) -> Param:
        return Param(x, Scalar.I32, array=True, shape=shape)

    out = (
        Param("n_bra", Scalar.I32), Param("n_ket", Scalar.I32),
        Param("k_ab", Scalar.I32), Param("k_cd", Scalar.I32),
        Param("n_ao", Scalar.I32),
        f64("bra_prim", nb, kab, Lit(len(REC))),
        f64("bra_exp", nb, kab, Lit(N_EX)),
        f64("AB", nb, Lit(3)),
        i32("bra_ao", nb, Lit(2)),
        f64("ket_prim", nk, kcd, Lit(len(REC))),
        *((f64("CD", nk, Lit(3)),) if ld else ()),
        i32("ket_ao", nk, Lit(2)),
        f64("D", nao, nao),
        f64(J_OUT, Lit(3), nao, nao, intent=Intent.OUT),
    )
    assert tuple(p.name for p in out) == params_of(am)
    return out
