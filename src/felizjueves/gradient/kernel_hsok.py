"""The spin-orbit exchange matrix on the Head-Gordon-Pople recurrence:
`Target.SOK` on `Engine.HGP` at order 0 (#823), `sok_`'s matrix on
`kernel_hk`'s nest.

    build_hsok_kernel(spec | (la, lc, lb, ld)) -> Kernel   one per K class
    hsok_spec(la, lc, lb, ld)       -> Spec    the class's SOK key on HGP
    hsok_name(class)                -> "hsok_{la}{lc}_{lb}{ld}"
    vrr_dag(class)                  -> the one VRR the kernel runs
    hrr_classes(class)              -> the four shifted HRR classes, by role
    hrr_dags(class)                 -> each cut to the targets the curl reads
    params_of(class)                -> the parameter names, in order
    launch_shape(n_bra, threads)    -> (n_bra, (threads, 1))

WHAT IT WRITES. With `W_k(ab|cd) = ((nabla a x nabla b)_k | cd)`,
libcint's `int2e_p1vxp1` in libcint's sign (no `i`, no `alpha^2/2`;
docs/implementation/spin_orbit.md), and a density `D`,

    K[k, a, b] += SUM_cd D_cd W_k(ac|db),     k = x, y, z outermost,

over every ORDERED shell quartet of one K class, each visited once and at
weight 1 (`kernel_hk`'s ordered sweep: no orbit, no mirror). Summed over
every K class the deposits are the whole `K_k`; `gradient.host_so.so_k` is
its host reference and `gradient.kernel_sok` its MMD twin. The kernel
writes `K_k` itself; the caller forms `K_k - K_k^T`.

THE KEY AND THE UNIT. `am` IS K'S HERMITE PAIRING, `(la, lc | lb, ld)`
(`kernel_hk`'s, `kernel_sok`'s): the ERI is `(ac|bd)` (`W` is symmetric in
its ket, so `(db) = (bd)`), the HGP bra pair `(a, c)` -- the two functions
of electron 1, both carrying a gradient -- and the ket pair `(b, d)`. One
key `coulomb/d0/(la,lc|lb,ld)/b1/sok.hgp/literal`, one unit. `W_k` has no
bra-ket symmetry and the gradients break the bra's within-pair one, so
`hk_`'s 8-fold orbits do not carry over: the class's own recurrence, the
identity deposit (`hk_`'s ordered mode, the only mode here).

THE ROUTE: two centre derivatives (`kernel_hsoj`'s, #822, on the bra pair
`(a, c)`). `nabla` acts on electron 1's coordinate, `d_r a = -d_A a`,
`d_r c = -d_C c`, so the two signs cancel and

    W_k(ac|bd) = eps_kij d_A,i d_C,j (ac|bd)

with each derivative by the Cartesian rule, `d/dA_i x_A^a e^{-alpha
x_A^2} = 2 alpha x_A^{a+1} - a_i x_A^{a-1}`:

    d_A,i d_C,j (ac|bd) =   4 alpha gamma (a+1_i, c+1_j|bd)
                          - 2 alpha c_j   (a+1_i, c-1_j|bd)
                          - 2 gamma a_i   (a-1_i, c+1_j|bd)
                          +       a_i c_j (a-1_i, c-1_j|bd)

the four shifted classes `(a+-1, c+-1|bd)`. The exponent weights belong to
the PRIMITIVE pair; eq 28 is linear with geometry-only coefficients, so
they ride on the contraction, as `kernel_ghj`'s do. One VRR serves four
contractions, accumulated side by side in the `K_AB x K_CD` nest:

    CAB += 4 alpha gamma [e0|f0]^(0)  -> HRR (la+1, lc+1)   role "++"
    CA  += 2 alpha       [e0|f0]^(0)  -> HRR (la+1, lc-1)   role "+-"
    CB  += 2 gamma       [e0|f0]^(0)  -> HRR (la-1, lc+1)   role "-+"
    C   +=               [e0|f0]^(0)  -> HRR (la-1, lc-1)   role "--"

a role absent when a lowered `l` would be negative (every term it feeds
carries `a_i = 0` or `c_j = 0`), its set with it. Each HRR is its class cut
to the bra pairs the curl reads (`hgp.hrr.sub_dag`; `i != j`, so never the
same-axis raise of both). THE VRR (`vrr_dag`) is the closure, under
`hgp.vrr.reduce`, of the union of the sets' boundaries, on the fundamental
two Boys orders up (`L + 2`).

THE DEPOSIT, per contracted quartet (one thread). The curl acts on `c`,
which the density contracts, so no HRR target is pre-contracted: per
`(a, c, b, d)` element the six `X_ij = d_A,i d_C,j` from the four roles'
targets, and

    w_k = X_ij - X_ji,   (i, j, k) cyclic,
    x_k(a, b) += D[c][d] w_k           a thread-private buffer, then
    K[k, oa + a, ob + b] += x_k(a, b)  by `AtomicAdd`: `3 na nb` per quartet

(`kernel_hk._deposit`'s shape, three components). `D` is read where the
ordered quartet puts it, `D[c][d]`; nothing assumes a symmetric `D` and
nothing mirrors `K`. `K` is ZEROED BY THE CALLER; every quartet only adds.

NO SCREEN, `kernel_sok`'s and `kernel_ghk`'s position: `kernel_hk`'s bound
`G_ac G_bd max|D_cd|` bounds an ERI, not its curl, so every quartet is
computed and the kernel takes no `tau`, `Dsh`, `G_ab` or `G_cd`.

THE NEST AND THE RECORD ARE `kernel_hj`'s (`kernel_hk`'s, `kernel_ghj`'s):
one block per bra shell pair `(a, c)`, one thread per contracted quartet,
`|ac)` and its exponents `bra_exp[n_bra, k_ab, 2] = (alpha, gamma)` staged
in shared memory (every thread copies them; the IR has no barrier), bra
primitives outer and ket inner, the quartet scalars in
`eri/hgp_drive.py`'s operation order.

THE PARAMETER BLOCK:

    n_bra n_ket k_ab k_cd n_ao (I32)
    bra_prim[n_bra, k_ab, REC]  bra_exp[n_bra, k_ab, 2]  AB[n_bra, 3]
    bra_ao[n_bra, 2] (I32)                         the (a, c) records
    ket_prim[n_ket, k_cd, REC]  CD[n_ket, 3] (only when ld > 0)
    ket_ao[n_ket, 2] (I32)                         the (b, d) records
    D[n_ao, n_ao]
    K[3, n_ao, n_ao]            (OUT, read and AtomicAdd-ed)

ROUND-OFF, NOT BITWISE, against `gradient.host_so` (shifted-`l` classes of
the MMD host ERI) and against `kernel_sok`; the bounds are in
test/test_kernel_hsok.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host
references nor the interpreter nor `reference/` (test/test_layering.py,
rule `hsok_builder`).
"""

from __future__ import annotations

from types import MappingProxyType

from felizjueves.eri.fock.kernel_f import MAX_PRIM_PAIRS, REC
from felizjueves.eri.hjk.kernel_hj import (
    _DERIVED,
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
    _factors,
    _quartet_scalars,
)
from felizjueves.gradient.kernel_ghj import (
    AB_EX,
    N_EX,
    STAGING,
    acc_name,
    launch_shape,
)
from felizjueves.hgp import hrr, vrr
from felizjueves.hgp.recurrence import (
    fundamental_prelude,
    hrr_body,
    hrr_name,
    vrr_body,
    vrr_name,
)
from felizjueves.hgp.vrr import AmClass, Cart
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
    Space,
    Stmt,
    Var,
)
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = [
    "ATOMIC_REASON",
    "K_OUT",
    "NO_SCREEN",
    "ROLES",
    "ZEROED_K",
    "build_hsok_kernel",
    "hrr_classes",
    "hrr_dags",
    "hsok_name",
    "hsok_spec",
    "launch_shape",
    "params_of",
    "vrr_dag",
]

K_OUT = "K"  # the spin-orbit exchange matrix, [3, n_ao, n_ao], AtomicAdd-ed

ATOMIC_REASON = (
    "AtomicAdd: every ket of one bra shell pair adds into the same K row "
    "block (kernel_hk's reason)")

ZEROED_K = (
    "PRECONDITION: K is zeroed by the caller before the first SOK launch of "
    "a build; this kernel only adds")

NO_SCREEN = (
    "no screen: kernel_hk's bound G_ac G_bd max|D_cd| bounds the integral, "
    "not its curl, so every ordered quartet of the launch is visited")

# The four HRRs (module docstring): role -> (local prefix, accumulator set,
# shift of (la, lc)).
ROLES: dict[str, tuple[str, str, tuple[int, int]]] = {
    "++": ("HPQ", "CAB", (1, 1)),
    "+-": ("HPN", "CA", (1, -1)),
    "-+": ("HMQ", "CB", (-1, 1)),
    "--": ("HMN", "C", (-1, -1)),
}
# The weighted sets: their factor (the product of the `bra_exp` columns,
# each doubled).
_WEIGHT: dict[str, tuple[int, ...]] = {"CAB": (0, 1), "CA": (0,), "CB": (1,)}

# (i, j) per output axis k: eps_kij = +1
_CYCLIC = ((1, 2), (2, 0), (0, 1))


# --- the key -----------------------------------------------------------------


def hsok_spec(la: int, lc: int, lb: int, ld: int) -> Spec:
    """The K class `(la, lc | lb, ld)`, `Target.SOK` on `Engine.HGP`,
    order 0."""
    return Spec(Operator.COULOMB, 0, (la, lc, lb, ld), Target.SOK,
                engine=Engine.HGP)


def _class(cls: AmClass | Spec) -> AmClass:
    """The K class `(la, lc, lb, ld)` of a 4-tuple or of an SOK HGP
    `Spec`."""
    if isinstance(cls, Spec):
        spec = cls
    elif isinstance(cls, tuple) and len(cls) == 4:
        for v in cls:
            if type(v) is not int or v < 0:
                raise ValueError(f"class {cls!r}: each l is a non-negative "
                                 "int")
        spec = hsok_spec(*cls)
    else:
        raise TypeError("build_hsok_kernel takes (la, lc, lb, ld) or an SOK "
                        f"Spec, not {cls!r}")
    if (spec.target is not Target.SOK or spec.engine is not Engine.HGP
            or spec.derivative_order != 0):
        raise ValueError(f"{spec.key()}: the HGP SOK kernel builds Target.SOK "
                         "on Engine.HGP at order 0 only")
    if spec.levers:
        raise ValueError(f"{spec.key()}: lever {spec.levers[0]!r} is not read "
                         "by the HGP SOK kernel (one class mode, its own)")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: n_batches must be 1")
    la, lc, lb, ld = spec.am
    return la, lc, lb, ld


def hsok_name(cls: AmClass | Spec) -> str:
    """`hsok_{la}{lc}_{lb}{ld}` (`sok_name`'s spelling), each `l` `_`-
    separated once any is above 9."""
    la, lc, lb, ld = _class(cls)
    sep = "_" if max(la, lc, lb, ld) > 9 else ""
    return f"hsok_{la}{sep}{lc}_{lb}{sep}{ld}"


def params_of(cls: AmClass | Spec) -> tuple[str, ...]:
    """The parameter names, in order; `CD` only when `ld > 0` (the ket HRR
    reads it)."""
    ld = _class(cls)[3]
    return ("n_bra", "n_ket", "k_ab", "k_cd", "n_ao", "bra_prim", "bra_exp",
            "AB", "bra_ao", "ket_prim", *(("CD",) if ld else ()), "ket_ao",
            "D", K_OUT)


# --- the recurrences ---------------------------------------------------------


def hrr_classes(cls: AmClass | Spec) -> dict[str, AmClass]:
    """Role -> the HRR class it runs (`ROLES`), a role absent when a
    lowered `l` would be negative."""
    la, lc, lb, ld = _class(cls)
    out = {}
    for role, (_, _, (da, dc)) in ROLES.items():
        if la + da >= 0 and lc + dc >= 0:
            out[role] = (la + da, lc + dc, lb, ld)
    return out


def _shift(v: Cart, k: int, by: int) -> Cart:
    return tuple(c + by * (i == k) for i, c in enumerate(v))  # type: ignore[return-value]


def _x_terms(a: Cart, c: Cart, i: int, j: int
             ) -> tuple[tuple[str, Cart, Cart, int], ...]:
    """`d_A,i d_C,j (ac|..)` as `(role, a', c', n)` terms, `n` the integer
    factor and its sign (module docstring)."""
    ai, cj = a[i], c[j]
    out = [("++", _shift(a, i, 1), _shift(c, j, 1), 1)]
    if cj:
        out.append(("+-", _shift(a, i, 1), _shift(c, j, -1), -cj))
    if ai:
        out.append(("-+", _shift(a, i, -1), _shift(c, j, 1), -ai))
    if ai and cj:
        out.append(("--", _shift(a, i, -1), _shift(c, j, -1), ai * cj))
    return tuple(out)


def _needed(am: AmClass) -> dict[str, frozenset[tuple[Cart, Cart]]]:
    """Role -> the bra pairs `(a', c')` the curl reads: `i != j` only."""
    la, lc = am[0], am[1]
    out: dict[str, set[tuple[Cart, Cart]]] = {}
    for a in vrr.cartesians(la):
        for c in vrr.cartesians(lc):
            for i in range(3):
                for j in range(3):
                    if i != j:
                        for role, aa, cc, _ in _x_terms(a, c, i, j):
                            out.setdefault(role, set()).add((aa, cc))
    return {r: frozenset(v) for r, v in out.items()}


def hrr_dags(cls: AmClass | Spec) -> dict[str, hrr.HrrDag]:
    """Role -> its HRR: `hrr.build` of the role's class cut to the targets
    the curl reads (`hrr.sub_dag`), so no target is computed unread."""
    am = _class(cls)
    need = _needed(am)
    out = {}
    for role, hc in hrr_classes(am).items():
        full = hrr.build(hc)
        tg = [t for t in full.targets if (t[0], t[1]) in need.get(role, ())]
        if tg:
            out[role] = hrr.sub_dag(full, tg)
    return out


def _sets(am: AmClass) -> dict[str, tuple[tuple[Cart, Cart], ...]]:
    """Accumulator set -> its HRR's boundary `(e, f)`, in `hgp.vrr.targets`
    order of the role's class (one HRR per set)."""
    roles = hrr_classes(am)
    return {ROLES[role][1]: tuple((e, f) for e, f, _ in vrr.targets(roles[role])
                                  if (e, f) in hd.boundary)
            for role, hd in hrr_dags(am).items()}


def vrr_dag(cls: AmClass | Spec) -> vrr.VrrDag:
    """The one VRR (module docstring): the closure of every accumulator
    set's boundary under `hgp.vrr.reduce`, in `hgp.vrr.order_key` order."""
    am = _class(cls)
    tg = tuple(dict.fromkeys((e, f, 0) for bnd in _sets(am).values()
                             for e, f in bnd))
    terms: dict[vrr.Node, tuple[vrr.Term, ...]] = {}
    todo = list(tg)
    while todo:
        n = todo.pop()
        if n not in terms:
            terms[n] = vrr.reduce(n)
            todo.extend(t.child for t in terms[n])
    order = tuple(sorted(terms, key=vrr.order_key))
    return vrr.VrrDag(am, True, tg, MappingProxyType(terms), order)


def _local(role: str):
    prefix = ROLES[role][0]
    return lambda n: prefix + hrr_name(n)[1:]


# --- the kernel --------------------------------------------------------------


def _x(role_names: dict, a: Cart, c: Cart, b: Cart, d: Cart, i: int, j: int
       ) -> Expr:
    """`d_A,i d_C,j (ac|bd)` from the roles' HRR targets (module
    docstring)."""
    expr: Expr | None = None
    for role, aa, cc, n in _x_terms(a, c, i, j):
        v: Expr = Var(role_names[role]((aa, cc, b, d)))
        if abs(n) != 1:
            v = _c(Fn.MUL, Lit(float(abs(n))), v)
        if expr is None:
            assert n == 1
            expr = v
        else:
            expr = _c(Fn.ADD if n > 0 else Fn.SUB, expr, v)
    assert expr is not None
    return expr


def _deposit(am: AmClass, dags: dict[str, hrr.HrrDag]) -> list[Stmt]:
    """Per `(a, c, b, d)`: the six `X_ij`, the curl into the buffer
    weighted by `D[c][d]`; then three `AtomicAdd`s per `(a, b)`."""
    la, lc, lb, ld = am
    ca, cc, cb, cd = (vrr.cartesians(x) for x in am)
    names = {role: _local(role) for role in dags}

    def kbuf(k: int, ia: int, ib: int) -> str:
        return f"x{k}_{ia}_{ib}"

    out: list[Stmt] = [
        Note("the density block D[c][d], where the ordered quartet puts it"),
        *(_F(f"dcd{ic}_{id_}", Index("D", (_c(Fn.ADD, Var("oc"), Lit(ic)),
                                           _c(Fn.ADD, Var("od"), Lit(id_)))))
          for ic in range(len(cc)) for id_ in range(len(cd))),
        Note("the thread-private K buffer x_k(a, b), zeroed"),
        *(_F(kbuf(k, ia, ib), Lit(0.0)) for k in range(3)
          for ia in range(len(ca)) for ib in range(len(cb))),
        Note("per element (a, c, b, d): X_ij = d_A,i d_C,j (ac|bd), w_k = "
             "X_ij - X_ji, (i, j, k) cyclic; x_k(a, b) += D[c][d] w_k"),
    ]
    for ia, a in enumerate(ca):
        for ic, c in enumerate(cc):
            for ib, b in enumerate(cb):
                for id_, d in enumerate(cd):
                    tag = f"{ia}_{ic}_{ib}_{id_}"
                    for i in range(3):
                        for j in range(3):
                            if i != j:
                                out.append(_F(f"X{i}{j}_{tag}",
                                              _x(names, a, c, b, d, i, j)))
                    for k, (i, j) in enumerate(_CYCLIC):
                        x = Var(kbuf(k, ia, ib))
                        out.append(Assign(x, _c(Fn.ADD, x, _c(
                            Fn.MUL, Var(f"dcd{ic}_{id_}"), _c(
                                Fn.SUB, Var(f"X{i}{j}_{tag}"),
                                Var(f"X{j}{i}_{tag}"))))))
    out.append(Note(ATOMIC_REASON))
    out += [AtomicAdd(Index(K_OUT, (Lit(k), _c(Fn.ADD, Var("oa"), Lit(ia)),
                                    _c(Fn.ADD, Var("ob"), Lit(ib)))),
                      Var(kbuf(k, ia, ib)))
            for k in range(3) for ia in range(len(ca))
            for ib in range(len(cb))]
    return out


def build_hsok_kernel(cls: AmClass | Spec, *, name: str | None = None
                      ) -> Kernel:
    """The HGP spin-orbit exchange kernel of one K class (module
    docstring). `cls` is `(la, lc, lb, ld)` or a `Target.SOK`,
    `Engine.HGP` `Spec`."""
    am = _class(cls)
    la, lc, lb, ld = am
    sets = _sets(am)
    dags = hrr_dags(am)
    prelude, fundamental = fundamental_prelude(sum(am) + 2)
    vbody = tuple(vrr_body(vrr_dag(am), fundamental))
    vf = _factors(vbody)
    vneed = frozenset(vf | {i2 for n, i2, _ in _DERIVED if n in vf})

    hbody: list[Stmt] = []
    for role, hd in dags.items():
        acc, hcls = ROLES[role][1], hd.cls
        if not hd.boundary <= frozenset(sets[acc]):  # refuse, never misread
            raise ValueError(f"{am} {role}: the HRR boundary is not in {acc}")
        hbody += [Note(f"the {role} HRR, class {hcls}, on {acc}"),
                  *hrr_body(hd, lambda e, f, acc=acc: Var(acc_name(acc, e, f)),
                            name=_local(role))]
    hneed = frozenset(_factors(hbody))
    bra, k = Var("bra"), Var(KET)

    def bra_prim(f: int) -> Expr:
        return Index(AB_SH, (Var(KAB), Lit(f)))

    def ket_prim(f: int) -> Expr:
        return Index("ket_prim", (k, Var(KCD), Lit(f)))

    def ex(col: int) -> Expr:
        return Index(AB_EX, (Var(KAB), Lit(col)))

    accumulate: list[Stmt] = [
        Note("the four contractions: CAB weighted 4 alpha gamma, CA 2 alpha, "
             "CB 2 gamma, C plain -- eq 28 is linear in its boundary, so a "
             "per-primitive weight rides through the HRR exactly")]
    for acc, bnd in sets.items():
        for e, f in bnd:
            v: Expr = Var(vrr_name((e, f, 0)))
            if acc in _WEIGHT:
                v = _c(Fn.MUL, Var("t" + acc), v)
            x = Var(acc_name(acc, e, f))
            accumulate.append(Assign(x, _c(Fn.ADD, x, v)))

    weights: list[Stmt] = []
    for acc, cols in _WEIGHT.items():
        if acc not in sets:
            continue
        w: Expr = _c(Fn.MUL, Lit(2.0), ex(cols[0]))
        for col in cols[1:]:
            w = _c(Fn.MUL, w, _c(Fn.MUL, Lit(2.0), ex(col)))
        weights.append(_F("t" + acc, w))

    per_kcd = (
        Note("the ket primitive pair, from global memory"),
        *(_F(f"Qk{d}", ket_prim(_P + d)) for d in range(3)),
        *(_F(Factor.qc(d).value, ket_prim(_X + d)) for d in range(3)
          if Factor.qc(d).value in vneed),
        _F("q", ket_prim(_ZETA)),
        _F("Uq", ket_prim(_U)),
        *_quartet_scalars(vneed), *prelude, *vbody,
        *accumulate,
    )
    per_kab = (
        Note("the bra primitive pair and its exponents, from shared memory"),
        *(_F(f"Pb{d}", bra_prim(_P + d)) for d in range(3)),
        *(_F(Factor.pa(d).value, bra_prim(_X + d)) for d in range(3)
          if Factor.pa(d).value in vneed),
        _F("p", bra_prim(_ZETA)),
        _F("Ub", bra_prim(_U)),
        *weights,
        For(KCD, Lit(0), Var("k_cd"), Lit(1), per_kcd),
    )
    accs = [(acc, e, f) for acc, bnd in sets.items() for e, f in bnd]
    per_ket = (
        *(_F(Factor.cd(d).value, Index("CD", (k, Lit(d)))) for d in range(3)
          if Factor.cd(d).value in hneed),
        Decl("ob", Scalar.I32, init=Index("ket_ao", (k, Lit(0)))),
        Decl("od", Scalar.I32, init=Index("ket_ao", (k, Lit(1)))),
        Note(f"the {len(accs)} contracted boundary accumulators, "
             f"{len(sets)} sets, zeroed per ket"),
        *(_F(acc_name(acc, e, f), Lit(0.0)) for acc, e, f in accs),
        Note("the K_AB x K_CD primitive nest: bra outer (shared), ket inner "
             "(global) -- ao/hgp_drive's (i, j, k, l) order"),
        For(KAB, Lit(0), Var("k_ab"), Lit(1), per_kab),
        *hbody,
        *_deposit(am, dags),
    )
    per_bra = (
        *(_F(Factor.ab(d).value, Index("AB", (bra, Lit(d)))) for d in range(3)
          if Factor.ab(d).value in hneed),
        Decl("oa", Scalar.I32, init=Index("bra_ao", (bra, Lit(0)))),
        Decl("oc", Scalar.I32, init=Index("bra_ao", (bra, Lit(1)))),
        Note(STAGING),
        For(STAGE, Lit(0), Var("k_ab"), Lit(1), (
            *(Assign(Index(AB_SH, (Var(STAGE), Lit(f))),
                     Index("bra_prim", (bra, Var(STAGE), Lit(f))))
              for f in range(len(REC))),
            *(Assign(Index(AB_EX, (Var(STAGE), Lit(f))),
                     Index("bra_exp", (bra, Var(STAGE), Lit(f))))
              for f in range(N_EX)))),
        Note("one thread per contracted quartet: consecutive threads take "
             "consecutive |bd) ([Fock] §3.2)"),
        For(KET, Call(Fn.THREAD_X), Var("n_ket"), Call(Fn.BLOCK_DIM_X),
            per_ket),
    )
    body = (
        Note(f"spin-orbit exchange matrix by the HGP recurrence, K class "
             f"({la}{lc}|{lb}{ld}): one VRR (Boys order L + 2) into the "
             f"contractions {', '.join(sets)}, the HRRs {', '.join(dags)} "
             "after the nest, then K[k, a, b] += SUM_cd D_cd eps_kij d_A,i "
             "d_C,j (ac|bd) (felizjueves.gradient.kernel_hsok)"),
        Note(ZEROED_K),
        Note(NO_SCREEN),
        Note("launch: grid = n_bra, blockDim = (threads, 1); one block per "
             "bra shell pair (a, c)"),
        Decl("bra", Scalar.I32, init=Call(Fn.BLOCK_X)),
        Decl(AB_SH, Scalar.F64, (Lit(MAX_PRIM_PAIRS), Lit(len(REC))),
             Space.SHARED),
        Decl(AB_EX, Scalar.F64, (Lit(MAX_PRIM_PAIRS), Lit(N_EX)),
             Space.SHARED),
        If(_c(Fn.LT, bra, Var("n_bra")), per_bra),
    )
    return Kernel(name or hsok_name(am), _params(am), body)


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
        f64(K_OUT, Lit(3), nao, nao, intent=Intent.OUT),
    )
    assert tuple(p.name for p in out) == params_of(am)
    return out
