"""The spin-orbit Coulomb matrix on the Head-Gordon-Pople recurrence:
`Target.SOJ` on `Engine.HGP` at order 0 (#822), `soj_`'s matrix on
`kernel_hj`'s nest.

    build_hsoj_kernel((la, lb, lc, ld) | spec, ket=) -> Kernel  one per ordered class
    hsoj_spec(la, lb)               -> Spec    the bra pair's SOJ key on HGP
    hsoj_name(class)                -> "hsoj_{la}{lb}{lc}{ld}"
    vrr_dag(class)                  -> the one VRR the kernel runs
    hrr_classes(class)              -> the four shifted HRR classes, by role
    params_of(class)                -> the parameter names, in order
    launch_shape(n_bra, threads)    -> (n_bra, (threads, 1))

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
(`spec.AM_LENGTH`); the HGP recurrence is unrolled per quartet, so one key
`coulomb/d0/(la,lb)/b1/soj.hgp/literal` has one unit per ket class `(lc,
ld)`, the ket a builder argument (as `Target.ERI_DENSE`'s layout is), not
a key field. `W_k` has no bra-ket symmetry and the gradients break the
bra's within-pair one, so `hj_`'s 8-fold orbits do not carry over: every
ordered class is its own unit (`kernel_ghj`'s one class mode).

THE ROUTE: two centre derivatives. `nabla` acts on electron 1's
coordinate, `d_r m = -d_A m`, `d_r n = -d_B n`, so the two signs cancel and

    W_k(ab|cd) = eps_kij d_A,i d_B,j (ab|cd)

with each derivative by the Cartesian rule, `d/dA_i x_A^a e^{-alpha
x_A^2} = 2 alpha x_A^{a+1} - a_i x_A^{a-1}` (`kernel_ghj`'s):

    d_A,i d_B,j (ab|cd) =   4 alpha beta (a+1_i, b+1_j|cd)
                          - 2 alpha b_j  (a+1_i, b-1_j|cd)
                          - 2 beta  a_i  (a-1_i, b+1_j|cd)
                          +       a_i b_j (a-1_i, b-1_j|cd)

the four shifted classes `(a+-1, b+-1|cd)`. The exponent weights belong to
the PRIMITIVE pair; eq 28 is linear with geometry-only coefficients, so
they ride on the contraction, as `kernel_ghj`'s do. One VRR serves four
contractions, accumulated side by side in the `K_AB x K_CD` nest:

    CAB += 4 alpha beta [e0|f0]^(0)   -> HRR (la+1, lb+1)   role "++"
    CA  += 2 alpha      [e0|f0]^(0)   -> HRR (la+1, lb-1)   role "+-"
    CB  += 2 beta       [e0|f0]^(0)   -> HRR (la-1, lb+1)   role "-+"
    C   +=              [e0|f0]^(0)   -> HRR (la-1, lb-1)   role "--"

a role absent when a lowered `l` would be negative (every term it feeds
carries `a_i = 0` or `b_j = 0`), its set with it. THE VRR (`vrr_dag`) is
the closure, under `hgp.vrr.reduce`, of the union of the sets' boundaries,
on the fundamental two Boys orders up (`L + 2`). Every node keeps
`hgp.vrr.reduce`'s terms.

THE DEPOSIT, per contracted quartet (one thread). Each role's HRR targets
are contracted with the ket's density block first,

    R_role(a', b') = SUM_kl D[c_k][d_l] H_role(a', b' | c_k, d_l)

(`D` read where the ordered quartet puts it; no symmetry assumed), then per
bra element `(a, b)` the six `X_ij = d_A,i d_B,j` (`i != j`) from the four
`R`s, and

    w_k = X_ij - X_ji,   (i, j, k) cyclic,   J[k, oa + a, ob + b] += w_k

by `AtomicAdd`: `3 na nb` per quartet. No mirror: the `(n, m)` element is
written by the ordered quartet whose bra is `(b, a)` (another class, or
the same class's other ordered pair), and a diagonal shell pair writes
every `(a, b)` itself. `J` is ZEROED BY THE CALLER; every quartet only
adds.

NO SCREEN, `kernel_ghj`'s position: `kernel_hj`'s bound `G_ab G_cd
max|D_cd|` bounds an ERI, not a doubly-differentiated one, so every quartet
is computed and the kernel takes no `tau`, `Dsh`, `G_ab` or `G_cd`.

THE NEST AND THE RECORD ARE `kernel_hj`'s (and `kernel_ghj`'s): one block
per bra shell pair, one thread per contracted quartet, `|ab)` and its
exponents `bra_exp[n_bra, k_ab, 2] = (alpha, beta)` staged in shared memory
(every thread copies them; the IR has no barrier), bra primitives outer and
ket inner, the quartet scalars in `eri/hgp_drive.py`'s operation order.

THE PARAMETER BLOCK:

    n_bra n_ket k_ab k_cd n_ao (I32)
    bra_prim[n_bra, k_ab, REC]  bra_exp[n_bra, k_ab, 2]  AB[n_bra, 3]
    bra_ao[n_bra, 2] (I32)
    ket_prim[n_ket, k_cd, REC]  CD[n_ket, 3] (only when ld > 0)
    ket_ao[n_ket, 2] (I32)
    D[n_ao, n_ao]
    J[3, n_ao, n_ao]            (OUT, read and AtomicAdd-ed)

ROUND-OFF, NOT BITWISE, against `gradient.host_so` (shifted-`l` classes of
the MMD host ERI) and against `kernel_soj`; the bounds are in
test/test_kernel_hsoj.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host
references nor the interpreter nor `reference/` (test/test_layering.py,
rule `hsoj_builder`).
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
    "J_OUT",
    "ROLES",
    "ZEROED_J",
    "build_hsoj_kernel",
    "hrr_classes",
    "hrr_dags",
    "hsoj_name",
    "hsoj_spec",
    "launch_shape",
    "params_of",
    "vrr_dag",
]

J_OUT = "J"  # the spin-orbit Coulomb matrix, [3, n_ao, n_ao], AtomicAdd-ed

ATOMIC_REASON = (
    "AtomicAdd: every ket of one bra shell pair adds into the same J "
    "elements (kernel_hj's reason)")

ZEROED_J = (
    "PRECONDITION: J is zeroed by the caller before the first SOJ launch of "
    "a build; this kernel only adds")

# The four HRRs (module docstring): role -> (local prefix, accumulator set,
# shift of (la, lb)).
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

AmPair = tuple[int, int]


# --- the key -----------------------------------------------------------------


def hsoj_spec(la: int, lb: int) -> Spec:
    """The bra pair class `(la, lb)`, `Target.SOJ` on `Engine.HGP`, order 0."""
    return Spec(Operator.COULOMB, 0, (la, lb), Target.SOJ, engine=Engine.HGP)


def _class(cls: AmClass | Spec, ket: AmPair | None = None) -> AmClass:
    """The ordered class `(la, lb, lc, ld)` of a 4-tuple, or of an SOJ HGP
    `Spec` (the bra) and `ket = (lc, ld)`."""
    if isinstance(cls, Spec):
        spec = cls
        if ket is None:
            raise TypeError(f"{spec.key()}: the HGP SOJ unit needs its ket "
                            "class, ket=(lc, ld) (the module docstring)")
    elif isinstance(cls, tuple) and len(cls) == 4 and ket is None:
        spec, ket = hsoj_spec(*cls[:2]), (cls[2], cls[3])
    else:
        raise TypeError("build_hsoj_kernel takes (la, lb, lc, ld), or an SOJ "
                        f"Spec and ket=(lc, ld), not {cls!r}, ket={ket!r}")
    if (spec.target is not Target.SOJ or spec.engine is not Engine.HGP
            or spec.derivative_order != 0):
        raise ValueError(f"{spec.key()}: the HGP SOJ kernel builds Target.SOJ "
                         "on Engine.HGP at order 0 only")
    if spec.levers:
        raise ValueError(f"{spec.key()}: lever {spec.levers[0]!r} is not read "
                         "by the HGP SOJ kernel (one class mode, its own)")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: n_batches must be 1")
    lc, ld = ket
    for v in (lc, ld):
        if type(v) is not int or v < 0:
            raise ValueError(f"ket class {ket!r}: each l is a non-negative int")
    la, lb = spec.am
    return la, lb, lc, ld


def hsoj_name(cls: AmClass | Spec, ket: AmPair | None = None) -> str:
    """`hsoj_{la}{lb}{lc}{ld}`, `_`-separated once any `l` is above 9."""
    am = _class(cls, ket)
    sep = "_" if max(am) > 9 else ""
    return "hsoj_" + sep.join(map(str, am))


def params_of(cls: AmClass | Spec, ket: AmPair | None = None
              ) -> tuple[str, ...]:
    """The parameter names, in order; `CD` only when `ld > 0` (the ket HRR
    reads it)."""
    ld = _class(cls, ket)[3]
    return ("n_bra", "n_ket", "k_ab", "k_cd", "n_ao", "bra_prim", "bra_exp",
            "AB", "bra_ao", "ket_prim", *(("CD",) if ld else ()), "ket_ao",
            "D", J_OUT)


# --- the recurrences ---------------------------------------------------------


def hrr_classes(cls: AmClass | Spec, ket: AmPair | None = None
                ) -> dict[str, AmClass]:
    """Role -> the HRR class it runs (`ROLES`), a role absent when a
    lowered `l` would be negative."""
    la, lb, lc, ld = _class(cls, ket)
    out = {}
    for role, (_, _, (da, db)) in ROLES.items():
        if la + da >= 0 and lb + db >= 0:
            out[role] = (la + da, lb + db, lc, ld)
    return out


def _x_terms(a: Cart, b: Cart, i: int, j: int
             ) -> tuple[tuple[str, Cart, Cart, int], ...]:
    """`d_A,i d_B,j (ab|..)` as `(role, a', b', c)` terms, `c` the integer
    factor and its sign (module docstring)."""
    ai, bj = a[i], b[j]
    out = [("++", _shift(a, i, 1), _shift(b, j, 1), 1)]
    if bj:
        out.append(("+-", _shift(a, i, 1), _shift(b, j, -1), -bj))
    if ai:
        out.append(("-+", _shift(a, i, -1), _shift(b, j, 1), -ai))
    if ai and bj:
        out.append(("--", _shift(a, i, -1), _shift(b, j, -1), ai * bj))
    return tuple(out)


def _needed(am: AmClass) -> dict[str, frozenset[tuple[Cart, Cart]]]:
    """Role -> the bra pairs `(a', b')` the curl reads: `i != j` only, so
    never the same-axis raise of both (`(a+1_i, b+1_i)` for every `i`)."""
    la, lb = am[0], am[1]
    out: dict[str, set[tuple[Cart, Cart]]] = {}
    for a in vrr.cartesians(la):
        for b in vrr.cartesians(lb):
            for i in range(3):
                for j in range(3):
                    if i != j:
                        for role, aa, bb, _ in _x_terms(a, b, i, j):
                            out.setdefault(role, set()).add((aa, bb))
    return {r: frozenset(v) for r, v in out.items()}


def hrr_dags(cls: AmClass | Spec, ket: AmPair | None = None
             ) -> dict[str, hrr.HrrDag]:
    """Role -> its HRR: `hrr.build` of the role's class cut to the targets
    the curl reads (`hrr.sub_dag`), so no target is computed unread."""
    am = _class(cls, ket)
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


def vrr_dag(cls: AmClass | Spec, ket: AmPair | None = None) -> vrr.VrrDag:
    """The one VRR (module docstring): the closure of every accumulator
    set's boundary under `hgp.vrr.reduce`, in `hgp.vrr.order_key` order."""
    am = _class(cls, ket)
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


def _cart(v: Cart) -> str:
    return "_".join(map(str, v))


def _r_name(role: str, a: Cart, b: Cart) -> str:
    """The density-contracted HRR target `R_role(a, b)`."""
    return f"R{ROLES[role][0][1:]}_{_cart(a)}__{_cart(b)}"


def _shift(v: Cart, k: int, by: int) -> Cart:
    return tuple(c + by * (i == k) for i, c in enumerate(v))  # type: ignore[return-value]


# --- the kernel --------------------------------------------------------------


def _contract(am: AmClass, dags: dict[str, hrr.HrrDag]) -> list[Stmt]:
    """`R_role(a', b') = SUM_kl D[c_k][d_l] H_role(a', b'|c_k, d_l)`."""
    _, _, lc, ld = am
    cc, dd = vrr.cartesians(lc), vrr.cartesians(ld)
    out: list[Stmt] = [
        Note("the ket's density block, where the ordered quartet puts it"),
        *(_F(f"dcd{k}_{l}", Index("D", (_c(Fn.ADD, Var("oc"), Lit(k)),
                                        _c(Fn.ADD, Var("od"), Lit(l)))))
          for k in range(len(cc)) for l in range(len(dd))),  # noqa: E741
        Note("each HRR's targets contracted with it: R(a', b') = SUM_cd "
             "D_cd H(a', b'|c, d)"),
    ]
    for role, hd in dags.items():
        name = _local(role)
        pairs = dict.fromkeys((t[0], t[1]) for t in hd.targets)
        for a, b in pairs:
            acc: Expr | None = None
            for k, c in enumerate(cc):
                for l, d in enumerate(dd):  # noqa: E741
                    t = _c(Fn.MUL, Var(f"dcd{k}_{l}"),
                           Var(name((a, b, c, d))))
                    acc = t if acc is None else _c(Fn.ADD, acc, t)
            assert acc is not None
            out.append(_F(_r_name(role, a, b), acc))
    return out


def _x(a: Cart, b: Cart, i: int, j: int) -> Expr:
    """`d_A,i d_B,j (ab|D)` from the contracted roles (module docstring)."""
    expr: Expr | None = None
    for role, aa, bb, n in _x_terms(a, b, i, j):
        v: Expr = Var(_r_name(role, aa, bb))
        if abs(n) != 1:
            v = _c(Fn.MUL, Lit(float(abs(n))), v)
        if expr is None:
            assert n == 1
            expr = v
        else:
            expr = _c(Fn.ADD if n > 0 else Fn.SUB, expr, v)
    assert expr is not None
    return expr


def _deposit(am: AmClass) -> list[Stmt]:
    """Per bra element: the six `X_ij`, the curl, three `AtomicAdd`s."""
    la, lb, _, _ = am
    out: list[Stmt] = [
        Note("per bra element (a, b): X_ij = d_A,i d_B,j (ab|D), w_k = X_ij "
             "- X_ji, (i, j, k) cyclic; J[k, oa + a, ob + b] += w_k"),
        Note(ATOMIC_REASON),
    ]
    for ia, a in enumerate(vrr.cartesians(la)):
        for ib, b in enumerate(vrr.cartesians(lb)):
            tag = f"{ia}_{ib}"
            for i in range(3):
                for j in range(3):
                    if i != j:
                        out.append(_F(f"X{i}{j}_{tag}", _x(a, b, i, j)))
            row = _c(Fn.ADD, Var("oa"), Lit(ia))
            col = _c(Fn.ADD, Var("ob"), Lit(ib))
            for k, (i, j) in enumerate(_CYCLIC):
                out.append(AtomicAdd(
                    Index(J_OUT, (Lit(k), row, col)),
                    _c(Fn.SUB, Var(f"X{i}{j}_{tag}"), Var(f"X{j}{i}_{tag}"))))
    return out


def build_hsoj_kernel(cls: AmClass | Spec, ket: AmPair | None = None, *,
                      name: str | None = None) -> Kernel:
    """The HGP spin-orbit Coulomb kernel of one ordered class (module
    docstring). `cls` is `(la, lb, lc, ld)`, or a `Target.SOJ`,
    `Engine.HGP` `Spec` (the bra pair) with `ket = (lc, ld)`."""
    am = _class(cls, ket)
    la, lb, lc, ld = am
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
        Note("the four contractions: CAB weighted 4 alpha beta, CA 2 alpha, "
             "CB 2 beta, C plain -- eq 28 is linear in its boundary, so a "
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
        Decl("oc", Scalar.I32, init=Index("ket_ao", (k, Lit(0)))),
        Decl("od", Scalar.I32, init=Index("ket_ao", (k, Lit(1)))),
        Note(f"the {len(accs)} contracted boundary accumulators, "
             f"{len(sets)} sets, zeroed per ket"),
        *(_F(acc_name(acc, e, f), Lit(0.0)) for acc, e, f in accs),
        Note("the K_AB x K_CD primitive nest: bra outer (shared), ket inner "
             "(global) -- ao/hgp_drive's (i, j, k, l) order"),
        For(KAB, Lit(0), Var("k_ab"), Lit(1), per_kab),
        *hbody,
        *_contract(am, dags),
        *_deposit(am),
    )
    per_bra = (
        *(_F(Factor.ab(d).value, Index("AB", (bra, Lit(d)))) for d in range(3)
          if Factor.ab(d).value in hneed),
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
        Note(f"spin-orbit Coulomb matrix by the HGP recurrence, class "
             f"({la}{lb}|{lc}{ld}): one VRR (Boys order L + 2) into the "
             f"contractions {', '.join(sets)}, the HRRs {', '.join(dags)} "
             "after the nest, then J[k, m, n] += SUM_cd D_cd eps_kij d_A,i "
             "d_B,j (mn|cd) (felizjueves.gradient.kernel_hsoj)"),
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
    return Kernel(name or hsoj_name(am), _params(am), body)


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
