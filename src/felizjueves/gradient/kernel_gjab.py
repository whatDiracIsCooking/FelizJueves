"""The Coulomb-energy gradient kernel: `Target.JAB` at `derivative_order =
1`, the J chain's bra back-transform differentiated.

    build_gjab_kernel(spec | (la, lb), lowstack=) -> Kernel   one per class
    gjab_lowstack(spec | (la, lb))     -> bool     the default form's rule
    gjab_name(spec | (la, lb))         -> str      gjab_{la}{lb}
    gjab_spec(la, lb)                  -> Spec     the class's d1 key
    gjab_pq_spec(la, lb, lc, ld)       -> Spec     the [p|q] class it reads
    launch_shape(n_rec, threads)       -> (grid, block)

THE CHAIN. `E_J = 1/2 SUM D_ab D_cd (ab|cd)`, and its ket derivative equals
its bra derivative (the package docstring), so

    dE_J / dR_{A,k} = SUM_ab D_ab SUM_t (dA_k E^{ab})_t J_t

with `J_t = SUM_q [t|q] D_q` the J chain's `J_p` of the bra record -- one
Hermite order HIGHER than `J`'s own, `|t| <= la + lb + 1`, because
`dA E^{ab}` reaches `E^{a+1,b}`. That `J_p` is the ordinary d0 `[p|q]`
kernel of the quartet class with the bra raised by one,
`gjab_pq_spec(la, lb, lc, ld) = Spec(COULOMB, 0, (la + 1, lb, lc, ld),
Target.J)` (so `split` reads `(la + lb + 1, lc + ld)`), over the same bra
records and the J chain's kets (`DQ`, unchanged). Nothing in the `[p|q]`
kernel or its plan is new; a gradient build launches it one class up.

Per bra record (one thread), with the weights of `kernel_g1e.weights`
at `M = D` and the per-axis tables at `(la + 1, lb + 1)`:

    HA_k,t = SUM_r w_r (dA_k E)^{ab}_t,  HB_k,t likewise   |t| <= L + 1
    gA_k   = SUM_t HA_k,t Jp[row, t]                        gB_k likewise
    G[atom_a, k] += s gA_k,   G[atom_b, k] += s gB_k

(`kernel_g1e.hermite_densities`, shared; `s` the host's record scalar).
The result is the whole `dE_J` -- no half, no factor 2: the half of
`E_J` and the bra-plus-ket two cancel.

THE PARAMETER BLOCK, `kernel_jab`'s (the J chain's interleaved spelling)
plus the derivative's and the gradient's:

    params  n_rec n_ao n_atom n_rows (I32)
            zeta_ab[n_rec]  XPA[n_rec, 3]  XPB[n_rec, 3]  s  ea_bra  eb_ket
            off_a  off_b  row  atom_a  atom_b  [n_rec]  (I32)
            Jp[n_rows, n_p1]      J_p at order L + 1 (gjab_pq_spec's buffer)
            M[n_ao, n_ao]         the density D
            G[n_atom, 3]          (OUT, read and AtomicAdd-ed)

with `n_p1 = len(hermite_targets(la + lb + 1))`. `G` is ZEROED BY THE
CALLER; every record only adds.

THE LOW-STACK FORM (#619; `lowstack=True`, `kernel_g1e`'s low-stack gv
shape; the name, parameters, launch and `G` contract the same). The
unrolled form holds the six derivative densities `HA_k`, `HB_k` over
`hermite_targets(L + 1)` and the pooled derivative factors as straight-line
locals, ~210 KB of text at (dd). The low-stack form holds none of them: per
record the same head and per-axis tables one index up, then per block row
`(a, b)`, its weight `wt` read from `M`,

    gA_k += wt (2 alpha SUM_t E^{a+1_k,b}_t Jp[row, t]
                - a_k SUM_t E^{a-1_k,b}_t Jp[row, t]),   gB likewise

each SUM a rolled loop over the tables (`e_fragment.rolled_e_sum`) reading
the record's `Jp` row where it lies; there is no `R`, the `J_p` row is
already in global memory. THE DEFAULT FROM `la + lb = 5`
(`LOWSTACK_MIN_LSUM`, read by `gjab_lowstack`), the floor the rule
declared in data/measured/gjab.json reads from its rows
(`devtools/measure.sh gjab-compile`, a compiler and no card). Below the
floor the text is byte-identical to the form before #619.

ROUND-OFF, NOT BITWISE, against `gradient.host.coulomb_gradient`, which
sums row by row; the stated bound is in test/test_kernel_gjab.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor `gradient.host`
nor the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_eri3 import ToSpherical
from felizjueves.gradient.kernel_g1e import (
    ATOMIC_REASON,
    REC,
    ZEROED_G,
    Locals,
    axis_reader,
    derivative_reader,
    hermite_densities,
    launch_shape,
    lowstack_derivative,
    lowstack_differ,
    lowstack_rows,
    lowstack_weight,
    record_head,
    scatter_gradient,
    weights,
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
from felizjueves.plan.targets import hermite_targets
from felizjueves.spec import Operator, Spec, Target

__all__ = [
    "LOWSTACK_MIN_LSUM",
    "PQ_MAX_DENS",
    "PQ_REFUSED",
    "PQ_SPLIT",
    "build_gjab_kernel",
    "gjab_lowstack",
    "gjab_name",
    "gjab_pq_spec",
    "gjab_spec",
    "launch_shape",
    "n_p1",
]

# The la + lb floor of the low-stack default (#619): the smallest la + lb
# with an inadmissible unrolled class in data/measured/gjab.json
# (`devtools/measure.sh gjab-compile`, the rule declared before any row):
# (df) / (fd) at 18,976 / 21,240 B of sm_86 stack and (ff) at 46,680 B,
# over the 14,000 B budget; every class through la + lb = 4 fits on both
# arches (worst (dd), 8,648 B on sm_86).
LOWSTACK_MIN_LSUM: int | None = 5

# The Hermite [p|q] classes (lp, lq) the chain reads at g that the J
# chain's one-batch [p|q] kernel cannot serve (#795): the classes
# data/measured/gjab_g.json's rows refuse on either arch under its declared
# rule (over the 300 s compile budget, over FreeBreakfast's 41,120 B stack
# bar, or a J_p accumulator over 48 KiB of shared memory at 32 lanes).
# Every quartet class reading one is not claimed (gradient.md).
# (7, 8) and (8, 8) are over the stack bar on sm_86 (45,480 / 58,520 B);
# every lp = 9 is over 48 KiB of shared memory (220 slots, 56,320 B), and
# (9, 8) is also over the compile budget on both arches.
PQ_REFUSED: tuple[tuple[int, int], ...] = (
    (7, 8), (8, 8), (9, 0), (9, 1), (9, 2), (9, 3), (9, 4), (9, 5),
    (9, 6), (9, 7), (9, 8),
)

# PAST THE ONE-BATCH REACH (#796): each class of PQ_REFUSED that a split
# [p|q] serves, (lp, lq) -> (n_batches, n_chunks) of
# `mmd.kernel.build_pq_split`: data/measured/j_g.json's rows under its
# declared split rule (the first admissible of its candidates on both
# arches; measure/measure_j_g.py). A quartet class whose [p|q] is here is
# claimed by the split form.
# One batch in two chunks serves every class but (9, 8), which needs four:
# a chunk's unread targets are dropped by the compiler, so the stack falls
# with the chunk (worst (8, 8), 39,832 B on sm_86).
PQ_SPLIT: dict[tuple[int, int], tuple[int, int]] = {
    (7, 8): (1, 2), (8, 8): (1, 2), (9, 0): (1, 2), (9, 1): (1, 2),
    (9, 2): (1, 2), (9, 3): (1, 2), (9, 4): (1, 2), (9, 5): (1, 2),
    (9, 6): (1, 2), (9, 7): (1, 2), (9, 8): (1, 4),
}

# SEVERAL DENSITIES a [p|q] launch (#796): the largest `max_dens` of the
# store's ladder admissible at each measured class, its PQ_SPLIT form (or
# one batch); not emitted by any ladder.
PQ_MAX_DENS: dict[tuple[int, int], int] = {(5, 4): 64, (9, 4): 16,
                                           (9, 8): 16}

LOWSTACK_NOTE = (
    "LOW-STACK (#619): no Hermite density is formed; per block row, its "
    "weight read from M, the six derivative terms as rolled sums over the "
    "per-axis tables one index up against the record's Jp row in global "
    "memory (2 alpha SUM E^{a+1_k,b} Jp - a_k SUM E^{a-1_k,b} Jp)")


def gjab_spec(la: int, lb: int) -> Spec:
    """The bra pair class `(la, lb)` at derivative order 1, `Target.JAB`."""
    return Spec(Operator.COULOMB, 1, (la, lb), Target.JAB)


def gjab_pq_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The d0 `[p|q]` class whose `J_p` the gradient of bra class
    `(la, lb)` against ket class `(lc, ld)` reads: the bra raised by one."""
    return Spec(Operator.COULOMB, 0, (la + 1, lb, lc, ld), Target.J)


def n_p1(la: int, lb: int) -> int:
    """The second extent of `Jp`: the Hermite functions of order `L + 1`."""
    return len(hermite_targets(la + lb + 1))


def _class(cls: Spec | tuple[int, int]) -> tuple[int, int]:
    spec = cls if isinstance(cls, Spec) else gjab_spec(*cls)
    if spec.target is not Target.JAB or spec.derivative_order != 1:
        raise ValueError(f"{spec.key()} is not a d1 Target.JAB key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the gradient kernels take no levers")
    la, lb = spec.am
    return la, lb


def gjab_name(cls: Spec | tuple[int, int], *, spherical: bool = False,
              max_dens: int = 1) -> str:
    """The name `build_gjab_kernel(cls, spherical=, max_dens=)` gives its
    kernel, unbuilt: `gjab_{la}{lb}`; `ssgjab_{la}{lb}` with THE SPHERICAL
    INPUT, `_d{max_dens}` after it for SEVERAL DENSITIES."""
    la, lb = _class(cls)
    stem = f"{'ss' if spherical else ''}gjab_{la}{lb}"
    return stem if max_dens == 1 else f"{stem}_d{max_dens}"


def gjab_lowstack(cls: Spec | tuple[int, int]) -> bool:
    """THE SELECTION RULE (#619): True when `LOWSTACK_MIN_LSUM` is set and
    `la + lb >= LOWSTACK_MIN_LSUM`; there `build_gjab_kernel` emits the
    low-stack form by default. While the floor is None (no measured rows)
    every class defaults to the unrolled form."""
    la, lb = _class(cls)
    return LOWSTACK_MIN_LSUM is not None and la + lb >= LOWSTACK_MIN_LSUM


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _unrolled_values(la: int, lb: int) -> list[Stmt]:
    E = axis_reader(la + 1, lb + 1)
    pool = Locals()
    dA = derivative_reader(E, pool, "A")
    dB = derivative_reader(E, pool, "B")
    dens, names = hermite_densities(la, lb, E, dA, dB, with_h0=False)
    values: list[Stmt] = [
        Note("gA_k = SUM_t HA_k,t J_t (and B), J_t = Jp[row, t] at Hermite "
             f"order {la + lb + 1}: the bra derivative of E_J"),
    ]
    for side in "AB":
        for k in range(3):
            terms = [_c(Fn.MUL, Var(names[f"{side}{k}", n]),
                        Index("Jp", (Var("jr"), Lit(n))))
                     for n in range(n_p1(la, lb))
                     if (f"{side}{k}", n) in names]
            v: Expr = terms[0]
            for t in terms[1:]:
                v = _c(Fn.ADD, v, t)
            values.append(Decl(f"g{side}{k}", Scalar.F64, init=v))
    return [*weights(la, lb), *pool.decls, *dens, *values]


def _lowstack_values(la: int, lb: int) -> list[Stmt]:
    """THE LOW-STACK FORM (module docstring): the same sums as
    `_unrolled_values`, regrouped per block row."""
    def jp_read(h: Expr) -> Expr:
        return Index("Jp", (Var("jr"), h))

    def elem(a: tuple[Expr, Expr, Expr], b: tuple[Expr, Expr, Expr]
             ) -> tuple[Stmt, ...]:
        return (*lowstack_weight(la, lb),
                *lowstack_derivative(la, lb, a, b, jp_read, "wt", Fn.ADD))

    return [
        Note(LOWSTACK_NOTE),
        *lowstack_differ(la, lb),
        *(Decl(f"g{s}{k}", Scalar.F64, init=Lit(0.0))
          for s in "AB" for k in range(3)),
        Note("per block row (a, b), weight wt from M: gA_k += wt SUM_t "
             "(dA_k E^{ab})_t Jp[row, t] (the Cartesian rule, 2 alpha "
             "E^{a+1_k,b} - a_k E^{a-1_k,b}), gB likewise, each rolled over "
             "the per-axis tables (e_fragment.rolled_e_sum); Hermite order "
             f"{la + lb + 1}"),
        lowstack_rows(la, lb, elem),
    ]


def build_gjab_kernel(cls: Spec | tuple[int, int], *,
                      name: str | None = None,
                      lowstack: bool | None = None,
                      spherical: bool = False,
                      max_dens: int = 1) -> Kernel:
    """The Coulomb-energy gradient kernel of one bra pair class.

    `cls` is a d1 `Target.JAB` `Spec` or `(la, lb)`. See the module
    docstring. `lowstack` picks the form: `None` (the default) is
    `gjab_lowstack(cls)`, `True` / `False` force either at any class. Both
    forms have the same name, parameters, launch and `G` contract.

    `spherical=True` is THE SPHERICAL INPUT and `max_dens > 1` SEVERAL
    DENSITIES (module docstring, #795): the low-stack form only, so
    `lowstack=False` is refused with either, and `max_dens > 1` needs
    `spherical`.
    """
    la, lb = _class(cls)
    if type(max_dens) is not int or max_dens < 1:
        raise ValueError(f"max_dens is an int of at least 1, not {max_dens!r}")
    if max_dens > 1 and not spherical:
        raise ValueError("SEVERAL DENSITIES (max_dens > 1) is a form of the "
                         "spherical input: pass spherical=True")
    if spherical and lowstack is False:
        raise ValueError("the spherical input has the low-stack form only")
    if lowstack is None:
        lowstack = spherical or gjab_lowstack(cls)
    many = max_dens > 1
    kname = name or gjab_name((la, lb), spherical=spherical,
                              max_dens=max_dens)
    head = record_head(la + 1, lb + 1, interleaved=True)
    head.append(Decl("jr", Scalar.I32, init=Index("row", (Var(REC),))))
    tabs = ToSpherical(kname)
    if spherical:
        values = _sph_values(la, lb, max_dens, tabs)
        scatter = _sph_scatter(max_dens)
    else:
        values = (_lowstack_values if lowstack else _unrolled_values)(la, lb)
        scatter = scatter_gradient()
    per_rec = (*head, *values, *scatter)
    body: tuple[Stmt, ...] = (
        Note(f"gradient of E_J, bra class (la, lb) = ({la}, {lb}): "
             "G[A, k] += SUM_ab D_ab SUM_t (dA_k E^ab)_t J_t "
             "(felizjueves.gradient)"),
        Note(ZEROED_G),
        Note("launch: one thread per bra primitive-pair record"),
        Decl(REC, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, Var(REC), Var("n_rec")), per_rec),
    )
    nr, nao, nat, nrows = (Var("n_rec"), Var("n_ao"), Var("n_atom"),
                           Var("n_rows"))
    nd = (Var("n_dens"),) if many else ()

    def f64(nm: str, shape: tuple[Expr, ...]) -> Param:
        return Param(nm, Scalar.F64, array=True, shape=shape)

    def i32(nm: str) -> Param:
        return Param(nm, Scalar.I32, array=True, shape=(nr,))

    params = (
        Param("n_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        Param("n_atom", Scalar.I32),
        *((Param("n_dens", Scalar.I32),) if many else ()),
        Param("n_rows", Scalar.I32),
        f64("zeta_ab", (nr,)),
        f64("XPA", (nr, Lit(3))),
        f64("XPB", (nr, Lit(3))),
        f64("s", (nr,)),
        f64("ea_bra", (nr,)),
        f64("eb_ket", (nr,)),
        i32("off_a"),
        i32("off_b"),
        i32("row"),
        i32("atom_a"),
        i32("atom_b"),
        f64("Jp", (*nd, nrows, Lit(n_p1(la, lb)))),
        f64("M", (*nd, nao, nao)),
        Param("G", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(*nd, nat, Lit(3))),
    )
    return Kernel(kname, params, body, tabs.consts())


# ---------------------------------------------------------------------------
# THE SPHERICAL INPUT and SEVERAL DENSITIES (#795)
# ---------------------------------------------------------------------------

SPHERICAL_NOTE = (
    "SPHERICAL INPUT (#795): M in real solid harmonics at spherical oa, ob "
    "(kernel_eri3.aux_harmonics' convention, FreeBreakfast's "
    "spherical_transform_matrix); per Cartesian block row (a, b) the weight "
    "wt = SUM c^la[mu][a] c^lb[nu][b] (Ms[oa + mu, ob + nu] + fd Ms[ob + nu, "
    "oa + mu]), rolled over the CSR tables {kernel}_sc{l}_*, fd 0 on a "
    "diagonal shell pair (la == lb), else 1")

MANY_NOTE = (
    "SEVERAL DENSITIES (#795): n_dens densities a launch, 1 <= n_dens <= "
    "max_dens; per density d its weight wt{d} from M[d] and its Jp[d] row, "
    "and six accumulators g{side}{k}_{d}; each rolled sum reads the E "
    "tables once for every density. A density d >= n_dens reads density "
    "0's M and Jp (dd{d}), its weight is zeroed (on{d}) and its G slab is "
    "not touched")


def _term(c: Expr | None, x: Expr) -> Expr:
    """`c x`, or `x` itself where the transform is the identity."""
    return x if c is None else _c(Fn.MUL, c, x)


def _sums(la_t: int, lb_t: int, a: tuple[Expr, Expr, Expr],
          b: tuple[Expr, Expr, Expr], reads: list, dsts: list[str],
          tag: str) -> tuple[Stmt, ...]:
    """`dst_d = SUM_t E^{ab}_t X_d[t]` for every density at once: the
    loops of `e_fragment.rolled_e_sum` (its order, its partial sums
    `E_x (E_y (E_z X))`), each table entry read once for all of them, so
    one density's sum is that function's, bit for bit."""
    L = la_t + lb_t
    t = (Var(f"{tag}_tx"), Var(f"{tag}_ty"), Var(f"{tag}_tz"))
    base = [f"{tag}_b{x}" for x in "xyz"]
    n = len(dsts)
    sy = [f"{tag}_sy{d}" if n > 1 else f"{tag}_sy" for d in range(n)]
    sz = [f"{tag}_sz{d}" if n > 1 else f"{tag}_sz" for d in range(n)]

    def e(d: int) -> Index:
        return Index(ef.AXIS_ARRAYS[d], (_c(Fn.ADD, Var(base[d]), t[d]),))

    def acc(name: str, value: Expr) -> Assign:
        return Assign(Var(name), _c(Fn.ADD, Var(name), value))

    def top(d: int) -> Expr:
        return _c(Fn.ADD, _c(Fn.ADD, a[d], b[d]), Lit(1))

    h = ef.hermite_index(t)
    z_loop = For(t[2].name, Lit(0), top(2), Lit(1), tuple(
        acc(sz[i], _c(Fn.MUL, e(2), reads[i](h))) for i in range(n)))
    y_loop = For(t[1].name, Lit(0), top(1), Lit(1), (
        *(Decl(sz[i], Scalar.F64, init=Lit(0.0)) for i in range(n)),
        z_loop,
        *(acc(sy[i], _c(Fn.MUL, e(1), Var(sz[i]))) for i in range(n)),
    ))
    x_loop = For(t[0].name, Lit(0), top(0), Lit(1), (
        *(Decl(sy[i], Scalar.F64, init=Lit(0.0)) for i in range(n)),
        y_loop,
        *(acc(dsts[i], _c(Fn.MUL, e(0), Var(sy[i]))) for i in range(n)),
    ))
    return (
        *(Decl(base[d], Scalar.I32,
               init=ef.axis_table_index(a[d], b[d], 0, lb_t, L))
          for d in range(3)),
        *(Decl(x, Scalar.F64, init=Lit(0.0)) for x in dsts),
        x_loop,
    )


def _sph_values(la: int, lb: int, max_dens: int,
                tabs: ToSpherical) -> list[Stmt]:
    """THE SPHERICAL INPUT (module docstring), `max_dens` densities: the
    low-stack form's block-row nest, each row's weight carried from the
    spherical `M`, its six derivative sums taken for every density in one
    pass over the tables."""
    many = max_dens > 1
    dens = range(max_dens)

    def which(d: int) -> Expr:
        return Lit(0) if d == 0 else Var(f"dd{d}")

    def m_at(d: int, i: Expr, j: Expr) -> Index:
        return Index("M", (which(d), i, j) if many else (i, j))

    def jp(d: int):
        def read(h: Expr) -> Expr:
            return Index("Jp", (which(d), Var("jr"), h) if many
                         else (Var("jr"), h))
        return read

    def msym(d: int, mu: Expr, nu: Expr) -> Expr:
        a = _c(Fn.ADD, Var("oa"), mu)
        b = _c(Fn.ADD, Var("ob"), nu)
        mirror: Expr = m_at(d, b, a)
        if la == lb:
            mirror = _c(Fn.MUL, Var("fd"), mirror)
        return _c(Fn.ADD, m_at(d, a, b), mirror)

    def elem(a: tuple[Expr, Expr, Expr], b: tuple[Expr, Expr, Expr]
             ) -> tuple[Stmt, ...]:
        rb = Var("rb")

        def over_b(mu: Expr, ca: Expr | None) -> tuple[Stmt, ...]:
            return (
                *(Decl(f"wb{d}", Scalar.F64, init=Lit(0.0)) for d in dens),
                *tabs.over_terms(lb, rb, "sb", lambda nu, cb: tuple(
                    Assign(Var(f"wb{d}"), _c(Fn.ADD, Var(f"wb{d}"),
                                             _term(cb, msym(d, mu, nu))))
                    for d in dens)),
                *(Assign(Var(f"wt{d}"), _c(Fn.ADD, Var(f"wt{d}"),
                                           _term(ca, Var(f"wb{d}"))))
                  for d in dens),
            )

        out: list[Stmt] = [
            Decl("rb", Scalar.I32, init=ef.cartesian_index("b")),
            *(Decl(f"wt{d}", Scalar.F64, init=Lit(0.0)) for d in dens),
            *tabs.over_terms(la, Var("ra"), "sa", over_b),
            *(Assign(Var(f"wt{d}"), _c(Fn.MUL, Var(f"on{d}"),
                                       Var(f"wt{d}")))
              for d in dens if d > 0),
        ]
        for side, ab, two in (("A", a, "ea2"), ("B", b, "eb2")):
            for k in range(3):
                def moved(by: int, ab=ab, k=k) -> tuple[Expr, ...]:
                    step = _c(Fn.ADD if by > 0 else Fn.SUB, ab[k], Lit(1))
                    return tuple(step if x == k else ab[x] for x in range(3))
                up, lo = moved(1), moved(-1)
                ra_, rb_ = (up, b) if side == "A" else (a, up)
                la_, lb_ = (lo, b) if side == "A" else (a, lo)
                hi = [f"h{side}{k}_{d}" for d in dens]
                mm = [f"m{side}{k}_{d}" for d in dens]
                dn = [f"l{side}{k}_{d}" for d in dens]
                reads = [jp(d) for d in dens]
                out += [
                    *_sums(la + 1, lb + 1, ra_, rb_, reads, hi,
                           f"p{side}{k}"),
                    *(Decl(x, Scalar.F64, init=Lit(0.0)) for x in dn),
                    If(_c(Fn.LT, Lit(0), ab[k]), (
                        *_sums(la + 1, lb + 1, la_, lb_, reads, mm,
                               f"q{side}{k}"),
                        *(Assign(Var(dn[d]), _c(Fn.MUL, ab[k], Var(mm[d])))
                          for d in dens),
                    )),
                    *(Assign(Var(f"g{side}{k}_{d}"), _c(
                        Fn.ADD, Var(f"g{side}{k}_{d}"), _c(
                            Fn.MUL, Var(f"wt{d}"), _c(
                                Fn.SUB, _c(Fn.MUL, Var(two), Var(hi[d])),
                                Var(dn[d])))))
                      for d in dens),
                ]
        return tuple(out)

    head: list[Stmt] = [Note(SPHERICAL_NOTE), *lowstack_differ(la, lb)]
    if la == lb:
        head += [Decl("fd", Scalar.F64, init=Lit(0.0)),
                 If(Var("differ"), (Assign(Var("fd"), Lit(1.0)),))]
    if many:
        head.append(Note(MANY_NOTE))
        for d in dens:
            if d == 0:
                continue
            live = _c(Fn.LT, Lit(d), Var("n_dens"))
            head += [
                Decl(f"dd{d}", Scalar.I32, init=Lit(0)),
                Decl(f"on{d}", Scalar.F64, init=Lit(0.0)),
                If(live, (Assign(Var(f"dd{d}"), Lit(d)),
                          Assign(Var(f"on{d}"), Lit(1.0)))),
            ]
    return [
        *head,
        *(Decl(f"g{s}{k}_{d}", Scalar.F64, init=Lit(0.0))
          for d in dens for s in "AB" for k in range(3)),
        Note("per block row (a, b), its weight carried from the spherical M: "
             "gA_k += wt SUM_t (dA_k E^{ab})_t Jp[row, t], gB likewise "
             f"(the Cartesian rule, rolled), Hermite order {la + lb + 1}"),
        lowstack_rows(la, lb, elem),
    ]


def _sph_scatter(max_dens: int) -> list[Stmt]:
    """`G[d, atom, k] += sk g{side}{k}_{d}`, density `d >= 1` only while
    `d < n_dens`."""
    many = max_dens > 1
    out: list[Stmt] = [Note(ATOMIC_REASON)]
    for d in range(max_dens):
        adds: list[Stmt] = []
        for side, atom in (("A", "aa"), ("B", "ab")):
            for k in range(3):
                at = (Lit(d), Var(atom), Lit(k)) if many else (Var(atom),
                                                              Lit(k))
                adds.append(AtomicAdd(Index("G", at), _c(
                    Fn.MUL, Var("sk"), Var(f"g{side}{k}_{d}"))))
        out += (adds if d == 0 else
                [If(_c(Fn.LT, Lit(d), Var("n_dens")), tuple(adds))])
    return out
