"""The Gamma-gather (#798, #795 part 3): the nuclear gradient of one
scatter pass contracted with a weight, the adjoint of `sxeri_`.

    build_gather_kernel(spec | (la, lb, lc, ld)) -> Kernel   one per class
    gather_name(am)                              -> `gsxeri_{la}{lb}{lc}{ld}`
    gather_spec(la, lb, lc, ld)                  -> Spec     the d1 key
    gather_pq_spec(la, lb, lc, ld)               -> Spec     the d0 plan
    launch_shape(n_task, lanes)                  -> (grid, (1, lanes))
    PARAMS                                       the parameter names

THE FUNCTIONAL (`gradient.host_gather`, its witness). One pass of
`kernel_eri.build_scatter_kernel` adds `scale` times its term's integral
into every element of a row range of the packed spherical lower triangle.
With `Gam` a slab of that shape, FreeBreakfast's back-transformed 4-index
weight of a conventional (non-DF) gradient (MP2, NEVPT2, CC, a CASSCF 2-RDM
in `seri_`'s layout), this kernel adds

    G[A, k] += scale SUM_{tasks} SUM_{owned f} Gam[place(f)] d(f)/dR_{A,k}

over the SAME TASKS AND ROLES the pass's `sxeri_` launch runs
(`packed.scatter_classes`, `task_role`), reading `Gam` at exactly the
addresses `sxeri_` writes, under exactly its ownership guard (`m >= n`,
`l >= s`, `diag => pidx(m, n) >= pidx(l, s)`, the launch's row range): so
the passes of a slab and their gathers are one another's adjoints, element
by element, and the whole gradient of `SUM Gam . slab` is the sum of the
passes' gathers. No derivative integral is written anywhere: each is
contracted with its weight where it is formed.

THE THREAD MAPPING: ONE WARP PER TASK (`kernel_gk`'s: `task = THREAD_X +
BLOCK_X BLOCK_DIM_X`, blockDim `(1, lanes)`), the task's ITEMS strip-mined
over `THREAD_Y`: an item is one (spherical bra row `(mu, nu)`, bra record,
ket record), `(2 la + 1)(2 lb + 1) n_brec n_krec` of them, so a lightly
contracted low-l task still fills the lanes. After the items, one
`WarpReduce` per component and lane 0 adds the task's twelve sums into
`G[atom, k]` of its four centres: THE REDUCTION BEFORE THE ATOMIC that #795
asks for, the warp's 32 lanes one add (there are ~`n_pair^2 / 2` tasks, not
the DF kernels' `n_pair n_aux_shell`). `G` is ZEROED BY THE CALLER.

PER ITEM, with `w = scale s_ab s_cd`:

    Wsph[lam, sig]  Gam at the element (mu, nu, lam, sig)'s place when the
                    task owns it there, else 0 (the scatter's guard)
    W[c, d]         SUM c^lc[lam][c] c^ld[sig][d] Wsph[lam, sig] -- the
                    spherical KET weight to Cartesians, rolled over
                    `kernel_eri3.ToSpherical`'s CSR tables
    R[r]            [r]^(0), |r| <= L + 1, by the plan of the d0 class with
                    the bra raised (`gather_pq_spec`), stored as it forms
    Emn[p]          SUM_ab c^la[mu][a] c^lb[nu][b] E^{ab}_p, |p| <= lp --
                    the spherical BRA row at the Hermite level (`seri_`'s)
    H[q]            SUM_cd W[c, d] (-1)^|q| E^{cd}_q, |q| <= lq
    U[p]            SUM_q R[p + q] H[q], |p| <= lp + 1
    Z[q]            SUM_p Emn[p] R[p + q], |q| <= lq + 1

and the derivatives on THREE centres by the Cartesian rule on their own
side's E tables, each a rolled sum (`kernel_gk._table_sum`):

    gA_k += w SUM_ab c c (2 alpha SUM E^{a+1_k,b} U - a_k SUM E^{a-1_k,b} U)
    gB_k += w SUM_ab c c (2 beta  SUM E^{a,b+1_k} U - b_k SUM E^{a,b-1_k} U)
    gC_k += w SUM_cd W[c, d] (2 gamma SUM E^{c+1_k,d} Z - c_k SUM E^{c-1_k,d} Z)

the ket's sign `(-1)^|q|` folded into its tables' odd entries
(`kernel_gk._ket_signs`). The FOURTH centre by translational invariance,
`gD = -(gA + gB + gC)`, per task: no D table, no tower above `L + 1`. The
host differentiates all four centres directly, so the rule is checked, not
shared.

THE KET'S DERIVATIVE, the design choice #795 names, is taken here as its
option (b) -- the canonical task (one quartet, once) on three centres, D by
invariance -- because the gather has no other: its tasks are `sxeri_`'s,
one per target block, and `Gam` is a general four-index weight with no
bra-ket symmetry, so the bra-only option (a), which needs every ordered
quartet with a weight symmetric under the swap, does not apply. One tower
serves both raised sides: `|p + q| <= L + 1` whether the bra or the ket is
raised.

THE STACK (one item a thread): `R` (`n_t(L + 1)`), the bra's compact
tables `(la + 1, lb + 1)` and the ket's `(lc + 1, ld)`, `Emn`, `U`, `Z`,
`H`, `W` and `Wsph` -- 3,278 doubles at (gg|gg) plus the recurrence's
temporaries (data/measured/gather.json has what the compilers made of it).

    params  n_task n_brec n_krec n_bpair n_kpair n_ao row0 n_row n_col
            n_atom (I32)  scale (F64)
            zeta_ab P XPA XPB s_ab ea_ab eb_ab [n_brec]  bra records
            zeta_cd Q XQC XQD s_cd ec_cd [n_krec]        ket records
            brec0 brec1 off_a off_b atom_a atom_b [n_bpair]  (I32)
            krec0 krec1 off_c off_d atom_c atom_d [n_kpair]  (I32)
            task_bra task_ket [n_task]  task_role [n_task, 5]  (I32)
            pidx[n_ao, n_ao] (I32)  Gam[n_row, n_col] (F64)
            G[n_atom, 3]  (OUT, AtomicAdd-ed; the caller zeroes it)

`sxeri_`'s parameters with `n_atom`, the three exponents of each record
(`alpha` on A, `beta` on B per bra record, `gamma` on C per ket record),
the atom of each shell of each pair, `Gam` in place of the output slab and
`G` the output. `n_ao` and the offsets count spherical functions, as the
pass's. `host_gather.gather_arrays` stages the additions.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host nor
the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_eri3 import ToSpherical, aux_harmonics
from felizjueves.eri.k_exchange.kernel_k import k_class_spec
from felizjueves.eri.k_exchange.levers.seams import bindings
from felizjueves.gradient.kernel_g1e import ZEROED_G
from felizjueves.gradient.kernel_gk import (
    KET_TABLES,
    _ket_signs,
    _offset_expr,
    _table_sum,
    compact_extent,
    tables_fragment,
)
from felizjueves.ir import (
    Assign,
    AtomicAdd,
    Call,
    Const,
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
    "PARAMS",
    "J_REFUSED",
    "PARAMS_J",
    "REFUSED",
    "build_gather_kernel",
    "gather_name",
    "gather_pq_spec",
    "gather_spec",
    "launch_shape",
]

Am = tuple[int, int, int, int]

# The classes data/measured/gather.json's declared rule refuses (300 s
# compile, 41,120 B stack, either arch; measure/measure_gather.py): none.
REFUSED: tuple[Am, ...] = ()

# THE J GRADIENT, OPTION (b) (#796): the `gjb_` classes data/measured/
# j_g.json's declared ket rule refuses (measure/measure_j_g.py): none.
J_REFUSED: tuple[Am, ...] = ()

PARAMS = ("n_task", "n_brec", "n_krec", "n_bpair", "n_kpair", "n_ao",
          "row0", "n_row", "n_col", "n_atom", "scale",
          "zeta_ab", "P", "XPA", "XPB", "s_ab", "ea_ab", "eb_ab",
          "zeta_cd", "Q", "XQC", "XQD", "s_cd", "ec_cd",
          "brec0", "brec1", "off_a", "off_b", "atom_a", "atom_b",
          "krec0", "krec1", "off_c", "off_d", "atom_c", "atom_d",
          "task_bra", "task_ket", "task_role", "pidx", "Gam", "G")

PARAMS_J = (*PARAMS[:-2], "M", "G")  # option (b): the density for Gam

ROLE = "task_role"
_ROLES = "mnls"
R_ARRAY, EMN, U_ARRAY, Z_ARRAY, H_ARRAY = "R", "Emn", "U", "Z", "H"
W_ARRAY, WS_ARRAY = "W", "Wsph"


def gather_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The quartet class `(la lb|lc ld)` at derivative order 1,
    `Target.ERI` (the full ERI's key, differentiated)."""
    return Spec(Operator.COULOMB, 1, (la, lb, lc, ld), Target.ERI)


def gather_pq_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The d0 class whose plan the gather runs: the bra raised by one,
    Hermite split `(la + lb + 1, lc + ld)` (`kernel_gk`'s move)."""
    return k_class_spec(la + 1, lb, lc, ld)


def _class(cls: Spec | Am) -> Am:
    spec = cls if isinstance(cls, Spec) else gather_spec(*cls)
    if spec.target is not Target.ERI or spec.derivative_order != 1:
        raise ValueError(f"{spec.key()} is not a d1 Target.ERI key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the gather takes no levers")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: the gather is built at one batch")
    la, lb, lc, ld = spec.am
    if la > lb or lc > ld:
        raise ValueError(f"{spec.am}: a staged class has la <= lb and "
                         "lc <= ld")
    return la, lb, lc, ld


def gather_name(cls: Spec | Am, *, density: bool = False) -> str:
    """The name `build_gather_kernel(cls, density=)` gives its kernel,
    unbuilt: `gsxeri_` over a slab, `gjb_` over a density (#796)."""
    return ("gjb_" if density else "gsxeri_") + "".join(map(str, _class(cls)))


def launch_shape(n_task: int, lanes: int) -> tuple[int, tuple[int, int]]:
    """`(n_task, (1, lanes))`: one warp per task."""
    if type(n_task) is not int or n_task < 1:
        raise ValueError(f"n_task = {n_task!r} is not a positive int")
    if type(lanes) is not int or lanes < 1:
        raise ValueError(f"lanes = {lanes!r} is not a positive int")
    return n_task, (1, lanes)


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _add(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def _sub(x: Expr, y: Expr) -> Call:
    return _c(Fn.SUB, x, y)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _lt(x: Expr, y: Expr) -> Call:
    return _c(Fn.LT, x, y)


def _is(v: Expr, j: int) -> Expr:
    """I32 `v == j` for `v` in 0..3, by `LT` alone (`kernel_eri._is`)."""
    if j == 0:
        return _lt(v, Lit(1))
    if j == 3:
        return _lt(Lit(2), v)
    return _mul(_lt(Lit(j - 1), v), _lt(v, Lit(j + 1)))


class _ByHarmonic:
    """`aux_harmonics(l)` as CSR tables keyed by the HARMONIC `m`
    (`{kernel}_hc{l}_off/idx/val`, `kernel_eri`'s `_Harmonics` layout: the
    Cartesian index and coefficient of each nonzero term of `c[m]`), in
    global memory, named after the kernel (#766)."""

    def __init__(self, kernel: str) -> None:
        self.kernel = kernel
        self.tables: dict[str, Const] = {}

    def at(self, l: int, part: str, k: Expr) -> Index:  # noqa: E741
        n = f"{self.kernel}_hc{l}_{part}"
        if n not in self.tables:
            terms = [[(i, c) for i, c in enumerate(col) if c != 0.0]
                     for col in aux_harmonics(l)]
            off = [0]
            for col in terms:
                off.append(off[-1] + len(col))
            flat = [t for col in terms for t in col]
            vals = {"off": tuple(off), "idx": tuple(i for i, _ in flat),
                    "val": tuple(float(c) for _, c in flat)}[part]
            self.tables[n] = Const(n, Scalar.F64 if part == "val"
                                   else Scalar.I32, vals, global_memory=True)
        return Index(n, (k,))

    def over_terms(self, l: int, m: Expr, tag: str,  # noqa: E741
                   body) -> tuple[Stmt, ...]:
        """`body(i, c)` once per nonzero `c^l[m][i]` of harmonic `m`: `i`
        the Cartesian index (I32), `c` its coefficient (F64); at s and p
        the identity, `body(m, None)` once, no table."""
        if l <= 1:
            return tuple(body(m, None))
        k = Var(f"{tag}_k")
        return (For(k.name, self.at(l, "off", m),
                    self.at(l, "off", _add(m, Lit(1))), Lit(1),
                    tuple(body(self.at(l, "idx", k), self.at(l, "val", k)))),)

    def consts(self) -> tuple[Const, ...]:
        return tuple(self.tables.values())


def _decode(l: int, idx: Expr, tag: str  # noqa: E741
            ) -> tuple[tuple[Stmt, ...], tuple[Var, Var, Var]]:
    """The components of `cartesians(l)[idx]`, `idx` an I32 expression
    (`kernel_eri._cart_decode`'s rule): `u = #{k in 1..l : k (k+1)/2 <=
    idx}`, `w = idx - u (u+1)/2`, then `(l - u, u - w, w)`."""
    u: Expr = Lit(0)
    for k in range(1, l + 1):
        step = _lt(Lit(k * (k + 1) // 2 - 1), idx)
        u = step if k == 1 else _add(u, step)
    uu, ww = Var(f"{tag}_u"), Var(f"{tag}_w")
    names = (Var(f"{tag}x"), Var(f"{tag}y"), Var(f"{tag}z"))
    return ((
        Decl(uu.name, Scalar.I32, init=u),
        Decl(ww.name, Scalar.I32, init=_sub(idx, _c(
            Fn.DIV, _mul(uu, _add(uu, Lit(1))), Lit(2)))),
        Decl(names[0].name, Scalar.I32, init=_sub(Lit(l), uu)),
        Decl(names[1].name, Scalar.I32, init=_sub(uu, ww)),
        Decl(names[2].name, Scalar.I32, init=ww),
    ), names)


def _term(c: Expr | None, x: Expr) -> Expr:
    return x if c is None else _mul(c, x)


def _moved(v: tuple[Expr, Expr, Expr], k: int, by: int):
    step = _add(v[k], Lit(1)) if by > 0 else _sub(v[k], Lit(1))
    return tuple(step if d == k else v[d] for d in range(3))


def _rule(arrays, l2: int, x, y, side: int, k: int, read, two: str,
          dst: str, tag: str) -> tuple[Stmt, ...]:
    """`dst = 2 e SUM E^{x'y'} X - n SUM E^{x''y''} X`: the Cartesian rule
    on axis `k` of side `side` (0 the row's first index, 1 its second),
    each sum a rolled one over the compact tables `arrays`."""
    v = (x, y)[side]
    up, lo = _moved(v, k, 1), _moved(v, k, -1)
    ux, uy = (up, y) if side == 0 else (x, up)
    wx, wy = (lo, y) if side == 0 else (x, lo)
    return (
        *_table_sum(arrays, l2, ux, uy, read, f"{tag}h", f"{tag}u"),
        Decl(f"{tag}l", Scalar.F64, init=Lit(0.0)),
        If(_lt(Lit(0), v[k]), (
            *_table_sum(arrays, l2, wx, wy, read, f"{tag}m", f"{tag}d"),
            Assign(Var(f"{tag}l"), _mul(v[k], Var(f"{tag}m"))),
        )),
        Decl(dst, Scalar.F64, init=_sub(_mul(Var(two), Var(f"{tag}h")),
                                        Var(f"{tag}l"))),
    )


def build_gather_kernel(cls: Spec | Am, *, name: str | None = None,
                        density: bool = False) -> Kernel:
    """The Gamma-gather of one full-ERI class (module docstring);
    `density=True` is THE J GRADIENT, OPTION (b) (#796): the weight at each
    owned place formed from a spherical density `M` instead of read from a
    slab."""
    la, lb, lc, ld = am = _class(cls)
    lp, lq = la + lb, lc + ld
    L1 = lp + lq + 1
    kname = name or gather_name(am, density=density)
    sph = ToSpherical(kname)
    hc = _ByHarmonic(kname)
    nsa, nsb, nsc, nsd = (2 * x + 1 for x in am)
    nc, nd = (len(ef.cartesians(x)) for x in (lc, ld))
    task, it = Var("task"), Var("it")
    ib, ik = Var("ib"), Var("ik")

    # --- the plan: [r]^(0), |r| <= L + 1, stored into R ---------------------
    (dag,) = builder_plan(gather_pq_spec(*am)).dags
    order = tuple(schedule(dag))
    targets = frozenset(hermite_targets(L1))
    held = {r for (r, m) in order if m == 0}
    assert targets <= held, "the recurrence never forms every [r]^(0)"
    prelude, fundamental = fundamental_prelude(
        [m for (r, m) in order if not any(r)])
    rec = store_targets((*prelude, *recurrence_body(dag, list(order),
                                                    fundamental)),
                        targets, L1, R_ARRAY)

    # --- the task: pairs, roles ---------------------------------------------
    def sel(r: str, j: int) -> Var:
        return Var(f"s{r}{j}")

    head: list[Stmt] = [
        Decl("tb", Scalar.I32, init=Index("task_bra", (task,))),
        Decl("tk", Scalar.I32, init=Index("task_ket", (task,))),
        *(Decl(v, Scalar.I32, init=Index(p, (Var("tb"),)))
          for v, p in (("b0", "brec0"), ("b1", "brec1"), ("oa", "off_a"),
                       ("ob", "off_b"), ("aa", "atom_a"), ("ab", "atom_b"))),
        *(Decl(v, Scalar.I32, init=Index(p, (Var("tk"),)))
          for v, p in (("k0", "krec0"), ("k1", "krec1"), ("oc", "off_c"),
                       ("od", "off_d"), ("ac", "atom_c"), ("ad", "atom_d"))),
        Note("the task's roles, as sxeri_ reads them: the block position "
             "(0..3 = a, b, c, d) of the target's m, n, l, s as selectors "
             "s{role}{position}, and diag"),
    ]
    for k, r in enumerate(_ROLES):
        head.append(Decl(f"p{r}", Scalar.I32, init=Index(ROLE, (task,
                                                                Lit(k)))))
        head.extend(Decl(sel(r, j).name, Scalar.I32,
                         init=_is(Var(f"p{r}"), j)) for j in range(4))
    head += [
        Decl("diag", Scalar.I32, init=Index(ROLE, (task, Lit(4)))),
        Decl("nbr", Scalar.I32, init=_sub(Var("b1"), Var("b0"))),
        Decl("nkr", Scalar.I32, init=_sub(Var("k1"), Var("k0"))),
        Decl("nrk", Scalar.I32, init=_mul(Var("nbr"), Var("nkr"))),
        Decl("n_it", Scalar.I32, init=_mul(Lit(nsa * nsb), Var("nrk"))),
        *(Decl(f"g{s}{k}", Scalar.F64, init=Lit(0.0))
          for s in "ABC" for k in range(3)),
        Note(f"the item's frame: R[n_t({L1})], the bra's compact tables "
             f"({la + 1}, {lb + 1}), the ket's ({lc + 1}, {ld}), Emn, U, Z, "
             "H, the ket weight W and its spherical Wsph"),
        Decl(R_ARRAY, Scalar.F64, (Lit(len(targets)),)),
        *(Decl(a, Scalar.F64, (Lit(compact_extent(la + 1, lb + 1)),))
          for a in ef.AXIS_ARRAYS),
        *(Decl(a, Scalar.F64, (Lit(compact_extent(lc + 1, ld)),))
          for a in KET_TABLES),
        Decl(EMN, Scalar.F64, (Lit(len(hermite_targets(lp))),)),
        Decl(U_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lp + 1))),)),
        Decl(Z_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lq + 1))),)),
        Decl(H_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lq))),)),
        Decl(W_ARRAY, Scalar.F64, (Lit(nc * nd),)),
        Decl(WS_ARRAY, Scalar.F64, (Lit(nsc * nsd),)),
    ]

    # --- one item: its row, records, the weight ------------------------------
    fa = _add(Var("oa"), Var("mu"))
    fb = _add(Var("ob"), Var("nu"))
    row_f = tuple(_add(_mul(sel(r, 0), fa), _mul(sel(r, 1), fb))
                  for r in _ROLES)

    def place(lam: Expr, sig: Expr) -> tuple[Stmt, ...]:
        """`Wsph[lam, sig]`: `Gam` at the element's place when the task owns
        it there (`kernel_eri.build_scatter_kernel`'s guard), else 0."""
        fc, fd = _add(Var("oc"), lam), _add(Var("od"), sig)
        m, n, l_, s = (_add(row_f[i], _add(_mul(sel(r, 2), fc),
                                           _mul(sel(r, 3), fd)))
                       for i, r in enumerate(_ROLES))
        out: list[Stmt] = [
            Decl("fm", Scalar.I32, init=m), Decl("fn", Scalar.I32, init=n),
            Decl("fl", Scalar.I32, init=l_), Decl("fs", Scalar.I32, init=s),
            Decl("pr", Scalar.I32, init=Index("pidx", (Var("fm"),
                                                        Var("fn")))),
            Decl("pc", Scalar.I32, init=Index("pidx", (Var("fl"),
                                                        Var("fs")))),
            Decl("gp", Scalar.I32, init=_mul(_lt(Var("pr"), Var("pc")),
                                             _sub(Var("pc"), Var("pr")))),
            Decl("hi", Scalar.I32, init=_add(Var("pr"), Var("gp"))),
            *(() if density else (
                Decl("lo", Scalar.I32, init=_sub(Var("pc"), Var("gp"))),)),
        ]
        owns = _mul(_mul(_lt(Var("fn"), _add(Var("fm"), Lit(1))),
                         _lt(Var("fs"), _add(Var("fl"), Lit(1)))),
                    _add(_lt(Var("diag"), Lit(1)),
                         _lt(Var("pc"), _add(Var("pr"), Lit(1)))))
        in_range = _mul(_lt(Var("row0"), _add(Var("hi"), Lit(1))),
                        _lt(Var("hi"), _add(Var("row0"), Var("n_row"))))
        at = _add(_mul(lam, Lit(nsd)), sig)
        ws = Index(WS_ARRAY, (at,))
        if density:
            value: tuple[Stmt, ...] = (
                Assign(ws, _mul(Index(DENSITY, (Var("fm"), Var("fn"))),
                                Index(DENSITY, (Var("fl"), Var("fs"))))),
                If(_lt(Var("fn"), Var("fm")), (Assign(ws, _mul(ws, Lit(2.0))),)),
                If(_lt(Var("fs"), Var("fl")), (Assign(ws, _mul(ws, Lit(2.0))),)),
                If(_mul(_lt(Var("pr"), _add(Var("pc"), Lit(1))),
                        _lt(Var("pc"), _add(Var("pr"), Lit(1)))),
                   (Assign(ws, _mul(ws, Lit(0.5))),)),
            )
        else:
            value = (Assign(ws, Index("Gam", (_sub(Var("hi"), Var("row0")),
                                              Var("lo")))),)
        out += [
            Assign(ws, Lit(0.0)),
            If(_mul(owns, in_range), value),
        ]
        return tuple(out)

    def ket_weight() -> tuple[Stmt, ...]:
        """`W[c nd + d] = SUM c^lc[lam][c] c^ld[sig][d] Wsph[lam, sig]`."""
        ci, di = Var("wc_i"), Var("wc_j")

        def over_c(lam: Expr, cc: Expr | None) -> tuple[Stmt, ...]:
            return (
                Decl("wv", Scalar.F64, init=Lit(0.0)),
                *sph.over_terms(ld, di, "wd", lambda sig, cd: (
                    Assign(Var("wv"), _add(Var("wv"), _term(cd, Index(
                        WS_ARRAY, (_add(_mul(lam, Lit(nsd)), sig),))))),)),
                Assign(Var("ww"), _add(Var("ww"), _term(cc, Var("wv")))),
            )

        return (
            For("wl", Lit(0), Lit(nsc), Lit(1), (
                For("ws", Lit(0), Lit(nsd), Lit(1),
                    place(Var("wl"), Var("ws"))),)),
            For(ci.name, Lit(0), Lit(nc), Lit(1), (
                For(di.name, Lit(0), Lit(nd), Lit(1), (
                    Decl("ww", Scalar.F64, init=Lit(0.0)),
                    *sph.over_terms(lc, ci, "wcc", over_c),
                    Assign(Index(W_ARRAY, (_add(_mul(ci, Lit(nd)), di),)),
                           Var("ww")),
                )),)),
        )

    # --- the tables and the Hermite sums -------------------------------------
    frag_ab = tables_fragment(la + 1, lb + 1, ef.AXIS_ARRAYS)
    binds_ab = {k: v for k, v in bindings(frag_ab, Index("zeta_ab", (ib,)),
                                          "XPA", "XPB", ib).items()
                if k in frag_ab.binds}
    for arr in ef.AXIS_ARRAYS:
        binds_ab[arr] = Var(arr)
    frag_cd = tables_fragment(lc + 1, ld, KET_TABLES)
    binds_cd = {k: v for k, v in bindings(frag_cd, Var("et"), "XQC", "XQD",
                                          ik).items() if k in frag_cd.binds}
    for arr in KET_TABLES:
        binds_cd[arr] = Var(arr)

    def at_t(t) -> Expr:
        return ef.hermite_index(t)

    def shifted(p, q) -> Expr:
        return ef.hermite_index(tuple(_add(p[x], q[x]) for x in range(3)))

    def compact_at(arrays, l2: int, a, b, t, d: int) -> Index:
        return Index(arrays[d], (_add(_offset_expr(a[d], b[d], l2), t[d]),))

    def emn() -> tuple[Stmt, ...]:
        """`Emn[p] = SUM_ab c^la[mu][a] c^lb[nu][b] E^{ab}_p`."""
        def over_a(ia: Expr, ca: Expr | None) -> tuple[Stmt, ...]:
            dec_a, a = _decode(la, ia, "ea")

            def over_b(jb: Expr, cb: Expr | None) -> tuple[Stmt, ...]:
                dec_b, b = _decode(lb, jb, "eb")
                coef = _term(ca, Lit(1.0) if cb is None else cb)
                t = (Var("et_x"), Var("et_y"), Var("et_z"))
                inner = Assign(Index(EMN, (at_t(t),)), _add(
                    Index(EMN, (at_t(t),)), _mul(Var("ec"), _mul(_mul(
                        compact_at(ef.AXIS_ARRAYS, lb + 1, a, b, t, 0),
                        compact_at(ef.AXIS_ARRAYS, lb + 1, a, b, t, 1)),
                        compact_at(ef.AXIS_ARRAYS, lb + 1, a, b, t, 2)))))
                return (
                    *dec_b, Decl("ec", Scalar.F64, init=coef),
                    For("et_x", Lit(0), _add(_add(a[0], b[0]), Lit(1)),
                        Lit(1), (
                            For("et_y", Lit(0), _add(_add(a[1], b[1]),
                                                     Lit(1)), Lit(1), (
                                For("et_z", Lit(0), _add(_add(a[2], b[2]),
                                                         Lit(1)), Lit(1),
                                    (inner,)),)),)),
                )
            return (*dec_a, *hc.over_terms(lb, Var("nu"), "hb", over_b))
        return (
            For("ez", Lit(0), Lit(len(hermite_targets(lp))), Lit(1), (
                Assign(Index(EMN, (Var("ez"),)), Lit(0.0)),)),
            *hc.over_terms(la, Var("mu"), "ha", over_a),
        )

    def hsum() -> tuple[Stmt, ...]:
        """`H[q] = SUM_cd W[c, d] (-1)^|q| E^{cd}_q`, the sign in the
        tables."""
        def row_c(c):
            def row_d(d):
                t = (Var("hq_x"), Var("hq_y"), Var("hq_z"))
                inner = Assign(Index(H_ARRAY, (at_t(t),)), _add(
                    Index(H_ARRAY, (at_t(t),)), _mul(Var("hw"), _mul(_mul(
                        compact_at(KET_TABLES, ld, c, d, t, 0),
                        compact_at(KET_TABLES, ld, c, d, t, 1)),
                        compact_at(KET_TABLES, ld, c, d, t, 2)))))
                return (
                    Decl("rd", Scalar.I32, init=ef.cartesian_index("d")),
                    Decl("hw", Scalar.F64, init=Index(W_ARRAY, (_add(
                        _mul(Var("rc"), Lit(nd)), Var("rd")),))),
                    For("hq_x", Lit(0), _add(_add(c[0], d[0]), Lit(1)),
                        Lit(1), (
                            For("hq_y", Lit(0), _add(_add(c[1], d[1]),
                                                     Lit(1)), Lit(1), (
                                For("hq_z", Lit(0), _add(_add(c[2], d[2]),
                                                         Lit(1)), Lit(1),
                                    (inner,)),)),)),
                )
            return (Decl("rc", Scalar.I32, init=ef.cartesian_index("c")),
                    ef.cartesian_loops(ld, ("dx", "dy", "dz"), row_d,
                                       tag="d"))
        return (
            For("hz", Lit(0), Lit(len(hermite_targets(lq))), Lit(1), (
                Assign(Index(H_ARRAY, (Var("hz"),)), Lit(0.0)),)),
            ef.cartesian_loops(lc, ("cx", "cy", "cz"), row_c, tag="c"),
        )

    def usum() -> For:
        """`U[p] = SUM_q R[p + q] H[q]`, `|p| <= lp + 1`, `|q| <= lq`."""
        def per_p(p):
            def per_q(q):
                return (Assign(Var("us"), _add(Var("us"), _mul(
                    Index(R_ARRAY, (shifted(p, q),)),
                    Index(H_ARRAY, (at_t(q),))))),)
            return (Decl("us", Scalar.F64, init=Lit(0.0)),
                    ef.hermite_loops(lq, per_q, tag="uq"),
                    Assign(Index(U_ARRAY, (at_t(p),)), Var("us")))
        return ef.hermite_loops(lp + 1, per_p, tag="up")

    def zsum() -> For:
        """`Z[q] = SUM_p Emn[p] R[p + q]`, `|q| <= lq + 1`, `|p| <= lp`."""
        def per_q(q):
            def per_p(p):
                return (Assign(Var("zs"), _add(Var("zs"), _mul(
                    Index(EMN, (at_t(p),)),
                    Index(R_ARRAY, (shifted(p, q),))))),)
            return (Decl("zs", Scalar.F64, init=Lit(0.0)),
                    ef.hermite_loops(lp, per_p, tag="zp"),
                    Assign(Index(Z_ARRAY, (at_t(q),)), Var("zs")))
        return ef.hermite_loops(lq + 1, per_q, tag="zq")

    def u_read(t) -> Expr:
        return Index(U_ARRAY, (at_t(t),))

    def z_read(t) -> Expr:
        return Index(Z_ARRAY, (at_t(t),))

    def bra_derivs() -> tuple[Stmt, ...]:
        """`gA`, `gB` over the row's Cartesian terms."""
        def over_a(ia: Expr, ca: Expr | None) -> tuple[Stmt, ...]:
            dec_a, a = _decode(la, ia, "da")

            def over_b(jb: Expr, cb: Expr | None) -> tuple[Stmt, ...]:
                dec_b, b = _decode(lb, jb, "db")
                coef = _term(ca, Lit(1.0) if cb is None else cb)
                out: list[Stmt] = [*dec_b, Decl("wab", Scalar.F64,
                                                init=_mul(Var("w"), coef))]
                for side, two in ((0, "ea2"), (1, "eb2")):
                    s = "AB"[side]
                    for k in range(3):
                        out += [
                            *_rule(ef.AXIS_ARRAYS, lb + 1, a, b, side, k,
                                   u_read, two, f"v{s}{k}", f"r{s}{k}"),
                            Assign(Var(f"g{s}{k}"), _add(
                                Var(f"g{s}{k}"), _mul(Var("wab"),
                                                      Var(f"v{s}{k}")))),
                        ]
                return tuple(out)
            return (*dec_a, *hc.over_terms(lb, Var("nu"), "gb", over_b))
        return hc.over_terms(la, Var("mu"), "ga", over_a)

    def ket_derivs() -> For:
        """`gC` over every Cartesian ket element."""
        def row_c(c):
            def row_d(d):
                out: list[Stmt] = [
                    Decl("rd", Scalar.I32, init=ef.cartesian_index("d")),
                    Decl("wcd", Scalar.F64, init=_mul(Var("w"), Index(
                        W_ARRAY, (_add(_mul(Var("rc"), Lit(nd)),
                                       Var("rd")),)))),
                ]
                for k in range(3):
                    out += [
                        *_rule(KET_TABLES, ld, c, d, 0, k, z_read, "ec2",
                               f"vC{k}", f"rC{k}"),
                        Assign(Var(f"gC{k}"), _add(
                            Var(f"gC{k}"), _mul(Var("wcd"),
                                                Var(f"vC{k}")))),
                    ]
                return tuple(out)
            return (Decl("rc", Scalar.I32, init=ef.cartesian_index("c")),
                    ef.cartesian_loops(ld, ("dx", "dy", "dz"), row_d,
                                       tag="d"))
        return ef.cartesian_loops(lc, ("cx", "cy", "cz"), row_c, tag="c")

    item: list[Stmt] = [
        Decl("row", Scalar.I32, init=_c(Fn.DIV, it, Var("nrk"))),
        Decl("rem", Scalar.I32, init=_sub(it, _mul(Var("row"), Var("nrk")))),
        Decl("ibo", Scalar.I32, init=_c(Fn.DIV, Var("rem"), Var("nkr"))),
        Decl("ib", Scalar.I32, init=_add(Var("b0"), Var("ibo"))),
        Decl("ik", Scalar.I32, init=_add(Var("k0"), _sub(
            Var("rem"), _mul(Var("ibo"), Var("nkr"))))),
        Decl("mu", Scalar.I32, init=_c(Fn.DIV, Var("row"), Lit(nsb))),
        Decl("nu", Scalar.I32, init=_sub(Var("row"), _mul(Var("mu"),
                                                          Lit(nsb)))),
        Note("the ket weight of this bra row: Gam at sxeri_'s places, "
             "carried to Cartesians"),
        *ket_weight(),
        Note("the record pair: w = scale s_ab s_cd, the exponents"),
        Decl("w", Scalar.F64, init=_mul(Var("scale"), _mul(
            Index("s_ab", (ib,)), Index("s_cd", (ik,))))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_ab", (ib,)))),
        Decl("eb2", Scalar.F64, init=_mul(Lit(2.0), Index("eb_ab", (ib,)))),
        Decl("ec2", Scalar.F64, init=_mul(Lit(2.0), Index("ec_cd", (ik,)))),
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (ib,))),
        Decl("et", Scalar.F64, init=Index("zeta_cd", (ik,))),
        *(Decl(n, Scalar.F64, init=_sub(Index("P", (ib, Lit(d))),
                                        Index("Q", (ik, Lit(d)))))
          for d, n in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("et")), _add(Var("ze"), Var("et"))))),
        Note(f"[r]^(0) by the plan of the d0 class ({la + 1},{lb}|{lc},{ld})"
             f" at L + 1 = {L1}, each stored into R as it forms"),
        *rec,
        Note(f"the bra's per-axis E, ({la + 1}, {lb + 1}), compact"),
        Inline(frag_ab, binds_ab),
        Note(f"the ket's per-axis E, ({lc + 1}, {ld}), compact, its odd-t "
             "entries negated: (-1)^|q|"),
        Inline(frag_cd, binds_cd),
        _ket_signs(lc + 1, ld),
        Note("Emn[p] = SUM_ab c[mu][a] c[nu][b] E^ab_p, the spherical bra row"),
        *emn(),
        Note("H[q] = SUM_cd W[c, d] (-1)^|q| E^cd_q"),
        *hsum(),
        Note(f"U[p] = SUM_q R[p + q] H[q], |p| <= {lp + 1}"),
        usum(),
        Note(f"Z[q] = SUM_p Emn[p] R[p + q], |q| <= {lq + 1}"),
        zsum(),
        Note("gA, gB: the Cartesian rule on the bra tables over U, per term "
             "of the spherical row"),
        *bra_derivs(),
        Note("gC: the Cartesian rule on the ket tables over Z, per "
             "Cartesian ket element, W its weight"),
        ket_derivs(),
    ]

    tail: list[Stmt] = [
        Note("gD = -(gA + gB + gC): translational invariance"),
        *(Decl(f"gD{k}", Scalar.F64, init=_sub(Lit(0.0), _add(_add(
            Var(f"gA{k}"), Var(f"gB{k}")), Var(f"gC{k}"))))
          for k in range(3)),
        Note("reduce across the warp: every lane sees the task's sum"),
    ]
    for s in "ABCD":
        for k in range(3):
            tail += [Decl(f"r{s}{k}", Scalar.F64),
                     WarpReduce(Var(f"r{s}{k}"), Var(f"g{s}{k}"))]
    tail += [
        Note("AtomicAdd by lane 0: a task's four centres, twelve adds"),
        If(_lt(Call(Fn.THREAD_Y), Lit(1)), tuple(
            AtomicAdd(Index("G", (Var(atom), Lit(k))), Var(f"r{s}{k}"))
            for s, atom in (("A", "aa"), ("B", "ab"), ("C", "ac"),
                            ("D", "ad")) for k in range(3))),
    ]
    per_task: list[Stmt] = [
        *head,
        Note("items (spherical bra row, bra record, ket record) "
             "strip-mined over threadIdx.y, stride blockDim.y"),
        For(it.name, Call(Fn.THREAD_Y), Var("n_it"), Call(Fn.BLOCK_DIM_Y),
            tuple(item)),
        *tail,
    ]
    body: tuple[Stmt, ...] = (
        Note(f"Gamma-gather of the full-ERI class ({la},{lb}|{lc},{ld}): "
             "G[X, k] += scale SUM Gam[place(f)] d(f)/dX_k over the tasks "
             "and owned elements of sxeri_'s pass, A, B, C by the Cartesian "
             "rule, D by invariance, [r] at L + 1 = "
             f"{L1} (felizjueves.gradient.kernel_ggather)"),
        Note(ZEROED_G),
        Note("launch: blockDim = (1, warp width), one warp per task"),
        Decl("task", Scalar.I32, init=_add(Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_lt(task, Var("n_task")), tuple(per_task)),
    )
    if density:
        body = (Note(DENSITY_NOTE), *body)
    return Kernel(kname, _params(density), body,
                  (*sph.consts(), *hc.consts()))


DENSITY = "M"
DENSITY_NOTE = (
    "THE J GRADIENT, OPTION (b) (#796): the Coulomb pass's tasks, the "
    "weight at each owned place (m >= n, l >= s, pidx(m, n) >= pidx(l, s) on "
    "a diagonal block) f_mn f_ls M[m, n] M[l, s], f = 2 off a pair's "
    "diagonal, halved on pr == pc: SUM over the places is E_J = 1/2 SUM "
    "M M (mn|ls), each unordered quartet once, on three centres and D by "
    "invariance; M the spherical density, no slab")


def _params(density: bool = False) -> tuple[Param, ...]:
    ntask, nbr, nkr = Var("n_task"), Var("n_brec"), Var("n_krec")
    nbp, nkp, nao = Var("n_bpair"), Var("n_kpair"), Var("n_ao")

    def f64(n: str, *shape: Expr) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, *shape: Expr) -> Param:
        return Param(n, Scalar.I32, array=True, shape=shape)

    out = (
        *(Param(n, Scalar.I32) for n in PARAMS[:10]),
        Param("scale", Scalar.F64),
        f64("zeta_ab", nbr), f64("P", nbr, Lit(3)), f64("XPA", nbr, Lit(3)),
        f64("XPB", nbr, Lit(3)), f64("s_ab", nbr), f64("ea_ab", nbr),
        f64("eb_ab", nbr),
        f64("zeta_cd", nkr), f64("Q", nkr, Lit(3)), f64("XQC", nkr, Lit(3)),
        f64("XQD", nkr, Lit(3)), f64("s_cd", nkr), f64("ec_cd", nkr),
        *(i32(n, nbp) for n in ("brec0", "brec1", "off_a", "off_b",
                                "atom_a", "atom_b")),
        *(i32(n, nkp) for n in ("krec0", "krec1", "off_c", "off_d",
                                "atom_c", "atom_d")),
        i32("task_bra", ntask), i32("task_ket", ntask),
        i32(ROLE, ntask, Lit(5)), i32("pidx", nao, nao),
        (f64(DENSITY, nao, nao) if density
         else f64("Gam", Var("n_row"), Var("n_col"))),
        Param("G", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Var("n_atom"), Lit(3))),
    )
    assert tuple(p.name for p in out) == (PARAMS_J if density else PARAMS)
    return out
