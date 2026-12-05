"""The three-center DF gradient kernel: `Target.ERI3` at `derivative_order
= 1`.

    build_geri3_kernel(spec | (la, lb, lP), spherical=False, max_dens=1)
                                            -> Kernel        one per class
    geri3_name(spec | (la, lb, lP), spherical=False, max_dens=1)
                                            -> str           (ss)geri3_{la}{lb}{lP}[_dN]
    geri3_spec(la, lb, lP)                  -> Spec          the class's d1 key
    geri3_plan(spec | (la, lb, lP))         -> (dag, order)  the tower one up
    launch_shape(n_cell, threads)           -> (grid, block)

Per cell (an AO shell pair crossed with an aux shell) of one class, staged
as `kernel_eri3` stages it (`eri.density_fit.eri3.eri3_classes`), the
cell's contribution to

    G[A, k] += SUM_mnP Gam_mnP d(mn|P) / dR_{A,k}

(`felizjueves.gradient`; `gradient.host_df.eri3_gradient` is the reference,
by another route on the aux side). `Gam` is any `[n_ao, n_ao, n_aux]`
tensor (`eri3`'s layout); a DF-J gradient passes `D (x) d`.

THREE CENTRES, TWO RULES (`host_df`'s module docstring):

- the AO pair's centres `A` and `B` by the Cartesian rule on the per-axis
  `E` tables one index above the class (`kernel_g1e`'s readers, #586's
  `axis_tables_fragment` at `(la + 1, lb + 1)`),
  `dA E^{ij}_t = 2 alpha E^{i+1,j}_t - i E^{i-1,j}_t`, `dB` likewise;
- the aux centre `C` by the Hermite shift: its single-center `E` does not
  depend on `C`, and `[r]^(0)` reads `P - C`, so
  `d/dC_k [t + tau]^(0) = -[t + tau + 1_k]^(0)`.

Per bra record, the weighted Hermite densities at each aux row `q` (the
weights `w_{r,q}` formed once per cell, `kernel_g1e.weights`' rule in
`(m, n)` at each aux function):

    H0_q,t   = SUM_r w_rq E^r_t                  |t| <= la + lb
    HA_k,q,t = SUM_r w_rq (dA_k E)^r_t           |t| <= la + lb + 1   (HB likewise)

then per aux record, `u_t,q = SUM_tau [t + tau]^(0) Eket[q, tau]` (the d0
kernel's inner sum, `|t| <= la + lb + 1`), and with `w = s_ij s_k` and the
class's sign `(-1)^{lP}`:

    gA_k +-= w SUM_q SUM_t HA_k,q,t u_t,q          (gB likewise)
    gC_k -+= w SUM_q SUM_t H0_q,t   u_{t + 1_k},q

and once per cell nine `AtomicAdd`s, `G[atom_a] += gA`, `G[atom_b] += gB`,
`G[atom_p] += gC`. `G` is ZEROED BY THE CALLER. No centre is inferred from
the others, so `SUM_A G[A] = 0` is a check.

THE TOWER is the plan of the `Target.J` quartet `(la + 1, lb | lP, 0)` at
`L + 1` (`geri3_plan`), its targets no `u` reads dropped by
`kernel_gmetric.live_body`.

THE THREAD MAPPING is `kernel_eri3`'s: one thread per cell, the bra records
outer, the aux records inner. A cell staged SWAPPED needs no flag: the weight
rule is symmetric in `(m, n)` and `atom_a` / `atom_b` follow the staged order
(`gradient.host_df.eri3_records`).

ROUND-OFF, NOT BITWISE, against `host_df` (another route on `C`, the plan's
MILD DAG against `reference.pq`, the weights folded in first).

THE LOW-STACK FORM (#613), the default from `L = la + lb + lP >=
LOWSTACK_MIN_L = 5` (`geri3_lowstack`; `lowstack=` forces either form,
the name, parameters, launch and `G` contract the same). The form above
holds every weight, `H0` and the six derivative densities per aux row of a
bra record across the aux loop (26 MB of text at (ff|i)); this one holds
none of them:

    per cell:    gA gB gC = 0;  R[n_t(L + 1)], U[n_t(la + lb + 1)]  local
    per bra:     Ex Ey Ez = e_fragment.axis_tables_fragment(la + 1, lb + 1)
    per aux:     the tower, each read [r]^(0) stored into R as it forms;
                 Cx Cy Cz = e_fragment.center_tables_fragment(lP)
                 for each aux row q:  U[t] = SUM_tau R[t + tau] E^q_tau
                     for each bra row (a, b):  wt from M (the weight rule)
                         gA_k +-= w wt (2 alpha SUM E^{a+1_k,b} U
                                        - a_k SUM E^{a-1_k,b} U)
                         gB_k likewise on b;  gC_k -+= w wt SUM E^{ab}_t U[t+1_k]

each SUM a rolled loop over the tables (`e_fragment.rolled_e_sum`, its
`up=k` the Hermite shift). The gate is measured: every unrolled class at
`L <= 4` is within #606's 14,000 B of stack on `sm_86` and `gfx1200`, and
at `L = 5` (sf|d), (pd|d), (pf|p), (dd|p) and (df|s) are not on `sm_86`
(data/measured/df_grad_lowstack.json, `devtools/measure.sh
df-grad-lowstack-compile`, its rule declared before any row). Every
low-stack unit through (ff|i) is at most 13,792 B of `sm_86` stack and
12,816 B of `gfx1200` scratch. The contraction folds of the unrolled form
are chunked (`kernel_gmetric.chunked_fold`), so it builds at Python's
default recursion limit at any class.

COMPACT TABLES (#1265), opt-in (`compact=True`, the low-stack form only;
the unrolled one refuses it): `kernel_d2eri3`'s #1263 move one derivative
order down. The bra tables hold only the reachable `E^{ij}_t`, `t <= i +
j` (`bra_tables`: `kernel_gk.tables_fragment`, read by `rolled_e_sum` at
`kernel_gk.compact_index`), 125 doubles a side at (ff|.) against 225. Only
where an entry lives moves, never a value or a sum's order, so the two
low-stack forms agree BITWISE (test/test_kernel_geri3.py). `kernel_xeri3`
takes the same tables. Standalone nvcc 13.0, `sm_86`: (ff|i) 13,792 ->
11,600 B (`xeri3`: 13,536 -> 11,280 B).

THE BLOCK-SHARED TOWER (#779), opt-in (`shared=True`, the low-stack form
over compact tables; the unrolled form and dense tables refuse it):
`kernel_d2eri3`'s warp-shared lever (#1265, #1346) under the per-thread
launch. The launch, grid, block and `G` contract are the per-thread
form's (one thread per cell, any `blockDim.x` that is a multiple of the
warp width), but the BLOCK takes the cells the launch hands it one at a
time (`block_cells`), every thread on each. Per record pair one thread
forms the tower `R` and the aux tables, and on a bra record's first pair
another the compact bra tables, into SHARED memory; a `Barrier`; the
pair's items (aux row `q`, bra row `a`), strided over the threads, each
forming its own `U` and adding its row's terms into the thread's nine
sums; a closing `Barrier` (`block_pairs`). Per cell the sums are reduced
over each warp and the warp's first lane adds them into `G` (nine
`AtomicAdd`s a warp). A thread keeps `U`, `Mq` and its scalars: standalone
nvcc 13.0 `sm_86`, device-linked, `ssgeri3_448` 24,496 -> 8,816 B of stack
(16,248 B shared), `ssgeri3_447` 22,256 -> 6,640 B, `ssgeri3_348` 18,744
-> 5,632 B; hipcc 7.2.4 `gfx1200` scratch 21,264 -> 5,280 B at (gg|8).
ROUND-OFF, NOT BITWISE, against the per-thread form: the items' terms are
summed per thread and then over the warp, another order
(test/test_kernel_eri3_block_shared.py: within 16 eps of the split-centre
scale, measured at most 10.1 eps at (ff|i)).

THE SPHERICAL-GAMMA INPUT (`spherical=True`, `ssgeri3_`, either form).
`M` in real solid harmonics on all three indices, `M[n_sph, n_sph,
n_aux_sph]`, with spherical `off_a`, `off_b`, `off_p` and `n_ao`, `n_aux`:
the consumer's Gamma as it is built, never carried to the Cartesian
functions (FreeBreakfast's DF-RHF gradient, whose Gamma comes from the
fully spherical `ssperi3_` fit). The gradient is linear in `M`, so the
kernel carries its own cell's block to the Cartesian weights the rest of
it reads, `w_cart = c^la c^lb c^lP Ms`, `c^l` `kernel_eri3.aux_harmonics(l)`
(the `ssperi3_` convention, FreeBreakfast's `spherical_transform_matrix`
shell block transposed), and `Ms` the weight rule above on spherical slots:

- unrolled: the cell's `(2la+1)(2lb+1)(2lP+1)` spherical weights `ms`
  loaded once, then every `w{r}_{q}` a literal sum over their nonzero
  coefficients (`spherical_cell_weights`), so the densities and the
  contraction are the Cartesian kernel's text unchanged;
- low-stack: per Cartesian aux row `q` of a (bra, aux) record pair, the
  local block `Mq[mu, nu] = SUM_m c^lP[m][q] Ms[mu, nu, m]` (at most 49
  doubles at (ff|.)), and per element `wt = SUM c^la[mu][a] c^lb[nu][b]
  Mq[mu, nu]`, each sum rolled over CSR tables of `aux_harmonics`
  transposed (`{kernel}_sc{l}_off/idx/val`, `ir.Const` in global memory,
  #766, named after the kernel). A diagonal
  pair scales the mirror term by `fd = 0`, where the Cartesian form takes
  `M[a, a']` alone. s and p are the identity, read straight.

The low-stack machinery is `SphericalGamma` (below), which
`kernel_d2eri3` and `kernel_dneri3` take unchanged for their own
spherical-Gamma inputs (`ssd2eri3_`, `ssd3eri3_`, `ssd4eri3_`): the weights
of all three are this kernel's.

ROUND-OFF against the Cartesian kernel over the Cartesian `M = U Ms Uᵀ`:
interpreted (test/test_kernel_eri3_deriv_spherical.py), every class at
`la + lb + lP <= 4` of `test_kernel_geri3.py`'s bases in both forms within
0.63 eps of the split-centre scale over `|U| |Ms| |U|ᵀ` (gate 16). Held
on a card by FreeBreakfast's
`experimental/rust/rhf_gradient` against PySCF's `df.grad.rhf` (cc-pVDZ,
cc-pVTZ with f, cc-pVDZ-acCD), which emits the ladder through (ff|i).

SEVERAL DENSITIES (`max_dens > 1`, `ssgeri3_{la}{lb}{lP}_d{max_dens}`,
FreeBreakfast#2773, #2780): the per-thread low-stack spherical form over
`n_dens` densities a launch, `1 <= n_dens <= max_dens` a parameter after
`n_atom`, `M[n_dens, n_ao, n_ao, n_aux]` in and `G[n_dens, n_atom, 3]`
out (each slab zeroed by the caller), `G[d]` the one-density kernel's
over `M[d]`. A consumer whose densities share the derivative integrals,
FreeBreakfast's MP2 Hessian contracting each coordinate's first-order
Gamma, pays for the tower, `U` and the nine derivative sums of each
element once instead of once a density. Per density the kernel keeps its
`Mq{d}` block, its weight `ww{d} = w wt{d}` and nine accumulators
`g{side}{k}_{d}`; each of the nine sums is formed once into `t{g}` and
added into every density's accumulator. The densities are unrolled to
`max_dens`, so the accumulators stay scalars, and a density `d >= 1`
past the launch's count is skipped behind a uniform `d < n_dens` branch
(its block not filled, its `ww{d}` 0, its `G` slab not touched); density
0 is unconditional. Every class takes the low-stack form, the unrolled
ones included: the unrolled form holds every weight per aux row, which
`max_dens` would multiply. The block-shared tower and the Cartesian `M`
refuse it. BITWISE the one-density low-stack kernel per density in the
interpreter (each term the same product in the same order;
test/test_kernel_eri3_deriv_spherical.py); a compiler may contract the
two forms' products differently. Prototype, standalone nvcc 13.0
`sm_86` / hipcc 7.2.4 `gfx1200` at six densities: no occupancy moved
(every kernel already at 255 registers, 8 waves a SIMD), the stack
(dd|f) 5,152 -> 6,560 B / 5,168 -> 7,808 B and lower for the classes
unrolled today; one launch over six densities took 0.26 to 0.46 of six
one-density launches on the RTX 3080 (FreeBreakfast docs/mp2_hessian.md).

    params  n_cell n_bra_rec n_aux_rec n_ao n_aux n_atom (I32)
            [n_dens (I32), SEVERAL DENSITIES alone]
            zeta_ab[n_bra_rec]  P XPA XPB[n_bra_rec, 3]  s_ab  ea_bra  eb_ket
            A[n_aux_rec, 3]  alpha[n_aux_rec]  s_aux[n_aux_rec]
            ab_rec0 ab_rec1 p_rec0 p_rec1 off_a off_b off_p
                atom_a atom_b atom_p [n_cell]  (I32)
            M[n_ao, n_ao, n_aux]                 the contracted tensor Gam
                ([n_dens, n_ao, n_ao, n_aux], SEVERAL DENSITIES)
            G[n_atom, 3]  (OUT, read and AtomicAdd-ed; [n_dens, n_atom, 3])

The arrays are `Eri3Class.arrays()`' (`s` as `s_aux`) plus
`host_df.eri3_records`' exponents and atoms.

A builder: vendor-neutral IR. It imports neither `ao/` nor `gradient.host_df`
(its witness) nor the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.eri.density_fit.kernel_metric import S_AUX
from felizjueves.gradient.kernel_g1e import (
    ATOMIC_REASON,
    ZEROED_G,
    Locals,
    axis_reader,
    derivative_reader,
)
from felizjueves.gradient.kernel_gk import (
    compact_extent,
    compact_index,
    tables_fragment,
)
from felizjueves.gradient.kernel_gmetric import (
    center_binds,
    center_cols,
    chunked_fold,
    launch_shape,
    reads,
    tower,
    unit,
)
from felizjueves.ir import (
    Assign,
    AtomicAdd,
    Barrier,
    Call,
    Const,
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
    LaneBroadcast,
    Lit,
    Note,
    Param,
    Scalar,
    Space,
    Stmt,
    Var,
    WarpReduce,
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
    "LOWSTACK_MIN_L",
    "MQ_ARRAY",
    "SphericalGamma",
    "ToSpherical",
    "slot_classes",
    "spherical_cell_weights",
    "bra_tables",
    "block_pairs",
    "build_geri3_kernel",
    "cartesian_of",
    "cell_weights",
    "geri3_lowstack",
    "geri3_name",
    "geri3_plan",
    "geri3_spec",
    "launch_shape",
]

CELL = "cell"  # one thread per (AO shell pair, aux shell)
BRA = "ib"  # the bra record, serial
KET = "ik"  # the aux record, serial inside the bra

_WEIGHTS = (
    "w_rq = M[a_i, b_j, P_q] + M[b_j, a_i, P_q] off the diagonal, "
    "M[a_i, a_j, P_q] on a diagonal shell pair: SUM_mnP M_mnP X_mnP "
    "exactly, for any M")


def geri3_spec(la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)` at derivative order 1, `Target.ERI3`."""
    return Spec(Operator.COULOMB, 1, (la, lb, lP), Target.ERI3)


def _class(cls: Spec | tuple[int, int, int]) -> tuple[int, int, int]:
    spec = cls if isinstance(cls, Spec) else geri3_spec(*cls)
    if spec.target is not Target.ERI3 or spec.derivative_order != 1:
        raise ValueError(f"{spec.key()} is not a d1 Target.ERI3 key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the gradient kernels take no levers")
    la, lb, lP = spec.am
    return la, lb, lP


def geri3_name(cls: Spec | tuple[int, int, int], *,
               spherical: bool = False, max_dens: int = 1) -> str:
    """The kernel name: `geri3_` and the three `l`s, `_`-separated once any
    is two digits (`kernel_eri3.eri3_name`'s rule); `ssgeri3_` for THE
    SPHERICAL-GAMMA INPUT; `_d{max_dens}` after it for SEVERAL DENSITIES."""
    am = _class(cls)
    sep = "_" if max(am) > 9 else ""
    stem = ("ssgeri3_" if spherical else "geri3_") + sep.join(map(str, am))
    return stem if max_dens == 1 else f"{stem}_d{max_dens}"


def geri3_plan(cls: Spec | tuple[int, int, int]) -> tuple[BatchDag, Order]:
    """The plan of the quartet `(la + 1, lb | lP, 0)`: the tower at
    `L + 1`."""
    la, lb, lP = _class(cls)
    (dag,) = plan(Spec(Operator.COULOMB, 0, (la + 1, lb, lP, 0),
                       Target.J)).dags
    return dag, schedule(dag)


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _fold(terms: list[Expr]) -> Expr:
    out = terms[0]
    for t in terms[1:]:
        out = _c(Fn.ADD, out, t)
    return out


def _plus(*vs: tuple[int, ...]) -> tuple[int, int, int]:
    return tuple(sum(v[d] for v in vs) for d in range(3))  # type: ignore[return-value]


def cell_weights(la: int, lb: int, lP: int) -> list[Stmt]:
    """`w{r}_{q}` per Cartesian pair `r` and aux row `q`, from `M`."""
    nb, nP = len(ef.cartesians(lb)), len(ef.cartesians(lP))
    rows = range(len(ef.block_rows(la, lb)))

    def m(i: Expr, j: Expr, q: int) -> Index:
        return Index("M", (i, j, _c(Fn.ADD, Var("op"), Lit(q))))

    def plus(base: str, k: int) -> Expr:
        return _c(Fn.ADD, Var(base), Lit(k))

    def off(r: int, q: int) -> Expr:
        i, j = divmod(r, nb)
        return _c(Fn.ADD, m(plus("oa", i), plus("ob", j), q),
                  m(plus("ob", j), plus("oa", i), q))

    names = [(r, q) for r in rows for q in range(nP)]
    if la != lb:
        return [Note(_WEIGHTS), *(Decl(f"w{r}_{q}", Scalar.F64, init=off(r, q))
                                  for r, q in names)]
    differ = _c(Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
                _c(Fn.LT, Var("ob"), Var("oa")))
    return [
        Note(_WEIGHTS),
        *(Decl(f"w{r}_{q}", Scalar.F64, init=Lit(0.0)) for r, q in names),
        If(differ,
           tuple(Assign(Var(f"w{r}_{q}"), off(r, q)) for r, q in names),
           tuple(Assign(Var(f"w{r}_{q}"), m(plus("oa", r // nb),
                                            plus("oa", r % nb), q))
                 for r, q in names)),
    ]


_SPHERICAL_WEIGHTS = (
    "SPHERICAL GAMMA: M is in real solid harmonics on all three indices; "
    "w_rq = SUM c^la[mu][a] c^lb[nu][b] c^lP[m][q] Ms[mu, nu, m] "
    "(aux_harmonics, nonzero terms only), Ms the weight rule on spherical "
    "slots: SUM_mnP M_mnP X_mnP over the Cartesian X carried to them")


def _sym_m(la: int, lb: int, nsb: int, nsP: int) -> tuple[
        list[Stmt], dict[tuple[int, int, int], str]]:
    """The cell's spherical weights `ms{mu}_{nu}_{m}` under the weight rule,
    `M[a, b] + M[b, a]` off the diagonal, `M[a, a']` on a diagonal pair,
    over spherical slots (THE SPHERICAL-GAMMA INPUT)."""
    nsa = 2 * la + 1

    def m(i: Expr, j: Expr, k: int) -> Index:
        return Index("M", (i, j, _c(Fn.ADD, Var("op"), Lit(k))))

    def plus(base: str, k: int) -> Expr:
        return _c(Fn.ADD, Var(base), Lit(k))

    def off(mu: int, nu: int, k: int) -> Expr:
        return _c(Fn.ADD, m(plus("oa", mu), plus("ob", nu), k),
                  m(plus("ob", nu), plus("oa", mu), k))

    keys = [(mu, nu, k) for mu in range(nsa) for nu in range(nsb)
            for k in range(nsP)]
    names = {key: "ms{}_{}_{}".format(*key) for key in keys}
    if la != lb:
        return [Decl(names[x], Scalar.F64, init=off(*x)) for x in keys], names
    differ = _c(Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
                _c(Fn.LT, Var("ob"), Var("oa")))
    return [
        *(Decl(names[x], Scalar.F64, init=Lit(0.0)) for x in keys),
        If(differ,
           tuple(Assign(Var(names[x]), off(*x)) for x in keys),
           tuple(Assign(Var(names[x]), m(plus("oa", x[0]), plus("oa", x[1]),
                                         x[2])) for x in keys)),
    ], names


def spherical_cell_weights(la: int, lb: int, lP: int) -> list[Stmt]:
    """`w{r}_{q}` per Cartesian pair `r` and Cartesian aux row `q`, carried
    from the spherical `M` (THE SPHERICAL-GAMMA INPUT): the unrolled form's
    `cell_weights`, the same names, so the rest of the kernel is unchanged."""
    ca, cb, cP = aux_harmonics(la), aux_harmonics(lb), aux_harmonics(lP)
    carts_a, carts_b = ef.cartesians(la), ef.cartesians(lb)
    nb, nP = len(carts_b), len(ef.cartesians(lP))
    nsb, nsP = 2 * lb + 1, 2 * lP + 1
    loads, ms = _sym_m(la, lb, nsb, nsP)
    out: list[Stmt] = [Note(_SPHERICAL_WEIGHTS), *loads]
    for r in range(len(carts_a) * nb):
        i, j = divmod(r, nb)
        for q in range(nP):
            terms: list[Expr] = []
            for mu, row_a in enumerate(ca):
                if row_a[i] == 0.0:
                    continue
                for nu, row_b in enumerate(cb):
                    if row_b[j] == 0.0:
                        continue
                    for k, row_p in enumerate(cP):
                        if row_p[q] == 0.0:
                            continue
                        c = row_a[i] * row_b[j] * row_p[q]
                        v: Expr = Var(ms[mu, nu, k])
                        terms.append(v if c == 1.0 else _mul(Lit(c), v))
            out.append(Decl(f"w{r}_{q}", Scalar.F64,
                            init=_fold(terms) if terms else Lit(0.0)))
    return out


def build_geri3_kernel(cls: Spec | tuple[int, int, int], *,
                       name: str | None = None,
                       lowstack: bool | None = None,
                       compact: bool = False,
                       shared: bool = False,
                       spherical: bool = False,
                       max_dens: int = 1) -> Kernel:
    """The three-center gradient kernel of one class (module docstring).

    `cls` is a d1 `Target.ERI3` `Spec` or `(la, lb, lP)`. `lowstack` picks
    the form: `None` (the default) is `geri3_lowstack(cls)` (THE LOW-STACK
    FORM), `True` / `False` force it. The name, parameters, launch and `G`
    contract are the same in both. `compact=True` stores the low-stack
    form's bra tables COMPACT (#1265, module docstring); the unrolled form
    refuses it. `shared=True` is THE BLOCK-SHARED TOWER (#779, module
    docstring): the block's threads take its cells one at a time, the
    compact bra tables, the tower `R` and the aux tables in SHARED memory;
    it needs `compact=True`. `spherical=True` reads `M` in real solid
    harmonics on all three indices (THE SPHERICAL-GAMMA INPUT, `ssgeri3_`),
    in either form. `max_dens > 1` is SEVERAL DENSITIES (module
    docstring): the kernel takes `n_dens`, from 1 to `max_dens`, densities
    `M[d]` into as many `G[d]`, in the per-thread low-stack spherical form
    alone, which it then picks for every class."""
    la, lb, lP = _class(cls)
    if lowstack is None:
        lowstack = max_dens > 1 or geri3_lowstack((la, lb, lP))
    if compact and not lowstack:
        raise ValueError(f"{geri3_name((la, lb, lP))}: compact tables are "
                         "the low-stack form's alone")
    if shared and not (lowstack and compact):
        raise ValueError(f"{geri3_name((la, lb, lP))}: the block-shared "
                         "tower is the low-stack form's alone, over compact "
                         "tables")
    if max_dens < 1:
        raise ValueError(f"{geri3_name((la, lb, lP))}: max_dens is at "
                         f"least 1, not {max_dens}")
    if max_dens > 1 and not (spherical and lowstack and not shared):
        raise ValueError(f"{geri3_name((la, lb, lP))}: several densities "
                         "are the per-thread low-stack spherical form's "
                         "alone")
    if name is None:
        name = geri3_name((la, lb, lP), spherical=spherical,
                          max_dens=max_dens)
    if lowstack:
        return _build_lowstack((la, lb, lP), name, compact, spherical,
                               shared, max_dens)
    Lab = la + lb
    dag, order = geri3_plan((la, lb, lP))
    fP = ef.center_fragment(lP)
    rowsB, rowsP = ef.block_rows(la, lb), ef.cartesians(lP)
    nP = len(rowsP)
    odd = lP % 2 == 1  # (-1)^{|tau|}, one sign for the class
    ib, ik, cell = Var(BRA), Var(KET), Var(CELL)
    ts0, ts1 = hermite_targets(Lab), hermite_targets(Lab + 1)
    index1 = {t: n for n, t in enumerate(ts1)}

    # --- the bra side: per-axis E one up, the weighted densities -------------
    E = axis_reader(la + 1, lb + 1)
    pool = Locals()
    dA = derivative_reader(E, pool, "A")
    dB = derivative_reader(E, pool, "B")

    def prod(f: list[Expr]) -> Expr:
        return _mul(_mul(f[0], f[1]), f[2])

    dens: list[Stmt] = []
    H0: dict[tuple[int, int], str] = {}  # (q, n over ts0) -> name
    HD: dict[tuple[str, int, int], str] = {}  # (side k, q, n over ts1)
    for q in range(nP):
        for n, t in enumerate(ts0):
            terms = [_mul(Var(f"w{r}_{q}"), prod([E(d, a[d], b[d], t[d])
                                                  for d in range(3)]))
                     for r, (a, b) in enumerate(rowsB)
                     if all(t[d] <= a[d] + b[d] for d in range(3))]
            if terms:
                H0[q, n] = f"H0q{q}_{n}"
                dens.append(Decl(H0[q, n], Scalar.F64, init=_fold(terms)))
    for side, D in (("A", dA), ("B", dB)):
        for k in range(3):
            for q in range(nP):
                for n, t in enumerate(ts1):
                    terms = []
                    for r, (a, b) in enumerate(rowsB):
                        top = [a[d] + b[d] + (d == k) for d in range(3)]
                        if any(t[d] > top[d] for d in range(3)):
                            continue
                        f = [D(d, a[d], b[d], t[d]) if d == k
                             else E(d, a[d], b[d], t[d]) for d in range(3)]
                        terms.append(_mul(Var(f"w{r}_{q}"), prod(f)))
                    if terms:
                        HD[f"{side}{k}", q, n] = f"H{side}{k}q{q}_{n}"
                        dens.append(Decl(HD[f"{side}{k}", q, n], Scalar.F64,
                                         init=_fold(terms)))

    # --- the aux side: u_t,q and the nine sums --------------------------------
    need: set[tuple[int, int]] = {(n, q) for (_, q, n) in HD}
    for (q, n) in H0:
        for k in range(3):
            need.add((index1[_plus(ts0[n], unit(k))], q))
    inner: list[Stmt] = []
    for n, q in sorted(need, key=lambda x: (x[1], x[0])):
        inner.append(Decl(f"u{n}_{q}", Scalar.F64, init=_fold([
            _mul(Var(node_name((_plus(ts1[n], tau), 0))),
                 Index("Eket", (Lit(q), Lit(j))))
            for j, tau in center_cols(rowsP[q], lP)])))
    wanted: set[str] = set()
    for st in inner:
        wanted |= reads(st.init)
    plus_ab, minus_ab = (Fn.SUB, Fn.ADD) if odd else (Fn.ADD, Fn.SUB)
    contract: list[Stmt] = []
    for side in "AB":
        for k in range(3):
            terms = [_mul(Var(HD[f"{side}{k}", q, n]), Var(f"u{n}_{q}"))
                     for (s, q, n) in HD if s == f"{side}{k}"]
            g = Var(f"g{side}{k}")
            links, total = chunked_fold(terms, f"s{side}{k}")
            contract += links
            contract.append(Assign(g, _c(plus_ab, g,
                                         _mul(Var("w"), total))))
    for k in range(3):
        terms = [_mul(Var(H0[q, n]),
                      Var(f"u{index1[_plus(ts0[n], unit(k))]}_{q}"))
                 for (q, n) in H0]
        g = Var(f"gC{k}")
        links, total = chunked_fold(terms, f"sC{k}")
        contract += links
        contract.append(Assign(g, _c(minus_ab, g,
                                     _mul(Var("w"), total))))

    ket_body: tuple[Stmt, ...] = (
        Decl("aq", Scalar.F64, init=Index("alpha", (ik,))),
        *(Decl(nm, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                       Index("A", (ik, Lit(d)))))
          for d, nm in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var(ef.ZETA), Var("aq")),
            _c(Fn.ADD, Var(ef.ZETA), Var("aq"))))),
        Note(f"[t+tau]^(0) by the plan's DAG for the quartet ({la + 1},{lb}|"
             f"{lP},0) at L + 1 = {Lab + lP + 1}, the targets no u reads "
             "dropped with everything only they read"),
        *tower(order, dag, wanted),
        Decl("Eket", Scalar.F64, (Lit(nP), Lit(len(hermite_targets(lP))))),
        Inline(fP, center_binds(fP, Var("aq"), "Eket")),
        Note("u_t,q = SUM_tau [t+tau] Eket_q,tau over the live tau"),
        *inner,
        Decl("w", Scalar.F64, init=_mul(Var("sb"), Index(S_AUX, (ik,)))),
        Note(f"gA, gB {'-' if odd else '+'}= w SUM H(dE)_t u_t (the Cartesian "
             f"rule); gC {'+' if odd else '-'}= w SUM H0_t u_(t+1_k) (the "
             f"Hermite shift); (-1)^|tau| = (-1)^{lP} on every live tau"),
        *contract,
    )
    binds: dict[str, Expr] = {ef.ZETA: Var(ef.ZETA),
                              ef.HALF_INV_ZETA: Var("hiz")}
    for d in range(3):
        binds[Factor.pa(d).name_in_kernel] = Index("XPA", (ib, Lit(d)))
        binds[Factor.pb(d).name_in_kernel] = Index("XPB", (ib, Lit(d)))
    for arr in ef.AXIS_ARRAYS:
        binds[arr] = Var(arr)
    n_tab = ef.axis_table_extent(la + 1, lb + 1)
    bra_body: tuple[Stmt, ...] = (
        Decl(ef.ZETA, Scalar.F64, init=Index("zeta_ab", (ib,))),
        Note("hiz = 1/(2 zeta), not `half_inv_zeta`: the aux fragment binds "
             "that name"),
        Decl("hiz", Scalar.F64, init=_c(Fn.DIV, Lit(0.5), Var(ef.ZETA))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        Decl("sb", Scalar.F64, init=Index("s_ab", (ib,))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_bra", (ib,)))),
        Decl("eb2", Scalar.F64, init=_mul(Lit(2.0), Index("eb_ket", (ib,)))),
        Note(f"the undressed per-axis E^{{ij}}_t, i <= {la + 1}, j <= "
             f"{lb + 1}: one index above the class on each side, for the "
             "derivative rule"),
        *(Decl(arr, Scalar.F64, (Lit(n_tab),)) for arr in ef.AXIS_ARRAYS),
        Inline(ef.axis_tables_fragment(la + 1, lb + 1), binds),
        Note("the derivative factors, each declared where first read"),
        *pool.decls,
        Note("the weighted Hermite densities of this bra record, per aux row"),
        *dens,
        For(KET, Var("p0"), Var("p1"), Lit(1), ket_body),
    )
    scatter: list[Stmt] = [Note(ATOMIC_REASON)]
    for side, atom in (("A", "aa"), ("B", "ab"), ("C", "ap")):
        for k in range(3):
            scatter.append(AtomicAdd(Index("G", (Var(atom), Lit(k))),
                                     Var(f"g{side}{k}")))
    per_cell: tuple[Stmt, ...] = (
        Decl("b0", Scalar.I32, init=Index("ab_rec0", (cell,))),
        Decl("b1", Scalar.I32, init=Index("ab_rec1", (cell,))),
        Decl("p0", Scalar.I32, init=Index("p_rec0", (cell,))),
        Decl("p1", Scalar.I32, init=Index("p_rec1", (cell,))),
        Decl("oa", Scalar.I32, init=Index("off_a", (cell,))),
        Decl("ob", Scalar.I32, init=Index("off_b", (cell,))),
        Decl("op", Scalar.I32, init=Index("off_p", (cell,))),
        Decl("aa", Scalar.I32, init=Index("atom_a", (cell,))),
        Decl("ab", Scalar.I32, init=Index("atom_b", (cell,))),
        Decl("ap", Scalar.I32, init=Index("atom_p", (cell,))),
        *(spherical_cell_weights(la, lb, lP) if spherical
          else cell_weights(la, lb, lP)),
        *(Decl(f"g{s}{k}", Scalar.F64, init=Lit(0.0))
          for s in "ABC" for k in range(3)),
        Note("the bra records of the cell's shell pair, serially"),
        For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),
        *scatter,
    )
    body: tuple[Stmt, ...] = (
        Note(f"gradient of the three-center DF integral, class (la, lb, lP) "
             f"= ({la}, {lb}, {lP}): G[A, k] += SUM_mnP M_mnP d(mn|P)/dR_"
             "{A,k} (felizjueves.gradient)"),
        Note(ZEROED_G),
        Note("launch: one thread per (AO shell pair, aux shell) cell"),
        Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
    )
    return Kernel(name, _params(), body)


def _params(max_dens: int = 1) -> tuple[Param, ...]:
    """The parameter list, the same in both forms (module docstring); with
    `max_dens > 1` (SEVERAL DENSITIES) `n_dens` after `n_atom`, and `M` and
    `G` one slab a density."""

    def f64(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.I32, array=True, shape=shape)

    ncell, nbra, naux_rec = Var("n_cell"), Var("n_bra_rec"), Var("n_aux_rec")
    nao, naux, nat = Var("n_ao"), Var("n_aux"), Var("n_atom")
    many = max_dens > 1
    nd = Var("n_dens")
    return (
        Param("n_cell", Scalar.I32),
        Param("n_bra_rec", Scalar.I32),
        Param("n_aux_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        Param("n_aux", Scalar.I32),
        Param("n_atom", Scalar.I32),
        *((Param("n_dens", Scalar.I32),) if many else ()),
        f64("zeta_ab", (nbra,)),
        f64("P", (nbra, Lit(3))),
        f64("XPA", (nbra, Lit(3))),
        f64("XPB", (nbra, Lit(3))),
        f64("s_ab", (nbra,)),
        f64("ea_bra", (nbra,)),
        f64("eb_ket", (nbra,)),
        f64("A", (naux_rec, Lit(3))),
        f64("alpha", (naux_rec,)),
        f64(S_AUX, (naux_rec,)),
        *(i32(n, (ncell,)) for n in ("ab_rec0", "ab_rec1", "p_rec0",
                                     "p_rec1", "off_a", "off_b", "off_p",
                                     "atom_a", "atom_b", "atom_p")),
        f64("M", (nd, nao, nao, naux) if many else (nao, nao, naux)),
        Param("G", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(nd, nat, Lit(3)) if many else (nat, Lit(3))),
    )


# ---------------------------------------------------------------------------
# The low-stack form (#613)
# ---------------------------------------------------------------------------

# every class from L = la + lb + lP = 5 (#613): the smallest L with an
# inadmissible unrolled class (data/measured/df_grad_lowstack.json)
LOWSTACK_MIN_L = 5
R_ARRAY = "R"  # [r]^(0) of one (bra, aux) pair, hermite_targets(L + 1) order
U_ARRAY = "U"  # SUM_tau [t+tau] E^q_tau of one aux row q, |t| <= la + lb + 1
AUX_TABLES = ("Cx", "Cy", "Cz")  # the aux record's single-center tables

LOWSTACK_NOTE = (
    "LOW-STACK (#613): the bra's per-axis E tables one index up in place of "
    "the weighted densities, [r]^(0) into a local R as it forms, U[t] of one "
    "aux row, and each element's nine derivative terms as rolled sums over "
    "the tables, its weight read from M where it is used: no per-record "
    "density and no per-cell weight is held")


def geri3_lowstack(cls: Spec | tuple[int, int, int]) -> bool:
    """THE SELECTION RULE (#613): True when `la + lb + lP >=
    LOWSTACK_MIN_L`; there `build_geri3_kernel` emits the low-stack form by
    default. False below, where the unrolled text is unchanged."""
    return sum(_class(cls)) >= LOWSTACK_MIN_L


def _iadd(x: Expr, y: Expr) -> Expr:
    return _c(Fn.ADD, x, y)


def bra_tables(la_t: int, lb_t: int, compact: bool):
    """The low-stack bra's per-axis tables at `(la_t, lb_t)`: the fragment
    filling `Ex Ey Ez`, their extent, and `e_fragment.rolled_e_sum` reading
    them. `compact` keeps only the reachable `E^{ij}_t`, `t <= i + j`
    (`kernel_gk.tables_fragment` at `kernel_gk.compact_index`, #1265): the
    same values summed in the same order, so the two agree BITWISE."""
    if not compact:
        return (ef.axis_tables_fragment(la_t, lb_t),
                ef.axis_table_extent(la_t, lb_t), ef.rolled_e_sum)

    def index(i: Expr, j: Expr, t: Expr) -> Expr:
        return compact_index(i, j, t, lb_t)

    def e_sum(*args, **kw) -> tuple[Stmt, ...]:
        return ef.rolled_e_sum(*args, index=index, **kw)

    return (tables_fragment(la_t, lb_t, ef.AXIS_ARRAYS),
            compact_extent(la_t, lb_t), e_sum)


class ToSpherical:
    """`aux_harmonics(l)` transposed, as `ir.Const` CSR tables keyed by the
    Cartesian row (THE SPHERICAL-GAMMA INPUT, the low-stack form):
    `{kernel}_sc{l}_off` (I32, `ncart + 1`: Cartesian `i`'s terms are
    `off[i] .. off[i+1]`), `..._idx` (I32, the harmonic `m + l`) and
    `..._val` (F64, `c[m][i]`), each row's nonzero terms in harmonic order.
    In global memory (`Const(global_memory=True)`, #766): a separately
    compiled library's units share one 64 KiB constant bank, which three
    families of 70 classes' tables overflowed (FreeBreakfast#2151). Named
    after the kernel, as when they were `__constant__` with external
    linkage, so no two units' tables share a name either way."""

    def __init__(self, kernel: str) -> None:
        self.kernel = kernel
        self.tables: dict[str, Const] = {}

    def at(self, l: int, part: str, k: Expr) -> Index:  # noqa: E741
        n = f"{self.kernel}_sc{l}_{part}"
        if n not in self.tables:
            c = aux_harmonics(l)
            rows = [[(mu, col[i]) for mu, col in enumerate(c) if col[i] != 0.0]
                    for i in range(len(ef.cartesians(l)))]
            flat = [t for row in rows for t in row]
            off, acc = [0], 0
            for row in rows:
                acc += len(row)
                off.append(acc)
            vals = {"off": tuple(off), "idx": tuple(m for m, _ in flat),
                    "val": tuple(float(v) for _, v in flat)}[part]
            self.tables[n] = Const(n, Scalar.F64 if part == "val"
                                   else Scalar.I32, vals, global_memory=True)
        return Index(n, (k,))

    def row_sum(self, l: int, row: Expr, term, acc: str,  # noqa: E741
                tag: str) -> tuple[Stmt, ...]:
        """`acc = SUM_k val[k] term(idx[k])` over Cartesian `row`'s terms."""
        k = Var(f"{tag}_k")
        return (Decl(acc, Scalar.F64, init=Lit(0.0)),
                For(k.name, self.at(l, "off", row),
                    self.at(l, "off", _iadd(row, Lit(1))), Lit(1),
                    (Assign(Var(acc), _iadd(Var(acc), _mul(
                        self.at(l, "val", k), term(self.at(l, "idx", k))))),)))

    def consts(self) -> tuple[Const, ...]:
        return tuple(self.tables.values())


MQ_ARRAY = "Mq"  # one Cartesian aux row's spherical (mu, nu) weights


class SphericalGamma:
    """THE SPHERICAL-GAMMA INPUT of a low-stack, per-element three-center
    kernel (`geri3`'s low-stack form, and `kernel_d2eri3`'s and
    `kernel_dneri3`'s, which take the same weights): `M` in real solid
    harmonics on all three indices at spherical `oa`, `ob`, `op`, carried
    per Cartesian aux row `rq` to a local `(2la+1)(2lb+1)` block `Mq`
    (`fill`) and per Cartesian element `(ra, rb)` to its weight `wt`
    (`weight`), by the CSR tables of `ToSpherical`, named after the
    kernel. The kernel declares `cell_decls()` once per cell (after `oa`,
    `ob`), `mq_decl()` among its locals, `fill()` after `rq` and `weight()`
    in place of its Cartesian weight, and passes `consts()`."""

    def __init__(self, kernel: str, la: int, lb: int,  # noqa: E741
                 lP: int, dens: int | None = None,
                 tabs: ToSpherical | None = None) -> None:
        self.tabs = tabs or ToSpherical(kernel)
        self.la, self.lb, self.lP = la, lb, lP
        self.nsa, self.nsb = 2 * la + 1, 2 * lb + 1
        # SEVERAL DENSITIES (#2773): `M[d, ...]`, its block `Mq{d}`, its
        # weight `wt{d}`; `None` is the one-density kernel's text, unchanged.
        self.dens = dens
        self.mq = MQ_ARRAY if dens is None else f"{MQ_ARRAY}{dens}"
        self.wt = "wt" if dens is None else f"wt{dens}"

    def ms_at(self, mu: Expr, nu: Expr, k: Expr) -> Expr:
        """The weight rule on spherical slots: `M[a, b] + M[b, a]`, its
        second term scaled by `fd` (0 on a diagonal pair) when `la == lb`."""
        def at(i: Expr, j: Expr) -> Index:
            sub = (i, j, _iadd(Var("op"), k))
            if self.dens is not None:
                sub = (Lit(self.dens), *sub)
            return Index("M", sub)
        a, b = _iadd(Var("oa"), mu), _iadd(Var("ob"), nu)
        mirror: Expr = at(b, a)
        if self.la == self.lb:
            mirror = _mul(Var("fd"), mirror)
        return _iadd(at(a, b), mirror)

    def mq_at(self, mu: Expr, nu: Expr) -> Index:
        return Index(self.mq, (_iadd(_mul(mu, Lit(self.nsb)), nu),))

    def fill(self) -> tuple[Stmt, ...]:
        """`Mq[mu nsb + nu] = SUM_m c^lP[m][q] Ms[mu, nu, m]`, once per
        Cartesian aux row `rq` of a (bra, aux) record pair."""
        mu, nu = Var("smu"), Var("snu")
        if self.lP <= 1:
            inner: tuple[Stmt, ...] = (Assign(self.mq_at(mu, nu),
                                              self.ms_at(mu, nu, Var("rq"))),)
        else:
            inner = (*self.tabs.row_sum(self.lP, Var("rq"),
                                        lambda m: self.ms_at(mu, nu, m),
                                        "mqs", "kq"),
                     Assign(self.mq_at(mu, nu), Var("mqs")))
        return (Note("SPHERICAL GAMMA: Mq[mu, nu] = SUM_m c^lP[m][q] "
                     "Ms[mu, nu, m], this aux row's spherical bra weights"),
                For(mu.name, Lit(0), Lit(self.nsa), Lit(1), (
                    For(nu.name, Lit(0), Lit(self.nsb), Lit(1), inner),)))

    def weight(self) -> tuple[Stmt, ...]:
        """`wt = SUM c^la[mu][a] c^lb[nu][b] Mq[mu, nu]`, the Cartesian
        element's weight from this aux row's spherical block."""
        ra, rb = Var("ra"), Var("rb")
        tabs, la, lb = self.tabs, self.la, self.lb

        def over_b(mu: Expr, acc: str) -> tuple[Stmt, ...]:
            if lb <= 1:
                return (Decl(acc, Scalar.F64, init=self.mq_at(mu, rb)),)
            return tabs.row_sum(lb, rb, lambda nu: self.mq_at(mu, nu), acc,
                                "kb")

        wt = self.wt
        if la <= 1:
            return over_b(ra, wt)
        ka = Var("ka_k")
        return (Decl(wt, Scalar.F64, init=Lit(0.0)),
                For(ka.name, tabs.at(la, "off", ra),
                    tabs.at(la, "off", _iadd(ra, Lit(1))), Lit(1), (
                        *over_b(tabs.at(la, "idx", ka), "wb"),
                        Assign(Var(wt), _iadd(Var(wt), _mul(
                            tabs.at(la, "val", ka), Var("wb")))),)))

    def cell_decls(self) -> tuple[Stmt, ...]:
        """The note, and `fd` (1 off the diagonal, 0 on a diagonal pair)
        when `la == lb`."""
        out: tuple[Stmt, ...] = (Note(_SPHERICAL_WEIGHTS),)
        if self.la == self.lb:
            differ_at = _c(Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
                           _c(Fn.LT, Var("ob"), Var("oa")))
            out += (Decl("fd", Scalar.F64, init=Lit(0.0)),
                    If(differ_at, (Assign(Var("fd"), Lit(1.0)),)))
        return out

    def mq_decl(self) -> Decl:
        return Decl(self.mq, Scalar.F64, (Lit(self.nsa * self.nsb),))

    def consts(self) -> tuple[Const, ...]:
        return self.tabs.consts()


def cartesian_of(tag: str, l: int, i: Expr,  # noqa: E741
                 names: tuple[str, str, str]) -> tuple[Stmt, ...]:
    """The row at `i` in `cartesians(l)` (`e_fragment.cartesian_loops`'
    order, without the loops): `{tag}_u` the number of `k` in `1..l` with
    `k (k + 1) / 2 <= i`, `{tag}_w = i - u (u + 1) / 2`, and the three
    components `l - u`, `u - w`, `w` as the I32 locals `names`, so
    `e_fragment.cartesian_index(tag)` reads `i` back."""
    u, w = Var(f"{tag}_u"), Var(f"{tag}_w")
    count: Expr = Lit(0)
    for k in range(1, l + 1):
        count = _iadd(count, _c(Fn.LT, Lit(k * (k + 1) // 2 - 1), i))
    cx, cy, cz = names
    return (
        Decl(u.name, Scalar.I32, init=count),
        Decl(w.name, Scalar.I32, init=_c(Fn.SUB, i, _c(
            Fn.DIV, _mul(u, _iadd(u, Lit(1))), Lit(2)))),
        Decl(cx, Scalar.I32, init=_c(Fn.SUB, Lit(l), u)),
        Decl(cy, Scalar.I32, init=_c(Fn.SUB, u, w)),
        Decl(cz, Scalar.I32, init=w),
    )


# ---------------------------------------------------------------------------
# The block-shared tower (#779)
# ---------------------------------------------------------------------------

ITEM = "it"  # the item a thread is on, strided by the block's width
BLOCK_CELL = "c_i"  # the block's cell a step of its cell loop is on
UNIT = "su"  # a pair's shared-memory units: the tower, the bra tables

BLOCK_NOTE = (
    "BLOCK-SHARED TOWER (#779): the block's threads take its cells (one "
    "thread a cell at launch) one at a time; per record pair one thread "
    "forms the tower R and the aux tables, and on a bra record's first pair "
    "another its compact tables, into SHARED memory; between two barriers "
    "the threads take the pair's items, strided by the block's width")


def slot_classes(l: int, spherical: bool  # noqa: E741
                 ) -> tuple[tuple[int, ...], ...]:
    """THE BLOCK-SHARED TOWER's split of `cartesians(l)` (#779,
    `kernel_xeri3`'s items): the Cartesian rows, ascending, in classes
    no harmonic slot spans, so one thread owning a class's rows owns
    every slot they reach. Cartesian: each row its own class. Spherical:
    the connected components of `aux_harmonics(l)`'s nonzero pattern
    (the rows sharing a harmonic, transitively), at most four for any `l`
    (the rows' parity patterns)."""
    n = len(ef.cartesians(l))
    if not spherical or l <= 1:
        return tuple((i,) for i in range(n))
    root = list(range(n))

    def find(i: int) -> int:
        while root[i] != i:
            i = root[i]
        return i

    for row in aux_harmonics(l):
        hit = [i for i, c in enumerate(row) if c != 0.0]
        for i in hit[1:]:
            root[find(i)] = find(hit[0])
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return tuple(sorted(tuple(g) for g in groups.values()))


def block_cells(per_cell: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """THE BLOCK-SHARED TOWER's cell loop: the cells `BLOCK_X BLOCK_DIM_X
    ..` that the one-thread-a-cell launch hands the block, ONE AT A TIME,
    every thread of the block on each (`cell` declared, block-uniform), so
    the launch, grid and block are the per-thread form's."""
    width = Call(Fn.BLOCK_DIM_X)
    return (
        Decl("c_0", Scalar.I32, init=_mul(Call(Fn.BLOCK_X), width)),
        Decl("c_n", Scalar.I32, init=_c(Fn.SUB, Var("n_cell"), Var("c_0"))),
        If(_c(Fn.LT, width, Var("c_n")), (Assign(Var("c_n"), width),)),
        Note("every thread of the block on each of the block's cells in "
             "turn"),
        For(BLOCK_CELL, Lit(0), Var("c_n"), Lit(1), (
            Decl(CELL, Scalar.I32, init=_iadd(Var("c_0"), Var(BLOCK_CELL))),
            *per_cell,
        )),
    )


def block_pairs(n_items: Expr, n_inner: int, bra_head: tuple[Stmt, ...],
                pair_head: tuple[Stmt, ...], tables: tuple[Stmt, ...],
                pair: tuple[Stmt, ...],
                item: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """THE BLOCK-SHARED TOWER's record pairs of one cell, `ib` outer, `ik`
    inner, as warp- and block-uniform loops. Every thread runs `bra_head`
    per bra record and `pair_head` per pair (the per-record scalars); per
    pair the units `su` strided over the threads -- `pair` (the tower and
    the aux tables into shared memory) always, `tables` (the bra tables)
    on the bra record's first pair -- then a `Barrier`; the pair's
    `n_items` items `it`, strided over the threads, each split `it = o
    n_inner + i` (`it_o`, `it_i`) before `item`; a closing `Barrier`, so
    the next pair's writes follow every read of this one."""
    lane, width = Call(Fn.THREAD_X), Call(Fn.BLOCK_DIM_X)
    it = Var(ITEM)
    return (
        For(BRA, Var("b0"), Var("b1"), Lit(1), (
            *bra_head,
            For(KET, Var("p0"), Var("p1"), Lit(1), (
                *pair_head,
                Decl("n_su", Scalar.I32, init=_iadd(Lit(1), _c(
                    Fn.LT, Var(KET), _iadd(Var("p0"), Lit(1))))),
                For(UNIT, lane, Var("n_su"), width, (
                    If(_c(Fn.LT, Var(UNIT), Lit(1)), pair, tables),)),
                Barrier(),
                For(ITEM, lane, n_items, width, (
                    Decl("it_o", Scalar.I32, init=_c(Fn.DIV, it,
                                                     Lit(n_inner))),
                    Decl("it_i", Scalar.I32, init=_c(Fn.SUB, it, _mul(
                        Var("it_o"), Lit(n_inner)))),
                    *item,
                )),
                Barrier(),
            )),
        )),
    )


def _build_lowstack(am: tuple[int, int, int], name: str | None,
                    compact: bool = False, spherical: bool = False,
                    shared: bool = False, max_dens: int = 1) -> Kernel:
    """`build_geri3_kernel`'s kernel with no density and no weight held
    (module docstring, THE LOW-STACK FORM): the same parameters, launch and
    `G` contract. `compact` stores the bra tables compact (#1265); `shared`
    is THE BLOCK-SHARED TOWER (#779); `max_dens > 1` SEVERAL DENSITIES."""
    la, lb, lP = am
    Lab = la + lb
    L1 = Lab + lP + 1  # the tower's order
    dag, order = geri3_plan(am)
    fB, n_tab, e_sum = bra_tables(la + 1, lb + 1, compact)
    fP = ef.center_tables_fragment(lP)
    odd = lP % 2 == 1
    cell, ib, ik = Var(CELL), Var(BRA), Var(KET)
    targets = frozenset(_plus(t, tau) for t in hermite_targets(Lab + 1)
                        for q in ef.cartesians(lP)
                        for _, tau in center_cols(q, lP))
    tw = store_targets(tower(order, dag, {node_name((r, 0)) for r in targets}),
                       targets, L1, R_ARRAY)
    plus_ab, minus_ab = (Fn.SUB, Fn.ADD) if odd else (Fn.ADD, Fn.SUB)
    space = Space.SHARED if shared else Space.LOCAL

    def u_read(h: Expr) -> Expr:
        return Index(U_ARRAY, (h,))

    def m_at(i: Expr, j: Expr) -> Index:
        return Index("M", (i, j, _iadd(Var("op"), Var("rq"))))

    name = name or geri3_name(am, spherical=spherical)
    sg = SphericalGamma(name, la, lb, lP)
    many = max_dens > 1
    n_dens = max_dens
    sgs = ([SphericalGamma(name, la, lb, lP, d, sg.tabs)
            for d in range(n_dens)] if many else [sg])

    def gname(s_: str, k: int, d: int) -> str:
        return f"g{s_}{k}_{d}" if many else f"g{s_}{k}"

    def live(d: int, stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        """`stmts` of density `d`, behind `d < n_dens` past the first,
        which every launch has (SEVERAL DENSITIES)."""
        if d == 0:
            return stmts
        return (If(_c(Fn.LT, Lit(d), Var("n_dens")), stmts),)

    def density_weight(d: int, g_: SphericalGamma) -> tuple[Stmt, ...]:
        """`ww{d} = w wt{d}`, density `d`'s weight of the element; 0 for a
        density past the launch's count."""
        ww = Var(f"ww{d}")
        if d == 0:
            return (*g_.weight(),
                    Decl(ww.name, Scalar.F64, init=_mul(Var("w"),
                                                         Var(g_.wt))))
        return (Decl(ww.name, Scalar.F64, init=Lit(0.0)),
                *live(d, (*g_.weight(),
                          Assign(ww, _mul(Var("w"), Var(g_.wt))))))

    def u_rows(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        """`rq`, the spherical block (`Mq`) and `U` of the aux row `q`."""
        def u_of(t: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def r_at(tau: tuple[Expr, Expr, Expr]) -> Expr:
                return Index(R_ARRAY, (ef.hermite_index(tuple(
                    _iadd(t[d], tau[d]) for d in range(3))),))
            return (*ef.rolled_center_sum(lP, q, r_at, "u", tag="c",
                                          arrays=AUX_TABLES),
                    Assign(Index(U_ARRAY, (ef.hermite_index(t),)), Var("u")))

        return (
            Decl("rq", Scalar.I32, init=ef.cartesian_index("q")),
            *(st for d, g_ in enumerate(sgs) if spherical
              for st in (live(d, g_.fill()) if many else g_.fill())),
            Note("U[t] = SUM_tau [t+tau]^(0) E^q_tau over the live tau of "
                 "this aux row, for every |t| <= la + lb + 1: once per (t, q)"),
            ef.hermite_loops(Lab + 1, u_of, tag="h"),
            Note(f"per element (a, b, q), weight wt from M: gA_k "
                 f"{'-' if odd else '+'}= w wt SUM_t (dA_k E^{{ab}})_t U[t] "
                 "(the Cartesian rule, 2 alpha E^{a+1_k,b} - a_k E^{a-1_k,b}"
                 f"), gB likewise, gC_k {'+' if odd else '-'}= w wt SUM_t "
                 "E^{ab}_t U[t + 1_k] (the Hermite shift), each rolled over "
                 f"the per-axis tables; (-1)^|tau| = (-1)^{lP} on every live "
                 "tau"),
        )

    def row(a: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        def elem(b: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            m, n = _iadd(Var("oa"), Var("ra")), _iadd(Var("ob"), Var("rb"))
            off = _iadd(m_at(m, n), m_at(n, m))
            if many:
                # a density past the launch's count keeps `ww{d} = 0`
                weight = tuple(st for d, g_ in enumerate(sgs)
                               for st in density_weight(d, g_))
            elif spherical:
                weight = sg.weight()
            elif la != lb:
                weight: tuple[Stmt, ...] = (
                    Decl("wt", Scalar.F64, init=off),)
            else:
                weight = (
                    Decl("wt", Scalar.F64, init=Lit(0.0)),
                    If(Var("differ"), (Assign(Var("wt"), off),),
                       (Assign(Var("wt"), m_at(m, _iadd(
                           Var("oa"), Var("rb")))),)),
                )
            out: list[Stmt] = [
                Decl("rb", Scalar.I32, init=ef.cartesian_index("b")),
                *weight,
                *(() if many else
                  (Decl("ww", Scalar.F64, init=_mul(Var("w"), Var("wt"))),)),
            ]

            def add(g: str, op: Fn, term: Expr) -> list[Stmt]:
                if not many:
                    return [Assign(Var(g), _c(op, Var(g),
                                              _mul(Var("ww"), term)))]
                return [Decl(f"t{g}", Scalar.F64, init=term),
                        *(Assign(Var(f"{g}_{d}"), _c(
                            op, Var(f"{g}_{d}"),
                            _mul(Var(f"ww{d}"), Var(f"t{g}"))))
                          for d in range(n_dens))]
            for side, ab, two in (("A", a, "ea2"), ("B", b, "eb2")):
                for k in range(3):
                    def moved(by: int, ab=ab, k=k) -> tuple[Expr, ...]:
                        step = (_iadd(ab[k], Lit(1)) if by > 0
                                else _c(Fn.SUB, ab[k], Lit(1)))
                        return tuple(step if d == k else ab[d]
                                     for d in range(3))
                    up, lo = moved(1), moved(-1)
                    ra_, rb_ = (up, b) if side == "A" else (a, up)
                    la_, lb_ = (lo, b) if side == "A" else (a, lo)
                    hi, dn = f"h{side}{k}", f"l{side}{k}"
                    out += [
                        *e_sum(la + 1, lb + 1, ra_, rb_,
                               u_read, hi, tag=f"p{side}{k}"),
                        Decl(dn, Scalar.F64, init=Lit(0.0)),
                        If(_c(Fn.LT, Lit(0), ab[k]), (
                            *e_sum(la + 1, lb + 1, la_, lb_,
                                   u_read, f"m{side}{k}",
                                   tag=f"q{side}{k}"),
                            Assign(Var(dn), _mul(ab[k],
                                                 Var(f"m{side}{k}"))),
                        )),
                        *add(f"g{side}{k}", plus_ab, _c(
                            Fn.SUB, _mul(Var(two), Var(hi)), Var(dn))),
                    ]
            for k in range(3):
                out += [
                    *e_sum(la + 1, lb + 1, a, b, u_read,
                           f"hC{k}", tag=f"pC{k}", up=k),
                    *add(f"gC{k}", minus_ab, Var(f"hC{k}")),
                ]
            return tuple(out)
        return (Decl("ra", Scalar.I32, init=ef.cartesian_index("a")),
                ef.cartesian_loops(lb, ("bx", "by", "bz"), elem, tag="b"))

    def per_q(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        return (*u_rows(q),
                ef.cartesian_loops(la, ("ax", "ay", "az"), row, tag="a"))

    aux_binds: dict[str, Expr] = {n: Var(n) for n in AUX_TABLES}
    if ef.HALF_INV_ZETA in fP.binds:
        aux_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("aq"))
    aq = Decl("aq", Scalar.F64, init=Index("alpha", (ik,)))
    pair_tower: tuple[Stmt, ...] = (
        *(Decl(nm, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                       Index("A", (ik, Lit(d)))))
          for d, nm in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("aq")),
            _c(Fn.ADD, Var("ze"), Var("aq"))))),
        Note(f"[t+tau]^(0) by the plan's DAG for the quartet ({la + 1},{lb}|"
             f"{lP},0) at L + 1 = {L1}, the targets no U reads dropped, each "
             "live one stored into R as it forms"),
        *tw,
    )
    aux_decls = tuple(Decl(n, Scalar.F64, (Lit(ef.center_table_extent(lP)),),
                           space) for n in AUX_TABLES)
    aux_tables: tuple[Stmt, ...] = (
        Note("the aux record's single-center E, per axis: "
             "e_fragment.center_tables_fragment, inlined"),
        *(() if shared else aux_decls),
        Inline(fP, aux_binds),
    )
    w_decl = Decl("w", Scalar.F64, init=_mul(Var("sb"), Index(S_AUX, (ik,))))
    ket_body: tuple[Stmt, ...] = (
        aq, *pair_tower, *aux_tables, w_decl,
        ef.cartesian_loops(lP, ("qx", "qy", "qz"), per_q, tag="q"),
    )
    bra_binds: dict[str, Expr] = {ef.ZETA: Var("ze"),
                                  **{n: Var(n) for n in ef.AXIS_ARRAYS}}
    if ef.HALF_INV_ZETA in fB.binds:
        bra_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("ze"))
    for d in range(3):
        bra_binds[Factor.pa(d).name_in_kernel] = Index("XPA", (ib, Lit(d)))
        bra_binds[Factor.pb(d).name_in_kernel] = Index("XPB", (ib, Lit(d)))
    bra_head: tuple[Stmt, ...] = (
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        Decl("sb", Scalar.F64, init=Index("s_ab", (ib,))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_bra", (ib,)))),
        Decl("eb2", Scalar.F64, init=_mul(Lit(2.0), Index("eb_ket", (ib,)))),
    )
    table_decls = tuple(Decl(n, Scalar.F64, (Lit(n_tab),), space)
                        for n in ef.AXIS_ARRAYS)
    bra_tables_stmts: tuple[Stmt, ...] = (
        Note(f"the undressed per-axis E^{{ij}}_t, i <= {la + 1}, j <= "
             f"{lb + 1}: one index above the class on each side, for the "
             "derivative rule (e_fragment.axis_tables_fragment)"),
        *(() if shared else table_decls),
        Inline(fB, bra_binds),
    )
    bra_body: tuple[Stmt, ...] = (
        *bra_head, *bra_tables_stmts,
        Note("the aux records of the cell"),
        For(KET, Var("p0"), Var("p1"), Lit(1), ket_body),
    )
    scatter: list[Stmt] = [Note(ATOMIC_REASON)]
    for d in range(n_dens):
        adds = tuple(
            AtomicAdd(Index("G", (Lit(d), Var(atom), Lit(k)) if many
                            else (Var(atom), Lit(k))), Var(gname(side, k, d)))
            for side, atom in (("A", "aa"), ("B", "ab"), ("C", "ap"))
            for k in range(3))
        scatter += live(d, adds) if many else adds
    differ: tuple[Stmt, ...] = ()
    differ_at = _c(Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
                   _c(Fn.LT, Var("ob"), Var("oa")))
    if spherical:
        differ = sg.cell_decls()
    elif la == lb:
        differ = (Note(_WEIGHTS), Decl("differ", Scalar.I32, init=differ_at))
    else:
        differ = (Note(_WEIGHTS),)
    cell_head: tuple[Stmt, ...] = (
        Decl("b0", Scalar.I32, init=Index("ab_rec0", (cell,))),
        Decl("b1", Scalar.I32, init=Index("ab_rec1", (cell,))),
        Decl("p0", Scalar.I32, init=Index("p_rec0", (cell,))),
        Decl("p1", Scalar.I32, init=Index("p_rec1", (cell,))),
        Decl("oa", Scalar.I32, init=Index("off_a", (cell,))),
        Decl("ob", Scalar.I32, init=Index("off_b", (cell,))),
        Decl("op", Scalar.I32, init=Index("off_p", (cell,))),
        Decl("aa", Scalar.I32, init=Index("atom_a", (cell,))),
        Decl("ab", Scalar.I32, init=Index("atom_b", (cell,))),
        Decl("ap", Scalar.I32, init=Index("atom_p", (cell,))),
        *differ,
        Note(LOWSTACK_NOTE),
        *(Decl(gname(s, k, d), Scalar.F64, init=Lit(0.0))
          for d in range(n_dens) for s in "ABC" for k in range(3)),
    )
    locals_: tuple[Stmt, ...] = (
        *(Decl(n, Scalar.F64, (Lit(len(hermite_targets(x))),),
               space if n == R_ARRAY else Space.LOCAL)
          for n, x in ((R_ARRAY, L1), (U_ARRAY, Lab + 1))),
        *((g_.mq_decl() for g_ in sgs) if spherical else ()),
    )
    head = Note(f"gradient of the three-center DF integral, class (la, lb, "
                f"lP) = ({la}, {lb}, {lP}), LOW-STACK (#613): G[A, k] += "
                "SUM_mnP M_mnP d(mn|P)/dR_{A,k} (felizjueves.gradient)")
    if not shared:
        per_cell: tuple[Stmt, ...] = (
            *cell_head, *locals_,
            Note("the bra records of the cell's shell pair, serially"),
            For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),
            *scatter,
        )
        body: tuple[Stmt, ...] = (
            head, Note(ZEROED_G),
            Note("launch: one thread per (AO shell pair, aux shell) cell"),
            Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
                Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
            If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
        )
        return Kernel(name, _params(n_dens), body, sg.consts())

    n_a = len(ef.cartesians(la))
    n_items = Lit(len(ef.cartesians(lP)) * n_a)
    item: tuple[Stmt, ...] = (
        Note("the item (aux row q, bra row a) = (it_o, it_i): its U, then "
             "its row's elements, into this thread's sums"),
        *cartesian_of("q", lP, Var("it_o"), ("qx", "qy", "qz")),
        *u_rows((Var("qx"), Var("qy"), Var("qz"))),
        *cartesian_of("a", la, Var("it_i"), ("ax", "ay", "az")),
        *row((Var("ax"), Var("ay"), Var("az"))),
    )
    reduced: tuple[Stmt, ...] = (
        Note("each thread's sums over the cell's items, summed over its "
             "warp; the warp's first lane adds them into G (blockDim.x a "
             "multiple of the warp width)"),
        *(WarpReduce(Var(f"g{s}{k}"), Var(f"g{s}{k}"))
          for s in "ABC" for k in range(3)),
        Decl("lane0", Scalar.I32, init=Lit(0)),
        LaneBroadcast(Var("lane0"), Call(Fn.THREAD_X), Lit(0)),
        If(_c(Fn.LT, Call(Fn.THREAD_X), _iadd(Var("lane0"), Lit(1))),
           tuple(scatter)),
    )
    per_cell = (
        *cell_head,
        *block_pairs(n_items, n_a, bra_head, (aq, w_decl),
                     bra_tables_stmts, (*pair_tower, *aux_tables), item),
        *reduced,
    )
    body = (
        head, Note(ZEROED_G), Note(BLOCK_NOTE),
        Note("launch: one thread per (AO shell pair, aux shell) cell, as "
             "the per-thread form; the block takes its cells in turn"),
        *table_decls, *aux_decls, *locals_,
        *block_cells(per_cell),
    )
    return Kernel(name, _params(), body, sg.consts())
