"""The UNCONTRACTED three-center d1 kernel: `Target.ERI3` at
`derivative_order = 1` with the kernel-body lever `uncontracted` (#692,
#693's lever), keyed ``coulomb/d1/(la,lb|lP)/b1/eri3/uncontracted``.

    build_xeri3_kernel(spec | (la, lb, lP)) -> Kernel        one per class
    xeri3_name(spec | (la, lb, lP))         -> str           xeri3_{la}{lb}{lP}
    xeri3_spec(la, lb, lP)                  -> Spec          the class's key
    launch_shape(n_cell, threads)           -> (grid, block)

The derivative integrals THEMSELVES, in libcint's `int3c2e_ip1` form, over
one AUX BLOCK of the caller's choosing:

    X[k, m, n, P - aux0] = (nabla_k m n | P) = -d(mn|P) / dA_k

`A` the centre of `m`, `X` `[3, n_ao, n_ao, n_blk]`: `eri3`'s `(m, n, P)`
layout with the Cartesian axis outermost, over the block's aux functions
`aux0 .. aux0 + n_blk - 1` (`gradient.host_df.eri3_ip1` is the reference,
on the full aux range). A DF-RHF Hessian contracts it many ways (DF-J's
`SUM_P X d_P` and `SUM_mn X D_mn`, DF-K's `SUM_lP X Gam_lnP`, the cross
terms' `(ij|P)^x`), each a gemm, and resolves atoms by slicing -- what
PySCF's `df.hessian.rhf` does with `int3c2e_ip1` in aux blocks. No fused
kernel covers all of them, so this one writes the tensor.

THE AUX CENTRE NEEDS NO SECOND KERNEL. Each integral is translationally
invariant, `d/dA + d/dB + d/dC = 0`, and `nabla = -d/dR` on each centre,
so

    (mn | nabla_k P) = -X[k, m, n, P] - X[k, n, m, P]

(libcint's `int3c2e_ip2`), which the caller forms. THE SIGN CHECK: with
`ip1 = -dA`, `ip1^T = -dB` (the `(n, m)` slot is `n`'s own centre), and
`ip2 = -dC = dA + dB = -ip1 - ip1^T`. test_kernel_xeri3.py holds the host
to libcint's `int3c2e_ip1_cart` and the identity to `int3c2e_ip2_cart`.

THE BLOCK. The full tensor is `3 n_ao^2 n_aux` doubles (9 GB at 500 AOs and
1500 aux functions), so the caller launches over a SUBSET of the cells,
as PySCF batches over aux shells: every cell whose aux shell lies in the
block, staged as `kernel_eri3` stages them (`eri.density_fit.eri3.
eri3_classes`, then the per-cell arrays restricted to the block's cells).
The kernel assumes nothing about the cells it is not given: it writes only
the slots of the cells it is given, and reads nothing but its inputs.
`off_p` stays the aux function's index in the whole aux basis; the column
written is `off_p - aux0`, so every listed cell's aux shell must lie in
`[aux0, aux0 + n_blk)`. The linear index of `X` is I32: keep `3 n_row
n_ao n_blk < 2^31`.

THE ROW WINDOW (FreeBreakfast#2705). `X` holds the rows `m` in `[row0,
row0 + n_row)` alone, `X[k, m - row0, n, P - aux0]`, `[3, n_row, n_ao,
n_blk]`: a cell's `(m, n)` slots are written only where its `m` shell
starts in the window, its `(n, m)` slots only where its `n` shell does,
and a side outside it is not computed. The window must cut no shell: a
shell's rows are all in it or none. `row0 = 0`, `n_row = n_ao` is the
whole block. A caller that reads `X` only on a few rows (an atom's, say)
so launches over many more aux functions in the same memory, `n_ao /
n_row` times the block's.

THE SCATTER. A cell is an AO shell pair `i <= j` crossed with one aux
shell. It owns the slots `(m, n)` and `(n, m)` for `m` in shell `i`, `n` in
shell `j`, every aux function of its shell. It ADDS into them with
`AtomicAdd` (#2535), into an `X` the CALLER ZEROES first, so a cell may be
launched as several SUB-CELLS, each a sub-range of its bra records
(`ab_rec0 .. ab_rec1`) and of its aux records (`p_rec0 .. p_rec1`) with
every other field copied: the record sums are linear, and each sub-cell
adds its share (`gpu_layer.md`'s "Deep contractions" in the workspace,
the split that cuts a deep contraction across threads). Launched whole,
each slot is one thread's and its adds run in that thread's order, so a
run is still deterministic; split, the order of a slot's adds is the
card's. Per element `(a, b, q)` of a staged
cell it writes `(m, n)` = `(oa + a, ob + b)` with the `dA` rule and `(n,
m)` with the `dB` rule; a cell staged SWAPPED needs no flag, the rows
follow the staged order. A DIAGONAL shell pair (`oa == ob`, `la == lb`)
writes the `dA` slot alone: over every `(a, b)` of the shell that is every
slot, and the `dB` one would be the same number by another route.

THE ROUTE is `kernel_geri3`'s low-stack form (#613) with the weights and
the atom reduction removed: the bra's per-axis `E` tables one index up
(`e_fragment.axis_tables_fragment(la + 1, lb + 1)`), the Cartesian rule
`dA E^{ab}_t = 2 alpha E^{a+1_k,b}_t - a_k E^{a-1_k,b}_t` (and `dB`) as
rolled sums over them, `[t + tau]^(0)` by the plan's tower for the quartet
`(la + 1, lb | lP, 0)` at `L + 1` stored into `R`, and `U[t] = SUM_tau
[t + tau]^(0) E^q_tau` per aux row. One form at every class: no weight and
no density is held, so the stack is `kernel_geri3`'s low-stack one less the
weights. Per cell:

    per bra record:   Ex Ey Ez = axis_tables_fragment(la + 1, lb + 1)
      per aux record: R = the tower; Cx Cy Cz = center_tables_fragment(lP)
        per aux row q:  U[t] = SUM_tau R[t + tau] E^q_tau
          per (a, b):   X[k, m, n, q] -+= w (2 alpha SUM E^{a+1_k,b} U
                                            - a_k SUM E^{a-1_k,b} U)
                        X[k, n, m, q] likewise on b (not on a diagonal pair)

`w = s_ab s_aux`, the sign `(-1)^{lP}` of every live `tau` then the `-` of
`nabla`, folded into `w`. The slots accumulate in global memory over the
records by `AtomicAdd`; the kernel never zeroes them, the caller does.

THE SPHERICAL OUTPUT (`spherical=True`, `ssxeri3_{la}{lb}{lP}`): `X` in
real solid harmonics on all three indices, `X[k, mu, nu, m - aux0]`, with
`off_a`, `off_b`, `off_p`, `aux0`, `n_ao` and `n_blk` all spherical
(`eri.density_fit.eri3.spherical_offsets` of each basis), so a DF-RHF
Hessian over a spherical basis and the fully spherical `ssperi3_` fit
takes it as built. The arithmetic stays Cartesian: each element's value
`x` (per side and axis, as above) is carried to every harmonic slot it
reaches, `X[k, oa + mu, ob + nu, pc + m] -+= c^la[mu][a] c^lb[nu][b]
c^lP[m][q] x`, `c^l` `kernel_eri3.aux_harmonics(l)` (the `ssperi3_`
convention), each sum rolled over `kernel_geri3.ToSpherical`'s CSR tables
(`{kernel}_sc{l}_*`, named after the kernel) and read straight at s and p,
where the table is the identity. The slots are still the cell's own (the
harmonics of its shells), added into atomically; a diagonal pair's dA
slots alone are every Cartesian slot of the block, so carried they are
every harmonic slot. Interpreted against this kernel's Cartesian `X`
carried on the host, `c X cᵀ cᵀ`, every class at `la + lb + lP <= 4`
within 0.78 eps of `|c| |X| |c|ᵀ |c|ᵀ` (gate 16), only the cells' slots
written, and over a strict aux block
(test/test_kernel_eri3_deriv_spherical.py).

THE BLOCK-SHARED TOWER (#779), opt-in (`shared=True`, over compact tables
only): `kernel_geri3`'s, the launch and `X` contract unchanged. The block
takes its cells one at a time, and per record pair one thread forms the
tower and the aux tables and another, on a bra record's first pair, the
compact bra tables, into SHARED memory (`kernel_geri3.block_pairs`); the
pair's elements are split into ITEMS that own disjoint slots -- per
(aux-row class, bra-row class, ket-row class) of `slot_classes`, the
classes no harmonic slot spans (each Cartesian row its own class, the ket
rows one class, in the Cartesian output; the parity classes of the solid
harmonics, at most four an `l`, in the spherical one) -- each walking its
rows in the per-thread order. Every slot so takes the same updates in the
same order, pair after pair across the barriers: BITWISE the per-thread
form over whole cells (test/test_kernel_eri3_block_shared.py). A class's
rows are read from I32 tables `{kernel}_cls{q,a,b}_off/idx` in global
memory where a class holds more than one row. Standalone nvcc 13.0 `sm_86`,
device-linked: `ssxeri3_448` 23,536 -> 7,632 B of stack (16,248 B shared),
`ssxeri3_447` 21,120 -> 5,664 B, `ssxeri3_348` 17,896 -> 4,680 B; hipcc
7.2.4 `gfx1200` scratch 20,384 -> 4,528 B at (gg|8). At (gg|8) a pair has
64 items (4 x 4 x 4 classes) in the spherical output.
With the `AtomicAdd` stores (#2535), each unit compiled alone (`-c`):
`ssxeri3_448` 23,232 B compact, 7,392 B shared, `ssxeri3_447` 21,040 /
6,880 B (nvcc 13.0 `sm_86`); hipcc 7.2.4 `gfx1200` scratch 20,400 /
4,512 B at (gg|8): no form's stack grew.

ROUND-OFF, NOT BITWISE, against `host_df.eri3_ip1` (the same rule on the AO
side, the plan's MILD DAG against `reference.pq`).

    params  n_cell n_bra_rec n_aux_rec n_ao n_blk aux0 row0 n_row (I32)
            zeta_ab[n_bra_rec]  P XPA XPB[n_bra_rec, 3]  s_ab  ea_bra  eb_ket
            A[n_aux_rec, 3]  alpha[n_aux_rec]  s_aux[n_aux_rec]
            ab_rec0 ab_rec1 p_rec0 p_rec1 off_a off_b off_p [n_cell]  (I32)
            X[3, n_row, n_ao, n_blk]  (OUT, the cells' slots AtomicAdd-ed
                                      into; the caller zeroes them)

The arrays are `Eri3Class.arrays()`' (`s` as `s_aux`) plus
`host_df.eri3_records`' exponents; `kernel_geri3`'s, less `M`, `G`, the
atoms and `n_aux` / `n_atom`, plus `n_blk`, `aux0`, `row0` and `n_row`.

A builder: vendor-neutral IR. It imports neither `ao/` nor `gradient.host_df`
(its witness) nor the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_metric import S_AUX
from felizjueves.gradient.kernel_geri3 import (
    AUX_TABLES,
    BLOCK_NOTE,
    R_ARRAY,
    U_ARRAY,
    ToSpherical,
    block_cells,
    block_pairs,
    bra_tables,
    cartesian_of,
    geri3_plan,
    slot_classes,
)
from felizjueves.gradient.kernel_gmetric import center_cols, launch_shape, tower
from felizjueves.ir import (
    Assign,
    AtomicAdd,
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
    Lit,
    Note,
    Param,
    Scalar,
    Space,
    Stmt,
    Var,
)
from felizjueves.mmd import e_fragment as ef
from felizjueves.mmd.recurrence import (
    PQ_PARAMS,
    THETA,
    node_name,
    store_targets,
)
from felizjueves.plan.targets import hermite_targets
from felizjueves.spec import Operator, Spec, Target, lever_provenance

__all__ = [
    "build_xeri3_kernel",
    "slot_classes",
    "launch_shape",
    "xeri3_name",
    "xeri3_spec",
]

UNCONTRACTED = "uncontracted"  # the kernel-body lever (levers.VOCABULARY)
CELL = "cell"  # one thread per (AO shell pair, aux shell) of the block
BRA = "ib"  # the bra record, serial
KET = "ik"  # the aux record, serial inside the bra

OWNED = ("AtomicAdd: a cell's (m, n) and (n, m) slots over its aux shell's "
         "columns accumulate over its records in X itself, which the caller "
         "zeroes; a cell launched as sub-cells (sub-ranges of its bra and aux "
         "records) adds each sub-cell's share into the same slots")
SPHERICAL = (
    "SPHERICAL OUTPUT: X is in real solid harmonics on all three indices, "
    "at spherical off_a, off_b, off_p, aux0, n_ao and n_blk; each Cartesian "
    "element's value is carried to every harmonic slot it reaches, "
    "c^la[mu][a] c^lb[nu][b] c^lP[m][q] (aux_harmonics), by the CSR tables")
WINDOW = ("the row window: a side's slots are written only where its shell "
          "starts in [row0, row0 + n_row), at row m - row0; the caller's "
          "window cuts no shell")
DIAGONAL = ("a diagonal shell pair (oa == ob) writes the dA slot alone: over "
            "every (a, b) of the shell that is every slot")


def xeri3_spec(la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)` at d1, `Target.ERI3`, uncontracted."""
    return Spec(Operator.COULOMB, 1, (la, lb, lP), Target.ERI3,
                (UNCONTRACTED,))


def _class(cls: Spec | tuple[int, int, int]) -> tuple[int, int, int]:
    spec = cls if isinstance(cls, Spec) else xeri3_spec(*cls)
    if spec.target is not Target.ERI3 or spec.derivative_order != 1:
        raise ValueError(f"{spec.key()} is not a d1 Target.ERI3 key")
    if spec.levers != (UNCONTRACTED,):
        raise ValueError(f"{spec.key()}: the uncontracted three-center "
                         f"derivative is the key with exactly the lever "
                         f"{UNCONTRACTED!r} (the contraction is "
                         "kernel_geri3's)")
    la, lb, lP = spec.am
    return la, lb, lP


def xeri3_name(cls: Spec | tuple[int, int, int], *,
               spherical: bool = False) -> str:
    """`xeri3_` and the three `l`s, `_`-separated once any is two digits
    (`kernel_eri3.eri3_name`'s rule); `ssxeri3_` for THE SPHERICAL
    OUTPUT."""
    am = _class(cls)
    return (("ssxeri3_" if spherical else "xeri3_")
            + ("_" if max(am) > 9 else "").join(map(str, am)))


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _iadd(x: Expr, y: Expr) -> Expr:
    return _c(Fn.ADD, x, y)


def _plus(*vs: tuple[int, ...]) -> tuple[int, int, int]:
    return tuple(sum(v[d] for v in vs) for d in range(3))  # type: ignore[return-value]


def _csr(tabs: ToSpherical, l: int, row: Expr, tag: str,  # noqa: E741
         body) -> tuple[Stmt, ...]:
    """`body(harmonic, coefficient)` for each nonzero `c^l[m][row]`
    (THE SPHERICAL OUTPUT): a loop over `tabs`' CSR row, or at s and p,
    where the table is the identity, `body(row, None)` once."""
    if l <= 1:
        return tuple(body(row, None))
    k = Var(f"{tag}_k")
    return (For(k.name, tabs.at(l, "off", row),
                tabs.at(l, "off", _iadd(row, Lit(1))), Lit(1),
                tuple(body(tabs.at(l, "idx", k), tabs.at(l, "val", k)))),)


def build_xeri3_kernel(cls: Spec | tuple[int, int, int], *,
                       name: str | None = None,
                       compact: bool = False,
                       shared: bool = False,
                       spherical: bool = False) -> Kernel:
    """The uncontracted three-center d1 kernel of one class (module
    docstring). `cls` is an uncontracted d1 `Target.ERI3` `Spec` or `(la,
    lb, lP)`. `compact=True` stores the bra tables COMPACT, `t <= i + j`
    only (`kernel_geri3.bra_tables`, #1265): bitwise the same values.
    `shared=True` is THE BLOCK-SHARED TOWER (#779, module docstring),
    over compact tables only: bitwise the per-thread form.
    `spherical=True` writes `X` in real solid harmonics on all three
    indices (module docstring, THE SPHERICAL OUTPUT, `ssxeri3_`)."""
    la, lb, lP = _class(cls)
    if shared and not compact:
        raise ValueError(f"{xeri3_name((la, lb, lP))}: the block-shared "
                         "tower is over compact tables")
    name = name or xeri3_name((la, lb, lP), spherical=spherical)
    tabs = ToSpherical(name)
    Lab = la + lb
    L1 = Lab + lP + 1  # the tower's order
    dag, order = geri3_plan((la, lb, lP))
    fB, n_tab, e_sum = bra_tables(la + 1, lb + 1, compact)
    fP = ef.center_tables_fragment(lP)
    nA, nB, nP = (len(ef.cartesians(x)) for x in (la, lb, lP))
    # X = -dA, and dA carries (-1)^{lP}: an odd class adds, an even one
    # subtracts, by a negated weight `w` (exact, so the values are the
    # plain stores' bit for bit).
    negate = lP % 2 == 0
    cell, ib, ik = Var(CELL), Var(BRA), Var(KET)
    targets = frozenset(_plus(t, tau) for t in hermite_targets(Lab + 1)
                        for q in ef.cartesians(lP)
                        for _, tau in center_cols(q, lP))
    tw = store_targets(tower(order, dag, {node_name((r, 0)) for r in targets}),
                       targets, L1, R_ARRAY)

    def u_read(h: Expr) -> Expr:
        return Index(U_ARRAY, (h,))

    def x_at(k: int, m: Expr, n: Expr, col: Expr) -> Index:
        return Index("X", (Lit(k), _c(Fn.SUB, m, Var("row0")), n, col))

    def store(k: int, side: str, v: Expr) -> tuple[Stmt, ...]:
        """`X[k, m, n, q] acc= v` at the element's slot, or, spherical,
        `x = v` and `X[k, mu, nu, m] acc= c^la[mu][a] c^lb[nu][b]
        c^lP[m][q] x` at every harmonic slot it reaches (the dB side at
        `(nu, mu)`)."""
        if not spherical:
            m, n = _iadd(Var("oa"), Var("ra")), _iadd(Var("ob"), Var("rb"))
            col = _iadd(Var("pc"), Var("rq"))
            dst = x_at(k, m, n, col) if side == "A" else x_at(k, n, m, col)
            return (AtomicAdd(dst, v),)
        value = f"x{side}{k}"

        def times(c: Expr | None, v: Expr) -> Expr:
            return v if c is None else _mul(c, v)

        def over_a(mu: Expr, ca: Expr | None):
            yield Decl(f"xa{side}{k}", Scalar.F64, init=times(ca, Var(value)))
            yield from _csr(tabs, lb, Var("rb"), f"sb{side}{k}",
                            lambda nu, cb: over_b(mu, nu, cb))

        def over_b(mu: Expr, nu: Expr, cb: Expr | None):
            yield Decl(f"xb{side}{k}", Scalar.F64,
                       init=times(cb, Var(f"xa{side}{k}")))
            yield from _csr(tabs, lP, Var("rq"), f"sq{side}{k}",
                            lambda mp, cq: over_q(mu, nu, mp, cq))

        def over_q(mu: Expr, nu: Expr, mp: Expr, cq: Expr | None):
            m, n = _iadd(Var("oa"), mu), _iadd(Var("ob"), nu)
            col = _iadd(Var("pc"), mp)
            dst = x_at(k, m, n, col) if side == "A" else x_at(k, n, m, col)
            yield AtomicAdd(dst, times(cq, Var(f"xb{side}{k}")))

        return (Decl(value, Scalar.F64, init=v),
                *_csr(tabs, la, Var("ra"), f"sa{side}{k}", over_a))

    def u_rows(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        """`rq` and `U` of the aux row `q`."""
        def u_of(t: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def r_at(tau: tuple[Expr, Expr, Expr]) -> Expr:
                return Index(R_ARRAY, (ef.hermite_index(tuple(
                    _iadd(t[d], tau[d]) for d in range(3))),))
            return (*ef.rolled_center_sum(lP, q, r_at, "u", tag="c",
                                          arrays=AUX_TABLES),
                    Assign(Index(U_ARRAY, (ef.hermite_index(t),)), Var("u")))

        return (
            Decl("rq", Scalar.I32, init=ef.cartesian_index("q")),
            Note("U[t] = SUM_tau [t+tau]^(0) E^q_tau over the live tau of "
                 "this aux row, for every |t| <= la + lb + 1: once per (t, q)"),
            ef.hermite_loops(Lab + 1, u_of, tag="h"),
            Note("per element (a, b, q): X[k, m, n] += w SUM_t "
                 "(dA_k E^{ab})_t U[t] (the Cartesian rule, "
                 "2 alpha E^{a+1_k,b} - a_k E^{a-1_k,b}), X[k, n, m] likewise "
                 "on b, by AtomicAdd; X = -dA (nabla), (-1)^|tau| = "
                 f"(-1)^{lP} on every live tau, in w"),
        )

    def row(a: tuple[Expr, Expr, Expr], b_loop=None) -> tuple[Stmt, ...]:
        def elem(b: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            out: list[Stmt] = [
                Decl("rb", Scalar.I32, init=ef.cartesian_index("b"))]
            for side, ab, two in (("A", a, "ea2"), ("B", b, "eb2")):
                side_out: list[Stmt] = []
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
                    side_out += [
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
                        *store(k, side, _mul(Var("w"), _c(
                            Fn.SUB, _mul(Var(two), Var(hi)),
                            Var(dn)))),
                    ]
                kept = If(Var(f"in_{side.lower()}"), tuple(side_out))
                if side == "B" and la == lb:
                    out.append(If(Var("differ"), (kept,)))
                else:
                    out.append(kept)
            return tuple(out)
        loop = ((ef.cartesian_loops(lb, ("bx", "by", "bz"), elem, tag="b"),)
                if b_loop is None else b_loop(elem))
        return (Decl("ra", Scalar.I32, init=ef.cartesian_index("a")),
                *loop)

    def per_q(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        return (*u_rows(q),
                ef.cartesian_loops(la, ("ax", "ay", "az"), row, tag="a"))

    aux_binds: dict[str, Expr] = {n: Var(n) for n in AUX_TABLES}
    if ef.HALF_INV_ZETA in fP.binds:
        aux_binds[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), Var("aq"))
    aq = Decl("aq", Scalar.F64, init=Index("alpha", (ik,)))
    w_abs = _mul(Var("sb"), Index(S_AUX, (ik,)))
    w_decl = Decl("w", Scalar.F64,
                  init=_c(Fn.SUB, Lit(0.0), w_abs) if negate else w_abs)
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
    aux_note = Note("the aux record's single-center E, per axis: "
                    "e_fragment.center_tables_fragment, inlined")
    ket_body: tuple[Stmt, ...] = (
        aq, *pair_tower, aux_note,
        *(Decl(n, Scalar.F64, (Lit(ef.center_table_extent(lP)),))
          for n in AUX_TABLES),
        Inline(fP, aux_binds),
        w_decl,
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
    tables_note = Note(f"the undressed per-axis E^{{ij}}_t, i <= {la + 1}, "
                       f"j <= {lb + 1}: one index above the class on each "
                       "side, for the derivative rule "
                       "(e_fragment.axis_tables_fragment)")
    bra_body: tuple[Stmt, ...] = (
        *bra_head, tables_note,
        *(Decl(n, Scalar.F64, (Lit(n_tab),)) for n in ef.AXIS_ARRAYS),
        Inline(fB, bra_binds),
        Note("the aux records of the cell"),
        For(KET, Var("p0"), Var("p1"), Lit(1), ket_body),
    )
    differ: tuple[Stmt, ...] = ()
    if la == lb:
        differ = (Note(DIAGONAL), Decl("differ", Scalar.I32, init=_c(
            Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
            _c(Fn.LT, Var("ob"), Var("oa")))),)
    cell_head: tuple[Stmt, ...] = (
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
        *(Decl(f"in_{s}", Scalar.I32, init=_mul(
            _c(Fn.LT, _c(Fn.SUB, Var("row0"), Lit(1)), Var(f"o{s}")),
            _c(Fn.LT, Var(f"o{s}"), _iadd(Var("row0"), Var("n_row")))))
          for s in ("a", "b")),
    )
    per_cell: tuple[Stmt, ...] = (
        *cell_head,
        *differ,
        Note(OWNED),
        *(Decl(n, Scalar.F64, (Lit(len(hermite_targets(x))),))
          for n, x in ((R_ARRAY, L1), (U_ARRAY, Lab + 1))),
        Note("the bra records of the cell's shell pair, serially"),
        For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),
    )
    if shared:
        return _shared_kernel(
            name, (la, lb, lP), spherical, tabs, n_tab,
            bra_head=bra_head, tables=(tables_note, Inline(fB, bra_binds)),
            pair_head=(aq, w_decl),
            pair=(*pair_tower, aux_note, Inline(fP, aux_binds)),
            u_rows=u_rows, row=row, differ=differ,
            cell_head=cell_head)
    body: tuple[Stmt, ...] = (
        Note(f"the uncontracted d1 three-center integrals, class (la, lb, "
             f"lP) = ({la}, {lb}, {lP}): X[k, m, n, P - aux0] = (nabla_k m n"
             "|P), libcint's int3c2e_ip1, over the cells of one aux block "
             "(felizjueves.gradient.kernel_xeri3)"),
        Note(lever_provenance(UNCONTRACTED)),
        *((Note(SPHERICAL),) if spherical else ()),
        Note("the aux centre is the caller's: (mn|nabla_k P) = -X[k, m, n, "
             "P] - X[k, n, m, P] (translational invariance)"),
        Note("launch: one thread per (AO shell pair, aux shell) cell"),
        Decl(CELL, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, cell, Var("n_cell")), per_cell),
    )
    return Kernel(name, _params(), body, tabs.consts())


def _params() -> tuple[Param, ...]:
    """The parameter list (module docstring)."""

    def f64(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.I32, array=True, shape=shape)

    ncell, nbra, naux_rec = Var("n_cell"), Var("n_bra_rec"), Var("n_aux_rec")
    nao, nblk = Var("n_ao"), Var("n_blk")
    return (
        Param("n_cell", Scalar.I32),
        Param("n_bra_rec", Scalar.I32),
        Param("n_aux_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        Param("n_blk", Scalar.I32),
        Param("aux0", Scalar.I32),
        Param("row0", Scalar.I32),
        Param("n_row", Scalar.I32),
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
                                     "p_rec1", "off_a", "off_b", "off_p")),
        Param("X", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(3), Var("n_row"), nao, nblk)),
    )


def _members(tag: str, l: int, classes: tuple[tuple[int, ...], ...],  # noqa: E741
             cls: Expr, names: tuple[str, str, str], kernel: str,
             consts: list[Const], body) -> tuple[Stmt, ...]:
    """`body(row)` for each Cartesian row of `cartesians(l)` in the class
    `cls` of `classes` (`slot_classes`), ascending: one row (`cls` itself)
    when every class is one row, the whole `cartesian_loops` nest when there
    is one class, else a loop over the class's rows read from the I32 tables
    `{kernel}_cls{tag}_off` / `_idx` (global memory, #766), appended to
    `consts`. Each row's components are the I32 locals `names`, its index
    `e_fragment.cartesian_index(tag)`."""
    comps = tuple(Var(n) for n in names)
    if all(len(c) == 1 for c in classes):
        return (*cartesian_of(tag, l, cls, names), *body(comps))
    if len(classes) == 1:
        return (ef.cartesian_loops(l, names, body, tag=tag),)
    off, idx = [0], []
    for c in classes:
        idx += c
        off.append(len(idx))
    t_off = Const(f"{kernel}_cls{tag}_off", Scalar.I32, tuple(off),
                  global_memory=True)
    t_idx = Const(f"{kernel}_cls{tag}_idx", Scalar.I32, tuple(idx),
                  global_memory=True)
    consts += [t_off, t_idx]
    m = Var(f"{tag}_m")
    return (For(m.name, Index(t_off.name, (cls,)),
                Index(t_off.name, (_iadd(cls, Lit(1)),)), Lit(1), (
                    Decl(f"{tag}_r", Scalar.I32, init=Index(t_idx.name, (m,))),
                    *cartesian_of(tag, l, Var(f"{tag}_r"), names),
                    *body(comps))),)


def _shared_kernel(name: str, am: tuple[int, int, int], spherical: bool,
                   tabs: ToSpherical, n_tab: int, *, bra_head, tables,
                   pair_head, pair, u_rows, row, differ,
                   cell_head) -> Kernel:
    """THE BLOCK-SHARED TOWER (#779, module docstring): the per-thread
    form's statements, its bra tables, tower and aux tables in shared memory
    (`kernel_geri3.block_pairs`), its cells taken by the whole block in turn
    (`kernel_geri3.block_cells`), and each pair's elements split into items
    that own disjoint slots (`slot_classes` of the aux row, the bra row and,
    spherical, the ket row), so every slot takes the same updates in the
    same order: bitwise the per-thread form."""
    la, lb, lP = am
    Lab = la + lb
    L1 = Lab + lP + 1
    consts: list[Const] = []
    cq, ca = slot_classes(lP, spherical), slot_classes(la, spherical)
    cb = (slot_classes(lb, True) if spherical
          else (tuple(range(len(ef.cartesians(lb)))),))
    n_inner = len(ca) * len(cb)
    split = (Decl("it_a", Scalar.I32, init=_c(Fn.DIV, Var("it_i"),
                                               Lit(len(cb)))),
             Decl("it_b", Scalar.I32, init=_c(Fn.SUB, Var("it_i"), _mul(
                 Var("it_a"), Lit(len(cb))))))

    def b_loop(elem) -> tuple[Stmt, ...]:
        return _members("b", lb, cb, Var("it_b"), ("bx", "by", "bz"), name,
                        consts, elem)

    def per_q(q):
        return (*u_rows(q),
                *_members("a", la, ca, Var("it_a"), ("ax", "ay", "az"), name,
                          consts, lambda a: row(a, b_loop)))

    item = (
        Note("the item (aux-row class, bra-row class[, ket-row class]) = "
             "(it_o, it_a[, it_b]): every element of its rows, whose slots "
             "no other item reaches (slot_classes), in the per-thread "
             "form's order"),
        *split,
        *_members("q", lP, cq, Var("it_o"), ("qx", "qy", "qz"), name, consts,
                  per_q),
    )
    per_cell = (
        *cell_head, *differ, Note(OWNED),
        *block_pairs(Lit(len(cq) * n_inner), n_inner, bra_head, pair_head,
                     tables, pair, item),
    )
    shared = tuple(Decl(n, Scalar.F64, (Lit(k),), Space.SHARED)
                   for n, k in ((*((a, n_tab) for a in ef.AXIS_ARRAYS),
                                 *((a, ef.center_table_extent(lP))
                                   for a in AUX_TABLES),
                                 (R_ARRAY, len(hermite_targets(L1))))))
    body: tuple[Stmt, ...] = (
        Note(f"the uncontracted d1 three-center integrals, class (la, lb, "
             f"lP) = ({la}, {lb}, {lP}): X[k, m, n, P - aux0] = (nabla_k m n"
             "|P), libcint's int3c2e_ip1, over the cells of one aux block "
             "(felizjueves.gradient.kernel_xeri3)"),
        Note(lever_provenance(UNCONTRACTED)),
        *((Note(SPHERICAL),) if spherical else ()),
        Note("the aux centre is the caller's: (mn|nabla_k P) = -X[k, m, n, "
             "P] - X[k, n, m, P] (translational invariance)"),
        Note(BLOCK_NOTE),
        Note("launch: one thread per (AO shell pair, aux shell) cell, as "
             "the per-thread form; the block takes its cells in turn"),
        *shared,
        Decl(U_ARRAY, Scalar.F64, (Lit(len(hermite_targets(Lab + 1))),)),
        *block_cells(per_cell),
    )
    return Kernel(name, _params(), body, (*tabs.consts(), *consts))
