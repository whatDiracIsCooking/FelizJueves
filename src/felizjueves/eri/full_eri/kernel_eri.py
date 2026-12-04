"""The full-ERI kernel, `Target.ERI`: every `(mn|ls)` of a class, packed.

    build_eri_kernel(spec | (la, lb, lc, ld), lowstack=None,
                     spherical=False)        -> Kernel
                                              one per class
    spherical_name(am)                        -> `seri_{la}{lb}{lc}{ld}`
    build_scatter_kernel(cls, spherical=True) -> Kernel
                                              one pass kernel per class
    scatter_name(am, spherical=True)          -> `sxeri_{la}{lb}{lc}{ld}`
    eri_lowstack(cls)                         -> bool     the form's rule
    task_threads(cls, lowstack=None)          -> int      threads per task
    eri_spec(la, lb, lc, ld)                  -> Spec     the class's key
    quartet_spec(cls)                         -> Spec     the Target.J quartet
    eri_plan(cls)                             -> (dag, order)
    launch_shape(n_task, threads, rows=1)     -> (grid, block)
    contraction(am) / launch(head, per_task) / input_params(scalars)
    lowstack_body(am, element, ...) / lowstack_launch(head, am, per_item)
                                              the pieces `kernel_dense` shares

`kernel_schwarz`'s kernel, widened from the diagonal of one pair against
itself to the whole block of a bra shell pair against a ket shell pair, by
McMurchie & Davidson's Hermite path (`eri/eri.py`, its witness):

    (ab|cd) = SUM_{bra rec i} SUM_{ket rec k} s_i s_k
              SUM_p E^{ab}_p(i) SUM_q (-1)^{|q|} [p+q]^(0)(P_i - Q_k) E^{cd}_q(k)

THE RECURRENCE is the `Target.J` quartet `(la lb|lc ld)`'s: `eri_plan` asks
`pipeline.plan` for that spec and `recurrence.fundamental_prelude` /
`recurrence_body` spell its one DAG in `schedule`'s order, with every
statement no element reads dropped by `kernel_schwarz._live`'s backward pass.

THE THREAD MAPPING: ONE THREAD PER TASK, a task being one (bra shell pair, ket
shell pair) of the class (`full_eri.packed.eri_classes`: the host chooses the
tasks, so the eight-fold symmetry and any screening are the staging's, not
the kernel's). The thread runs the double loop over the bra pair's records
`[brec0, brec1)` and the ket pair's `[krec0, krec1)` serially -- the bra `E`
block formed once per bra record, the ket's once per (bra, ket) -- and holds
one accumulator per element of the `n_ab x n_cd` block in registers.

THE CONTRACTION, per (bra, ket) record pair, kernel_k's staging:

    I_c[p]   = SUM_q +-[p+q]^(0) Eket[c, q]          per ket row c, every p
    acc_rc  += (s_i s_k) * SUM_p Ebra[r, p] I_c[p]    per element (r, c)

each sum a left fold in `hermite_targets` order over the structurally nonzero
`p` (of row `r`) and `q` (of row `c`), from its first term, odd `|q|`
subtracted. No prefactor: the dressing is in `s`, `(2/sqrt(pi)) theta` in
`[0]^(m)`. ROUND-OFF, NOT BITWISE, against `eri.eri` (the host's `[p|q]` is
`reference.pq`'s recursion and it dresses each `E` entry).

THE SCATTER, PLAIN STORES INTO A ROW RANGE OF THE LOWER TRIANGLE. With
`pidx[m, n]` the host's packed pair index (`packed.pair_index`, symmetric),
element `(r, c)` = `((a, b), (c, d))` has the packed pair indices
`pr = pidx[oa + a, ob + b]` and `pc = pidx[oc + c, od + d]`, and goes to

    eri[hi - row0, lo],   hi = max(pr, pc),  lo = min(pr, pc),

when `row0 <= hi < row0 + n_row`, and nowhere otherwise: the LAUNCH'S ROW
RANGE of the lower triangle (`packed`, THE ROW RANGE), indexed relative to
it, so the flat index `(hi - row0) n_col + lo` is bounded by the slab's
`n_row n_col` (the staging's int32 check), not `n_pp^2`. Nothing above the
diagonal is written: the bra-ket symmetry is the triangle, no mirror store.
A DIAGONAL shell pair (`oa == ob`, possible only when `la == lb`) writes
its lower triangle `a >= b` only, as `kernel_schwarz`'s does, so `(mn|..)`
and `(nm|..)` are one store; the ket likewise. A task that pairs a shell
pair with itself (possible only when the bra's pair class is the ket's)
holds `(pr, pc)` and `(pc, pr)`, one place: the element with `pc <= pr`
adds it. So every element of the triangle has one owning pair of shell
pairs.

THE ACCUMULATION (FreeBreakfast#2538). Every write is an `AtomicAdd` into
an `eri` the CALLER ZEROES, never a store, so a task may be launched as
several SUB-TASKS: a deep shell pair's record range `[rec0, rec1)` cut
into sub-ranges, each a row of the pair table with the pair's offsets
copied, and each task of the pair named once per sub-pair on each side
(the workspace's "Deep contractions", `gpu_layer.md`, which cuts a
contraction of 20 x 20 primitives across threads). Ownership above is by
the offsets and the roles alone, never the record range, so each sub-task
adds its share into the elements its whole task owns, and the record sums
are linear. Launched whole, each element is one thread's and its adds
run in that thread's order onto zero, so a run is deterministic and the
values are the stores' bit for bit; split, the order of an element's adds
is the card's. ROUND-OFF, not bitwise, then.

    params  n_task n_brec n_krec n_bpair n_kpair n_ao row0 n_row n_col (I32)
            zeta_ab[n_brec] P[n_brec, 3] XPA XPB [n_brec, 3] s_ab[n_brec]
            zeta_cd[n_krec] Q[n_krec, 3] XQC XQD [n_krec, 3] s_cd[n_krec]
            brec0 brec1 off_a off_b [n_bpair]  krec0 krec1 off_c off_d
            [n_kpair]  task_bra task_ket [n_task]  pidx[n_ao, n_ao]  (I32)
            eri[n_row, n_col]  (OUT, each owned element AtomicAdd-ed
                                into; the caller zeroes it)

`n_col >= row0 + n_row` (`packed.row_range`'s is exactly that). Elements of
tasks not launched, above the diagonal, and of rows outside the range are
untouched: the caller zeroes the slab first. The staging (`packed.eri_classes(basis,
rows)`) lists the tasks with an element in the range; any other task's
elements are all skipped, so launching one is waste, not error.

THE LOW-STACK FORM (every class with a d, f or g shell, `eri_lowstack`; forced by
`lowstack=True` at any class). The form above holds the whole `n_ab x
n_cd` block in accumulators and the bra and ket `E` blocks and every
`I_c[p]` in locals: an `sm_86` frame of 43.9 KB at (dd|dd), all of it
reserved for every resident thread, and (ff|ff) would hold 10,000
accumulators. The low-stack form holds no block. A thread takes `rows`
consecutive bra rows `(a, b)` of ONE TASK, serially (`lowstack_body`):
here ONE ROW, so `task_threads = n_a n_b` threads per task
(`launch_shape(n_task, threads, rows=n_a n_b)`); `kernel_dense` takes the
`n_b` rows of one Cartesian `a`. Chosen by measurement (RTX A6000): one
row a thread is up to 5x faster for the packed path's few tasks a class
((ff|ff), 55 tasks: 0.95 against 5.2 ms), `n_b` rows a thread is faster
once the card is full (the dense path's many) because `[t]^(0)` is formed
once per thread. The task is the FAST index (`chunk = item / n_task`,
`task = item - chunk n_task`): the lanes of a warp are consecutive tasks
on the same rows, so every rolled loop runs the same trip counts across
the warp. Per (bra, ket) record pair:

    [t]^(0), |t| <= L     the same plan DAG, once, into a local R
                          (hermite_targets order)
    per-axis E tables     e_fragment.axis_tables_fragment, the bra's per
                          bra record, the ket's per ket record from -XQC,
                          -XQD: E^{cd}_q(-X) = (-1)^{lc+ld-|q|} E^{cd}_q(X)
                          exactly, which folds the (-1)^{|q|} of [p+q]
                          into one class-wide sign
    per row r = (a, b):   Er = E^{ab}_p over the row's reach, expanded once;
                          G[q] = SUM_p Er[p] R[p+q] for every |q| <= lc+ld;
                          per column (c, d), v = SUM_q E^{cd}_q(-X) G[q]
                          (e_fragment.rolled_e_sum over the ket tables), and
                          the element += (+-) w v IN PLACE in `eri` by
                          AtomicAdd (THE ACCUMULATION)

so the frame is R, G, Er, the six tables and the Boys `F_m`: 1,251
doubles at (ff|ff) (455 + 84 + 27 + 6 x 112 + 13), no accumulator; 2,549
at (gg|gg), L = 16, the `[p|q]` ladder's top and the emit cap
(969 + 165 + 48 + 6 x 225 + 17; FreeBreakfast#2321).
Ownership is the scatter's, element by element: a diagonal bra pair's rows
`rb > ra` and a diagonal ket pair's columns `d > c` are skipped, a task
that pairs a shell pair with itself stores element `(pr, pc)` only from the
row with `pc <= pr`, and an element whose row `max(pr, pc)` is outside the
launch's range is skipped; each owned one accumulates in place at
`eri[hi - row0, lo]`. So every element still has one owning task, no
mirror; its adds are atomic (THE ACCUMULATION). ROUND-OFF, not bitwise,
against the form above (the sums run in another order); the device bound's
analysis (test_eri_full_device) covers both.

THE SPHERICAL OUTPUT (`spherical=True`; FreeBreakfast#2320). Every index in
real solid harmonics: element `((mu, nu), (lam, sig))` of the packed lower
triangle, `pidx`, `n_ao` and the offsets counting spherical functions
(`packed`, SPHERICAL PAIRS), the row range and the scatter unchanged.
The convention is `kernel_eri3.aux_harmonics` (`ssperi3_`'s, FreeBreakfast's
`spherical_transform_matrix`): s and p are the identity, so through (pp|pp)
the kernel is the Cartesian text, renamed. Named `seri_` (`seri_3333`).

THE DECISION. The low-stack form never holds a finished Cartesian block to
transform: each thread owns one Cartesian bra row and adds it into global
memory per record pair, and the threads of a task's other rows are other
threads. `ssperi3_`'s answer (a column's Cartesian block formed locally and
transformed before the global add) needs the whole bra block in one
thread, which is the accumulator block the low-stack form exists to drop
(10,000 at (ff|ff)). A cross-thread transform needs atomics or a second
pass, losing the one-owner plain store. Instead the transform moves to
where each side is linear and local:

  - THE BRA, at the Hermite level. A thread owns one SPHERICAL bra row
    `(mu, nu)` (`task_threads = (2 la + 1)(2 lb + 1)`) and forms, per
    record pair,

        E^{mu nu}_p = SUM_{a, b} c[mu][a] c[nu][b] E^{ab}_p,  |p| <= la + lb,

    each Cartesian term over its own reach from the bra tables, then `G[q]
    = SUM_p E^{mu nu}_p [p+q]^(0)` over every `|p| <= la + lb`. The rest
    of the row is the Cartesian path's, already in harmonics on the bra.
  - THE KET, at the column level, `ssperi3_`'s pattern on one row: every
    Cartesian column `v_cd = SUM_q E^{cd}_q(-X) G[q]` into a local `Vk[nC
    nD]`, then per `lam` `Tl[d] = SUM_c c[lam][c] Vk[c nD + d]` and per
    `sig` the element `+= (+-) w SUM_d c[sig][d] Tl[d]` in place (by
    `AtomicAdd`), under the Cartesian ownership rules on
    spherical indices: a diagonal pair's `nu <= mu` / `sig <= lam`, a
    self-paired task's `pc <= pr`, the launch's range.

Each element still has one owning task and one add per record pair. A
side through p takes the Cartesian path (identity). The cost: the bra
row's `G` folds over every `|p| <= la + lb` rather than one row's reach
(84 against at most 27 terms at (ff|.)), on `(2l+1)^2` rather than
`n_cart^2` rows (49 against 100 at (ff|.)), and the added frame is `Er`
widened to `n_t(la + lb)` plus `Vk[nC nD]` and `Tl[nD]`: 1,418 doubles
at (ff|ff) against the Cartesian 1,251, and 2,906 at (gg|gg) against
2,549. The coefficients are read from CSR tables of `aux_harmonics`
keyed by the harmonic (`{kernel}_hc{l}_off/idx/val`) in global memory,
named after the kernel (#766). Only in the low-stack form from d: the
one-thread form refuses `spherical` there. ROUND-OFF, not bitwise,
against the Cartesian kernel transformed on the host; the bound adds the
transform's roundings (test_kernel_eri_full, THE SPHERICAL OUTPUT).

THE SCATTER PASSES (`build_scatter_kernel`; FreeBreakfast#2322). A slab
of the conventional mode (`G = A - X / 2`, `X`) is a sequence of passes
over one kernel per class, `sxeri_{la}{lb}{lc}{ld}` (`xeri_` Cartesian),
each pass a term and a scale (`packed`, THE SCATTER
PASSES: the staging, the roles and the ownership rule, decided there).
The kernel is the low-stack form at every class (one thread per
spherical bra row, THE SPHERICAL OUTPUT's transforms), with three
changes:

  - the WHOLE block: no diagonal-pair row guard, no ket lower triangle, no
    self-paired skip; the task's roles `task_role[task]` place each
    element `(a, b, c, d)` at `(pidx(m, n), pidx(l, s))`'s `(max, min)`,
    `m .. s` selected from the four function indices by I32 selectors of
    the roles, under `m >= n`, `l >= s`, `diag => pidx(m, n) >=
    pidx(l, s)`, and the launch's row range (`packed.scatter_target`);
  - `w = scale s_i s_k`, `scale` an F64 scalar.

Each element of a pass has one owning task, and every write is an
`AtomicAdd` (THE ACCUMULATION): a slab's passes add onto one another in
launch order, into a batch the caller zeroes once before the first. The
output form is the row range's slab, unchanged.

THE IDLE ROWS (`skip_idle`, OFF; #773). In the Coulomb pass a task whose bra
is a diagonal shell pair holds rows `(m, n)` with `n > m`, none of whose
elements writes; `skip_idle=True` returns such a thread before its record
loops (a task guard, recovering more than the canonical kernel's row
guard, which still forms `[t]^(0)` per record pair). The exchange passes'
bra never holds both indices of a target pair, so there it never fires.
The slabs are bit-identical either way. MEASURED NEUTRAL, so it ships off:
hexane/cc-pVDZ (78 shells, n_pp 11,935, the last quarter of the rows, 2.4M
tasks and ~5M threads a pass), one process a class, both arms alternating
(`measure/measure_scatter_cuts.py`, GH200): Coulomb pass 173.8 ms off,
174.6 ms on (1.004x); the exchange passes 1.002x and 0.997x. Only a
diagonal bra pair's upper rows idle, a few percent of the tasks of the
`la == lb > 0` classes, and the lanes of a warp are consecutive tasks, so
an idle row rarely idles a warp.

A builder: vendor-neutral IR. It imports neither `ao/` nor the interpreter
nor `reference/`.
"""

from __future__ import annotations

from collections.abc import Callable

from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.eri.kernel_schwarz import _live, _plus, _reads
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
    Stmt,
    Var,
)
from felizjueves.mmd import e_fragment as ef
from felizjueves.mmd.recurrence import (
    PQ_PARAMS,
    THETA,
    fundamental_prelude,
    node_name,
    recurrence_body,
)
from felizjueves.plan.dag import BatchDag
from felizjueves.plan.pipeline import plan
from felizjueves.plan.schedule import Order, schedule
from felizjueves.plan.targets import hermite_targets
from felizjueves.spec import Operator, Spec, Target

__all__ = [
    "LOWSTACK_MIN_L",
    "OUT",
    "RECORD_ARRAYS",
    "build_eri_kernel",
    "build_scatter_kernel",
    "eri_lowstack",
    "eri_plan",
    "eri_spec",
    "launch_shape",
    "quartet_spec",
    "scatter_name",
    "spherical_name",
    "task_threads",
]

TASK = "task"
INT32_MAX = 2 ** 31 - 1
BRA = "ib"
KET = "ik"
OUT = "eri"

# The parameter names, in order (the driver checks a kernel against them).
SCALARS = ("n_task", "n_brec", "n_krec", "n_bpair", "n_kpair", "n_ao",
           "row0", "n_row", "n_col")
RECORD_ARRAYS = ("zeta_ab", "P", "XPA", "XPB", "s_ab",
                 "zeta_cd", "Q", "XQC", "XQD", "s_cd")
INDEX_ARRAYS = ("brec0", "brec1", "off_a", "off_b",
                "krec0", "krec1", "off_c", "off_d",
                "task_bra", "task_ket", "pidx")


def eri_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The quartet class `(la lb|lc ld)` as a generation key, `Target.ERI`."""
    return Spec(Operator.COULOMB, 0, (la, lb, lc, ld), Target.ERI)


def _spec(cls: Spec | tuple[int, int, int, int]) -> Spec:
    spec = cls if isinstance(cls, Spec) else eri_spec(*cls)
    if spec.target is not Target.ERI:
        raise ValueError(f"{spec.key()} is not a Target.ERI key")
    return spec


def quartet_spec(cls: Spec | tuple[int, int, int, int]) -> Spec:
    """The `Target.J` quartet with the same `am`, whose plan the class runs."""
    return Spec(Operator.COULOMB, 0, _spec(cls).am, Target.J)


def eri_plan(cls: Spec | tuple[int, int, int, int]
             ) -> tuple[BatchDag, Order]:
    """`pipeline.plan(quartet_spec(cls))`'s one DAG and `schedule(dag)`."""
    (dag,) = plan(quartet_spec(cls)).dags
    return dag, schedule(dag)


def launch_shape(n_task: int, threads: int = 32, *, rows: int = 1
                 ) -> tuple[int, tuple[int, int]]:
    """`(grid, (threads, 1))`: `rows` threads per task (`task_threads`:
    1, or the bra block's rows in the low-stack form)."""
    if type(n_task) is not int or n_task < 1:
        raise ValueError(f"n_task = {n_task!r} is not a positive int")
    if type(threads) is not int or threads < 1:
        raise ValueError(f"threads = {threads!r} is not a positive int")
    if type(rows) is not int or rows < 1:
        raise ValueError(f"rows = {rows!r} is not a positive int")
    if n_task * rows > INT32_MAX:
        raise ValueError(f"{n_task} tasks x {rows} rows passes int32 (the "
                         "kernel's thread index)")
    return -(-(n_task * rows) // threads), (threads, 1)


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _binds(frag, zeta: Expr, at: Expr, array: str, xa: str,
           xb: str) -> dict[str, Expr]:
    out: dict[str, Expr] = {ef.ZETA: zeta, ef.E_ARRAY: Var(array)}
    if ef.HALF_INV_ZETA in frag.binds:
        out[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), zeta)
    for d in range(3):
        out[Factor.pa(d).name_in_kernel] = Index(xa, (at, Lit(d)))
        out[Factor.pb(d).name_in_kernel] = Index(xb, (at, Lit(d)))
    return out


def _reach(row, ts) -> list[tuple[int, tuple[int, int, int]]]:
    a, b = row
    return [(j, t) for j, t in enumerate(ts)
            if all(t[d] <= a[d] + b[d] for d in range(3))]


def contraction(am: tuple[int, int, int, int]) -> tuple[Stmt, ...]:
    """One task's statements up to its scatter: the task's pair indices,
    record ranges and AO offsets (`tb tk b0 b1 k0 k1 oa ob oc od`), the
    accumulators `acc{r}_{c}` of the block `(ab|cd)` (`r` over
    `e_fragment.block_rows(la, lb)`, `c` over `block_rows(lc, ld)`, zeroed),
    and the bra-record loop that fills them (module docstring, THE
    CONTRACTION). `am` is any AO-order quartet: the plan is the `Target.J`
    quartet's with that `am`. Shared with `kernel_dense`, whose scatter
    differs."""
    la, lb, lc, ld = am
    (dag,) = plan(Spec(Operator.COULOMB, 0, am, Target.J)).dags
    order = schedule(dag)
    fbra, fket = ef.block_fragment(la, lb), ef.block_fragment(lc, ld)
    rows, cols = ef.block_rows(la, lb), ef.block_rows(lc, ld)
    tp, tq = hermite_targets(la + lb), hermite_targets(lc + ld)
    task, ib, ik = Var(TASK), Var(BRA), Var(KET)
    reach_r = [_reach(r, tp) for r in rows]
    reach_c = [_reach(c, tq) for c in cols]
    used_p = sorted({i for rr in reach_r for i, _ in rr})

    # --- the contraction of one (bra, ket) record pair ---------------------
    stage1: list[Stmt] = []
    for kc, rc in enumerate(reach_c):
        for i in used_p:
            p = tp[i]
            acc: Expr | None = None
            for j, q in rc:
                term = _c(Fn.MUL, Var(node_name((_plus(p, q), 0))),
                          Index("Eket", (Lit(kc), Lit(j))))
                acc = term if acc is None else _c(
                    Fn.SUB if sum(q) % 2 else Fn.ADD, acc, term)
            stage1.append(Decl(f"I{kc}_{i}", Scalar.F64, init=acc))
    stage2: list[Stmt] = []
    for r, rr in enumerate(reach_r):
        for kc in range(len(cols)):
            v: Expr | None = None
            for i, _ in rr:
                term = _c(Fn.MUL, Index("Ebra", (Lit(r), Lit(i))),
                          Var(f"I{kc}_{i}"))
                v = term if v is None else _c(Fn.ADD, v, term)
            a = Var(f"acc{r}_{kc}")
            stage2.append(Assign(a, _c(Fn.ADD, a, _c(Fn.MUL, Var("w"), v))))
    wanted: set[str] = set()
    for st in stage1:
        wanted |= _reads(st.init)

    prelude, fundamental = fundamental_prelude(
        [m for (r, m) in order if not any(r)])
    tower = _live((*prelude, *recurrence_body(dag, order, fundamental)),
                  wanted)

    ket_body: tuple[Stmt, ...] = (
        Decl("et", Scalar.F64, init=Index("zeta_cd", (ik,))),
        *(Decl(n, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                      Index("Q", (ik, Lit(d)))))
          for d, n in enumerate(PQ_PARAMS)),
        Note("theta^2 = zeta eta / (zeta + eta), j_engine.md 'Two defects in "
             "the source'"),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _c(Fn.MUL, Var("ze"), Var("et")),
            _c(Fn.ADD, Var("ze"), Var("et"))))),
        Note(f"[p+q]^(0) by the plan's DAG for the quartet ({la},{lb}|{lc},"
             f"{ld}), statements no element reads dropped"),
        *tower,
        Note("the undressed E block of this ket record: "
             "e_fragment.block_fragment, inlined"),
        Decl("Eket", Scalar.F64, (Lit(len(cols)), Lit(len(tq)))),
        Inline(fket, _binds(fket, Var("et"), ik, "Eket", "XQC", "XQD")),
        Decl("w", Scalar.F64, init=_c(Fn.MUL, Var("sb"),
                                      Index("s_cd", (ik,)))),
        Note("stage 1, per ket row c: I_c[p] = SUM_q +-[p+q] Eket[c, q]"),
        *stage1,
        Note("stage 2, per element (r, c): acc += s_i s_k SUM_p Ebra[r, p] "
             "I_c[p]"),
        *stage2,
    )
    bra_body: tuple[Stmt, ...] = (
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        Decl("sb", Scalar.F64, init=Index("s_ab", (ib,))),
        Note("the undressed E block of this bra record, once: "
             "e_fragment.block_fragment, inlined"),
        Decl("Ebra", Scalar.F64, (Lit(len(rows)), Lit(len(tp)))),
        Inline(fbra, _binds(fbra, Var("ze"), ib, "Ebra", "XPA", "XPB")),
        Note("the ket records of the task's ket shell pair"),
        For(KET, Var("k0"), Var("k1"), Lit(1), ket_body),
    )

    return (
        Decl("tb", Scalar.I32, init=Index("task_bra", (task,))),
        Decl("tk", Scalar.I32, init=Index("task_ket", (task,))),
        Decl("b0", Scalar.I32, init=Index("brec0", (Var("tb"),))),
        Decl("b1", Scalar.I32, init=Index("brec1", (Var("tb"),))),
        Decl("k0", Scalar.I32, init=Index("krec0", (Var("tk"),))),
        Decl("k1", Scalar.I32, init=Index("krec1", (Var("tk"),))),
        Decl("oa", Scalar.I32, init=Index("off_a", (Var("tb"),))),
        Decl("ob", Scalar.I32, init=Index("off_b", (Var("tb"),))),
        Decl("oc", Scalar.I32, init=Index("off_c", (Var("tk"),))),
        Decl("od", Scalar.I32, init=Index("off_d", (Var("tk"),))),
        *(Decl(f"acc{r}_{kc}", Scalar.F64, init=Lit(0.0))
          for r in range(len(rows)) for kc in range(len(cols))),
        Note("the bra records of the task's bra shell pair, serially"),
        For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),
    )


def launch(head: tuple[Stmt, ...], per_task: tuple[Stmt, ...]
           ) -> tuple[Stmt, ...]:
    """A kernel body: `head`'s notes, the task index, and `per_task` under
    `task < n_task`."""
    return (
        *head,
        Note("launch: one thread per (bra shell pair, ket shell pair) task"),
        Decl(TASK, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, Var(TASK), Var("n_task")), per_task),
    )


def input_params(scalars: tuple[str, ...]) -> tuple[Param, ...]:
    """`scalars` (I32), then the record and pair arrays and the task list,
    in `kernel_eri`'s order -- everything up to its `pidx`."""
    def f64(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, shape: tuple[Expr, ...]) -> Param:
        return Param(n, Scalar.I32, array=True, shape=shape)

    nbr, nkr = Var("n_brec"), Var("n_krec")
    nbp, nkp, ntask = Var("n_bpair"), Var("n_kpair"), Var("n_task")
    return (
        *(Param(n, Scalar.I32) for n in scalars),
        f64("zeta_ab", (nbr,)), f64("P", (nbr, Lit(3))),
        f64("XPA", (nbr, Lit(3))), f64("XPB", (nbr, Lit(3))),
        f64("s_ab", (nbr,)),
        f64("zeta_cd", (nkr,)), f64("Q", (nkr, Lit(3))),
        f64("XQC", (nkr, Lit(3))), f64("XQD", (nkr, Lit(3))),
        f64("s_cd", (nkr,)),
        *(i32(n, (nbp,)) for n in INDEX_ARRAYS[:4]),
        *(i32(n, (nkp,)) for n in INDEX_ARRAYS[4:8]),
        i32("task_bra", (ntask,)), i32("task_ket", (ntask,)),
    )


def spherical_name(am: tuple[int, int, int, int]) -> str:
    """The spherical kernel's name, `seri_{la}{lb}{lc}{ld}`."""
    return "seri_" + "".join(map(str, am))


def build_eri_kernel(cls: Spec | tuple[int, int, int, int], *,
                     name: str | None = None,
                     lowstack: bool | None = None,
                     spherical: bool = False) -> Kernel:
    """The full-ERI kernel of one quartet class (module docstring).
    `lowstack` picks the form: `None` is `eri_lowstack(cls)`, `True` /
    `False` force either at any class; same name and parameters, and
    `task_threads` threads per task. `spherical` writes every index in
    real solid harmonics (THE SPHERICAL OUTPUT), named `seri_`; from d it
    exists in the low-stack form only."""
    spec = _spec(cls)
    if spec.levers:
        raise ValueError(f"{spec.key()}: the full ERI kernel takes no levers")
    if lowstack is None:
        lowstack = eri_lowstack(spec)
    if spherical:
        name = name or spherical_name(spec.am)
        if not lowstack and max(spec.am) >= 2:
            raise ValueError(f"{spec.key()}: the spherical output exists in "
                             "the low-stack form only from d")
    if lowstack:
        return _build_eri_lowstack(spec, name, spherical)
    la, lb, lc, ld = spec.am

    # --- the scatter --------------------------------------------------------
    nb, nd = len(ef.cartesians(lb)), len(ef.cartesians(ld))

    def plus(base: str, k: int) -> Expr:
        return _c(Fn.ADD, Var(base), Lit(k))

    def lower(n_first: int, n_second: int, diag: bool) -> list[int]:
        return [x * n_second + y for x in range(n_first)
                for y in range(n_second) if not (diag and y > x)]

    all_r = lower(len(ef.cartesians(la)), nb, False)
    low_r = lower(len(ef.cartesians(la)), nb, True)
    all_c = lower(len(ef.cartesians(lc)), nd, False)
    low_c = lower(len(ef.cartesians(lc)), nd, True)

    same = (la, lb) == (lc, ld)  # a task may pair a shell pair with itself

    def stores(rs: list[int], cs: list[int]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for r in rs:
            for kc in cs:
                at, guard = _place(Var(f"pr{r}"), Var(f"pc{kc}"), same)
                out.append(If(guard, (AtomicAdd(at, Var(f"acc{r}_{kc}")),)))
        return tuple(out)

    def differ(x: str, y: str) -> Expr:
        return _c(Fn.ADD, _c(Fn.LT, Var(x), Var(y)), _c(Fn.LT, Var(y), Var(x)))

    def ket_split(rs: list[int]) -> tuple[Stmt, ...]:
        if lc != ld:
            return stores(rs, all_c)
        return (If(differ("oc", "od"), stores(rs, all_c),
                   (Note("diagonal ket shell pair: its lower triangle only"),
                    *stores(rs, low_c))),)

    scatter: tuple[Stmt, ...]
    if la != lb:
        scatter = ket_split(all_r)
    else:
        scatter = (If(differ("oa", "ob"), ket_split(all_r),
                      (Note("diagonal bra shell pair: its lower triangle "
                            "only"), *ket_split(low_r))),)

    row_idx = [Decl(f"pr{r}", Scalar.I32, init=Index("pidx", (
        plus("oa", r // nb), plus("ob", r % nb)))) for r in all_r]
    col_idx = [Decl(f"pc{kc}", Scalar.I32, init=Index("pidx", (
        plus("oc", kc // nd), plus("od", kc % nd)))) for kc in all_c]

    per_task: tuple[Stmt, ...] = (
        *contraction(spec.am),
        Note("the packed pair index of every row and column"),
        *row_idx,
        *col_idx,
        *(_other_decls() if same else ()),
        Note("scatter: one AtomicAdd per owned element at (max, min) of "
             "its pair indices, in the launch's row range, no mirror -- "
             "each element belongs to one task's pairs, whose sub-pairs "
             "add their shares into a zeroed eri"),
        *scatter,
    )
    body = launch((Note(f"full ERI, class ({la},{lb}|{lc},{ld}) at L = "
                        f"{la + lb + lc + ld}: rows [row0, row0 + n_row) of "
                        "the lower triangle of eri[pidx(m,n), pidx(l,s)] = "
                        "(mn|ls) (eri/full_eri/packed.py, eri/eri.py)"),),
                  per_task)
    return Kernel(name or f"eri_{la}{lb}{lc}{ld}", _params(), body)


# ---------------------------------------------------------------------------
# The low-stack form: one thread per (task, bra Cartesian a)
# ---------------------------------------------------------------------------

CHUNK = "chunk"  # the thread's chunk of the task's bra rows
R_ARRAY = "R"  # [t]^(0), hermite_targets(L) order
G_ARRAY = "G"  # G[q] = SUM_p E^{ab}_p [p+q]^(0), hermite_targets(lc+ld)
BRA_ARRAYS = ("Ebx", "Eby", "Ebz")  # the bra's per-axis E tables
KET_ARRAYS = ("Ekx", "Eky", "Ekz")  # the ket's, from the negated X
LOWSTACK_MIN_L = 2  # the low-stack form takes every class with l >= 2 (d)
ER_ARRAY = "Er"  # the row's E^{ab}_p over its reach


def eri_lowstack(cls: Spec | tuple[int, int, int, int]) -> bool:
    """THE SELECTION RULE: True when the class has a shell with
    `l >= LOWSTACK_MIN_L` (d), where `build_eri_kernel` and
    `kernel_dense.build_dense_kernel` emit the low-stack form by default.
    Only the s and p classes, through (pp|pp), keep the one-thread-per-task
    form: from d it spills (`eri_1112` up; 43.9 KB at (dd|dd) against the
    low-stack 3.9 KB, and faster in 5 of 6 measured (dd|dd) shapes).
    Takes a `Target.ERI` or `Target.ERI_DENSE` key, or `am`."""
    am = cls.am if isinstance(cls, Spec) else tuple(cls)
    return max(am) >= LOWSTACK_MIN_L


def _width(l: int, spherical: bool) -> int:  # noqa: E741
    return 2 * l + 1 if spherical else len(ef.cartesians(l))


def _n_rows(am: tuple[int, int, int, int], spherical: bool = False) -> int:
    return _width(am[0], spherical) * _width(am[1], spherical)


def task_threads(cls: Spec | tuple[int, int, int, int],
                 lowstack: bool | None = None,
                 spherical: bool = False) -> int:
    """Threads per task of THIS kernel: 1 in the one-thread-per-task form,
    the bra block's `n_a n_b` rows in the low-stack form, one row each --
    `(2 la + 1)(2 lb + 1)` spherical rows with `spherical` (`lowstack=None`
    is `eri_lowstack(cls)`; `kernel_dense.task_threads` is the dense
    kernel's)."""
    am = cls.am if isinstance(cls, Spec) else tuple(cls)
    if lowstack is None:
        lowstack = eri_lowstack(am)
    return _n_rows(am, spherical) if lowstack else 1


def _cart_decode(l: int, idx: Expr, tag: str  # noqa: E741
                 ) -> tuple[tuple[Stmt, ...], tuple[Var, Var, Var]]:
    """The components of `cartesians(l)[idx]`, `idx` an I32 expression:
    `u = #{k in 1..l : k (k+1) / 2 <= idx}`, `w = idx - u (u+1) / 2`, then
    `(l - u, u - w, w)` (`e_fragment.cartesian_loops`' order)."""
    u: Expr = Lit(0)
    for k in range(1, l + 1):
        step = _c(Fn.LT, Lit(k * (k + 1) // 2 - 1), idx)
        u = step if k == 1 else _c(Fn.ADD, u, step)
    uu, ww = Var(f"{tag}_u"), Var(f"{tag}_w")
    names = (Var(f"{tag}x"), Var(f"{tag}y"), Var(f"{tag}z"))
    return ((
        Decl(uu.name, Scalar.I32, init=u),
        Decl(ww.name, Scalar.I32, init=_c(Fn.SUB, idx, _c(
            Fn.DIV, _c(Fn.MUL, uu, _c(Fn.ADD, uu, Lit(1))), Lit(2)))),
        Decl(names[0].name, Scalar.I32, init=_c(Fn.SUB, Lit(l), uu)),
        Decl(names[1].name, Scalar.I32, init=_c(Fn.SUB, uu, ww)),
        Decl(names[2].name, Scalar.I32, init=ww),
    ), names)


def _table_binds(frag, zeta: Expr, at: Expr, xa: str, xb: str,
                 arrays: tuple[str, str, str], negate: bool
                 ) -> dict[str, Expr]:
    def x(name: str, d: int) -> Expr:
        v = Index(name, (at, Lit(d)))
        return _c(Fn.SUB, Lit(0.0), v) if negate else v
    out: dict[str, Expr] = {ef.ZETA: zeta}
    out.update({n: Var(a) for n, a in zip(ef.AXIS_ARRAYS, arrays,
                                         strict=True)})
    if ef.HALF_INV_ZETA in frag.binds:
        out[ef.HALF_INV_ZETA] = _c(Fn.DIV, Lit(0.5), zeta)
    for d in range(3):
        out[Factor.pa(d).name_in_kernel] = x(xa, d)
        out[Factor.pb(d).name_in_kernel] = x(xb, d)
    return out


# The builder's placement of one element: `element(ci, di)` -> (the output
# element `Index` of the row `(ra, rb)` and the column `(ci, di)`, the I32
# guard -- nonzero when the thread owns it -- or None), with `ra`, `rb` and
# whatever `row_decls` declared in scope.
Element = Callable[[Expr, Expr], tuple[Index, Expr | None]]


def _rows_loop(am: tuple[int, int, int, int], rows: int,
               body: tuple[Stmt, ...], row_decls: tuple[Stmt, ...],
               row_guard: Expr | None, tag: str,
               spherical: bool = False) -> For:
    """`for r in [r0, r0 + rows)`: `ra`, `rb` (spherical `mu`, `nu` with
    `spherical`), `row_decls`, then `body` under `row_guard`."""
    nb = _width(am[1], spherical)
    r = Var(f"{tag}r")
    inner: tuple[Stmt, ...] = (*row_decls, *(
        (If(row_guard, body),) if row_guard is not None else body))
    return For(r.name, Var("r0"), _c(Fn.ADD, Var("r0"), Lit(rows)), Lit(1), (
        Decl("ra", Scalar.I32, init=_c(Fn.DIV, r, Lit(nb))),
        Decl("rb", Scalar.I32, init=_c(Fn.SUB, r, _c(Fn.MUL, Var("ra"),
                                                     Lit(nb)))),
        *inner,
    ))


def lowstack_body(am: tuple[int, int, int, int], rows: int,
                  element: Element, row_decls: tuple[Stmt, ...] = (),
                  row_guard: Expr | None = None,
                  task_decls: tuple[Stmt, ...] = (),
                  harmonics: _Harmonics | None = None,
                  scatter: bool = False,
                  task_guard: Expr | None = None,
                  atomic: bool = False) -> tuple[Stmt, ...]:
    """The low-stack form's per-thread statements, after `lowstack_launch`
    declared `task` and `chunk`: the task's indices, its owned elements
    zeroed, then the record loops accumulating each element's
    `(+-) w SUM_q E^{cd}_q(-X) G[q]` in place (module docstring, THE
    LOW-STACK FORM). Shared with `kernel_dense`. With `harmonics` the rows
    and the `element` columns are spherical (THE SPHERICAL OUTPUT): a side
    with a d or higher shell is transformed by its tables, an s/p side is
    the identity and its text is the Cartesian one. `task_guard` (after
    `task_decls`), when given, runs the record loops only where it is
    nonzero: a thread that writes nothing returns before its first record
    pair. `atomic` adds every record pair's term with `AtomicAdd` into an
    `eri` the caller zeroes (THE ACCUMULATION); otherwise the first record
    pair stores and the rest add in place (`kernel_dense`'s)."""
    la, lb, lc, ld = am
    sph_bra = harmonics is not None and max(la, lb) >= 2
    sph_ket = harmonics is not None and max(lc, ld) >= 2
    n_c, n_d = len(ef.cartesians(lc)), len(ef.cartesians(ld))
    lp, lq = la + lb, lc + ld
    L = lp + lq
    (dag,) = plan(Spec(Operator.COULOMB, 0, am, Target.J)).dags
    order = schedule(dag)
    ts = hermite_targets(L)
    n_q = len(hermite_targets(lq))
    held = {r for (r, m) in order if m == 0}
    assert set(ts) <= held, "the recurrence never forms every [t]^(0)"
    prelude, fundamental = fundamental_prelude(
        [m for (r, m) in order if not any(r)])
    tower = _live((*prelude, *recurrence_body(dag, order, fundamental)),
                  {node_name((t, 0)) for t in ts})
    fbra, fket = ef.axis_tables_fragment(la, lb), ef.axis_tables_fragment(
        lc, ld)
    ib, ik = Var(BRA), Var(KET)
    sub = lq % 2 == 1  # (-1)^{|q|} E^{cd}_q = (-1)^{lc+ld} E^{cd}_q(-X)

    def g_of(a, b):
        def f(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            t = (Var("e_tx"), Var("e_ty"), Var("e_tz"))
            at = tuple(_c(Fn.ADD, t[d], q[d]) for d in range(3))
            inner = (
                Assign(Var("g"), _c(Fn.ADD, Var("g"), _c(
                    Fn.MUL, Index(ER_ARRAY, (Var("e_i"),)),
                    Index(R_ARRAY, (ef.hermite_index(at),))))),
                Assign(Var("e_i"), _c(Fn.ADD, Var("e_i"), Lit(1))),
            )
            return (
                Decl("g", Scalar.F64, init=Lit(0.0)),
                Decl("e_i", Scalar.I32, init=Lit(0)),
                _reach_loops(a, b, inner),
                Assign(Index(G_ARRAY, (ef.hermite_index(q),)), Var("g")),
            )
        return f

    def expand(a, b) -> tuple[Stmt, ...]:
        base = [ef.axis_table_index(a[d], b[d], 0, lb, lp) for d in range(3)]
        t = (Var("e_tx"), Var("e_ty"), Var("e_tz"))

        def e(d: int) -> Index:
            return Index(BRA_ARRAYS[d], (_c(Fn.ADD, base[d], t[d]),))
        return (
            Decl("e_i", Scalar.I32, init=Lit(0)),
            _reach_loops(a, b, (
                Assign(Index(ER_ARRAY, (Var("e_i"),)), _c(
                    Fn.MUL, _c(Fn.MUL, e(0), e(1)), e(2))),
                Assign(Var("e_i"), _c(Fn.ADD, Var("e_i"), Lit(1))),
            )),
        )

    def column(c: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        def cell(d: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            at, guard = element(ef.cartesian_index("c"),
                                ef.cartesian_index("d"))
            term = _c(Fn.MUL, Var("w"), Var("v"))
            work = (
                *ef.rolled_e_sum(lc, ld, c, d, lambda h: Index(G_ARRAY, (h,)),
                                 "v", tag="f", arrays=KET_ARRAYS),
                _write(at, term, sub, atomic),
            )
            return (If(guard, work),) if guard is not None else work
        return (ef.cartesian_loops(ld, ("dx", "dy", "dz"), cell, tag="d"),)

    # --- THE SPHERICAL OUTPUT: the bra row's E in solid harmonics --------
    def expand_spherical() -> tuple[Stmt, ...]:
        assert harmonics is not None
        h = harmonics
        ka, kb = Var("sa_k"), Var("sb_k")
        dec_a, a = _cart_decode(la, Var("ia"), "a")
        dec_b, b = _cart_decode(lb, Var("ib_"), "b")
        base = [ef.axis_table_index(a[d], b[d], 0, lb, lp) for d in range(3)]
        t = (Var("e_tx"), Var("e_ty"), Var("e_tz"))

        def e(d: int) -> Index:
            return Index(BRA_ARRAYS[d], (_c(Fn.ADD, base[d], t[d]),))
        at = Index(ER_ARRAY, (ef.hermite_index(t),))
        return (
            For("e_z", Lit(0), Lit(len(hermite_targets(lp))), Lit(1), (
                Assign(Index(ER_ARRAY, (Var("e_z"),)), Lit(0.0)),)),
            For(ka.name, h.at(la, "off", Var("ra")), h.at(la, "off", _c(
                Fn.ADD, Var("ra"), Lit(1))), Lit(1), (
                Decl("ia", Scalar.I32, init=h.at(la, "idx", ka)),
                *dec_a,
                Decl("ca", Scalar.F64, init=h.at(la, "val", ka)),
                For(kb.name, h.at(lb, "off", Var("rb")), h.at(lb, "off", _c(
                    Fn.ADD, Var("rb"), Lit(1))), Lit(1), (
                    Decl("ib_", Scalar.I32, init=h.at(lb, "idx", kb)),
                    *dec_b,
                    Decl("cab", Scalar.F64, init=_c(
                        Fn.MUL, Var("ca"), h.at(lb, "val", kb))),
                    _reach_loops(a, b, (Assign(at, _c(Fn.ADD, at, _c(
                        Fn.MUL, Var("cab"), _c(Fn.MUL, _c(
                            Fn.MUL, e(0), e(1)), e(2))))),)),
                )),
            )),
        )

    def g_spherical(q: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
        def term(p: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            pq_ = tuple(_c(Fn.ADD, p[d], q[d]) for d in range(3))
            return (Assign(Var("g"), _c(Fn.ADD, Var("g"), _c(
                Fn.MUL, Index(ER_ARRAY, (ef.hermite_index(p),)),
                Index(R_ARRAY, (ef.hermite_index(pq_),))))),)
        return (
            Decl("g", Scalar.F64, init=Lit(0.0)),
            ef.hermite_loops(lp, term, tag="hp"),
            Assign(Index(G_ARRAY, (ef.hermite_index(q),)), Var("g")),
        )

    # --- THE SPHERICAL OUTPUT: the ket's Cartesian columns, then c . c ----
    def ket_spherical() -> tuple[Stmt, ...]:
        assert harmonics is not None
        h = harmonics
        lam, sig, td = Var("lam"), Var("sig"), Var("td")

        def col(c: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
            def cell(d: tuple[Expr, Expr, Expr]) -> tuple[Stmt, ...]:
                return (
                    *ef.rolled_e_sum(lc, ld, c, d,
                                     lambda i: Index(G_ARRAY, (i,)), "v",
                                     tag="f", arrays=KET_ARRAYS),
                    Assign(Index(VK_ARRAY, (_c(Fn.ADD, _c(
                        Fn.MUL, ef.cartesian_index("c"), Lit(n_d)),
                        ef.cartesian_index("d")),)), Var("v")),
                )
            return (ef.cartesian_loops(ld, ("dx", "dy", "dz"), cell,
                                       tag="d"),)

        at, guard = element(lam, sig)
        term = _c(Fn.MUL, Var("w"), Var("sv"))
        work: tuple[Stmt, ...] = (
            *h.csr_sum(ld, sig, lambda k: Index(TL_ARRAY, (
                h.at(ld, "idx", k),)), "sv"),
            _write(at, term, sub, atomic),
        )
        return (
            Note("per Cartesian column (c, d): Vk[c nD + d] = SUM_q "
                 "E^{cd}_q(-X) G[q], rolled over the ket tables, LOCAL"),
            ef.cartesian_loops(lc, ("cx", "cy", "cz"), col, tag="c"),
            Note("the ket onto solid harmonics: for each lam, Tl[d] = SUM_c "
                 "c[lam][c] Vk[c nD + d]; then out[(mu nu), (lam sig)] += "
                 "(+-) w SUM_d c[sig][d] Tl[d], each sum over the CSR "
                 "tables' nonzero terms, in place"),
            For(lam.name, Lit(0), Lit(2 * lc + 1), Lit(1), (
                For(td.name, Lit(0), Lit(n_d), Lit(1), (
                    *h.csr_sum(lc, lam, lambda k: Index(VK_ARRAY, (_c(
                        Fn.ADD, _c(Fn.MUL, h.at(lc, "idx", k), Lit(n_d)),
                        td),)), "tl"),
                    Assign(Index(TL_ARRAY, (td,)), Var("tl")))),
                For(sig.name, Lit(0), Lit(2 * ld + 1), Lit(1),
                    (If(guard, work),) if guard is not None else work),
            )),
        )

    bra_part: tuple[Stmt, ...]
    if sph_bra:
        bra_part = (
            Note("the spherical row (mu, nu)'s E^{mu nu}_p = SUM_ab "
                 "c[mu][a] c[nu][b] E^{ab}_p over every |p| <= la + lb, "
                 "each Cartesian term over its reach, once"),
            *expand_spherical(),
            Note("G[q] = SUM_p E^{mu nu}_p [p+q]^(0) for every |q| <= lc "
                 "+ ld, a fold over every |p| <= la + lb"),
            ef.hermite_loops(lq, g_spherical, tag="q"),
        )
    else:
        dec_a, a = _cart_decode(la, Var("ra"), "a")
        dec_b, b = _cart_decode(lb, Var("rb"), "b")
        bra_part = (
            *dec_a, *dec_b,
            Note("the row's E^{ab}_p = (E_x E_y) E_z over its reach, once"),
            *expand(a, b),
            Note("G[q] = SUM_p E^{ab}_p [p+q]^(0) for every |q| <= lc + ld, "
                 "a fold over the row's reach in its loop order"),
            ef.hermite_loops(lq, g_of(a, b), tag="q"),
        )
    per_row: tuple[Stmt, ...] = (*bra_part, *(ket_spherical() if sph_ket else (
        Note("per column (c, d): out += (+-) w SUM_q E^{cd}_q(-X) G[q], "
             "rolled over the ket tables, in place"),
        ef.cartesian_loops(lc, ("cx", "cy", "cz"), column, tag="c"),
    )))
    ket_body: tuple[Stmt, ...] = (
        Decl("et", Scalar.F64, init=Index("zeta_cd", (ik,))),
        *(Decl(n, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"),
                                      Index("Q", (ik, Lit(d)))))
          for d, n in enumerate(PQ_PARAMS)),
        Note("theta^2 = zeta eta / (zeta + eta), j_engine.md 'Two defects in "
             "the source'"),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _c(Fn.MUL, Var("ze"), Var("et")),
            _c(Fn.ADD, Var("ze"), Var("et"))))),
        Note(f"[t]^(0), |t| <= {L}, by the plan's DAG for the quartet ({la},"
             f"{lb}|{lc},{ld}), once per record pair, then into the local R "
             "(hermite_targets order) so the rolled sums can index it"),
        *tower,
        *(Assign(Index(R_ARRAY, (Lit(i),)), Var(node_name((t, 0))))
          for i, t in enumerate(ts)),
        Note("the ket record's per-axis tables from -XQC, -XQD: "
             "E^{cd}_q(-X) = (-1)^{lc+ld-|q|} E^{cd}_q(X), exactly, so "
             "SUM_q (-1)^{|q|} E^{cd}_q G[q] = (-1)^{lc+ld} SUM_q "
             "E^{cd}_q(-X) G[q]"),
        Inline(fket, _table_binds(fket, Var("et"), ik, "XQC", "XQD",
                                  KET_ARRAYS, True)),
        *_weights(ib, ik, scatter, atomic),
        Note("the chunk's rows, serially"),
        _rows_loop(am, rows, per_row, row_decls, row_guard, "x",
                   harmonics is not None),
    )
    bra_body: tuple[Stmt, ...] = (
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        Decl("sb", Scalar.F64, init=Index("s_ab", (ib,))),
        Note("the bra record's per-axis E^{ij}_t tables, once"),
        Inline(fbra, _table_binds(fbra, Var("ze"), ib, "XPA", "XPB",
                                  BRA_ARRAYS, False)),
        Note("the ket records of the task's ket shell pair"),
        For(KET, Var("k0"), Var("k1"), Lit(1), ket_body),
    )
    return (
        Decl("tb", Scalar.I32, init=Index("task_bra", (Var(TASK),))),
        Decl("tk", Scalar.I32, init=Index("task_ket", (Var(TASK),))),
        Decl("b0", Scalar.I32, init=Index("brec0", (Var("tb"),))),
        Decl("b1", Scalar.I32, init=Index("brec1", (Var("tb"),))),
        Decl("k0", Scalar.I32, init=Index("krec0", (Var("tk"),))),
        Decl("k1", Scalar.I32, init=Index("krec1", (Var("tk"),))),
        Decl("oa", Scalar.I32, init=Index("off_a", (Var("tb"),))),
        Decl("ob", Scalar.I32, init=Index("off_b", (Var("tb"),))),
        Decl("oc", Scalar.I32, init=Index("off_c", (Var("tk"),))),
        Decl("od", Scalar.I32, init=Index("off_d", (Var("tk"),))),
        *task_decls,
        Decl("r0", Scalar.I32, init=_c(Fn.MUL, Var(CHUNK), Lit(rows))),
        *(Decl(n, Scalar.F64, (Lit(ef.axis_table_extent(la, lb)),))
          for n in BRA_ARRAYS),
        *(Decl(n, Scalar.F64, (Lit(ef.axis_table_extent(lc, ld)),))
          for n in KET_ARRAYS),
        Decl(R_ARRAY, Scalar.F64, (Lit(len(ts)),)),
        Decl(G_ARRAY, Scalar.F64, (Lit(n_q),)),
        Decl(ER_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lp)) if sph_bra
                                        else _max_reach(la, lb)),)),
        *((Decl(VK_ARRAY, Scalar.F64, (Lit(n_c * n_d),)),
           Decl(TL_ARRAY, Scalar.F64, (Lit(n_d),))) if sph_ket else ()),
        Note("the bra records of the task's bra shell pair, serially"),
        *((For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),)
          if task_guard is None else (If(task_guard, (
              For(BRA, Var("b0"), Var("b1"), Lit(1), bra_body),)),)),
    )


def _weights(ib: Var, ik: Var, scatter: bool,
             atomic: bool = False) -> tuple[Stmt, ...]:
    """`w = s_i s_k` (with `scatter`, `scale s_i s_k`) and, unless `atomic`,
    `first`, the first record pair."""
    w: Expr = _c(Fn.MUL, Var("sb"), Index("s_cd", (ik,)))
    if scatter:
        w = _c(Fn.MUL, Var("scale"), w)
    if atomic:
        return (Decl("w", Scalar.F64, init=w),)
    first: Expr = _c(Fn.MUL, _c(Fn.LT, ib, _c(Fn.ADD, Var("b0"), Lit(1))),
                     _c(Fn.LT, ik, _c(Fn.ADD, Var("k0"), Lit(1))))
    return (
        Decl("w", Scalar.F64, init=w),
        Note("the first record pair stores (+-) w v, every later one "
             "adds it: the same value as a zeroed element's first add, "
             "bit for bit"),
        Decl("first", Scalar.I32, init=first),
    )


def _write(at: Index, term: Expr, sub: bool, atomic: bool) -> Stmt:
    """`at += (+-) term`: by `AtomicAdd` with `atomic`, otherwise stored
    at the first record pair and added in place after it."""
    signed = _c(Fn.SUB, Lit(0.0), term) if sub else term
    if atomic:
        return AtomicAdd(at, signed)
    return If(Var("first"), (Assign(at, signed),),
              (Assign(at, _c(Fn.SUB if sub else Fn.ADD, at, term)),))


def _max_reach(la: int, lb: int) -> int:
    """The most Hermite `p` any row `(a, b)` reaches: max PROD (a_k+b_k+1)."""
    return max((a[0] + b[0] + 1) * (a[1] + b[1] + 1) * (a[2] + b[2] + 1)
               for a, b in ef.block_rows(la, lb))


def _reach_loops(a, b, body: tuple[Stmt, ...]) -> For:
    """`p` over the row's reach, `p_k = 0..a_k + b_k`, x outer: the I32
    loop variables `e_tx`, `e_ty`, `e_tz`."""
    def top(d: int) -> Expr:
        return _c(Fn.ADD, _c(Fn.ADD, a[d], b[d]), Lit(1))
    return For("e_tx", Lit(0), top(0), Lit(1), (
        For("e_ty", Lit(0), top(1), Lit(1), (
            For("e_tz", Lit(0), top(2), Lit(1), body),)),))


def lowstack_launch(head: tuple[Stmt, ...], am: tuple[int, int, int, int],
                    rows: int, per_item: tuple[Stmt, ...],
                    spherical: bool = False) -> tuple[Stmt, ...]:
    """A low-stack kernel body: `head`'s notes, the thread's task and chunk
    (`item = THREAD_X + BLOCK_X BLOCK_DIM_X`, `task = item / n`, `chunk =
    item - task n`, `n = task_threads`), and `per_item` under `task <
    n_task`."""
    n_rows = _n_rows(am, spherical)
    if n_rows % rows:
        raise ValueError(f"{rows} rows a thread do not divide {am}'s "
                         f"{n_rows}")
    n = n_rows // rows
    item = Var("item")
    return (
        *head,
        Note(f"launch: one thread per (task, chunk of "
             f"{rows} bra rows), {n} a task"),
        Decl("item", Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        Decl(CHUNK, Scalar.I32, init=_c(Fn.DIV, item, Var("n_task"))),
        Decl(TASK, Scalar.I32, init=_c(Fn.SUB, item, _c(
            Fn.MUL, Var(CHUNK), Var("n_task")))),
        If(_c(Fn.LT, Var(CHUNK), Lit(n)), per_item),
    )


def _differ(x: str, y: str) -> Expr:
    return _c(Fn.ADD, _c(Fn.LT, Var(x), Var(y)), _c(Fn.LT, Var(y), Var(x)))


def _both(x: Expr | None, y: Expr | None) -> Expr | None:
    if x is None or y is None:
        return y if x is None else x
    return _c(Fn.MUL, x, y)


def _params() -> tuple[Param, ...]:
    nao = Var("n_ao")
    return (
        *input_params(SCALARS),
        Param("pidx", Scalar.I32, array=True, shape=(nao, nao)),
        Param(OUT, Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Var("n_row"), Var("n_col"))),
    )


def _other_decls() -> tuple[Stmt, ...]:
    return (
        Note("other: the task does not pair a shell pair with itself; when "
             "it does, elements (pr, pc) and (pc, pr) are both the task's, "
             "one place, and the one with pc <= pr stores it"),
        Decl("other", Scalar.I32, init=_c(
            Fn.ADD, _differ("oa", "oc"), _differ("ob", "od"))))


def _place(pr: Expr, pc: Expr, same: bool) -> tuple[Index, Expr]:
    """Where the element of pair indices `(pr, pc)` goes, `eri[hi - row0,
    lo]`, and the I32 guard -- nonzero when its row `hi = max(pr, pc)` is
    in `[row0, row0 + n_row)` and, when `same` (the class may pair a shell
    pair with itself; `other` in scope), the task owns it (module
    docstring, THE SCATTER)."""
    lt = _c(Fn.LT, pr, pc)
    gap = _c(Fn.MUL, lt, _c(Fn.SUB, pc, pr))
    hi, lo = _c(Fn.ADD, pr, gap), _c(Fn.SUB, pc, gap)
    row0 = Var("row0")
    guard: Expr = _c(Fn.MUL, _c(Fn.LT, row0, _c(Fn.ADD, hi, Lit(1))),
                     _c(Fn.LT, hi, _c(Fn.ADD, row0, Var("n_row"))))
    if same:
        guard = _c(Fn.MUL, guard, _c(Fn.ADD, Var("other"), _c(
            Fn.LT, pc, _c(Fn.ADD, pr, Lit(1)))))
    return Index(OUT, (_c(Fn.SUB, hi, row0), lo)), guard


def _build_eri_lowstack(spec: Spec, name: str | None,
                        spherical: bool = False) -> Kernel:
    """`build_eri_kernel`'s low-stack form (module docstring, THE LOW-STACK
    FORM): the same parameters and output; with `spherical` every index in
    solid harmonics (THE SPHERICAL OUTPUT)."""
    la, lb, lc, ld = spec.am
    kname = name or f"eri_{la}{lb}{lc}{ld}"
    harmonics = _Harmonics(kname) if spherical else None
    pr = Var("pr")
    same = (la, lb) == (lc, ld)  # a task may pair a shell pair with itself

    def element(ci: Expr, di: Expr) -> tuple[Index, Expr | None]:
        pc = Index("pidx", (_c(Fn.ADD, Var("oc"), ci),
                            _c(Fn.ADD, Var("od"), di)))
        guard = None
        if lc == ld:  # a diagonal ket pair: its lower triangle
            guard = _c(Fn.ADD, _differ("oc", "od"), _c(
                Fn.LT, di, _c(Fn.ADD, ci, Lit(1))))
        at, owns = _place(pr, pc, same)  # the range, and (pr, pc) vs (pc, pr)
        return at, _both(guard, owns)

    row_decls = (Decl("pr", Scalar.I32, init=Index("pidx", (
        _c(Fn.ADD, Var("oa"), Var("ra")), _c(Fn.ADD, Var("ob"),
                                             Var("rb"))))),)
    row_guard = None
    if la == lb:  # a diagonal bra pair: rows rb <= ra
        row_guard = _c(Fn.ADD, _differ("oa", "ob"), _c(
            Fn.LT, Var("rb"), _c(Fn.ADD, Var("ra"), Lit(1))))
    body = lowstack_body(spec.am, 1, element, row_decls, row_guard,
                         _other_decls() if same else (), harmonics,
                         atomic=True)
    head = (Note(f"full ERI, class ({la},{lb}|{lc},{ld}) at L = "
                 f"{la + lb + lc + ld}, LOW-STACK: rows [row0, row0 + n_row) "
                 "of the lower triangle of eri[pidx(m,n), pidx(l,s)] = (mn|ls) "
                 "(eri/full_eri/packed.py, eri/eri.py)"),)
    if spherical and max(spec.am) >= 2:  # s and p: the Cartesian text
        head = (*head, Note(SPHERICAL_NOTE))
    kbody = lowstack_launch(head, spec.am, 1, body, spherical)
    return Kernel(kname, _params(), kbody,
                  harmonics.consts() if harmonics is not None else ())


# ---------------------------------------------------------------------------
# The spherical output (FreeBreakfast#2320)
# ---------------------------------------------------------------------------

VK_ARRAY = "Vk"  # one row's Cartesian ket columns, [c nD + d]
TL_ARRAY = "Tl"  # one spherical lam's row of them, SUM_c c[lam][c] Vk
SPHERICAL_NOTE = (
    "SPHERICAL (FreeBreakfast#2320): every index a real solid harmonic in "
    "aux_harmonics' convention (s and p the identity); n_ao, pidx and the "
    "offsets count spherical functions, one thread per spherical bra row "
    "(mu, nu): its E^{mu nu}_p is the c-weighted sum of the Cartesian rows' "
    "E, and each ket column's Cartesian block is formed locally and "
    "transformed before the in-place add")


class _Harmonics:
    """`aux_harmonics(l)` as `ir.Const` CSR tables keyed by the HARMONIC
    `m` (`{kernel}_hc{l}_off`, I32, `2 l + 2`: harmonic `m`'s terms are
    `off[m] .. off[m+1]`; `..._idx`, I32, the Cartesian index; `..._val`,
    F64, the coefficient), each harmonic's nonzero terms in Cartesian
    order. In global memory, named after the kernel (#766: one device link
    shares one 64 KiB constant bank)."""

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

    def csr_sum(self, l: int, m: Expr, term: Callable[[Expr], Expr],  # noqa: E741
                acc: str) -> tuple[Stmt, ...]:
        """`acc = SUM_k val[k] term(k)` over harmonic `m`'s terms, a left
        fold from 0."""
        k = Var(f"{acc}_k")
        return (Decl(acc, Scalar.F64, init=Lit(0.0)),
                For(k.name, self.at(l, "off", m),
                    self.at(l, "off", _c(Fn.ADD, m, Lit(1))), Lit(1),
                    (Assign(Var(acc), _c(Fn.ADD, Var(acc), _c(
                        Fn.MUL, self.at(l, "val", k), term(k)))),)))

    def consts(self) -> tuple[Const, ...]:
        return tuple(self.tables.values())


# ---------------------------------------------------------------------------
# The scatter passes (FreeBreakfast#2322)
# ---------------------------------------------------------------------------

SCATTER_SCALARS = SCALARS  # then `scale` (F64)
ROLE = "task_role"  # [n_task, 5]: pos_m pos_n pos_l pos_s diag
_ROLES = "mnls"


def scatter_name(am: tuple[int, int, int, int],
                 spherical: bool = True) -> str:
    """The scatter kernel's name: `sxeri_{la}{lb}{lc}{ld}`, or `xeri_`
    with Cartesian functions."""
    return ("sxeri_" if spherical else "xeri_") + "".join(map(str, am))


def _scatter_params() -> tuple[Param, ...]:
    nao, ntask = Var("n_ao"), Var("n_task")
    head = input_params(SCATTER_SCALARS)
    n = len(SCATTER_SCALARS)
    return (
        *head[:n],
        Param("scale", Scalar.F64),
        *head[n:],
        Param(ROLE, Scalar.I32, array=True, shape=(ntask, Lit(5))),
        Param("pidx", Scalar.I32, array=True, shape=(nao, nao)),
        Param(OUT, Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Var("n_row"), Var("n_col"))),
    )


def _is(v: Expr, j: int) -> Expr:
    """I32 `v == j` for `v` in 0..3, by `LT` alone."""
    if j == 0:
        return _c(Fn.LT, v, Lit(1))
    if j == 3:
        return _c(Fn.LT, Lit(2), v)
    return _c(Fn.MUL, _c(Fn.LT, Lit(j - 1), v), _c(Fn.LT, v, Lit(j + 1)))


def build_scatter_kernel(cls: Spec | tuple[int, int, int, int], *,
                         name: str | None = None,
                         spherical: bool = True,
                         skip_idle: bool = False) -> Kernel:
    """One pass's kernel of a class (module docstring, THE SCATTER
    PASSES): the low-stack form over the task's WHOLE block, each element
    placed by the task's roles, `scale` folded into `w`, added by
    `AtomicAdd`. `sxeri_`, every index in solid harmonics (THE SPHERICAL
    OUTPUT); `xeri_` with `spherical=False`. `skip_idle` (off; THE
    SCATTER PASSES, "the idle rows") returns a thread whose bra row writes
    nothing before its records."""
    spec = _spec(cls)
    if spec.levers:
        raise ValueError(f"{spec.key()}: the full ERI kernel takes no levers")
    la, lb, lc, ld = spec.am
    kname = name or scatter_name(spec.am, spherical)
    harmonics = _Harmonics(kname) if spherical else None
    task = Var(TASK)

    def sel(r: str, j: int) -> Var:
        return Var(f"s{r}{j}")

    task_decls: list[Stmt] = [Note(
        "the task's roles: the block position (0..3 = a, b, c, d) of the "
        "target's m, n, l, s, as selectors s{role}{position}, and diag, "
        "its target row block being its column block")]
    for k, r in enumerate(_ROLES):
        task_decls.append(Decl(f"p{r}", Scalar.I32,
                               init=Index(ROLE, (task, Lit(k)))))
        task_decls.extend(Decl(sel(r, j).name, Scalar.I32,
                               init=_is(Var(f"p{r}"), j)) for j in range(4))
    task_decls.append(Decl("diag", Scalar.I32, init=Index(ROLE, (task,
                                                                Lit(4)))))
    guard: Expr | None = None
    if skip_idle:
        nb = _width(lb, spherical)
        task_decls += [
            Note("AN IDLE ROW: the bra holds both m and n (or l and s) of "
                 "the target -- the Coulomb term -- and the row's n > m (s "
                 "> l), so none of its elements writes (a diagonal bra "
                 "pair's upper rows); the thread returns before its "
                 "records"),
            Decl("ia_", Scalar.I32, init=_c(Fn.DIV, Var(CHUNK), Lit(nb))),
            Decl("ib_r", Scalar.I32, init=_c(Fn.SUB, Var(CHUNK), _c(
                Fn.MUL, Var("ia_"), Lit(nb)))),
        ]
        fa_, fb_ = (_c(Fn.ADD, Var("oa"), Var("ia_")),
                    _c(Fn.ADD, Var("ob"), Var("ib_r")))

        def bra_f(r: str) -> Expr:
            return _c(Fn.ADD, _c(Fn.MUL, sel(r, 0), fa_),
                      _c(Fn.MUL, sel(r, 1), fb_))

        def idle(hi: str, lo: str) -> Expr:
            on_bra = _c(Fn.MUL, _c(Fn.LT, Var(f"p{hi}"), Lit(2)),
                        _c(Fn.LT, Var(f"p{lo}"), Lit(2)))
            return _c(Fn.MUL, on_bra, _c(Fn.LT, bra_f(hi), bra_f(lo)))
        guard = _c(Fn.LT, _c(Fn.ADD, idle("m", "n"), idle("l", "s")),
                   Lit(1))
    fa = _c(Fn.ADD, Var("oa"), Var("ra"))
    fb = _c(Fn.ADD, Var("ob"), Var("rb"))
    row_decls = tuple(
        Decl(f"h{r}", Scalar.I32, init=_c(Fn.ADD, _c(Fn.MUL, sel(r, 0), fa),
                                          _c(Fn.MUL, sel(r, 1), fb)))
        for r in _ROLES)

    def element(ci: Expr, di: Expr) -> tuple[Index, Expr | None]:
        fc = _c(Fn.ADD, Var("oc"), ci)
        fd = _c(Fn.ADD, Var("od"), di)
        m, n, l_, s = (_c(Fn.ADD, Var(f"h{r}"), _c(Fn.ADD, _c(
            Fn.MUL, sel(r, 2), fc), _c(Fn.MUL, sel(r, 3), fd)))
            for r in _ROLES)
        pr, pc = Index("pidx", (m, n)), Index("pidx", (l_, s))
        at, in_range = _place(pr, pc, False)
        owns = _c(Fn.MUL, _c(Fn.MUL, _c(Fn.LT, n, _c(Fn.ADD, m, Lit(1))),
                             _c(Fn.LT, s, _c(Fn.ADD, l_, Lit(1)))),
                  _c(Fn.ADD, _c(Fn.LT, Var("diag"), Lit(1)), _c(
                      Fn.LT, pc, _c(Fn.ADD, pr, Lit(1)))))
        return at, _c(Fn.MUL, owns, in_range)

    body = lowstack_body(spec.am, 1, element, row_decls, None,
                         tuple(task_decls), harmonics, scatter=True,
                         task_guard=guard, atomic=True)
    head = (Note(f"full ERI SCATTER PASS, class ({la},{lb}|{lc},{ld}) at L "
                 f"= {la + lb + lc + ld}: the whole block of each task, "
                 "element (a, b, c, d) to the target ((m n), (l s)) its "
                 "roles name, scale w, AtomicAdd, rows [row0, row0 + "
                 "n_row) of the lower triangle (eri/full_eri/packed.py, "
                 "THE SCATTER PASSES)"),)
    if spherical and max(spec.am) >= 2:
        head = (*head, Note(SPHERICAL_NOTE))
    kbody = lowstack_launch(head, spec.am, 1, body, spherical)
    return Kernel(kname, _scatter_params(), kbody,
                  harmonics.consts() if harmonics is not None else ())
