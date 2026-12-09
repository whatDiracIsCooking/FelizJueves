"""The `[p|q]` kernel of `[JEngine, v2, Alg. 1]`, built as a `Kernel`, not text.

    build_pq_kernel(L | spec) -> Kernel              n_batches = 1
    build_pq_kernels(spec)    -> tuple[Kernel, ...]  one per batch, atomized
    build_pq_split(spec, n_chunks, max_dens=1)
                              -> tuple[Kernel, ...]  batch x slot chunk, atomized
    pq_name(L | spec)         -> str                 build_pq_kernel's name, unbuilt

`build_pq_kernel` is one kernel per class, ONE BATCH (n_batches = 1), no
atomics; `build_pq_kernels` is a split class as a set of kernels, one per
batch of the plan, each contracting only its batch's targets and each
writing `J_p` through `passes.atomize` (see its docstring for the launch
convention and why the asymmetry is deliberate). Each
consumes the plan (pipeline steps 1-3: the sieved MILD DAG), the schedule
(step 4) and the IR, and is pipeline step 5's input: a backend (`emit/`) only
spells it. It is not under `plan/`, whose package is host-side counting.

THE DATA, per launch. A *bra index* is one Hermite Gaussian product of the bra
side (centre `P`, exponent `zeta`, Schwarz bound `Ip`) and carries the vector
`J_p` over the bra Hermite functions `p` (|p| <= lp); a *ket index* is one of
the ket side (`Q`, `eta`, `Iq`, its density bound `Dmax`) and carries the
density vector `D_q` over |q| <= lq. With L = lp + lq, every `[p|q]` is
`(-1)^|q| [p+q]^(0)` ([JEngine, v2, eqs. 7-9]), so the recurrence of one
(bra, ket) pair -- `recurrence.recurrence_body`, the class's DAG in its
schedule -- forms exactly the targets `[r]^(0)`, |r| <= L, and nothing else.

    params  n_bra n_ket (I32)  tau (F64)
            P[n_bra, 3]  zeta[n_bra]  Ip[n_bra]                  bra side
            Q[n_ket, 3]  eta[n_ket]   Iq[n_ket]  Dmax[n_ket]     ket side
            D[n_ket, n_q]                                         density
            J[n_bra, n_p]  (OUT)                                  J_p

with `p` and `q` in `plan.targets.hermite_targets(lp)` / `(lq)` order.

THE CONTRACT, from docs/implementation/j_engine.md, each as an IR node:

- one warp per bra index, `bra = THREAD_X + BLOCK_X * BLOCK_DIM_X`; the
  launch is `launch_shape(n_bra, lanes)` -- blockDim = (1, lanes), so the
  `lanes` consecutive threads of a warp share one bra index. The warp width
  is the device target's fact, never the IR's: it appears here only as the
  argument a caller reads from `device.Arch`.
- kets strip-mined over `THREAD_Y`, stride `BLOCK_DIM_Y`: a `For`;
- the screen `Dmax * Ip * Iq < tau` is a `Break`, not a skip, because the
  kets ARRIVE SORTED descending by `Iq * Dmax` -- a precondition carried in
  the kernel as a `Note`. Unsorted kets make the break a WRONG ANSWER, not a
  slow one (test/test_kernel.py shows it);
- `J_p` accumulated in a `Space.SHARED` array, one slot per lane, then one
  `WarpReduce` per `p` -- per `p` the batch TOUCHES (`batch_contraction`);
  in the one-batch case that is every `p`;
- the global write is a plain `Assign` by lane 0, one per bra index per
  block, NOT an `AtomicAdd`, in the single-batch case. `[JEngine, v2,
  Alg. 1]` presents line 10 as atomic-free and §5 corrects it once a class is
  split, which is why a batch kernel's write is atomized.

ONLY THE KET CONTRACTION IS AT SHELL-QUARTET LEVEL: `J_p = SUM_q [p|q] D_q`
([JEngine, v2, eqs. 20-22]). The `E` transform is bra-pair-only and is not in
this kernel, so it never materialises `[ab|cd]`: the only per-quartet values
are the recurrence's LOCAL scalars, and the only array it declares is the
shared `J_p` accumulator.

SHARED FOOTPRINT: `n_p * blockDim.y * 8` bytes for one batch, and for a
batch the number of `p` it touches in place of `n_p`. The default class for an int
L (`pq_spec`) splits L as lp = ceil(L/2), lq = floor(L/2), so for L <= 16,
lp <= 8, n_p <= 165, and the accumulator is at most 42 240 bytes at 32
lanes -- under the 48 KiB both of this box's cards give a block. A bra-heavy
split such as (16,0|0,0) needs 969 slots per lane and does not fit; that is a
launch-time limit, not an IR one, and the kernel tier is where it is measured.

PAST THE ONE-BATCH REACH (#796). `build_pq_split(spec, n_chunks)` cuts
each batch's touched `p` (`batch_contraction`) into `n_chunks` contiguous
near-equal CHUNKS and builds one kernel per (batch, chunk): the whole
batch's recurrence, the contraction of that chunk's `p` alone (a target no
chunk `p` reads, and every node only such targets feed, is dropped:
`_drop_dead`),
the shared accumulator `n_chunk * blockDim.y * 8` bytes, the write
atomized as a batch kernel's is. The launch is `build_pq_kernels'`: every
kernel, one `J` the caller zeroes. Batches shrink each kernel's DAG (the
stack and the compile), chunks its shared footprint; `kernel_gjab`'s
measured choice (`PQ_SPLIT`) names one pair per class it needs.

SEVERAL DENSITIES (#796). `max_dens = C > 1` (on `build_pq_kernel` and
`build_pq_split`) carries `n_dens <= C` densities a launch (`n_dens` a
run-time I32 after `n_ket`): `D[n_dens, n_ket, n_q]`, `J[n_dens, n_bra,
n_p]`. One recurrence a (bra, ket) pair serves every density: the
contraction is a rolled loop over `d < n_dens` into a PER-THREAD LOCAL
accumulator `Jl[C * n_slot]` (the shared one would grow C-fold), reduced
and written per density after the ket loop. The screen reads one `Dmax`
a ket: the caller's max over the launch's densities. Each density's `J` is
the one-density kernel's arithmetic in the same order, so it is BITWISE
that density's `max_dens = 1` launch. Its text does not grow with `C`; the
local array does (`C * n_slot * 8` bytes of stack), which is what the
measured rule bounds.

Nothing here is CUDA- or HIP-specific, and nothing here imports `reference/`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import fields, is_dataclass

from felizjueves.eri.j_coulomb.levers import fused, mixed
from felizjueves.ir import (
    Assign,
    Break,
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
    WarpReduce,
)
from felizjueves.ir.passes import atomize
from felizjueves.mmd.recurrence import (
    PQ_PARAMS,
    THETA,
    fundamental_prelude,
    node_name,
    recurrence_body,
)
from felizjueves.plan.dag import BatchDag
from felizjueves.plan.pipeline import plan
from felizjueves.plan.schedule import schedule
from felizjueves.plan.targets import R, hermite_targets
from felizjueves.spec import Operator, Spec, Target, lever_provenance

__all__ = [
    "JSH",
    "KET",
    "SORTED_KETS",
    "batch_contraction",
    "builder_plan",
    "lever_notes",
    "build_pq_kernel",
    "build_pq_kernels",
    "build_pq_split",
    "chunks",
    "pq_shared_bytes",
    "pq_name",
    "bra_functions",
    "ket_functions",
    "launch_shape",
    "k_spec",
    "pq_spec",
    "split",
]

KET = "k"  # the strip-mined ket loop's variable: what iteration counts key on
JSH = "Jsh"  # the shared J_p accumulator

SORTED_KETS = (
    "PRECONDITION: kets arrive sorted by Iq * Dmax, descending. The screen "
    "below is a break, not a continue: once Dmax * Ip * Iq < tau the whole "
    "tail is under it too. Unsorted kets make the break a wrong answer, not a "
    "slow one ([JEngine, v2, Alg. 1]; j_engine.md, 'The [p|q] kernel contract')"
)


# ---------------------------------------------------------------------------
# The class
# ---------------------------------------------------------------------------


def pq_spec(L: int, levers: tuple[str, ...] = (), n_batches: int = 1) -> Spec:
    """The default class of total L: (ceil(L/2), 0 | floor(L/2), 0), one
    batch unless `n_batches` says otherwise."""
    if type(L) is not int or L < 0:
        raise ValueError(f"L = {L!r} is not an int >= 0")
    return Spec(Operator.COULOMB, 0, ((L + 1) // 2, 0, L // 2, 0), Target.J,
                levers, n_batches)


def k_spec(L: int, *, n_batches: int = 1) -> Spec:
    """The default K class of total L: the one declared way to name a K cell.

    L splits as `pq_spec` splits it -- lp = ceil(L/2), lq = floor(L/2) -- so
    the K cell and the J cell of one L share (lp, lq), hence one plan and one
    Tables 1-3 row. Each pair's order is then distributed over its two
    shells, larger first: (la, lc) = (ceil(lp/2), floor(lp/2)), and
    (lb, ld) likewise from lq. `am` is `(la, lc, lb, ld)`, the Hermite
    pairing, bra first (`spec.py`, #196), so `split` reads (la + lc, lb + ld)
    unchanged.
    """
    if type(L) is not int or L < 0:
        raise ValueError(f"L = {L!r} is not an int >= 0")
    lp, lq = (L + 1) // 2, L // 2
    am = ((lp + 1) // 2, lp // 2, (lq + 1) // 2, lq // 2)
    return Spec(Operator.COULOMB, 0, am, Target.K, (), n_batches)


def split(spec: Spec) -> tuple[int, int]:
    """(lp, lq) = (l1 + l2, l3 + l4): the bra and ket Hermite orders.

    For a K class, `am = (la, lc, lb, ld)`, that is (la + lc, lb + ld)."""
    l1, l2, l3, l4 = spec.am
    return l1 + l2, l3 + l4


def pq_name(cls: int | Spec) -> str:
    """The name `build_pq_kernel(cls)` gives its kernel, without building it:
    `pq_L{L}_p{lp}_q{lq}`, a fixed function of the class (#419)."""
    spec = pq_spec(cls) if isinstance(cls, int) else cls
    lp, lq = split(spec)
    return f"pq_L{lp + lq}_p{lp}_q{lq}"


def bra_functions(spec: Spec) -> tuple[R, ...]:
    """The bra Hermite functions p, |p| <= lp: the layout of `J[bra, :]`."""
    return hermite_targets(split(spec)[0])


def ket_functions(spec: Spec) -> tuple[R, ...]:
    """The ket Hermite functions q, |q| <= lq: the layout of `D[ket, :]`."""
    return hermite_targets(split(spec)[1])


def launch_shape(n_bra: int, lanes: int) -> tuple[int, tuple[int, int]]:
    """(grid, (blockDim.x, blockDim.y)) = (n_bra, (1, lanes)): one warp per bra.

    `lanes` is the device's warp width (`device.Arch`), passed in -- the IR
    does not know it. A wider block puts two warps on one bra index, each
    writing its own partial sum: the contract forbids it.
    """
    return n_bra, (1, lanes)


# ---------------------------------------------------------------------------
# Expression helpers
# ---------------------------------------------------------------------------


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _tree(terms: list[Expr]) -> Expr:
    """A balanced ADD tree: shallow, so a long sum does not nest 165 deep."""
    if len(terms) == 1:
        return terms[0]
    mid = len(terms) // 2
    return _c(Fn.ADD, _tree(terms[:mid]), _tree(terms[mid:]))


def _f64(name: str, *, array: bool = True, intent: Intent = Intent.IN,
         shape: tuple[Expr, ...] = ()) -> Param:
    return Param(name, Scalar.F64, array=array, intent=intent, shape=shape)


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------


def build_pq_kernel(cls: int | Spec, *, name: str | None = None,
                    max_dens: int = 1) -> Kernel:
    """The [p|q] kernel of `[JEngine, v2, Alg. 1]` for one class, one batch.

    `cls` is a total L (the class `pq_spec(L)`) or a `Spec`. The recurrence is
    `pipeline.plan(spec)`'s DAG in `schedule`'s order; `n_batches != 1` is
    refused, because a split class writes `J_p` from several kernels and
    needs atomics: that is `build_pq_kernels`.

    The plan's levers are the plan layer's: `no-sieve`, and `tuned` (#161),
    the searched board's recorded cut and seed orders
    (`pipeline.tuned_plan`; a cell with no recorded choice is refused). A
    kernel-body lever (`levers.VOCABULARY`, #337) stays with the builder,
    which records it in the kernel as a `Note` (`lever_notes`); the plan
    never sees it (`builder_plan`). With no lever every emitted byte is the
    literal reconstruction's.
    """
    spec = pq_spec(cls) if isinstance(cls, int) else cls
    if not isinstance(spec, Spec):
        raise TypeError(f"build_pq_kernel takes an int L or a Spec, not {cls!r}")
    if spec.n_batches != 1:
        raise ValueError(
            f"n_batches = {spec.n_batches}: a split class writes J_p from "
            "several kernels and needs atomics ([JEngine, v2, §5]); "
            "build_pq_kernels builds it")
    _max_dens(spec, max_dens)
    (dag,) = builder_plan(spec).dags
    if name is None:
        name = pq_name(spec) + (f"_d{max_dens}" if max_dens > 1 else "")
    return _pq_kernel(spec, dag, name, "one batch", max_dens=max_dens)


def _max_dens(spec: Spec, max_dens: int) -> None:
    if type(max_dens) is not int or max_dens < 1:
        raise ValueError(f"max_dens is an int of at least 1, not {max_dens!r}")
    if max_dens > 1 and spec.kernel_body_levers():
        raise ValueError("SEVERAL DENSITIES (max_dens > 1) takes no "
                         "kernel-body lever: it is a form of the literal body")


def chunks(touched: tuple, n_chunks: int) -> tuple[tuple, ...]:
    """`touched` cut into `n_chunks` contiguous pieces, the first
    `len % n_chunks` one longer; refused when a piece would be empty."""
    if type(n_chunks) is not int or not 1 <= n_chunks <= len(touched):
        raise ValueError(f"n_chunks = {n_chunks!r} is not in 1..{len(touched)}")
    q, r = divmod(len(touched), n_chunks)
    out, at = [], 0
    for c in range(n_chunks):
        n = q + (c < r)
        out.append(touched[at:at + n])
        at += n
    return tuple(out)


def build_pq_split(spec: Spec, n_chunks: int, *,
                   max_dens: int = 1) -> tuple[Kernel, ...]:
    """PAST THE ONE-BATCH REACH (#796): one kernel per (batch of
    `plan(spec)`, chunk of that batch's touched `p`), in partition order
    then chunk order, each atomized; launched as `build_pq_kernels`' are,
    into one `J` the caller zeroes. Named `pq_name(spec)`, the batch's
    `_{direction}{a}_{b}` when `n_batches > 1`, then `_c{i}of{n_chunks}`
    and `_d{max_dens}` for SEVERAL DENSITIES. `n_chunks = 1` with one
    batch is still atomized: it is the split form, not the one-batch one."""
    if not isinstance(spec, Spec):
        raise TypeError(f"build_pq_split takes a Spec, not {spec!r}")
    _max_dens(spec, max_dens)
    out = []
    for b, dag in enumerate(builder_plan(spec).dags):
        stem = pq_name(spec)
        if spec.n_batches > 1:
            direction, a, c = dag.batch
            stem += f"_{direction}{a}_{c}"
        parts = chunks(batch_contraction(spec, dag), n_chunks)
        for i, part in enumerate(parts):
            name = (f"{stem}_c{i}of{n_chunks}"
                    + (f"_d{max_dens}" if max_dens > 1 else ""))
            head = (f"batch {b + 1} of {spec.n_batches}, chunk {i + 1} of "
                    f"{n_chunks} ({len(part)} p)")
            out.append(atomize(_pq_kernel(spec, dag, name, head,
                                          touched=part, max_dens=max_dens)))
    return tuple(out)


def pq_shared_bytes(kernel: Kernel, lanes: int) -> int:
    """The shared `J_p` accumulator's bytes at `lanes` lanes: 0 for a
    SEVERAL DENSITIES kernel (its accumulator is local)."""
    from felizjueves.ir import walk
    decl = [s for s in walk(kernel.body) if isinstance(s, Decl)
            and s.name == JSH]
    if not decl:
        return 0
    (d,) = decl
    return d.shape[0].value * lanes * 8


def build_pq_kernels(spec: Spec) -> tuple[Kernel, ...]:
    """One kernel per batch of `plan(spec)`, in partition order, each atomized.

    `n_batches == 1` delegates to `build_pq_kernel`: one kernel, a plain
    write, byte-identical to it -- so its golden files stay the control.

    A batch's kernel is named `pq_L{L}_p{lp}_q{lq}_{direction}{a}_{b}`, after
    `recurrence.build_recurrence_kernel`'s convention, and contracts only the
    `(p, q)` pairs whose `p + q` is one of that batch's targets (see
    `batch_contraction`); its write-back is `passes.atomize`d.

    THE ASYMMETRY IS DELIBERATE. The one-batch kernel keeps the plain write
    and a split one is atomic throughout: `[JEngine, v2, Alg. 1]` line 10 is
    atomic-free, and §5 corrects it only for the split case, where several
    kernels write the same `J_p`. Do not "unify" the two without a
    measurement -- an atomic the one-batch class does not need is a cost.

    THE LAUNCH, a convention rather than a type (its consumer, the kernel
    tier, has not fixed a signature): every kernel takes the same arguments
    and the same `launch_shape(n_bra, lanes)`, and they run in the returned
    order -- `Plan.dags` order -- into ONE `J` that the caller ZEROES first.
    Each batch adds its partial `J_p`; the batches' targets partition the
    class, so the partial sums add up to the whole. The sorted-ket
    precondition (`SORTED_KETS`) is per launch, so every batch carries it.
    The fundamentals are recomputed per batch, on purpose ([JEngine, v2,
    §5]): hoisting them across batches is a lever needing a measurement, and
    would reintroduce the cross-batch dependency batching exists to remove.
    """
    if not isinstance(spec, Spec):
        raise TypeError(f"build_pq_kernels takes a Spec, not {spec!r}")
    if spec.n_batches == 1:
        return (build_pq_kernel(spec),)
    lp, lq = split(spec)
    out = []
    for i, dag in enumerate(builder_plan(spec).dags):
        direction, a, b = dag.batch
        name = f"pq_L{lp + lq}_p{lp}_q{lq}_{direction}{a}_{b}"
        head = (f"batch {i + 1} of {spec.n_batches}, "
                f"{direction.upper()}_{{{a},{b}}}")
        out.append(atomize(_pq_kernel(spec, dag, name, head)))
    return tuple(out)


def builder_plan(spec: Spec):
    """`pipeline.plan` of `spec` without its kernel-body levers (#337).

    Those levers are the builder's (`levers.VOCABULARY`), not the plan
    layer's, which refuses any lever it does not implement; the rest (`no-
    sieve`, `tuned`) reach the plan as they always have."""
    return plan(spec.without_kernel_body_levers())


def lever_notes(spec: Spec) -> tuple[Note, ...]:
    """One provenance `Note` per kernel-body lever `spec` carries, in key
    order: what makes a lever-carrying build observable in its `Kernel`
    (#337). Empty for every spec without one, so no literal byte moves."""
    return tuple(Note(lever_provenance(lv))
                 for lv in spec.kernel_body_levers())


Contraction = tuple[tuple[int, R, tuple[tuple[int, R], ...]], ...]


def batch_contraction(spec: Spec, dag: BatchDag) -> Contraction:
    """What one batch's kernel contracts: `((i, p, ((j, q), ...)), ...)`.

    Every bra function `p` (index `i` in `bra_functions(spec)`) with at least
    one ket function `q` (index `j` in `ket_functions(spec)`) such that
    `(p + q, 0)` is one of `dag.targets`, with those `q` in order. A `p` with
    no such `q` is UNTOUCHED by the batch and is absent: no shared slot, no
    `WarpReduce`, no write -- not an added zero. This is the ONE list the
    kernel's shared extent, its reductions and its write-back all key on.
    """
    out = []
    for i, p in enumerate(bra_functions(spec)):
        qs = tuple((j, q) for j, q in enumerate(ket_functions(spec))
                   if ((p[0] + q[0], p[1] + q[1], p[2] + q[2]), 0) in dag.targets)
        if qs:
            out.append((i, p, qs))
    return tuple(out)


def _names_read(obj: object) -> Iterator[str]:
    """Every identifier `obj` (a statement, an expression, or a tuple of
    them) mentions, nested bodies included -- a superset of what it reads,
    which is all `_drop_dead` needs to stay safe."""
    if isinstance(obj, Var):
        yield obj.name
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _names_read(x)
    elif is_dataclass(obj) and not isinstance(obj, type):
        if isinstance(obj, Index):
            yield obj.array
        for f in fields(obj):
            if f.name != "name":
                yield from _names_read(getattr(obj, f.name))
        if hasattr(obj, "name_in_kernel") and obj.name_in_kernel is not None:
            yield obj.name_in_kernel


def _drop_dead(body: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """`body` less every local scalar `Decl` nothing after it reads (#796).

    A chunk of the split `[p|q]` contracts only its own `p`, so targets of
    the batch's recurrence no chunk `p` reads -- and the nodes only they
    feed -- are formed and never read. The device compiler would drop them
    anyway, but nvcc warns on each (#177-D), and a warning in generated
    text fails the compile phase (#92): so the emitter drops them. Only a
    straight-line `Decl` with an initialiser is ever removed; every other
    statement is kept, and everything it mentions is live."""
    live: set[str] = set()
    kept: list[Stmt] = []
    for s in reversed(body):
        if (isinstance(s, Decl) and not s.shape and s.space is Space.LOCAL
                and s.init is not None):
            if s.name not in live:
                continue
            live.update(_names_read(s.init))
        else:
            live.update(_names_read(s))
        kept.append(s)
    return tuple(reversed(kept))


def _contraction(touched, jsh, ket, target=Var) -> list[Stmt]:
    """The contraction block: one shared update per touched `p`, reading
    each target `[p+q]^(0)` as `target(name)` (a plain `Var`, or `mixed`'s
    widening of an F32 one)."""
    contract: list[Stmt] = [
        Note("J_p += SUM_q (-1)^|q| [p+q]^(0) D_q, [JEngine, v2, eqs. 7-9, "
             "20-22]: the only shell-quartet-level contraction; [ab|cd] is "
             "never formed"),
    ]
    for slot, (_, p, pairs) in enumerate(touched):
        plus: list[Expr] = []
        minus: list[Expr] = []
        for j, q in pairs:
            r = (p[0] + q[0], p[1] + q[1], p[2] + q[2])
            term = _c(Fn.MUL, target(node_name((r, 0))), ket("D", Lit(j)))
            (minus if sum(q) % 2 else plus).append(term)
        value: Expr = jsh(slot)
        if plus:
            value = _c(Fn.ADD, value, _tree(plus))
        if minus:
            value = _c(Fn.SUB, value, _tree(minus))
        contract.append(Assign(jsh(slot), value))
    return contract


def _pair_region(spec, dag, order, operands, touched, jsh,
                 ket) -> tuple[Stmt, ...]:
    """The ket loop's tail: the pair operands (`PQ_d`, `eta`, `theta`), the
    fundamentals' prelude, the recurrence region, then the contraction --
    or, under the `fused` lever (#344, `j_levers.fused`), the two
    interleaved so each target is contracted as it is formed; under the
    `mixed` lever (#346, `j_levers.mixed`), the operands narrowed and the
    prelude and recurrence F32 inside the FP64 boundary. The two compose."""
    levers = spec.kernel_body_levers()
    is_fused = fused.FUSED in levers
    ms = [m for (r, m) in order if not any(r)]
    target = Var
    if mixed.MIXED in levers:
        prelude, fundamental = mixed.prelude(ms)
        head = (*mixed.operands(operands), *prelude)
        body = mixed.narrow(recurrence_body(dag, order, fundamental),
                            dag.targets, widen_targets=is_fused)
        target = mixed.widen
    else:
        prelude, fundamental = fundamental_prelude(ms)
        head = (*operands, *prelude)
        body = recurrence_body(dag, order, fundamental)
    if is_fused:
        return (*head, *fused.fuse(body, touched, jsh=jsh,
                                   density=lambda j: ket("D", Lit(j))))
    return (*head, *body, *_contraction(touched, jsh, ket, target))


def _pq_kernel(spec: Spec, dag: BatchDag, name: str, head: str, *,
               touched: tuple | None = None, max_dens: int = 1) -> Kernel:
    """The [p|q] kernel over one batch's DAG, with the plain lane-0 write;
    `touched` (a chunk of `batch_contraction`'s) narrows the contraction."""
    if max_dens > 1:
        return _pq_kernel_dens(spec, dag, name, head, touched, max_dens)
    lp, lq = split(spec)
    ps, qs = bra_functions(spec), ket_functions(spec)
    order = schedule(dag)
    prune = touched is not None  # a chunk: drop what it never reads
    if touched is None:
        touched = batch_contraction(spec, dag)
    if not touched:
        raise ValueError(f"batch {dag.batch} of {spec.key()} contracts nothing")

    k, ty = Var(KET), Call(Fn.THREAD_Y)
    bra = Var("bra")

    def jsh(slot: int, lane: Expr = ty) -> Index:
        return Index(JSH, (Lit(slot), lane))

    def ket(arr: str, *more: Expr) -> Index:
        return Index(arr, (k, *more))

    # --- one (bra, ket) pair: the screen, PQ and theta, the recurrence ------
    pq_decls = [
        Decl(n, Scalar.F64, init=_c(Fn.SUB, Var(f"P{d}"), ket("Q", Lit(d))))
        for d, n in enumerate(PQ_PARAMS)
    ]
    operands: tuple[Stmt, ...] = (
        *pq_decls,
        Decl("et", Scalar.F64, init=ket("eta")),
        Note("theta^2 = zeta eta / (zeta + eta), j_engine.md 'Two defects in "
             "the source'"),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _c(Fn.MUL, Var("ze"), Var("et")),
            _c(Fn.ADD, Var("ze"), Var("et"))))),
    )

    ket_body: tuple[Stmt, ...] = (
        Decl("bound", Scalar.F64,
             init=_c(Fn.MUL, Var("Ib"), _c(Fn.MUL, ket("Iq"), ket("Dmax")))),
        Note("screen: Dmax * Ip * Iq < tau, and every later ket is under it "
             "too (sorted) -- so break"),
        If(_c(Fn.LT, Var("bound"), Var("tau")), (Break(),)),
        *_pair_region(spec, dag, order, operands, touched, jsh, ket),
    )
    if prune:
        ket_body = _drop_dead(ket_body)

    # --- one bra index: zero, strip-mine the kets, reduce, write ------------
    per_bra: list[Stmt] = [
        Note("accumulate J_p in shared memory, one slot per lane"),
        *(Assign(jsh(slot), Lit(0.0)) for slot in range(len(touched))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (bra, Lit(d))))
          for d in range(3)),
        Decl("ze", Scalar.F64, init=Index("zeta", (bra,))),
        Decl("Ib", Scalar.F64, init=Index("Ip", (bra,))),
        Note("kets strip-mined over threadIdx.y, stride blockDim.y"),
        For(KET, ty, Var("n_ket"), Call(Fn.BLOCK_DIM_Y), ket_body),
        Note("reduce J_p across the warp: every lane sees the sum"),
    ]
    for slot, (i, _, _) in enumerate(touched):
        per_bra += [Decl(f"Jp{i}", Scalar.F64),
                    WarpReduce(Var(f"Jp{i}"), jsh(slot))]
    per_bra += [
        Note("plain write, NOT atomic: one batch per class, so this kernel is "
             "the only writer of J_p. [JEngine, v2, Alg. 1] line 10 is "
             "atomic-free; §5 corrects it once a class is split (milestone 3)"),
        If(_c(Fn.LT, ty, Lit(1)), tuple(
            Assign(Index("J", (bra, Lit(i))), Var(f"Jp{i}"))
            for i, _, _ in touched)),
    ]

    body: tuple[Stmt, ...] = (
        Note(f"[JEngine, v2, Alg. 1]: J_p = SUM_q [p|q] D_q, class lp={lp} "
             f"lq={lq} (L={lp + lq}), {head}, no atomics"),
        *lever_notes(spec),
        Note(SORTED_KETS),
        Note("launch: blockDim = (1, warp width), one warp per bra index"),
        Decl("bra", Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        Decl(JSH, Scalar.F64, (Lit(len(touched)), Call(Fn.BLOCK_DIM_Y)),
             Space.SHARED),
        If(_c(Fn.LT, bra, Var("n_bra")), tuple(per_bra)),
    )
    nb, nk = Var("n_bra"), Var("n_ket")
    params = (
        Param("n_bra", Scalar.I32),
        Param("n_ket", Scalar.I32),
        _f64("tau", array=False),
        _f64("P", shape=(nb, Lit(3))), _f64("zeta", shape=(nb,)),
        _f64("Ip", shape=(nb,)),
        _f64("Q", shape=(nk, Lit(3))), _f64("eta", shape=(nk,)),
        _f64("Iq", shape=(nk,)), _f64("Dmax", shape=(nk,)),
        _f64("D", shape=(nk, Lit(len(qs)))),
        _f64("J", intent=Intent.OUT, shape=(nb, Lit(len(ps)))),
    )
    return Kernel(name, params, body)


JL = "Jl"  # SEVERAL DENSITIES: the per-thread local J_p accumulator
DENS = "d"

DENS_NOTE = (
    "SEVERAL DENSITIES (#796): n_dens <= max_dens densities a launch, "
    "D[n_dens, n_ket, n_q] -> J[n_dens, n_bra, n_p]; one recurrence a "
    "(bra, ket) pair, the contraction a rolled loop over the densities into "
    "a per-thread local accumulator, reduced per density after the kets; "
    "Dmax is the caller's max over the launch's densities")


def _pq_kernel_dens(spec: Spec, dag: BatchDag, name: str, head: str,
                    touched: tuple | None, max_dens: int) -> Kernel:
    """`_pq_kernel` carrying `n_dens <= max_dens` densities (#796)."""
    lp, lq = split(spec)
    ps, qs = bra_functions(spec), ket_functions(spec)
    order = schedule(dag)
    prune = touched is not None  # a chunk: drop what it never reads
    if touched is None:
        touched = batch_contraction(spec, dag)
    if not touched:
        raise ValueError(f"batch {dag.batch} of {spec.key()} contracts nothing")
    nt = len(touched)

    k, ty, d = Var(KET), Call(Fn.THREAD_Y), Var(DENS)
    bra = Var("bra")

    def jl(slot: int) -> Index:
        return Index(JL, (_c(Fn.ADD, _c(Fn.MUL, d, Lit(nt)), Lit(slot)),))

    def ket(arr: str, *more: Expr) -> Index:
        if arr == "D":
            return Index("D", (d, k, *more))
        return Index(arr, (k, *more))

    operands: tuple[Stmt, ...] = (
        *(Decl(n, Scalar.F64, init=_c(Fn.SUB, Var(f"P{x}"), ket("Q", Lit(x))))
          for x, n in enumerate(PQ_PARAMS)),
        Decl("et", Scalar.F64, init=ket("eta")),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _c(Fn.MUL, Var("ze"), Var("et")),
            _c(Fn.ADD, Var("ze"), Var("et"))))),
    )
    ms = [m for (r, m) in order if not any(r)]
    prelude, fundamental = fundamental_prelude(ms)
    nd = Var("n_dens")
    ket_body: tuple[Stmt, ...] = (
        Decl("bound", Scalar.F64,
             init=_c(Fn.MUL, Var("Ib"), _c(Fn.MUL, ket("Iq"), ket("Dmax")))),
        Note("screen: Dmax * Ip * Iq < tau (Dmax over the launch's "
             "densities), every later ket under it too (sorted) -- so break"),
        If(_c(Fn.LT, Var("bound"), Var("tau")), (Break(),)),
        *operands, *prelude, *recurrence_body(dag, order, fundamental),
        Note("one recurrence, every density: a rolled loop over d"),
        For(DENS, Lit(0), nd, Lit(1),
            tuple(_contraction(touched, jl, ket))),
    )
    if prune:
        ket_body = _drop_dead(ket_body)
    per_bra: list[Stmt] = [
        Note("accumulate J_p per density in a per-thread local array"),
        For("i", Lit(0), Lit(max_dens * nt), Lit(1),
            (Assign(Index(JL, (Var("i"),)), Lit(0.0)),)),
        *(Decl(f"P{x}", Scalar.F64, init=Index("P", (bra, Lit(x))))
          for x in range(3)),
        Decl("ze", Scalar.F64, init=Index("zeta", (bra,))),
        Decl("Ib", Scalar.F64, init=Index("Ip", (bra,))),
        Note("kets strip-mined over threadIdx.y, stride blockDim.y"),
        For(KET, ty, Var("n_ket"), Call(Fn.BLOCK_DIM_Y), ket_body),
    ]
    reduce: list[Stmt] = [Note("reduce J_p across the warp, per density")]
    for slot, (i, _, _) in enumerate(touched):
        reduce += [Decl(f"Jp{i}", Scalar.F64),
                   WarpReduce(Var(f"Jp{i}"), jl(slot))]
    reduce.append(If(_c(Fn.LT, ty, Lit(1)), tuple(
        Assign(Index("J", (d, bra, Lit(i))), Var(f"Jp{i}"))
        for i, _, _ in touched)))
    per_bra.append(For(DENS, Lit(0), nd, Lit(1), tuple(reduce)))

    body: tuple[Stmt, ...] = (
        Note(f"[JEngine, v2, Alg. 1]: J_p = SUM_q [p|q] D_q, class lp={lp} "
             f"lq={lq} (L={lp + lq}), {head}, no atomics"),
        Note(DENS_NOTE),
        Note(SORTED_KETS),
        Note("launch: blockDim = (1, warp width), one warp per bra index"),
        Decl("bra", Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        Decl(JL, Scalar.F64, (Lit(max_dens * nt),)),
        If(_c(Fn.LT, bra, Var("n_bra")), tuple(per_bra)),
    )
    nb, nk = Var("n_bra"), Var("n_ket")
    params = (
        Param("n_bra", Scalar.I32),
        Param("n_ket", Scalar.I32),
        Param("n_dens", Scalar.I32),
        _f64("tau", array=False),
        _f64("P", shape=(nb, Lit(3))), _f64("zeta", shape=(nb,)),
        _f64("Ip", shape=(nb,)),
        _f64("Q", shape=(nk, Lit(3))), _f64("eta", shape=(nk,)),
        _f64("Iq", shape=(nk,)), _f64("Dmax", shape=(nk,)),
        _f64("D", shape=(nd, nk, Lit(len(qs)))),
        _f64("J", intent=Intent.OUT, shape=(nd, nb, Lit(len(ps)))),
    )
    return Kernel(name, params, body)
