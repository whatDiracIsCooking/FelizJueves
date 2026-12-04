"""The packed full ERI, and `J` and `K` by GEMV over it, built ON A CARD.

    eri_steps(classes, n_ao, span=None, split=None)   -> [Step]
    split_pairs(args, size)                           -> args, sub-pairs
    gemv_step(n_pp, eri, Dp)                          -> Step
    kperm_step(eri)                                   -> Step
    interpret(classes, n_ao, *, init, span=None)      -> the slab, interpreted
    interpret_gemv(eri, D)                            -> J (or K over X_pp)
    interpret_kperm(eri)                              -> X_pp, interpreted
    build_on_card(classes, n_ao, backend, tc, workdir, span=None) -> the slab
    coulomb_on_card(eri, D, backend, tc, workdir)     -> J
    exchange_on_card(eri, D, backend, tc, workdir)    -> (X_pp, K)
    scatter_steps(basis, passes, rows=None, spherical=True) -> [Step]
    interpret_scatter(basis, passes, *, init, rows=None, spherical=True)
                                                      -> the slab, interpreted
    zeroed(basis, keep=None, rows=None, spherical=False) -> the slab handed in
    lower(basis, rows)                                -> the scatter's slab

THE SLAB HANDED IN. The kernels add into `eri` (`kernel_eri`, THE
ACCUMULATION), so a caller zeroes what they write: `zeroed` is the slab
with the elements the classes in `keep` own zero and every other one NaN,
`lower` the scatter's, every element of the range's lower triangle zero
and the rest NaN. An element written without being owned, or above the
diagonal, comes back NaN.

THE SCATTER PASSES (FreeBreakfast#2322): a slab's passes (`packed.Pass`,
`G_PASSES`, `X_PASSES`) are one launch per class of each pass's
`packed.scatter_classes`, in order, the slab carried from launch to launch
and from pass to pass; the kernels are `kernel_eri.build_scatter_kernel`'s,
one per class whatever the pass (term and scale are its arguments).

The records and tasks are `eri.full_eri.packed.eri_classes`', the kernels
`kernel_eri.build_eri_kernel`'s, `kernel_kperm.build_kperm_kernel`'s and
`kernel_gemv.build_gemv_kernel`'s, emitted
by `emit/cuda.py` / `emit/hip.py` unchanged into `workdir` -- harness, in
`test/`, not a second emitter.

`spherical` builds the `seri_` kernels (`kernel_eri`, THE SPHERICAL
OUTPUT) over `packed.eri_classes(..., spherical=True)`, `n_ao` then the
spherical function count.

`span` is a launch's `(row0, n_row, n_col)` (`packed.row_range`; None is
every row, `(0, n_pp, n_pp)`): the kernels write that slab of the lower
triangle, and `packed.mirror` of the whole one is the `ERI_pp` the permute
and the GEMV take.

ON THE SHARED RUNNER (#649): one runner per class's unit, one launch per
class, one thread per task, the slab carried from class to class. Every
element is owned by one task and added into by one thread in its own
order, so the chain runs `RUNS` times and every run must be bit-identical
to the first; the permute and the GEMV are one thread per column and
bit-reproducible too. `K` is the same GEMV kernel over `X_pp`.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from conftest import Toolchain
from harness_driver import Step, build_steps, run_chain
from plan_driver import RUNS

from felizjueves.eri.full_eri import kernel_eri, kernel_gemv, kernel_kperm
from felizjueves.eri.full_eri.packed import (
    EriClass,
    Pass,
    n_functions,
    n_packed,
    owned,
    pack_density,
    pair_index,
    pair_of,
    row_range,
    scatter_classes,
    unpack,
)
from felizjueves.ir import Intent, Kernel
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys

THREADS = 32  # lanes per block; not numerical
JOBS = min(8, os.cpu_count() or 1)  # unit compiles at once, per build
GEMV_THREADS = 128

_INT = ("brec0", "brec1", "off_a", "off_b", "krec0", "krec1", "off_c",
        "off_d", "task_bra", "task_ket", "task_role")


def _check_signature(kern: Kernel) -> None:
    names = [p.name for p in kern.params]
    want = [*kernel_eri.SCALARS, *kernel_eri.RECORD_ARRAYS,
            *kernel_eri.INDEX_ARRAYS, kernel_eri.OUT]
    if names != want or kern.params[-1].intent is not Intent.OUT:
        raise ValueError(f"{kern.name}: signature {names}, the staging "
                         f"wants {want}")


Span = tuple[int, int, int]


def _span(n_ao: int, span: Span | None) -> Span:
    n_pp = n_packed(n_ao)
    return (0, n_pp, n_pp) if span is None else span


def _args(c: EriClass, n_ao: int, span: Span | None) -> dict:
    arr = {k: np.asarray(v, dtype=np.int32 if k in _INT else np.float64)
           for k, v in c.arrays().items()}
    row0, n_row, n_col = _span(n_ao, span)
    return {"n_task": c.n_task, "n_brec": c.bra.n_rec, "n_krec": c.ket.n_rec,
            "n_bpair": c.bra.n_pair, "n_kpair": c.ket.n_pair, "n_ao": n_ao,
            "row0": row0, "n_row": n_row, "n_col": n_col, **arr,
            "pidx": np.asarray(pair_index(n_ao), dtype=np.int32)}


def split_pairs(args: dict, size: int) -> dict:
    """`args` (`_args`') with every shell pair launched as SUB-PAIRS
    (FreeBreakfast#2538): its record range cut into near-equal ranges of at
    most `size` records, each a pair-table row with the pair's offsets, and
    each task named once per sub-pair of its bra and of its ket, its roles
    copied (`kernel_eri`, THE ACCUMULATION)."""
    out = dict(args)
    first = {}
    for side, (r0, r1, o0, o1) in (("b", ("brec0", "brec1", "off_a", "off_b")),
                                   ("k", ("krec0", "krec1", "off_c", "off_d"))):
        rows, starts = [], []
        for p in range(len(args[r0])):
            a, b = int(args[r0][p]), int(args[r1][p])
            starts.append(len(rows))
            for part in np.array_split(np.arange(a, b), -(-(b - a) // size)):
                rows.append((int(part[0]), int(part[-1]) + 1,
                             int(args[o0][p]), int(args[o1][p])))
        starts.append(len(rows))
        first[side] = starts
        for j, k in enumerate((r0, r1, o0, o1)):
            out[k] = np.array([r[j] for r in rows], dtype=np.int32)
        out[f"n_{side}pair"] = len(rows)
    sub = [(t, i, j) for t in range(len(args["task_bra"]))
           for i in range(first["b"][args["task_bra"][t]],
                          first["b"][args["task_bra"][t] + 1])
           for j in range(first["k"][args["task_ket"][t]],
                          first["k"][args["task_ket"][t] + 1])]
    out["task_bra"] = np.array([i for _, i, _ in sub], dtype=np.int32)
    out["task_ket"] = np.array([j for _, _, j in sub], dtype=np.int32)
    if "task_role" in args:
        out["task_role"] = np.asarray(args["task_role"])[
            [t for t, _, _ in sub]].astype(np.int32)
    out["n_task"] = len(sub)
    return out


def eri_steps(classes: Sequence[EriClass], n_ao: int, *,
              lowstack: bool | None = None,
              span: Span | None = None,
              spherical: bool = False,
              split: int | None = None) -> list[Step]:
    """One launch per class in `classes`, every argument but `eri`;
    `lowstack` and `spherical` are `build_eri_kernel`'s (None: each
    class's rule); `split`, sub-pairs of at most that many records
    (`split_pairs`)."""
    steps = []
    for c in classes:
        kern = kernel_eri.build_eri_kernel(c.am, lowstack=lowstack,
                                           spherical=spherical)
        _check_signature(kern)
        args = _args(c, n_ao, span)
        if split is not None:
            args = split_pairs(args, split)
        grid, block = kernel_eri.launch_shape(
            args["n_task"], THREADS,
            rows=kernel_eri.task_threads(c.am, lowstack, spherical))
        steps.append(Step(kern, grid, block, args))
    return steps


def gemv_step(n_pp: int, eri: np.ndarray, Dp: np.ndarray) -> Step:
    """The GEMV's launch, every argument but `Jp`."""
    grid, block = kernel_gemv.launch_shape(n_pp, GEMV_THREADS)
    return Step(kernel_gemv.build_gemv_kernel(), grid, block,
                {"n_pp": n_pp, "eri": np.ascontiguousarray(eri),
                 "Dp": np.asarray(Dp, dtype=np.float64)})


def _kperm_args(eri: np.ndarray) -> dict:
    n_pp = eri.shape[0]
    n_ao = (int(np.sqrt(8 * n_pp + 1)) - 1) // 2
    assert n_packed(n_ao) == n_pp
    pm, pn = pair_of(n_ao)
    return {"n_ao": n_ao, "n_pp": n_pp,
            "pm": np.asarray(pm, dtype=np.int32),
            "pn": np.asarray(pn, dtype=np.int32),
            "pidx": np.asarray(pair_index(n_ao), dtype=np.int32),
            "eri": np.ascontiguousarray(eri)}


def kperm_step(eri: np.ndarray) -> Step:
    """The exchange permute's launch, every argument but `X`."""
    grid, block = kernel_kperm.launch_shape(eri.shape[0], GEMV_THREADS)
    return Step(kernel_kperm.build_kperm_kernel(), grid, block,
                _kperm_args(eri))


def interpret_kperm(eri: np.ndarray, *, threads: int = 5) -> np.ndarray:
    """`X_pp` from the interpreted permute over `eri`."""
    n_pp = eri.shape[0]
    grid, block = kernel_kperm.launch_shape(n_pp, threads)
    return Interpreter(kernel_kperm.build_kperm_kernel(),
                       launch=Launch(grid, block, 1)).run(
        **_kperm_args(eri), X=np.full((n_pp, n_pp), np.nan))[kernel_kperm.OUT]


def interpret(classes: Sequence[EriClass], n_ao: int, *,
              init: np.ndarray, threads: int = 3,
              lowstack: bool | None = None,
              span: Span | None = None,
              spherical: bool = False,
              split: int | None = None) -> np.ndarray:
    """The slab of `span` from the interpreted kernels of `classes`, onto
    `init` (its shape the slab's: every subscript is bounds-checked);
    `split`, `eri_steps`'."""
    eri = init
    for c in classes:
        args = _args(c, n_ao, span)
        if split is not None:
            args = split_pairs(args, split)
        grid, block = kernel_eri.launch_shape(
            args["n_task"], threads,
            rows=kernel_eri.task_threads(c.am, lowstack, spherical))
        eri = Interpreter(kernel_eri.build_eri_kernel(c.am,
                                                      lowstack=lowstack,
                                                      spherical=spherical),
                          launch=Launch(grid, block, 1), boys=boys).run(
            **args, eri=eri)[kernel_eri.OUT]
    return eri


def interpret_gemv(eri: np.ndarray, D, *, threads: int = 7) -> np.ndarray:
    """`J` from the interpreted GEMV over `eri` and `pack_density(D)`."""
    n_pp = eri.shape[0]
    grid, block = kernel_gemv.launch_shape(n_pp, threads)
    Jp = Interpreter(kernel_gemv.build_gemv_kernel(),
                     launch=Launch(grid, block, 1)).run(
        n_pp=n_pp, eri=eri, Dp=np.array(pack_density(D)),
        Jp=np.zeros(n_pp))[kernel_gemv.OUT]
    return np.array(unpack(list(Jp), len(D)))


def build_on_card(classes: Sequence[EriClass], n_ao: int, backend: str,
                  tc: Toolchain, workdir: Path, *,
                  lowstack: bool | None = None, span: Span | None = None,
                  init: np.ndarray | None = None,
                  spherical: bool = False) -> np.ndarray:
    """The slab of `span` of `classes` built on the card onto `init` (zero
    when None), the chain run `RUNS` times bit-identically. The caller
    holds the card (its device fixture)."""
    steps = eri_steps(classes, n_ao, lowstack=lowstack, span=span,
                      spherical=spherical)
    binaries = build_steps(tc, backend, steps, workdir, jobs=JOBS)
    _, n_row, n_col = _span(n_ao, span)
    if init is None:
        init = np.zeros((n_row, n_col))
    outs = run_chain(binaries, steps, kernel_eri.OUT, init, workdir,
                     runs=RUNS)
    assert all(np.array_equal(outs[0], x, equal_nan=True)
               for x in outs[1:]), "runs differ"
    return outs[0]


def coulomb_on_card(eri: np.ndarray, D, backend: str, tc: Toolchain,
                    workdir: Path) -> np.ndarray:
    """`J` by the GEMV on the card over `eri` and `pack_density(D)`."""
    n_pp = eri.shape[0]
    step = gemv_step(n_pp, eri, pack_density(D))
    binaries = build_steps(tc, backend, [step], workdir / "gemv")
    outs = run_chain(binaries, [step], kernel_gemv.OUT, np.zeros(n_pp),
                     workdir / "gemv", runs=RUNS)
    assert all(np.array_equal(outs[0], x) for x in outs[1:]), "runs differ"
    return np.array(unpack(list(outs[0]), len(D)))


def exchange_on_card(eri: np.ndarray, D, backend: str, tc: Toolchain,
                     workdir: Path) -> tuple[np.ndarray, np.ndarray]:
    """`(X_pp, K)`: the permute on the card over `eri`, then `K` by the GEMV
    on the card over `X_pp` and `pack_density(D)`, each `RUNS` times."""
    n_pp = eri.shape[0]
    step = kperm_step(eri)
    binaries = build_steps(tc, backend, [step], workdir / "kperm")
    outs = run_chain(binaries, [step], kernel_kperm.OUT,
                     np.zeros((n_pp, n_pp)), workdir / "kperm", runs=RUNS)
    assert all(np.array_equal(outs[0], x) for x in outs[1:]), "runs differ"
    X = outs[0]
    K = coulomb_on_card(X, D, backend, tc, workdir / "k")
    return X, K


def _scatter_signature(kern: Kernel) -> None:
    names = [p.name for p in kern.params]
    want = [*kernel_eri.SCATTER_SCALARS, "scale", *kernel_eri.RECORD_ARRAYS,
            *kernel_eri.INDEX_ARRAYS[:-1], kernel_eri.ROLE, "pidx",
            kernel_eri.OUT]
    if names != want or kern.params[-1].intent is not Intent.OUT:
        raise ValueError(f"{kern.name}: signature {names}, the staging "
                         f"wants {want}")


def scatter_steps(basis, passes: Sequence[Pass], rows=None, *,
                  spherical: bool = True,
                  threads: int = THREADS,
                  skip_idle: bool = False,
                  split: int | None = None) -> list[Step]:
    """Every pass's launches over `rows`, in order: one per class of its
    `scatter_classes`, every argument but `eri` (`skip_idle`,
    `build_scatter_kernel`'s; `split`, `eri_steps`')."""
    n = n_functions(basis, spherical)[1]
    span = row_range(basis, rows, spherical)
    steps = []
    for p in passes:
        for c in scatter_classes(basis, p.term, rows, spherical):
            kern = kernel_eri.build_scatter_kernel(c.am, spherical=spherical,
                                                   skip_idle=skip_idle)
            _scatter_signature(kern)
            args = _args(c, n, span)
            if split is not None:
                args = split_pairs(args, split)
            grid, block = kernel_eri.launch_shape(
                args["n_task"], threads,
                rows=kernel_eri.task_threads(c.am, True, spherical))
            steps.append(Step(kern, grid, block,
                              {**args, "scale": float(p.scale)}))
    return steps


def interpret_scatter(basis, passes: Sequence[Pass], *, init: np.ndarray,
                      rows=None, spherical: bool = True,
                      threads: int = 3, skip_idle: bool = False,
                      split: int | None = None) -> np.ndarray:
    """The slab of `rows` after `passes`, interpreted, onto `init`."""
    eri = init
    for s in scatter_steps(basis, passes, rows, spherical=spherical,
                           threads=threads, skip_idle=skip_idle,
                           split=split):
        eri = Interpreter(s.kernel, launch=Launch(s.grid, s.block, 1),
                          boys=boys).run(**s.args, eri=eri)[kernel_eri.OUT]
    return eri


def zeroed(basis, keep=None, rows=None, spherical: bool = False) -> np.ndarray:
    """The slab over `rows` the kernels of the classes in `keep` (every
    class when None) add into: their owned elements zero, every other one
    NaN (module docstring, THE SLAB HANDED IN)."""
    return np.where(np.array(owned(basis, keep, rows, spherical)), 0.0, np.nan)


def lower(basis, rows) -> np.ndarray:
    """The spherical slab over `rows` a slab's scatter passes add into:
    its lower triangle zero, the rest NaN."""
    r0, n_row, n_col = row_range(basis, rows, True)
    return np.where(np.tril(np.ones((n_row, n_col), dtype=bool), r0), 0.0,
                    np.nan)
