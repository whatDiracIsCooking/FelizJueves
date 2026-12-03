"""The full_eri scatter passes' two cost cuts (#773), MEASURED -- not a test.

At MOLECULE SCALE (hexane, C6H14, 20 atoms in cc-pVDZ, spherical: 78
shells, 154 functions, `n_pp` 11,935; the last quarter of the packed rows,
a launch per class of ~10^4 to 10^5 tasks, so the card is full and the
times are throughput, not one thread's latency), per class, ONE PROCESS a
class: both arms are units of one runner and alternate in one sequence
(`harness_driver.run_sequence`, `REPEATS` timed runs after `WARMUP`), and
the per-launch events are summed over the classes:

  - CUT 2, the Coulomb pass's idle rows (shipped OFF, neutral):
    `build_scatter_kernel(..., skip_idle=False)` (#772's kernel) against
    `skip_idle=True` (a thread whose bra row writes nothing returns before
    its records), for each of
    the three terms -- the exchange terms are the guard's cost alone, since
    their bra never holds both indices of a target pair. The two arms'
    slabs must be bit-identical (the guard only drops threads that write
    nothing).
  - CUT 1, one task for both exchange terms where `L == S` or `M == N`: its
    CEILING, the time of the second exchange pass's tasks whose target
    block has a diagonal shell pair (the evaluation the cut would save),
    against the whole second pass (packed, THE SCATTER PASSES, "one task
    for both exchange terms": not done, on this ceiling).

Printed only, no store row. Run as (the card's lock held, as every sweep):

    devtools/measure.sh scatter-cuts --backend cuda
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from eri_full_driver import THREADS, _args
from harness_driver import (
    Step,
    Zeros,
    build_runner,
    emit_unit,
    run_sequence,
    units_runner,
)
from oracle import basis as ob
from test_kernel_device import _toolchain

from felizjueves.ao import bse
from felizjueves.eri.full_eri import kernel_eri
from felizjueves.eri.full_eri.packed import (
    COULOMB,
    EXCHANGE_L,
    EXCHANGE_S,
    ScatterClass,
    n_functions,
    n_packed,
    row_range,
    scatter_classes,
)

WARMUP, REPEATS = 2, 5
JOBS = 16


def hexane() -> list[tuple[int, tuple[float, float, float]]]:
    """C6H14, a zigzag chain (bohr): C-C 2.9, C-H 2.06."""
    cc, ch, half = 2.9, 2.06, math.radians(54.75)
    atoms: list[tuple[int, tuple[float, float, float]]] = []
    for i in range(6):
        x, y = i * cc * math.sin(half), (i % 2) * cc * math.cos(half)
        s = -1 if i % 2 == 0 else 1
        atoms += [(6, (x, y, 0.0)), (1, (x, y + s * 0.7, ch * 0.9)),
                  (1, (x, y + s * 0.7, -ch * 0.9))]
    xl = 5 * cc * math.sin(half)
    atoms += [(1, (-1.9, -0.5, 0.0)), (1, (xl + 1.9, 2.17, 0.0))]
    return atoms


def _steps(c: ScatterClass, n: int, span, term_add: int, scale: float,
           kern) -> Step:
    grid, block = kernel_eri.launch_shape(
        c.n_task, THREADS, rows=kernel_eri.task_threads(c.am, True, True))
    return Step(kern, grid, block, {**_args(c, n, span), "add": term_add,
                                    "scale": scale})


def _coinciding(c: ScatterClass) -> ScatterClass | None:
    """The tasks of `c` whose target block has a diagonal shell pair
    (`M == N` or `L == S`), or None."""
    keep = []
    for t, (tb, tk, role) in enumerate(zip(c.task_bra, c.task_ket,
                                           c.task_role, strict=True)):
        q = (*c.bra.pairs[tb], *c.ket.pairs[tk])
        m, n_, l_, s = (q[role[k]] for k in range(4))
        if m == n_ or l_ == s:
            keep.append(t)
    if not keep:
        return None
    return replace(c, task_bra=tuple(c.task_bra[t] for t in keep),
                   task_ket=tuple(c.task_ket[t] for t in keep),
                   task_role=tuple(c.task_role[t] for t in keep))


def _runner(tc, backend, work: Path, name: str, arms) -> Path:
    """One runner over the arms' kernels, each its own unit."""
    units = [(emit_unit(k, backend, work), [k.name]) for k, _ in arms]
    return build_runner(tc, units_runner(backend, units, work, name),
                        work / name)


def _ab(binary: Path, work: Path, arms) -> tuple[list[float], list]:
    """`arms` = [(kernel, Step)]: one sequence alternating them, each onto
    its own slab and arrays; the per-arm mean launch time (ms) over the
    timed runs, and the slabs."""
    buffers: dict = {}
    steps = []
    for i, (k, st) in enumerate(arms):
        args = dict(st.args)
        for p in k.params:
            if p.array and p.name != kernel_eri.OUT:
                buffers[f"{p.name}{i}"] = np.ascontiguousarray(
                    args[p.name], dtype=np.int32 if p.type.name == "I32"
                    else np.float64)
                args[p.name] = f"{p.name}{i}"
        buffers[f"eri{i}"] = Zeros((int(args["n_row"]), int(args["n_col"])))
        args[kernel_eri.OUT] = f"eri{i}"
        steps.append(Step(k, st.grid, st.block, args))
    ran = run_sequence(binary, work / "run", buffers, steps,
                       outs=[f"eri{i}" for i in range(len(arms))],
                       runs=REPEATS, warmup=WARMUP, timeout=1800)
    ms = [float(np.mean([r[i] for r in ran.launch_ns])) / 1e6
          for i in range(len(arms))]
    return ms, [ran.load(f"eri{i}")[0] for i in range(len(arms))]


def _measure(backend: str, request, tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tc = _toolchain(backend, request)
    basis = ob.from_bse(bse.named("cc-pVDZ"), hexane())
    n = n_functions(basis, True)[1]
    npp = n_packed(n)
    rows = (npp * 3 // 4, npp)
    span = row_range(basis, rows, True)
    print(f"\nhexane/cc-pVDZ: {len(basis.shells)} shells, n_ao {n}, n_pp "
          f"{npp}, rows {rows}")

    def kern(am, skip, tag):
        return kernel_eri.build_scatter_kernel(
            am, spherical=True, skip_idle=skip,
            name=f"{tag}{''.join(map(str, am))}")

    jobs = []
    for term in (COULOMB, EXCHANGE_L, EXCHANGE_S):
        for c in scatter_classes(basis, term, rows, True):
            old, new = kern(c.am, False, "o"), kern(c.am, True, "n")
            arms = [(old, _steps(c, n, span, 0, 1.0, old)),
                    (new, _steps(c, n, span, 0, 1.0, new))]
            sub = _coinciding(c) if term == EXCHANGE_S else None
            if sub is not None:
                part = kern(c.am, False, "c")
                arms.append((part, _steps(sub, n, span, 0, 1.0, part)))
            jobs.append((term, c, arms))

    work = Path(os.environ.get("FJ_SCATTER_CUTS_DIR", tmp_path))
    with ThreadPoolExecutor(JOBS) as pool:
        binaries = list(pool.map(
            lambda it: _runner(tc, backend, work / f"j{it[0]}",
                               f"ab{it[0]}", it[1][2]), enumerate(jobs)))
    if os.environ.get("FJ_SCATTER_CUTS_BUILD_ONLY"):
        return
    totals: dict = {}
    for i, ((term, c, arms), binary) in enumerate(zip(jobs, binaries,
                                                      strict=True)):
        cells = c.n_task * kernel_eri.task_threads(c.am, True, True)
        ms, slabs = _ab(binary, work / f"j{i}", arms)
        assert np.array_equal(slabs[0], slabs[1]), (
            f"{term} {c.am}: the arms' slabs differ")
        t = totals.setdefault(term, [0.0, 0.0, 0.0, 0, 0])
        t[0] += ms[0]
        t[1] += ms[1]
        t[2] += ms[2] if len(ms) > 2 else 0.0
        t[3] += c.n_task
        t[4] += cells
        print(f"{term} {c.am}: {c.n_task} tasks {cells} cells  old "
              f"{ms[0]:.3f} new {ms[1]:.3f} ms" + (
                  f"  coinciding {ms[2]:.3f}" if len(ms) > 2 else ""))
    for term, (o, nw, co, nt, cells) in totals.items():
        print(f"TOTAL {term}: {nt} tasks {cells} cells, old {o:.2f} ms, "
              f"skip_idle {nw:.2f} ms ({nw / o:.3f}x)"
              + (f", coinciding tasks {co:.2f} ms ({co / o:.3f} of the pass)"
                 if co else ""))


@pytest.mark.cuda
def test_cuda_scatter_cuts_build(request, tmp_path, monkeypatch):
    """The runners alone (no card): run first, with FJ_SCATTER_CUTS_DIR,
    so the timed run's builds are the compiler cache's."""
    monkeypatch.setenv("FJ_SCATTER_CUTS_BUILD_ONLY", "1")
    _measure("cuda", request, tmp_path)


@pytest.mark.cuda
@pytest.mark.gpu
def test_cuda_scatter_cuts(request, tmp_path):
    _measure("cuda", request, tmp_path)


@pytest.mark.hip
@pytest.mark.gpu
def test_hip_scatter_cuts(request, tmp_path):
    _measure("hip", request, tmp_path)

