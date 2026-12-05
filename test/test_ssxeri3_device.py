"""`ssxeri3_` (#762) ON A CARD: one class, against the interpreter.

THE CASE. `ssxeri3_033` -- one of test_kernel_ssxeri3.py's scripted picks,
`la < lb` so the pair is staged swapped -- on test_kernel_xeri3.py's ladder
bases, one launch over every cell, into an `X` whose cells' slots the
caller zeroes (#2535: the kernel adds into them) and every other entry a
sentinel.

THE WITNESS is the interpreted kernel over the same arrays
(`df_grad_launch.run_xeri3(spherical=True)`), itself held to `xeri3_`'s
block carried to the harmonics on the host in test_kernel_ssxeri3.py.

THE BOUND, the issue's and test_kernel_ssxeri3.py's: `|X_dev - X_interp|
<= REL max|X|`, `REL = 1e-12`. The card runs the interpreter's arithmetic
(no fast math, no reassociation) with its own `exp` and Boys, which differ
by ulps (test_xeri3_device.py's `1e-13`), well inside it. Every slot the
cells do not own keeps the sentinel; each slot is one thread's, its
`AtomicAdd`s in that thread's order, so the `RUNS` runs are BIT-IDENTICAL.

THE SUB-CELLS (#2535, `split`): `ssxeri3_010` on test_kernel_geri3.py's
contracted bases, each cell's bra and aux records cut in two
(`df_grad_launch.split_cells`), against the interpreter over the WHOLE
cells: the same bound, now also covering the reordered adds (16 eps,
test_kernel_xeri3.py's sub-cell bound, is far inside `REL`). The order of
a slot's adds is the card's, so the runs are not held bit-identical.

THE BLOCK-SHARED TOWER (#779, `shared`): the same case in that form over
compact tables, the whole block of `THREADS` on the cell, each slot still
one item's (`kernel_xeri3.slot_classes`): the same bound, sentinel and
bit-identical runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from df_grad_launch import (
    n_spherical,
    run_xeri3,
    split_cells,
    to_spherical,
    xeri3_arrays,
)
from grad_driver import THREADS
from harness_driver import Step, build_steps, run_chain
from plan_driver import RUNS
from test_kernel_device import _toolchain
from test_kernel_geri3 import AUX, BASIS, NUCLEI
from test_kernel_ssxeri3 import REL, owned, picked
from test_kernel_xeri3 import _ladder_bases
from tiers import by_l

from felizjueves.eri.density_fit.eri3 import eri3_classes
from felizjueves.gradient.kernel_xeri3 import (
    build_xeri3_kernel,
    launch_shape,
    xeri3_name,
)
from felizjueves.reference.boys import boys

CLS = (0, 3, 3)
SPLIT_CLS = (0, 1, 0)
SENTINEL = 7.25
COMPILE_BUDGET_S = 300.0  # the user's per-compile budget (#613)


def _run(backend: str, request, tmp_path: Path, shared: bool,
         split: int = 1) -> None:
    tc = _toolchain(backend, request)
    c3 = SPLIT_CLS if split > 1 else CLS
    basis, aux = (BASIS, AUX) if split > 1 else _ladder_bases(CLS)
    n_ao, n_blk = n_spherical(basis), n_spherical(aux)
    (cls,) = [c for c in eri3_classes(basis, aux)
              if (c.la, c.lb, c.lP) == c3]
    arrs = xeri3_arrays(cls, basis, aux, NUCLEI)
    if split > 1:
        arrs = split_cells(arrs, split)
        assert len(arrs["ab_rec0"]) > len(cls.cells)
    n_cell = len(arrs["ab_rec0"])
    grid, block = launch_shape(n_cell, THREADS)
    arrs = to_spherical(arrs, basis, aux)
    steps = [Step(build_xeri3_kernel(c3, spherical=True, compact=shared,
                                     shared=shared), grid, block,
                  {**arrs, "n_cell": n_cell, "n_bra_rec": cls.n_bra_rec,
                   "n_aux_rec": cls.n_aux_rec, "n_ao": n_ao,
                   "n_blk": n_blk, "aux0": 0, "row0": 0, "n_row": n_ao})]
    mask = owned(basis, aux, c3)
    # the caller zeroes the cells' slots (#2535); every other entry a sentinel
    X0 = np.where(mask, 0.0, SENTINEL)[None].repeat(3, axis=0)
    bins = build_steps(tc, backend, steps, tmp_path,
                       timeout=COMPILE_BUDGET_S)
    got = run_chain(bins, steps, "X", X0, tmp_path / "runs", runs=RUNS)
    want, ran = run_xeri3(basis, aux, NUCLEI, boys=boys, classes={c3},
                          spherical=True, X=X0.copy(), compact=shared,
                          shared=shared, threads=THREADS,
                          lanes=THREADS if shared else 1)
    assert ran == (c3,)
    scale = float(np.abs(want[:, mask]).max())
    errs = [float(np.abs(x[:, mask] - want[:, mask]).max() / scale)
            for x in got]
    print(f"\n{backend} {xeri3_name(c3, spherical=True)} shared={shared}"
          f" split={split}"
          ": |X_dev - "
          f"X_interp| / max|X| per run {errs}; bit-identical "
          f"{all(np.array_equal(got[0], x) for x in got)}")
    assert scale > 0
    assert max(errs) <= REL
    for x in got:
        assert np.all(x[:, ~mask] == SENTINEL)
        if split == 1:
            assert np.array_equal(x, got[0])


_PARAM = [by_l(CLS, sum(CLS) + 1, id=xeri3_name(CLS, spherical=True))]
_SPLIT_PARAM = [by_l(SPLIT_CLS, sum(SPLIT_CLS) + 1,
                     id=xeri3_name(SPLIT_CLS, spherical=True))]
# the per-thread form, and THE BLOCK-SHARED TOWER (#779) over compact tables
FORMS = pytest.mark.parametrize("shared", [False, True],
                                ids=["per_thread", "shared"])


def test_the_case_is_a_scripted_pick() -> None:
    assert CLS in picked()


@pytest.mark.cuda
@pytest.mark.gpu
@pytest.mark.parametrize("cls", _PARAM)
@FORMS
def test_cuda_ssxeri3_matches_the_interpreter(cls, shared, request,
                                            tmp_path) -> None:
    _run("cuda", request, tmp_path, shared)


@pytest.mark.cuda
@pytest.mark.gpu
@pytest.mark.parametrize("cls", _SPLIT_PARAM)
@FORMS
def test_cuda_ssxeri3_sub_cells_match_the_whole_cells(cls, shared, request,
                                                      tmp_path) -> None:
    _run("cuda", request, tmp_path, shared, split=2)


@pytest.mark.hip
@pytest.mark.gpu
@pytest.mark.parametrize("cls", _PARAM)
@FORMS
def test_hip_ssxeri3_matches_the_interpreter(cls, shared, request,
                                            tmp_path) -> None:
    _run("hip", request, tmp_path, shared)


@pytest.mark.hip
@pytest.mark.gpu
@pytest.mark.parametrize("cls", _SPLIT_PARAM)
@FORMS
def test_hip_ssxeri3_sub_cells_match_the_whole_cells(cls, shared, request,
                                                     tmp_path) -> None:
    _run("hip", request, tmp_path, shared, split=2)
