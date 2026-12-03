"""`ssgeri3_` ON A CARD: one class, against the interpreter, with its CSR
tables in global memory (#766).

THE CASE. `ssgeri3_123` in the low-stack form, whose d and f shells read
their harmonics from `kernel_geri3.ToSpherical`'s tables (now `__device__
const`, not `__constant__`), on test_kernel_geri3.py's ladder bases (one
primitive a shell, `la` at A, `lb` at B, the aux shell at C), one launch
over every cell into a zeroed `G`, at a seeded random `Gam` spherical on
all three indices.

THE WITNESS is the interpreted kernel over the same arrays
(`df_grad_launch.run_eri3(spherical=True)`), itself held to `geri3_` over
the host-carried Cartesian `Gam` in test_kernel_eri3_deriv_spherical.py.

THE BOUND, test_grad_df_device.py's `DEV_TOL`: `|G_dev - G_interp| <=
1e-13 max|G|`. The card runs the interpreter's arithmetic (no fast math,
no reassociation) with its own `exp` and Boys, which differ by ulps, and
its atomics reorder the adds. The `RUNS` runs are compared with the
witness each.

THE BLOCK-SHARED TOWER (#779, `shared`): the same case in that form over
compact tables, the whole block of `THREADS` on the cell, against its own
interpretation at that block and warp width (its sums' order), the same
bound.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from df_grad_launch import eri3_arrays, n_spherical, run_eri3, to_spherical
from grad_driver import THREADS
from harness_driver import Step, build_steps, run_chain
from plan_driver import RUNS
from test_kernel_device import _toolchain
from test_kernel_geri3 import NUCLEI, _ladder_bases
from tiers import by_l

from felizjueves.eri.density_fit.eri3 import eri3_classes
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel, geri3_name
from felizjueves.gradient.kernel_gmetric import launch_shape
from felizjueves.reference.boys import boys

CLS = (1, 2, 3)
DEV_TOL = 1e-13  # of max|G|: test_grad_df_device.py's
SEED = 766
COMPILE_BUDGET_S = 300.0  # the user's per-compile budget (#613)


def _kernel(shared: bool = False):
    return build_geri3_kernel(CLS, lowstack=True, spherical=True,
                              compact=shared, shared=shared)


def _run(backend: str, request, tmp_path: Path, shared: bool) -> None:
    tc = _toolchain(backend, request)
    basis, aux = _ladder_bases(CLS)
    n_ao, n_aux = n_spherical(basis), n_spherical(aux)
    (cls,) = [c for c in eri3_classes(basis, aux)
              if (c.la, c.lb, c.lP) == CLS]
    gam = np.random.default_rng(SEED).uniform(-1.0, 1.0,
                                              (n_ao, n_ao, n_aux))
    grid, block = launch_shape(cls.n_cell, THREADS)
    arrs = to_spherical(eri3_arrays(cls, basis, aux, NUCLEI), basis, aux)
    steps = [Step(_kernel(shared), grid, block,
                  {**arrs, "M": gam, "n_cell": cls.n_cell,
                   "n_bra_rec": cls.n_bra_rec, "n_aux_rec": cls.n_aux_rec,
                   "n_ao": n_ao, "n_aux": n_aux, "n_atom": len(NUCLEI)})]
    G0 = np.zeros((len(NUCLEI), 3))
    bins = build_steps(tc, backend, steps, tmp_path,
                       timeout=COMPILE_BUDGET_S)
    got = run_chain(bins, steps, "G", G0, tmp_path / "runs", runs=RUNS)
    want, ran = run_eri3(basis, aux, NUCLEI, gam, boys=boys, classes={CLS},
                         lowstack=True, spherical=True, compact=shared,
                         shared=shared, threads=THREADS,
                         lanes=THREADS if shared else 1)
    assert ran == (CLS,)
    scale = float(np.abs(want).max())
    errs = [float(np.abs(g - want).max() / scale) for g in got]
    print(f"\n{backend} {geri3_name(CLS, spherical=True)} shared={shared}"
          ": |G_dev - "
          f"G_interp| / max|G| per run {errs}")
    assert scale > 0
    assert max(errs) <= DEV_TOL


_PARAM = [by_l(CLS, sum(CLS) + 1, id=geri3_name(CLS, spherical=True))]
# the low-stack form, and THE BLOCK-SHARED TOWER (#779) over compact tables
# against its own interpretation at the same block and warp
FORMS = pytest.mark.parametrize("shared", [False, True],
                                ids=["lowstack", "shared"])


def test_the_case_reads_global_tables() -> None:
    """The class is one whose unit holds CSR tables, all in global memory."""
    consts = _kernel().consts
    assert consts and all(c.global_memory for c in consts)


@pytest.mark.cuda
@pytest.mark.gpu
@pytest.mark.parametrize("cls", _PARAM)
@FORMS
def test_cuda_ssgeri3_matches_the_interpreter(cls, shared, request,
                                            tmp_path) -> None:
    _run("cuda", request, tmp_path, shared)


@pytest.mark.hip
@pytest.mark.gpu
@pytest.mark.parametrize("cls", _PARAM)
@FORMS
def test_hip_ssgeri3_matches_the_interpreter(cls, shared, request,
                                            tmp_path) -> None:
    _run("hip", request, tmp_path, shared)
