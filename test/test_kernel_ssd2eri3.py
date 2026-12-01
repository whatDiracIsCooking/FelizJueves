"""`ssd2eri3_` (#761): the d2 `(mn|P)` kernel at a spherical `Gam`, up the
ladder to (ff|i), interpreted and on a card.

THE CONTRACT (kernel_d2eri3, THE SPHERICAL-GAMMA INPUT): `ssd2eri3_` reads
`Gam` in real solid harmonics on all three indices and forms each cell's
Cartesian weights in registers, so it is `d2eri3_` over `Gam_cart = c^la
c^lb c^lP Gam_sph`, that transform done on the host.

THE BAR, by analysis: both kernels sum the same primitives in the same
order; only the weights differ, by the rounding of the transform (a sum of
at most 13 x 7 x 7 products per weight, in another order). So the
difference is a few eps of the host's absolute twin, `eri3_hessian(...,
absolute=True)` over `|c|^T |Gam_sph|` on each index, and the gate is
`TOL = 1e-12` of that twin's max (the issue's bar). The card adds its own
`exp` and Boys ulps and the atomics' order, each bounded by the same twin.
`max|H|` is no scale at high L (the tower cancels: test_hess_df_device.py).

SCOPE. test_kernel_eri3_deriv_spherical.py holds every class at `la + lb +
lP <= 3` on contracted bases; this file goes up the ladder that FreeBreakfast
emits (`emit.__main__.hess_eri3_classes(3, 6)`): (ff|i) and two classes
drawn from the rest of it above L = 3 by a seeded draw (`LADDER`), each on
test_kernel_geri3.py's ladder bases (one primitive a shell, `la` at A, `lb`
at B, the aux shell at C). One class, (pd|f), on the CUDA card (and the HIP
card, by marker) against the interpreter of the same kernel. `L` for the tier
cut is `la + lb + lP + 2`.
"""

from __future__ import annotations

import random
from functools import cache

import numpy as np
import pytest
from df_grad_launch import eri3_arrays, n_spherical, run_d2eri3, to_spherical
from hess_driver import HessLaunch, compile_hess
from test_kernel_device import _toolchain
from test_kernel_geri3 import NUCLEI, _cells, _ladder_bases
from tiers import by_l

from felizjueves.emit.__main__ import hess_eri3_classes
from felizjueves.eri.density_fit.eri3 import eri3_classes
from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.hessian import host_eri3
from felizjueves.hessian.kernel_d2eri3 import build_d2eri3_kernel, d2eri3_name
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq

EPS = 2.0 ** -52
TOL = 1e-12  # of max(twin): the module docstring
FF_I = (3, 3, 6)
LADDER = [FF_I, *random.Random(761).sample(
    [c for c in hess_eri3_classes(3, 6) if 3 < sum(c) and c != FF_I], 2)]
DEVICE_CLASS = (1, 2, 3)
COMPILE_BUDGET_S = 120.0  # test_hess_df_device.py's per-.cu budget


def _id(c) -> str:
    return "".join("spdfghi"[x] for x in c[:2]) + "|" + "spdfghi"[c[2]]


def _u(b) -> np.ndarray:
    """`[n_sph, n_cart]`: each shell's `aux_harmonics` block on the
    diagonal."""
    u = np.zeros((n_spherical(b), b.n_ao))
    r = 0
    for sh, c0 in zip(b.shells, b.offsets, strict=True):
        blk = np.array(aux_harmonics(sh.l))
        u[r:r + blk.shape[0], c0:c0 + blk.shape[1]] = blk
        r += blk.shape[0]
    return u


@cache
def _system(cls):
    """The ladder bases of `cls`, a random spherical `Gam` (not symmetric
    in `(m, n)`), its Cartesian carry and the absolute twin's max."""
    basis, aux = _ladder_bases(cls)
    gs = np.random.default_rng(761).standard_normal(
        (n_spherical(basis), n_spherical(basis), n_spherical(aux)))
    u, up = _u(basis), _u(aux)
    gc = np.einsum("ma,nb,pq,mnp->abq", u, u, up, gs, optimize=True)
    ga = np.einsum("ma,nb,pq,mnp->abq", np.abs(u), np.abs(u), np.abs(up),
                   np.abs(gs), optimize=True)
    twin = float(np.array(host_eri3.eri3_hessian(
        basis, aux, ga, NUCLEI, pq=pq, cells=_cells(basis, aux, cls),
        absolute=True)).max())
    return basis, aux, gs, gc, twin


def _close(got, want, scale: float, what: str) -> None:
    err = float(np.abs(got - want).max())
    print(f"\n{what}: {err / scale:.2e} of max(twin) "
          f"({err / scale / EPS:.2f} eps)")
    assert scale > 0
    assert err <= TOL * scale, f"{what}: {err / scale:.2e} of max(twin)"


def test_the_ladder_draw() -> None:
    """The draw is (ff|i) and two more classes of the emitted ladder, none
    of them inside the companion file's `la + lb + lP <= 3`."""
    assert LADDER[0] == FF_I and len(set(LADDER)) == 3
    assert all(c in hess_eri3_classes(3, 6) and sum(c) > 3 for c in LADDER)


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 2, id=_id(c))
                                 for c in LADDER])
def test_ssd2eri3_is_d2eri3_over_the_carried_gamma(cls) -> None:
    basis, aux, gs, gc, twin = _system(cls)
    got, ran = run_d2eri3(basis, aux, NUCLEI, gs, boys=boys, classes={cls},
                          spherical=True)
    assert ran == (cls,)
    want, _ = run_d2eri3(basis, aux, NUCLEI, gc, boys=boys, classes={cls},
                         lowstack=True)
    _close(got, want, twin, d2eri3_name(cls, spherical=True))


# --- on a card ------------------------------------------------------------------


def _launch(cls) -> HessLaunch:
    basis, aux, gs, *_ = _system(cls)
    (c,) = [c for c in eri3_classes(basis, aux)
            if (c.la, c.lb, c.lP) == cls]
    arrs = to_spherical(eri3_arrays(c, basis, aux, NUCLEI), basis, aux)
    return HessLaunch(build_d2eri3_kernel(cls, spherical=True), c.n_cell,
                      arrs | {"M": np.asarray(gs, dtype=np.float64)}, {
        "n_cell": c.n_cell, "n_bra_rec": c.n_bra_rec,
        "n_aux_rec": c.n_aux_rec, "n_ao": n_spherical(basis),
        "n_aux": n_spherical(aux), "n_atom": len(NUCLEI)},
        warp_per_record=True)


def _on_card(backend: str, request, tmp_path) -> None:
    cls = DEVICE_CLASS
    basis, aux, gs, _, twin = _system(cls)
    tc = _toolchain(backend, request)
    got = compile_hess([_launch(cls)], len(NUCLEI), backend, tc, tmp_path,
                       timeout=COMPILE_BUDGET_S).run()
    want, _ = run_d2eri3(basis, aux, NUCLEI, gs, boys=boys, classes={cls},
                         spherical=True)
    for i, h in enumerate(got):
        _close(h, want, twin, f"{backend} {d2eri3_name(cls, spherical=True)}"
               f" run {i}")


_DEVICE_L = sum(DEVICE_CLASS) + 2


@pytest.mark.cuda
@pytest.mark.gpu
@pytest.mark.parametrize("cls", [by_l(DEVICE_CLASS, _DEVICE_L,
                                      id=_id(DEVICE_CLASS))])
def test_cuda_ssd2eri3_is_the_interpreter(cls, request, tmp_path) -> None:
    _on_card("cuda", request, tmp_path)


@pytest.mark.hip
@pytest.mark.gpu
@pytest.mark.parametrize("cls", [by_l(DEVICE_CLASS, _DEVICE_L,
                                      id=_id(DEVICE_CLASS))])
def test_hip_ssd2eri3_is_the_interpreter(cls, request, tmp_path) -> None:
    _on_card("hip", request, tmp_path)
