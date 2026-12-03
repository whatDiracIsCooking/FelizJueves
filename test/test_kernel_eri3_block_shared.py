"""THE BLOCK-SHARED TOWER (#779) of `geri3_` / `xeri3_` and their fully
spherical twins, interpreted against the compact low-stack forms.

THE FORM. `shared=True` over compact tables: the one-thread-a-cell launch
unchanged, but the block takes its cells one at a time, the bra tables, the
tower `R` and the aux tables in SHARED memory, and each record pair's items
strided over the block's threads (module docstrings).

THE WITNESSES AND BOUNDS.

- `xeri3_` / `ssxeri3_`: BITWISE the compact per-thread form. Every slot
  takes the same updates in the same order: the items own disjoint slots
  (`kernel_xeri3.slot_classes`, checked below: no harmonic spans two
  classes), the pairs are barrier-separated in the per-thread order, and
  the values are formed by the same statements.
- `geri3_` / `ssgeri3_`: each thread sums its items' terms and the warp
  reduces them, so the sums are REORDERED: within `TOL = 16 eps` of the
  split-centre scale (test_kernel_geri3.py's yardstick; spherical, over the
  absolute twin `|U| |Ms| |U|^T`, test_kernel_eri3_deriv_spherical.py's).
  Measured at most 1.7 eps through L = 4 and 10.1 eps at (ff|i) on the
  one-primitive ladder bases.

Each at two launches: two 4-lane warps a block, and 3-thread blocks of
1-lane warps (several blocks, a partial last one). `L` for the tier cut is
`la + lb + lP + 1`.
"""

from __future__ import annotations

import numpy as np
import pytest
from df_grad_launch import run_eri3, run_xeri3
from test_kernel_eri3_deriv_spherical import _cart, _gam_sph
from test_kernel_geri3 import (
    AUX,
    BASIS,
    CLASSES,
    NUCLEI,
    _cells,
    _close,
    _gam,
    _id,
    _ladder_bases,
    _scale,
)
from tiers import by_l

from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel
from felizjueves.gradient.kernel_xeri3 import build_xeri3_kernel, slot_classes
from felizjueves.ir import Barrier, Decl, Space, walk
from felizjueves.mmd import e_fragment as ef
from felizjueves.reference.boys import boys

LAUNCHES = [(8, 4), (3, 1)]  # (threads a block, lanes a warp)
LADDER = [(2, 3, 4), (3, 3, 6)]  # above L = 4, on the ladder bases


def _cases():
    return [*(by_l((c, False), sum(c) + 1, id=_id(c)) for c in CLASSES),
            *(by_l((c, True), sum(c) + 1, id="".join(map(str, c)) + "-ladder")
              for c in LADDER)]


@pytest.mark.parametrize("launch", LAUNCHES, ids=["8x4", "3x1"])
@pytest.mark.parametrize("case", _cases())
def test_the_block_shared_geri3_is_the_compact_one(case, launch) -> None:
    cls, ladder = case
    threads, lanes = launch
    basis, aux = _ladder_bases(cls) if ladder else (BASIS, AUX)
    Gam = _gam(basis, aux)
    want, _ = run_eri3(basis, aux, NUCLEI, Gam, boys=boys, classes={cls},
                       lowstack=True, compact=True)
    got, ran = run_eri3(basis, aux, NUCLEI, Gam, boys=boys, classes={cls},
                        lowstack=True, compact=True, shared=True,
                        threads=threads, lanes=lanes)
    assert ran == (cls,)
    _close(got, want, _scale(basis, aux, NUCLEI, Gam,
                             _cells(basis, aux, cls)),
           f"block-shared geri3 {cls}")


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=_id(c))
                                 for c in CLASSES])
def test_the_block_shared_ssgeri3_is_the_compact_one(cls) -> None:
    gs = _gam_sph()
    want, _ = run_eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                       lowstack=True, compact=True, spherical=True)
    got, ran = run_eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                        lowstack=True, compact=True, shared=True,
                        spherical=True, threads=8, lanes=4)
    assert ran == (cls,)
    _close(got, want, _scale(BASIS, AUX, NUCLEI, _cart(gs, absolute=True),
                             _cells(BASIS, AUX, cls)),
           f"block-shared ssgeri3 {cls}")


@pytest.mark.parametrize("spherical", [False, True], ids=["cart", "sph"])
@pytest.mark.parametrize("launch", LAUNCHES, ids=["8x4", "3x1"])
@pytest.mark.parametrize("case", _cases())
def test_the_block_shared_xeri3_is_the_compact_one_bitwise(
        case, launch, spherical) -> None:
    cls, ladder = case
    threads, lanes = launch
    basis, aux = _ladder_bases(cls) if ladder else (BASIS, AUX)
    want, _ = run_xeri3(basis, aux, NUCLEI, boys=boys, classes={cls},
                        compact=True, spherical=spherical)
    got, ran = run_xeri3(basis, aux, NUCLEI, boys=boys, classes={cls},
                         compact=True, shared=True, spherical=spherical,
                         threads=threads, lanes=lanes)
    assert ran == (cls,)
    assert np.array_equal(got, want), (cls, spherical)


def test_the_block_shared_xeri3_over_a_strict_aux_block() -> None:
    """A strict subset of the aux shells (`aux0 > 0`) over a sentinel-filled
    `X`: bitwise the compact form's, so the same slots written and no
    other."""
    sh = range(2, 4)
    classes = {(0, 0, 2), (0, 1, 2), (1, 1, 3), (0, 2, 2)}
    for spherical in (False, True):
        want, ran = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, aux_shells=sh,
                              classes=classes, compact=True,
                              spherical=spherical)
        X0 = np.full_like(want, 7.25)
        want, _ = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, aux_shells=sh,
                            classes=classes, compact=True,
                            spherical=spherical, X=X0.copy())
        got, ran2 = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, aux_shells=sh,
                              classes=classes, compact=True, shared=True,
                              spherical=spherical, threads=8, lanes=4,
                              X=X0.copy())
        assert ran2 == ran and len(ran) == 4
        assert np.array_equal(got, want), spherical
        assert (got == 7.25).any()


@pytest.mark.parametrize("l", range(9))
def test_no_harmonic_spans_two_slot_classes(l: int) -> None:  # noqa: E741
    """The classes partition the rows, ascending, and every harmonic's
    nonzero rows lie in one: an item owning a class owns its slots."""
    n = len(ef.cartesians(l))
    for spherical in (False, True):
        classes = slot_classes(l, spherical)
        assert sorted(i for c in classes for i in c) == list(range(n))
        assert all(list(c) == sorted(c) for c in classes)
        if not spherical:
            assert all(len(c) == 1 for c in classes)
            continue
        assert len(classes) <= 4
        of = {i: k for k, c in enumerate(classes) for i in c}
        for row in aux_harmonics(l):
            assert len({of[i] for i, v in enumerate(row) if v != 0.0}) == 1


def test_the_form_is_over_compact_tables_alone() -> None:
    with pytest.raises(ValueError, match="block-shared"):
        build_geri3_kernel((1, 1, 1), lowstack=True, shared=True)
    with pytest.raises(ValueError, match="block-shared"):
        build_geri3_kernel((1, 1, 1), lowstack=False, compact=False,
                           shared=True)
    with pytest.raises(ValueError, match="block-shared"):
        build_xeri3_kernel((1, 1, 1), shared=True)


@pytest.mark.parametrize("spherical", [False, True])
def test_the_tower_and_tables_are_shared_and_the_default_has_none(
        spherical) -> None:
    for build in (lambda **k: build_geri3_kernel((2, 2, 3), lowstack=True,
                                                 spherical=spherical, **k),
                  lambda **k: build_xeri3_kernel((2, 2, 3),
                                                 spherical=spherical, **k)):
        shared = list(walk(build(compact=True, shared=True).body))
        names = {s.name for s in shared
                 if isinstance(s, Decl) and s.space is Space.SHARED}
        assert names == {"Ex", "Ey", "Ez", "Cx", "Cy", "Cz", "R"}
        assert any(isinstance(s, Barrier) for s in shared)
        plain = list(walk(build(compact=True).body))
        assert not any(isinstance(s, Barrier) for s in plain)
        assert not any(isinstance(s, Decl) and s.space is Space.SHARED
                       for s in plain)
