"""`kernel_soeri3`: the three-center spin-orbit tensor on MMD (#818),
interpreted, against `gradient.host_so` and libcint's witness.

THE QUANTITY. `X[k, m, n, P] = W_k(mn|P) = ((nabla m x nabla n)_k|P)`,
libcint's `int3c2e_pvxp1`, over one aux block, in `kernel_xeri3`'s layout
and staging.

THE WITNESSES, two:

- the host, `host_so.so_eri3_block` (four shifted-`l` classes of the host
  `eri3_block` per triple, `reference.pq` against the plan's MILD DAG; it
  evaluates the `(n, m)` side by its own route where the kernel negates the
  `(m, n)` one): every class `la <= lb <= 2`, `lP <= 2` on
  test_kernel_geri3.py's bases (swapped, diagonal and off-diagonal pairs,
  contracted and not), one launch per class, within `TOL = 16 eps` of the
  class's `max|X|`;
- libcint, through #817's tracked witness (`oracle.manifest.so_witness`:
  H2O/STO-3G plus a d on O, an aux basis s..f, `int3c2e_pvxp1_cart`):
  every class of the system at once, at `oracle.tolerance.F64_REL` of
  `max|W|`, #817's host suite's own bar (`slow`: it reaches (dd|f)).

THE BLOCK, THE ROW WINDOW, THE SUB-CELLS: `kernel_xeri3`'s contracts, each
held here as test_kernel_xeri3.py holds them.

`L` for the tier cut is `la + lb + lP + 2`, the Hermite order the derivative
and the raise reach: up to 4 fast, above it `slow`.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache

import numpy as np
import pytest
from df_grad_launch import split_cells, xeri3_arrays
from oracle import basis as ob
from oracle import manifest
from oracle.tolerance import F64_REL
from test_kernel_geri3 import AUX, BASIS, NUCLEI
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.density_fit.eri3 import eri3_classes
from felizjueves.gradient import host_so
from felizjueves.gradient.kernel_soeri3 import (
    build_soeri3_kernel,
    launch_shape,
    soeri3_name,
    soeri3_spec,
)
from felizjueves.gradient.kernel_xeri3 import xeri3_spec
from felizjueves.ir import Assign, AtomicAdd, Index, Intent, Raw, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52
TOL = 16 * EPS  # of the class's max|X|
L_CAP = 2  # every shell through d (#818's acceptance)
CLASSES = [(a, b, p) for a in range(L_CAP + 1) for b in range(a, L_CAP + 1)
           for p in range(L_CAP + 1)]


def _id(c) -> str:
    return soeri3_name(c)


def _L(c) -> int:
    return sum(c) + 2


def run_soeri3(basis, aux, nuclei, *, classes: Iterable | None = None,
               aux_shells: range | None = None,
               cells: Iterable | None = None, threads: int = 7,
               X: np.ndarray | None = None, split: int = 1,
               rows: range | None = None):
    """`soeri3_` over ONE AUX BLOCK, staged as `df_grad_launch.run_xeri3`
    stages `xeri3_` (its arguments, less the forms `soeri3_` lacks): `X`
    `[3, len(rows), n_ao, n_blk]` from `aux0 = aux.offsets[aux_shells.
    start]`, passed in (default zeros) and returned."""
    sh = range(len(aux.shells)) if aux_shells is None else aux_shells
    aux0 = aux.offsets[sh.start] if len(sh) else 0
    n_blk = sum(aux.shells[n].n_cart for n in sh)
    n_ao = basis.n_ao
    want = None if classes is None else set(classes)
    only = None if cells is None else set(cells)
    win = range(n_ao) if rows is None else rows
    X = np.zeros((3, len(win), n_ao, n_blk)) if X is None else X
    ran = []
    for cls in eri3_classes(basis, aux):
        c = (cls.la, cls.lb, cls.lP)
        if want is not None and c not in want:
            continue
        keep = [i for i, (a, b, n) in enumerate(cls.cells) if n in sh and (
            only is None or (min(a, b), max(a, b), n) in only)]
        if not keep:
            continue
        arrs = xeri3_arrays(cls, basis, aux, nuclei, keep)
        del arrs["eb_ket"]  # no derivative lands on n's exponent
        if split > 1:
            arrs = split_cells(arrs, split)
        n_cell = len(arrs["ab_rec0"])
        grid, block = launch_shape(n_cell, threads)
        X = Interpreter(build_soeri3_kernel(c),
                        launch=Launch(grid, block, 1), boys=boys).run(
            n_cell=n_cell, n_bra_rec=cls.n_bra_rec,
            n_aux_rec=cls.n_aux_rec, n_ao=n_ao, n_blk=n_blk,
            aux0=aux0, row0=win.start, n_row=len(win), X=X, **arrs)["X"]
        ran.append(c)
    return X, tuple(ran)


def _cells(basis, aux, cls) -> list[tuple[int, int, int]]:
    sh, ash = basis.shells, aux.shells
    return [(i, j, n) for i in range(len(sh)) for j in range(i, len(sh))
            for n in range(len(ash))
            if (*sorted((sh[i].l, sh[j].l)), ash[n].l) == cls]


def _host(basis, aux, cells) -> tuple[np.ndarray, np.ndarray]:
    """The host's `W` on the cells' slots, both orders evaluated, and the
    mask of those slots."""
    n = basis.n_ao
    W = np.zeros((3, n, n, aux.n_ao))
    owned = np.zeros(W.shape, dtype=bool)
    off, aoff = basis.offsets, aux.offsets
    for i, j, q in cells:
        si, sj, sq = basis.shells[i], basis.shells[j], aux.shells[q]
        m = slice(off[i], off[i] + si.n_cart)
        r = slice(off[j], off[j] + sj.n_cart)
        p = slice(aoff[q], aoff[q] + sq.n_cart)
        W[:, m, r, p] = host_so.so_eri3_block(si, sj, sq, pq=pq)
        W[:, r, m, p] = host_so.so_eri3_block(sj, si, sq, pq=pq)
        owned[:, m, r, p] = owned[:, r, m, p] = True
    return W, owned


def _close(got, want, scale: float, what: str) -> None:
    err = float(np.abs(got - want).max())
    print(f"\n{what}: {err / scale / EPS:.2f} eps of scale")
    assert err <= TOL * scale, f"{what}: {err / scale / EPS:.1f} eps of scale"


# --- the host, every class ------------------------------------------------------


@pytest.mark.parametrize("cls", [by_l(c, _L(c), id=_id(c)) for c in CLASSES])
def test_one_launch_over_the_class_is_the_host_tensor(cls) -> None:
    X, ran = run_soeri3(BASIS, AUX, NUCLEI, classes={cls})
    assert ran == (cls,)
    want, owned = _host(BASIS, AUX, _cells(BASIS, AUX, cls))
    assert np.abs(want).max() > 0
    assert np.all(X[~owned] == 0.0)
    _close(X, want, float(np.abs(want).max()), soeri3_name(cls))


def test_the_staging_reaches_swapped_and_diagonal_cells() -> None:
    by = {(c.la, c.lb, c.lP): c for c in eri3_classes(BASIS, AUX)}
    assert any(by[(0, 1, 0)].swapped)
    assert any(a == b for a, b, _ in by[(1, 1, 0)].cells)
    assert any(a != b for a, b, _ in by[(1, 1, 0)].cells)


# --- the block, the row window, the sub-cells ------------------------------------


def test_an_aux_block_over_a_subset_of_its_cells_writes_those_alone() -> None:
    block = range(1, 3)  # the aux p and d shells; s, f and g left out
    classes = {c for c in CLASSES if _L(c) <= 4}
    inside = [c for cls in sorted(classes) for c in _cells(BASIS, AUX, cls)
              if c[2] in block]
    cells = inside[::2]  # a strict subset of the block's cells
    assert 0 < len(cells) < len(inside)
    aux0 = AUX.offsets[block.start]
    n_blk = sum(AUX.shells[n].n_cart for n in block)
    want, owned = _host(BASIS, AUX, cells)
    want, owned = (a[..., aux0:aux0 + n_blk] for a in (want, owned))
    sentinel = 7.25
    X0 = np.where(owned, 0.0, sentinel)  # the caller zeroes the cells' slots
    X, ran = run_soeri3(BASIS, AUX, NUCLEI, classes=classes,
                        aux_shells=block, cells=cells, X=X0)
    assert ran
    assert np.all(X[~owned] == sentinel)
    _close(X[owned], want[owned], float(np.abs(want).max()), "the block")


def test_a_row_window_writes_its_rows_alone() -> None:
    """THE ROW WINDOW: the rows of the d and p shells on A (shells 1, 2),
    every class through L = 4, against the whole tensor's rows."""
    off = BASIS.offsets
    rows = range(off[1], off[3])
    classes = {c for c in CLASSES if _L(c) <= 4}
    whole, _ = run_soeri3(BASIS, AUX, NUCLEI, classes=classes)
    X, ran = run_soeri3(BASIS, AUX, NUCLEI, classes=classes, rows=rows)
    assert ran and X.shape == (3, len(rows), BASIS.n_ao, AUX.n_ao)
    assert np.array_equal(X, whole[:, rows.start:rows.stop])


# AUX's s shell has two records, so lP = 0 splits both ranges
SPLIT_CASES = [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 2, 0)]


@pytest.mark.parametrize("cls", SPLIT_CASES, ids=_id)
def test_a_cell_split_into_sub_cells_sums_to_the_whole_cell(cls) -> None:
    whole, ran = run_soeri3(BASIS, AUX, NUCLEI, classes={cls})
    assert ran == (cls,)
    by = {(c.la, c.lb, c.lP): c for c in eri3_classes(BASIS, AUX)}
    k = by[cls]
    assert (np.subtract(k.ab_rec1, k.ab_rec0) > 1).any()
    assert (np.subtract(k.p_rec1, k.p_rec0) > 1).any()
    got, _ = run_soeri3(BASIS, AUX, NUCLEI, classes={cls}, split=2)
    _close(got, whole, float(np.abs(whole).max()), f"{_id(cls)} split")


# --- libcint, through #817's witness ---------------------------------------------


@cache
def _witness():
    w = manifest.so_witness()
    basis = ob.from_fixture(w.parent)
    aux = Basis(tuple(Shell(s.l, s.centre, s.exponents, s.coefficients)
                      for s in w.aux.shells))
    nuclei = tuple((float(a.charge), tuple(a.coord)) for a in w.parent.atoms)
    return w, basis, aux, nuclei


@pytest.mark.slow  # every class of the witness's system, through (dd|f)
def test_the_kernel_is_libcints_int3c2e_pvxp1_on_the_witness() -> None:
    w, basis, aux, nuclei = _witness()
    X, ran = run_soeri3(basis, aux, nuclei)
    assert max(sum(c) for c in ran) == 7  # (dd|f)
    scale = float(np.abs(w.eri3).max())
    err = float(np.abs(X - w.eri3).max())
    print(f"\nsoeri3 against int3c2e_pvxp1: {err / scale:.2e} of max|W|")
    assert err <= F64_REL * scale


# --- the kernel's shape -----------------------------------------------------------


def test_the_key_and_the_name() -> None:
    s = soeri3_spec(0, 1, 2)
    assert s.key() == "coulomb/d0/(0,1|2)/b1/soeri3/literal"
    assert soeri3_name((0, 1, 2)) == "soeri3_012"
    assert soeri3_name((0, 11, 0)) == "soeri3_0_11_0"
    assert build_soeri3_kernel(s).name == "soeri3_012"


def test_another_key_is_refused() -> None:
    with pytest.raises(ValueError, match="not a Target.SOERI3 key"):
        build_soeri3_kernel(xeri3_spec(0, 1, 2))
    with pytest.raises(ValueError, match="not a Target.SOERI3 key"):
        build_soeri3_kernel(Spec(Operator.COULOMB, 0, (1, 0, 0), Target.ERI3))


def test_the_refusal_is_lifted_on_mmd_alone() -> None:
    assert soeri3_spec(1, 2, 3).engine is Engine.MMD
    for e in (Engine.RYS,):  # HGP's lifted by #821 (test_kernel_hsoeri3.py)
        with pytest.raises(ValueError, match="declared, not built"):
            Spec(Operator.COULOMB, 0, (1, 2, 3), Target.SOERI3, engine=e)


def test_the_parameters_and_the_one_output() -> None:
    k = build_soeri3_kernel((0, 1, 1))
    assert [p.name for p in k.params] == [
        "n_cell", "n_bra_rec", "n_aux_rec", "n_ao", "n_blk", "aux0",
        "row0", "n_row", "zeta_ab", "P", "XPA", "XPB", "s_ab", "ea_bra", "A",
        "alpha", "s_aux", "ab_rec0", "ab_rec1", "p_rec0", "p_rec1", "off_a",
        "off_b", "off_p", "X"]
    assert [q.name for q in k.params if q.intent is Intent.OUT] == ["X"]


def test_every_store_into_x_is_an_atomic_add_and_no_raw_escape_hatch(
        ) -> None:
    for cls in ((0, 0, 0), (1, 1, 1), (1, 2, 2), (2, 2, 2)):
        nodes = list(walk(build_soeri3_kernel(cls).body))
        assert not any(isinstance(s, Raw) for s in nodes)
        assert not any(isinstance(s, Assign) and isinstance(s.dst, Index)
                       and s.dst.array == "X" for s in nodes), cls
        assert any(isinstance(s, AtomicAdd) and s.dst.array == "X"
                   for s in nodes), cls
