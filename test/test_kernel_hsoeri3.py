"""`kernel_hsoeri3`: the three-center spin-orbit tensor on HGP (#821),
interpreted, against `gradient.host_so`, the MMD twin and libcint's witness.

THE QUANTITY. `X[k, m, n, P] = W_k(mn|P) = ((nabla m x nabla n)_k|P)`,
libcint's `int3c2e_pvxp1`, over one aux block, in `soeri3_`'s layout and
`kernel_xeri3`'s staging (with `eb_ket`, which `soeri3_` drops).

THE WITNESSES, three:

- the host, `host_so.so_eri3_block`, every class `la <= lb <= 2`, `lP <= 2`
  on test_kernel_geri3.py's bases (swapped, diagonal and off-diagonal pairs,
  contracted and not), one launch per class, at `oracle.tolerance.F64_REL`
  of the class's `max|X|`, #817's host suite's own bar (the issue's). The
  MMD twin's tighter `16 eps` is NOT met: the four shifted classes are each
  larger than the curl they cancel to, and the HGP route rounds them in
  another order than the host, so measured at most 36.99 eps, at (sd|d);
  every class's figure is printed;
- the MMD twin `soeri3_` (#818), interpreted on the same staging, within
  `2 TOL = 32 eps` of its `max|X|` (test_kernel_hgeri3.py's cross-engine
  bar: both round; measured at most 28.81 eps, at (dd|d));
- libcint, through #817's tracked witness (`oracle.manifest.so_witness`):
  every class of the system at once at `oracle.tolerance.F64_REL` of
  `max|W|` (`slow`: it reaches (dd|f)).

THE BLOCK, THE ROW WINDOW, THE SUB-CELLS: `soeri3_`'s contracts, held as
test_kernel_soeri3.py holds them (the block within `TOL = 16 eps` of the
host over its L <= 4 classes, the row window bitwise, the sub-cells within
`TOL` of the whole cell).

`L` for the tier cut is `la + lb + lP + 2`, the order the two shifts reach:
up to 4 fast, above it `slow`.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pytest
from df_grad_launch import split_cells, xeri3_arrays
from oracle.tolerance import F64_REL
from test_kernel_geri3 import AUX, BASIS, NUCLEI
from test_kernel_soeri3 import (
    _L,
    CLASSES,
    TOL,
    _cells,
    _close,
    _host,
    _witness,
    run_soeri3,
)
from tiers import by_l

from felizjueves.eri.density_fit.eri3 import eri3_classes
from felizjueves.gradient.kernel_hsoeri3 import (
    build_hsoeri3_kernel,
    hsoeri3_name,
    hsoeri3_spec,
    shifted_tables,
)
from felizjueves.gradient.kernel_soeri3 import (
    build_soeri3_kernel,
    launch_shape,
    soeri3_spec,
)
from felizjueves.ir import Assign, AtomicAdd, Index, Intent, Raw, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52


def _id(c) -> str:
    return hsoeri3_name(c)


def run_hsoeri3(basis, aux, nuclei, *, classes: Iterable | None = None,
                aux_shells: range | None = None,
                cells: Iterable | None = None, threads: int = 7,
                X: np.ndarray | None = None, split: int = 1,
                rows: range | None = None):
    """`hsoeri3_` over ONE AUX BLOCK, staged as test_kernel_soeri3.py's
    `run_soeri3` stages `soeri3_`, `eb_ket` kept."""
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
        if split > 1:
            arrs = split_cells(arrs, split)
        n_cell = len(arrs["ab_rec0"])
        grid, block = launch_shape(n_cell, threads)
        X = Interpreter(build_hsoeri3_kernel(c),
                        launch=Launch(grid, block, 1), boys=boys).run(
            n_cell=n_cell, n_bra_rec=cls.n_bra_rec,
            n_aux_rec=cls.n_aux_rec, n_ao=n_ao, n_blk=n_blk,
            aux0=aux0, row0=win.start, n_row=len(win), X=X, **arrs)["X"]
        ran.append(c)
    return X, tuple(ran)


# --- the host and the MMD twin, every class ---------------------------------------


@pytest.mark.parametrize("cls", [by_l(c, _L(c), id=_id(c)) for c in CLASSES])
def test_one_launch_over_the_class_is_the_host_tensor(cls) -> None:
    X, ran = run_hsoeri3(BASIS, AUX, NUCLEI, classes={cls})
    assert ran == (cls,)
    want, owned = _host(BASIS, AUX, _cells(BASIS, AUX, cls))
    assert np.abs(want).max() > 0
    assert np.all(X[~owned] == 0.0)
    scale = float(np.abs(want).max())
    err = float(np.abs(X - want).max())
    print(f"\n{hsoeri3_name(cls)}: {err / scale / EPS:.2f} eps of max|X|")
    assert err <= F64_REL * scale


@pytest.mark.parametrize("cls", [by_l(c, _L(c), id=_id(c)) for c in CLASSES])
def test_the_hgp_and_mmd_kernels_agree(cls) -> None:
    got, _ = run_hsoeri3(BASIS, AUX, NUCLEI, classes={cls})
    want, _ = run_soeri3(BASIS, AUX, NUCLEI, classes={cls})
    scale = float(np.abs(want).max())
    err = float(np.abs(got - want).max())
    print(f"\nhsoeri3 vs soeri3 {cls}: {err / scale / EPS:.2f} eps")
    assert err <= 2 * TOL * scale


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
    X, ran = run_hsoeri3(BASIS, AUX, NUCLEI, classes=classes,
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
    whole, _ = run_hsoeri3(BASIS, AUX, NUCLEI, classes=classes)
    X, ran = run_hsoeri3(BASIS, AUX, NUCLEI, classes=classes, rows=rows)
    assert ran and X.shape == (3, len(rows), BASIS.n_ao, AUX.n_ao)
    assert np.array_equal(X, whole[:, rows.start:rows.stop])


# AUX's s shell has two records, so lP = 0 splits both ranges
SPLIT_CASES = [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 2, 0)]


@pytest.mark.parametrize("cls", SPLIT_CASES, ids=_id)
def test_a_cell_split_into_sub_cells_sums_to_the_whole_cell(cls) -> None:
    whole, ran = run_hsoeri3(BASIS, AUX, NUCLEI, classes={cls})
    assert ran == (cls,)
    got, _ = run_hsoeri3(BASIS, AUX, NUCLEI, classes={cls}, split=2)
    _close(got, whole, float(np.abs(whole).max()), f"{_id(cls)} split")


# --- libcint, through #817's witness ---------------------------------------------


@pytest.mark.slow  # every class of the witness's system, through (dd|f)
def test_the_kernel_is_libcints_int3c2e_pvxp1_on_the_witness() -> None:
    w, basis, aux, nuclei = _witness()
    X, ran = run_hsoeri3(basis, aux, nuclei)
    assert max(sum(c) for c in ran) == 7  # (dd|f)
    scale = float(np.abs(w.eri3).max())
    err = float(np.abs(X - w.eri3).max())
    print(f"\nhsoeri3 against int3c2e_pvxp1: {err / scale:.2e} of max|W|")
    assert err <= F64_REL * scale


# --- the kernel's shape -----------------------------------------------------------


def test_the_key_and_the_name() -> None:
    s = hsoeri3_spec(0, 1, 2)
    assert s.key() == "coulomb/d0/(0,1|2)/b1/soeri3.hgp/literal"
    assert hsoeri3_name((0, 1, 2)) == "hsoeri3_012"
    assert hsoeri3_name((0, 11, 0)) == "hsoeri3_0_11_0"
    assert build_hsoeri3_kernel(s).name == "hsoeri3_012"


def test_another_key_is_refused() -> None:
    with pytest.raises(ValueError, match="not an HGP Target.SOERI3 key"):
        build_hsoeri3_kernel(soeri3_spec(0, 1, 2))
    with pytest.raises(ValueError, match="not an HGP Target.SOERI3 key"):
        build_hsoeri3_kernel(Spec(Operator.COULOMB, 0, (1, 0, 0),
                                  Target.ERI3, engine=Engine.HGP))


def test_the_refusal_is_lifted_on_hgp_and_rys_is_still_refused() -> None:
    assert hsoeri3_spec(1, 2, 3).engine is Engine.HGP
    with pytest.raises(ValueError, match="declared, not built"):
        Spec(Operator.COULOMB, 0, (1, 2, 3), Target.SOERI3,
             engine=Engine.RYS)


def test_the_shifted_classes() -> None:
    assert [(t.tag, t.am, t.kind) for t in shifted_tables((1, 2, 1))] == [
        ("uu", (3, 2, 1, 0), "W"), ("ud", (3, 0, 1, 0), "X"),
        ("du", (1, 2, 1, 0), "Y"), ("dd", (1, 0, 1, 0), "1")]
    assert [t.tag for t in shifted_tables((0, 0, 2))] == ["uu"]
    assert [t.tag for t in shifted_tables((0, 1, 0))] == ["uu", "du"]


def test_the_parameters_are_xeri3s_with_the_one_output() -> None:
    k = build_hsoeri3_kernel((0, 1, 1))
    mmd = [p.name for p in build_soeri3_kernel((0, 1, 1)).params]
    names = [p.name for p in k.params]
    assert names == [*mmd[:mmd.index("ea_bra") + 1], "eb_ket",
                     *mmd[mmd.index("ea_bra") + 1:]]
    assert [q.name for q in k.params if q.intent is Intent.OUT] == ["X"]


def test_every_store_into_x_is_an_atomic_add_and_no_raw_escape_hatch(
        ) -> None:
    for cls in ((0, 0, 0), (1, 1, 1), (1, 2, 2), (2, 2, 2)):
        nodes = list(walk(build_hsoeri3_kernel(cls).body))
        assert not any(isinstance(s, Raw) for s in nodes)
        assert not any(isinstance(s, Assign) and isinstance(s.dst, Index)
                       and s.dst.array == "X" for s in nodes), cls
        assert any(isinstance(s, AtomicAdd) and s.dst.array == "X"
                   for s in nodes), cls
