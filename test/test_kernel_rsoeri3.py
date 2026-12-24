"""`kernel_rsoeri3`: the three-center spin-orbit tensor on Rys quadrature
(#824), interpreted, against `gradient.host_so`, the MMD twin `soeri3_` and
libcint's witness.

THE QUANTITY. `X[k, m, n, P] = W_k(mn|P) = ((nabla m x nabla n)_k|P)`,
libcint's `int3c2e_pvxp1`, over one aux block, in `kernel_soeri3`'s layout,
parameters and staging (`test_kernel_soeri3.run_soeri3`'s, the builder
swapped).

THE WITNESSES, three:

- the host, `host_so.so_eri3_block`, every class `la <= lb <= 2`, `lP <= 2`
  on test_kernel_geri3.py's bases (swapped, diagonal and off-diagonal
  pairs, contracted and not), one launch per class, within `TOL = 16 eps`
  of the class's `max|X|` at `L = la + lb + lP + 2 <= 4` and `HIGH_TOL = 64
  eps` above (test_kernel_rgeri3.py's two bars for the Rys engine's
  differentiated kernels: the 2D recurrence's round-off grows with the
  rule). Measured at writing: at most 14.58 eps at L <= 4 ((pp|s)), 17.23
  eps above ((dd|s), N = 4);
- the MMD twin `soeri3_` (#818), interpreted on the same staging, within
  `CROSS_TOL = 32 eps` (`2 TOL`, test_kernel_rgeri3.py's and
  test_kernel_reri3.py's cross-engine bar). Measured at most 13.18 eps,
  (dd|p);
- libcint, through #817's tracked witness (`oracle.manifest.so_witness`,
  through (dd|f)): every class of the system at once, at
  `oracle.tolerance.F64_REL` of `max|W|` (`slow`).

THE BLOCK, THE ROW WINDOW, THE SUB-CELLS: `kernel_soeri3`'s contracts, held
as test_kernel_soeri3.py holds them.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pytest
from df_grad_launch import split_cells, xeri3_arrays
from oracle.tolerance import F64_REL
from test_kernel_geri3 import AUX, BASIS, NUCLEI
from test_kernel_soeri3 import _cells, _host, _witness, run_soeri3
from tiers import by_l

from felizjueves.eri.density_fit.eri3 import eri3_classes
from felizjueves.gradient.kernel_rsoeri3 import (
    RSOERI3_L_MAX,
    build_rsoeri3_kernel,
    launch_shape,
    rsoeri3_name,
    rsoeri3_spec,
)
from felizjueves.gradient.kernel_soeri3 import build_soeri3_kernel, soeri3_spec
from felizjueves.ir import Assign, AtomicAdd, Index, Intent, Raw, Rys, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.rys.roots import roots_weights
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52
TOL = 16 * EPS  # of the class's max|X|, L <= 4
HIGH_TOL = 64 * EPS  # above L = 4
CROSS_TOL = 2 * TOL  # against the MMD twin
L_CAP = 2  # every shell through d (#824's acceptance)
CLASSES = [(a, b, p) for a in range(L_CAP + 1) for b in range(a, L_CAP + 1)
           for p in range(L_CAP + 1)]


def _id(c) -> str:
    return rsoeri3_name(c)


def _L(c) -> int:
    return sum(c) + 2


def _tol(c) -> float:
    return TOL if _L(c) <= 4 else HIGH_TOL


def run_rsoeri3(basis, aux, nuclei, *, classes: Iterable | None = None,
                aux_shells: range | None = None,
                cells: Iterable | None = None, threads: int = 7,
                X: np.ndarray | None = None, split: int = 1,
                rows: range | None = None):
    """`rsoeri3_` over ONE AUX BLOCK, staged exactly as
    `test_kernel_soeri3.run_soeri3` stages `soeri3_` (its arguments and
    return)."""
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
        del arrs["eb_ket"]  # beta is zeta_ab - ea_bra
        if split > 1:
            arrs = split_cells(arrs, split)
        n_cell = len(arrs["ab_rec0"])
        grid, block = launch_shape(n_cell, threads)
        X = Interpreter(build_rsoeri3_kernel(c),
                        launch=Launch(grid, block, 1), boys=boys,
                        rys=roots_weights).run(
            n_cell=n_cell, n_bra_rec=cls.n_bra_rec,
            n_aux_rec=cls.n_aux_rec, n_ao=n_ao, n_blk=n_blk,
            aux0=aux0, row0=win.start, n_row=len(win), X=X, **arrs)["X"]
        ran.append(c)
    return X, tuple(ran)


def _close(got, want, scale: float, tol: float, what: str) -> None:
    err = float(np.abs(got - want).max())
    print(f"\n{what}: {err / scale / EPS:.2f} eps of scale")
    assert err <= tol * scale, f"{what}: {err / scale / EPS:.1f} eps of scale"


# --- the host and the MMD twin, every class ---------------------------------------


@pytest.mark.parametrize("cls", [by_l(c, _L(c), id=_id(c)) for c in CLASSES])
def test_one_launch_over_the_class_is_the_host_and_the_mmd_tensor(
        cls) -> None:
    X, ran = run_rsoeri3(BASIS, AUX, NUCLEI, classes={cls})
    assert ran == (cls,)
    want, owned = _host(BASIS, AUX, _cells(BASIS, AUX, cls))
    scale = float(np.abs(want).max())
    assert scale > 0
    assert np.all(X[~owned] == 0.0)
    _close(X, want, scale, _tol(cls), f"{rsoeri3_name(cls)} vs host")
    mmd, _ = run_soeri3(BASIS, AUX, NUCLEI, classes={cls})
    _close(X, mmd, scale, CROSS_TOL, f"{rsoeri3_name(cls)} vs soeri3_")


# --- the block, the row window, the sub-cells ------------------------------------

FAST = {c for c in CLASSES if _L(c) <= 4}


def test_an_aux_block_over_a_subset_of_its_cells_writes_those_alone() -> None:
    block = range(1, 3)  # the aux p and d shells; s, f and g left out
    inside = [c for cls in sorted(FAST) for c in _cells(BASIS, AUX, cls)
              if c[2] in block]
    cells = inside[::2]  # a strict subset of the block's cells
    assert 0 < len(cells) < len(inside)
    aux0 = AUX.offsets[block.start]
    n_blk = sum(AUX.shells[n].n_cart for n in block)
    want, owned = _host(BASIS, AUX, cells)
    want, owned = (a[..., aux0:aux0 + n_blk] for a in (want, owned))
    sentinel = 7.25
    X0 = np.where(owned, 0.0, sentinel)  # the caller zeroes the cells' slots
    X, ran = run_rsoeri3(BASIS, AUX, NUCLEI, classes=FAST,
                         aux_shells=block, cells=cells, X=X0)
    assert ran
    assert np.all(X[~owned] == sentinel)
    _close(X[owned], want[owned], float(np.abs(want).max()), TOL, "the block")


def test_a_row_window_writes_its_rows_alone() -> None:
    """THE ROW WINDOW: the rows of the d and p shells on A (shells 1, 2),
    every class through L = 4, against the whole tensor's rows."""
    off = BASIS.offsets
    rows = range(off[1], off[3])
    whole, _ = run_rsoeri3(BASIS, AUX, NUCLEI, classes=FAST)
    X, ran = run_rsoeri3(BASIS, AUX, NUCLEI, classes=FAST, rows=rows)
    assert ran and X.shape == (3, len(rows), BASIS.n_ao, AUX.n_ao)
    assert np.array_equal(X, whole[:, rows.start:rows.stop])


# AUX's s shell has two records, so lP = 0 splits both ranges
SPLIT_CASES = [(0, 0, 0), (0, 1, 0), (1, 1, 0)]


@pytest.mark.parametrize("cls", SPLIT_CASES, ids=_id)
def test_a_cell_split_into_sub_cells_sums_to_the_whole_cell(cls) -> None:
    whole, ran = run_rsoeri3(BASIS, AUX, NUCLEI, classes={cls})
    assert ran == (cls,)
    by = {(c.la, c.lb, c.lP): c for c in eri3_classes(BASIS, AUX)}
    k = by[cls]
    assert (np.subtract(k.ab_rec1, k.ab_rec0) > 1).any()
    assert (np.subtract(k.p_rec1, k.p_rec0) > 1).any()
    got, _ = run_rsoeri3(BASIS, AUX, NUCLEI, classes={cls}, split=2)
    _close(got, whole, float(np.abs(whole).max()), TOL, f"{_id(cls)} split")


# --- libcint, through #817's witness ---------------------------------------------


@pytest.mark.slow  # every class of the witness's system, through (dd|f)
def test_the_kernel_is_libcints_int3c2e_pvxp1_on_the_witness() -> None:
    w, basis, aux, nuclei = _witness()
    X, ran = run_rsoeri3(basis, aux, nuclei)
    assert max(sum(c) for c in ran) == 7  # (dd|f), N = 5
    scale = float(np.abs(w.eri3).max())
    err = float(np.abs(X - w.eri3).max())
    print(f"\nrsoeri3 against int3c2e_pvxp1: {err / scale:.2e} of max|W|")
    assert err <= F64_REL * scale


# --- the kernel's shape -----------------------------------------------------------


def test_the_key_and_the_name() -> None:
    s = rsoeri3_spec(0, 1, 2)
    assert s.key() == "coulomb/d0/(0,1|2)/b1/soeri3.rys/literal"
    assert rsoeri3_name((0, 1, 2)) == "rsoeri3_012"
    assert build_rsoeri3_kernel(s).name == "rsoeri3_012"


def test_another_key_is_refused() -> None:
    with pytest.raises(ValueError, match="not a Rys Target.SOERI3 key"):
        build_rsoeri3_kernel(soeri3_spec(0, 1, 2))
    with pytest.raises(ValueError, match="not a Rys Target.SOERI3 key"):
        build_rsoeri3_kernel(Spec(Operator.COULOMB, 0, (1, 0, 0),
                                  Target.ERI3, engine=Engine.RYS))


def test_the_rule_bounds_the_class() -> None:
    assert RSOERI3_L_MAX == 7
    for c in ((2, 2, 3), (0, 3, 4), (3, 3, 1)):
        assert build_rsoeri3_kernel(c).name == rsoeri3_name(c)
    with pytest.raises(ValueError, match=r"6 Rys nodes; .*\(la \+ lb \+ lP <= 7\)"):
        build_rsoeri3_kernel((2, 2, 4))


def test_the_rule_is_raised_for_the_two_gradients() -> None:
    for c, n in (((0, 0, 0), 2), ((0, 1, 0), 2), ((1, 1, 0), 3),
                 ((2, 2, 2), 5)):
        (rule,) = [s for s in walk(build_rsoeri3_kernel(c).body)
                   if isinstance(s, Rys)]
        assert rule.n == n, c


def test_the_refusal_is_lifted_on_rys() -> None:
    s = Spec(Operator.COULOMB, 0, (1, 2, 3), Target.SOERI3, engine=Engine.RYS)
    assert s == rsoeri3_spec(1, 2, 3)
    assert build_rsoeri3_kernel(s).name == "rsoeri3_123"


def test_the_parameters_are_the_mmd_twins() -> None:
    k = build_rsoeri3_kernel((0, 1, 1))
    assert k.params == build_soeri3_kernel((0, 1, 1)).params
    assert [q.name for q in k.params if q.intent is Intent.OUT] == ["X"]


def test_every_store_into_x_is_an_atomic_add_and_no_raw_escape_hatch(
        ) -> None:
    for cls in ((0, 0, 0), (1, 1, 1), (1, 2, 2), (2, 2, 2)):
        nodes = list(walk(build_rsoeri3_kernel(cls).body))
        assert not any(isinstance(s, Raw) for s in nodes)
        assert not any(isinstance(s, Assign) and isinstance(s.dst, Index)
                       and s.dst.array == "X" for s in nodes), cls
        assert any(isinstance(s, AtomicAdd) and s.dst.array == "X"
                   for s in nodes), cls
