"""`hessian.host_dneri3`: the contracted order-`n` nuclear derivative of
`(mn|P)`, against oracles independent of the order-`n` rule.

THE ORACLES:

- at `n = 1` and `n = 2` the generic host IS `gradient.host_df.
  eri3_gradient` and `hessian.host_eri3.eri3_hessian` (each held to finite
  differences of the order below, test/test_gradient_host_df.py,
  test/test_hessian_host_eri3.py), to `EXACT_TOL = 1e-14` of `max|T|`;
- at `n = 3` and `n = 4`, a central finite difference of the order below in
  every coordinate of every atom (the atom's AO shells, aux shells and
  nucleus moved together), `h = 1e-4` bohr, so the truncation is
  `O(h^2)`: measured 8.5e-9 (d3) and 6.8e-9 (d4) of `max|T|` on these
  inputs, held to `FD_TOL = 1e-7`. The d3 one differentiates the
  INDEPENDENT `host_eri3`; the d4 one this module's own d3, which the d3
  test holds.

TRANSLATIONAL INVARIANCE in every slot, `SUM_X T[.., X, k, ..] = 0`, holds
only if every centre's derivative is right, since none is inferred from
another: `INVAR_TOL = 1e-12` of `max|T|` (measured 7e-15 d3, 1.8e-14 d4).
FULL PERMUTATION SYMMETRY of the `(X, k)` pairs holds by construction for
the components scattered into every ordering, and is checked exactly.

`Gam` is a random tensor, NOT symmetric in `(m, n)`. The basis is
test_hessian_host_eri3.py's three-atom s, p AO / s, p, d aux set (every
class through `(pp|d)`). The d4 finite difference (~30 s) is `slow`.
"""

from __future__ import annotations

import itertools
from functools import cache

import numpy as np
import pytest
from test_hessian_host_eri3 import AUX, BASIS, NUCLEI, _gam, _moved

from felizjueves.gradient import host_df as grad
from felizjueves.gradient.host import shell_atoms
from felizjueves.hessian import host_dneri3 as host
from felizjueves.hessian import host_eri3
from felizjueves.reference.pq import pq

FD_H = 1e-4  # bohr
FD_TOL = 1e-7  # of max|T|: the O(h^2) truncation, ~8e-9 measured
INVAR_TOL = 1e-12  # of max|T|
EXACT_TOL = 1e-14  # of max|T|: the generic host against d1 and d2's


@cache
def _t(order: int, absolute: bool = False) -> np.ndarray:
    return np.array(host.eri3_derivative(BASIS, AUX, _gam(BASIS, AUX), NUCLEI,
                                         order, pq=pq, absolute=absolute))


def _below(order: int, basis, aux, nuc) -> np.ndarray:
    Gam = _gam(BASIS, AUX)
    if order == 3:  # the independent d2 host
        return np.array(host_eri3.eri3_hessian(basis, aux, Gam, nuc, pq=pq))
    return np.array(host.eri3_derivative(basis, aux, Gam, nuc, order - 1,
                                         pq=pq))


def _fd(order: int) -> np.ndarray:
    at, aat = shell_atoms(BASIS, NUCLEI), shell_atoms(AUX, NUCLEI)
    n = len(NUCLEI)
    T = np.zeros((n, 3) * order)
    for B in range(n):
        for l in range(3):  # noqa: E741
            g = []
            for h in (FD_H, -FD_H):
                nuc = tuple((Z, tuple(c + h * (d == l)
                                      for d, c in enumerate(C)))
                            if a == B else (Z, C)
                            for a, (Z, C) in enumerate(NUCLEI))
                g.append(_below(order, _moved(BASIS, at, B, l, h),
                                _moved(AUX, aat, B, l, h), nuc))
            T[..., B, l] = (g[0] - g[1]) / (2 * FD_H)
    return T


def test_orders_one_and_two_are_the_gradient_and_hessian_hosts() -> None:
    Gam = _gam(BASIS, AUX)
    g = np.array(grad.eri3_gradient(BASIS, AUX, Gam, NUCLEI, pq=pq))
    assert np.abs(_t(1) - g).max() <= EXACT_TOL * np.abs(g).max()
    H = np.array(host_eri3.eri3_hessian(BASIS, AUX, Gam, NUCLEI, pq=pq))
    assert np.abs(_t(2) - H).max() <= EXACT_TOL * np.abs(H).max()


@pytest.mark.parametrize("order", [
    3, pytest.param(4, marks=pytest.mark.slow)])
def test_each_order_is_the_finite_difference_of_the_one_below(order) -> None:
    T = _t(order)
    scale = np.abs(T).max()
    assert scale > 0
    err = np.abs(T - _fd(order)).max()
    assert err <= FD_TOL * scale, f"d{order}: {err / scale:.2e}"


@pytest.mark.parametrize("order", [3, 4])
def test_translational_invariance_in_every_slot(order) -> None:
    T = _t(order)
    scale = np.abs(T).max()
    for slot in range(order):
        assert np.abs(T.sum(axis=2 * slot)).max() <= INVAR_TOL * scale


@pytest.mark.parametrize("order", [3, 4])
def test_full_permutation_symmetry(order) -> None:
    T = _t(order)
    for perm in itertools.permutations(range(order)):
        axes = [ax for p in perm for ax in (2 * p, 2 * p + 1)]
        assert np.array_equal(T, T.transpose(axes))


@pytest.mark.parametrize("order", [3, 4])
def test_the_absolute_twin_bounds_the_derivative(order) -> None:
    T, A = _t(order), _t(order, True)
    assert (A >= 0).all() and (np.abs(T) <= A * (1 + 1e-12)).all()


def test_the_cells_partition_the_derivative() -> None:
    Gam = _gam(BASIS, AUX)
    ns, na = len(BASIS.shells), len(AUX.shells)
    parts = sum(np.array(host.eri3_derivative(
        BASIS, AUX, Gam, NUCLEI, 3, pq=pq, cells=[(i, j, n)]))
        for i in range(ns) for j in range(i, ns) for n in range(na))
    assert np.abs(parts - _t(3)).max() <= 1e-14 * np.abs(_t(3)).max()


def test_the_components_and_their_orderings() -> None:
    assert [len(host.components(n)) for n in (1, 2, 3, 4)] == [9, 45, 165,
                                                               495]
    for n in (2, 3):
        assert sum(len(host.permutations(c))
                   for c in host.components(n)) == 9 ** n
    assert host.permutations(((0, 0), (0, 0), (2, 1))) == (
        ((0, 0), (0, 0), (2, 1)), ((0, 0), (2, 1), (0, 0)),
        ((2, 1), (0, 0), (0, 0)))


def test_refusals() -> None:
    Gam = _gam(BASIS, AUX)
    with pytest.raises(ValueError, match="is not i <= j"):
        host.eri3_derivative(BASIS, AUX, Gam, NUCLEI, 3, pq=pq,
                             cells=[(1, 0, 0)])
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError, match="not a positive int"):
            host.components(bad)
