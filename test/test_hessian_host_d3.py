"""`hessian.host_d3`: the Coulomb and exchange energies' THIRD nuclear
derivatives (#809), against an oracle independent of the thrice-applied
derivative rule.

THE ORACLE is a central finite difference of `hessian.host.coulomb_hessian`
/ `exchange_hessian` (themselves held to finite differences of the gradient,
test/test_hessian_host.py), in every coordinate of every atom, the atom's
shells and nucleus moved together, `D` fixed:

    T[:, :, 3A + k]   ~   (H(R + h e_{A,k}) - H(R - h e_{A,k})) / 2h

with `h = 1e-4` bohr: measured 1.2e-8 (J) and 9.2e-9 (K) of `max|T|` on
the two-atom s, p basis, held to `FD_TOL = 1e-7` of `max|T|`.

THE CHECKS NOTHING INFERS: `T` symmetric under every permutation of its
three slots (`T[x, y, z] = BBB + BBK(x, y; z) + BBK(x, z; y) + BKK`, the
`x` slot on the bra, so only the sum over every quartet need be) and
`SUM_X T[X k, ., .] = 0` (every centre differentiated), both to `1e-13`
of `max|T|`; the parts adding to the whole; the second-derivative kets
keyed by every ordered atom-axis pair.

The fast tier: the two-atom s, p basis. `slow`: H2O/STO-3G and H2O/STO-3G
with a d shell on oxygen (the d-shell molecule the issue asks for).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from test_gradient_host import _moved
from test_hessian_host import _case

from felizjueves.gradient import host as gh
from felizjueves.hessian import host, host_d3
from felizjueves.reference.pq import one_centre

FD_H = 1e-4  # bohr
FD_TOL = 1e-7  # of max|T|: the O(h^2) truncation, ~1e-8 measured
EXACT_TOL = 1e-13  # of max|T|: symmetry, invariance, the parts' sum

CUBIC = {"J": host_d3.coulomb_cubic, "K": host_d3.exchange_cubic}
HESSIAN = {"J": host.coulomb_hessian, "K": host.exchange_hessian}


@cache
def _density(n: int) -> np.ndarray:
    X = np.random.default_rng(7).standard_normal((n, n))
    return X @ X.T / n


@cache
def _cubic(name: str, which: str, parts: str = "all") -> np.ndarray:
    basis, nuclei = _case(name)
    return np.array(CUBIC[which](basis, _density(basis.n_ao), nuclei,
                                 one_centre=one_centre, parts=parts))


CASES = [pytest.param("pair_sp", id="pair_sp"),
         pytest.param("h2o_sto3g_j", id="h2o_sto3g",
                      marks=(pytest.mark.slow,)),
         pytest.param("h2o_sto3g_d_grad", id="h2o_sto3g_d",
                      marks=(pytest.mark.slow,))]
WHICH = ("J", "K")
PERMS = ((1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1))


@pytest.mark.parametrize("which", WHICH)
@pytest.mark.parametrize("name", CASES)
def test_the_cubic_is_the_finite_difference_of_the_hessian(name,
                                                           which) -> None:
    basis, nuclei = _case(name)
    D = _density(basis.n_ao)
    T = _cubic(name, which)
    atoms = gh.shell_atoms(basis, nuclei)
    F = np.zeros_like(T)
    for A in range(len(nuclei)):
        for k in range(3):
            h = [np.array(HESSIAN[which](b, D, n, one_centre=one_centre))
                 for b, n in (_moved(basis, nuclei, atoms, A, k, s)
                              for s in (FD_H, -FD_H))]
            F[:, :, 3 * A + k] = (h[0] - h[1]) / (2 * FD_H)
    scale = np.abs(T).max()
    assert scale > 1e-3
    assert np.abs(T - F).max() <= FD_TOL * scale


@pytest.mark.parametrize("which", WHICH)
@pytest.mark.parametrize("name", CASES)
def test_the_cubic_is_symmetric_and_translationally_invariant(
        name, which) -> None:
    T = _cubic(name, which)
    scale = np.abs(T).max()
    for p in PERMS:
        assert np.abs(T - T.transpose(p)).max() <= EXACT_TOL * scale
    m = len(_case(name)[1])
    assert np.abs(T.reshape(m, 3, 3 * m, 3 * m).sum(0)).max() <= (
        EXACT_TOL * scale)


@pytest.mark.parametrize("which", WHICH)
def test_the_parts_are_the_whole(which) -> None:
    parts = [_cubic("pair_sp", which, p) for p in ("bbb", "bbk", "bkk")]
    T = _cubic("pair_sp", which)
    scale = np.abs(T).max()
    assert np.abs(sum(parts) - T).max() <= EXACT_TOL * scale
    assert all(np.abs(P).max() > 1e-6 * scale for P in parts)


def test_the_slot_multisets() -> None:
    assert len(host_d3.bra_slots()) == 6
    assert [len(host_d3.components(n)) for n in (1, 2, 3)] == [6, 21, 56]
    comp = host_d3.components(3)[1]  # two of one slot, one of another
    assert len(host_d3.orderings(comp)) == 3
    assert sum(len(host_d3.orderings(c))
               for c in host_d3.components(3)) == 6 ** 3


def test_the_second_derivative_kets_are_the_records() -> None:
    basis, nuclei = _case("pair_sp")
    D = _density(basis.n_ao)
    d2k = host_d3.coulomb_d2kets(basis, D, nuclei)
    m = len(nuclei)
    assert set(d2k) == {(C, k, E, n) for C in range(m) for k in range(3)
                        for E in range(m) for n in range(3)}
    # (C, l, D, m) and (D, m, C, l) are the same second derivative
    for (C, k, E, n), ks in d2k.items():
        other = d2k[(E, n, C, k)]
        assert len(ks) == len(other)
    for lc in range(2):
        for ld in range(2):
            rec = np.array(host_d3.ket_second_derivative_records(
                basis, D, lc, ld))
            assert rec.shape[0] == 21 and np.isfinite(rec).all()


def test_a_bad_parts_and_a_bad_pair_are_refused() -> None:
    basis, nuclei = _case("pair_sp")
    D = _density(basis.n_ao)
    for f in CUBIC.values():
        with pytest.raises(ValueError, match="parts"):
            f(basis, D, nuclei, one_centre=one_centre, parts="both")
    with pytest.raises(ValueError, match="i <= j"):
        host_d3.coulomb_cubic(basis, D, nuclei, one_centre=one_centre,
                              pairs=[(1, 0)])
    with pytest.raises(ValueError, match="out of range"):
        host_d3.exchange_cubic(basis, D, nuclei, one_centre=one_centre,
                               quartets=[(0, 0, 0, 99)])
