"""`ssxeri3_` (#762) above test_kernel_eri3_deriv_spherical.py's
`la + lb + lP <= 4`: the spherical uncontracted d1 kernel, interpreted,
against `xeri3_`'s block carried to the solid harmonics on the host, at a
few ladder classes picked by script, (ff|i) among them.

THE WITNESS. `xeri3_`'s Cartesian `X` (held to the host and to libcint in
test_kernel_xeri3.py through (ff|i)), each index carried by its shell's
`aux_harmonics` table on the host: `X_sph = c X_cart c^T c^T`.

THE BOUND, by analysis: `|X_ssx - X_sph| <= REL max|X_sph|`, `REL =
1e-12`, the rounding of the transform. The kernel and the host form the
same sums of products of the same Cartesian values with the same table
entries in another order; at (ff|i) a spherical entry is a sum over at most
`10 * 10 * 28` Cartesian terms, each table entry `O(1)`, so the reordering
costs a few hundred eps of the largest term, below `1e-12` of `max|X|`
while the tables carry no cancellation larger than their own norm.

THE CLASSES. (ff|i), the top of FreeBreakfast's ladder (`la <= lb <= 3`,
`lP <= 6`), and `N_PICKED` more drawn from its classes above
`la + lb + lP = 4` (below it, test_kernel_eri3_deriv_spherical.py has
every class) by `numpy.random.default_rng(SEED)`. The bases are
test_kernel_xeri3.py's ladder bases (one primitive each, `la < lb` staged
swapped, `la == lb` with a diagonal and an off-diagonal pair). Every slot
of the class's cells is checked, and no other slot is written.

All `slow` (`L = la + lb + lP + 1 >= 6`).
"""

from __future__ import annotations

import numpy as np
import pytest
from df_grad_launch import n_spherical, run_xeri3
from test_kernel_geri3 import NUCLEI
from test_kernel_xeri3 import LADDER, _cells, _ladder_bases
from tiers import by_l

from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.gradient.kernel_xeri3 import xeri3_name
from felizjueves.reference.boys import boys

REL = 1e-12  # of max|X_sph| (module docstring)
SEED = 762
N_PICKED = 3
FFI = (3, 3, 6)


def picked() -> list[tuple[int, int, int]]:
    """(ff|i) and `N_PICKED` ladder classes above L = 4, drawn by seed."""
    pool = [c for c in LADDER if sum(c) > 4 and c != FFI]
    rng = np.random.default_rng(SEED)
    idx = sorted(rng.choice(len(pool), N_PICKED, replace=False))
    return [pool[i] for i in idx] + [FFI]


def u_of(b) -> np.ndarray:
    """`[n_sph, n_cart]`: each shell's `aux_harmonics` block on the
    diagonal."""
    u = np.zeros((n_spherical(b), b.n_ao))
    r = 0
    for sh, c0 in zip(b.shells, b.offsets, strict=True):
        blk = np.array(aux_harmonics(sh.l))
        u[r:r + blk.shape[0], c0:c0 + blk.shape[1]] = blk
        r += blk.shape[0]
    return u


def to_harmonics(xc: np.ndarray, basis, aux) -> np.ndarray:
    u, up = u_of(basis), u_of(aux)
    return np.einsum("ma,nb,pq,kabq->kmnp", u, u, up, xc, optimize=True)


def owned(basis, aux, cls) -> np.ndarray:
    """`[n_sph, n_sph, n_aux_sph]`: the slots the class's cells own."""
    so = np.cumsum([0] + [2 * s.l + 1 for s in basis.shells])
    sp = np.cumsum([0] + [2 * s.l + 1 for s in aux.shells])
    out = np.zeros((so[-1], so[-1], sp[-1]), dtype=bool)
    for i, j, n in _cells(basis, aux, cls):
        p = slice(sp[n], sp[n + 1])
        out[so[i]:so[i + 1], so[j]:so[j + 1], p] = True
        out[so[j]:so[j + 1], so[i]:so[i + 1], p] = True
    return out


def test_the_pick_holds_ffi_and_classes_above_l4() -> None:
    cls = picked()
    assert FFI in cls and len(set(cls)) == N_PICKED + 1
    assert all(c in LADDER and sum(c) > 4 for c in cls)


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=xeri3_name(c))
                                 for c in picked()])
def test_ssxeri3_is_xeri3_carried_to_the_harmonics(cls) -> None:
    basis, aux = _ladder_bases(cls)
    mask = owned(basis, aux, cls)
    # the caller zeroes the cells' slots (#2535); every other entry NaN
    nan = np.where(mask, 0.0, np.nan)[None].repeat(3, axis=0)
    got, ran = run_xeri3(basis, aux, NUCLEI, boys=boys, classes={cls},
                         spherical=True, X=nan)
    assert ran == (cls,)
    xc, _ = run_xeri3(basis, aux, NUCLEI, boys=boys, classes={cls})
    want = to_harmonics(xc, basis, aux)
    assert np.isnan(got[:, ~mask]).all()
    assert not np.isnan(got[:, mask]).any()
    scale = float(np.abs(want[:, mask]).max())
    err = float(np.abs(got[:, mask] - want[:, mask]).max())
    print(f"\n{xeri3_name(cls, spherical=True)}: |X - c X_cart c^T c^T| / "
          f"max|X| = {err / scale:.2e}")
    assert scale > 0
    assert err <= REL * scale
