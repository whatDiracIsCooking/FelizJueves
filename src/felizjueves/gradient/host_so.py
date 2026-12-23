"""The host references of the spin-orbit two-electron integrals (#817):
the Breit-Pauli two-electron spin-orbit integral, its Coulomb and exchange
contractions, and its three-centre (density-fitted) class.

    so_quartet(sa, sb, sc, sd, *, pq)   -> W[3, na, nb, nc, nd]
    so_eri(basis, *, pq)                -> W[3, n, n, n, n]
    so_j(basis, D, *, pq, W=None)       -> J[3, n, n]
    so_k(basis, D, *, pq, W=None)       -> K[3, n, n]
    so_k_prime(basis, D, *, pq, W=None) -> K'[3, n, n]
    so_eri3_block(sa, sb, sP, *, pq)    -> W[3, na, nb, nP]
    so_eri3(basis, aux, *, pq, aux_range=None)
                                        -> W[3, n, n, P1 - P0]

THE INTEGRAL. With `nabla` the gradient in electron 1's coordinate,

    W_k(ab|cd) = ((nabla a x nabla b)_k | cd)
               = eps_kmn INT INT d_m a(r1) d_n b(r1) c(r2) d(r2) / r12

real, ANTISYMMETRIC in `a, b` (`eps_kmn = -eps_knm`), symmetric in `c, d`,
with no symmetry between the pairs. It is libcint's `int2e_p1vxp1` in
libcint's own sign (no `i`, no `alpha^2/2`): test_so_host.py holds every
function here to tracked fixtures of it (`oracle.manifest.so_witness`).
`k` is the outermost axis of every array, x, y, z.

THE THREE TARGETS (`spec.Target.SOJ`, `SOK`, `SOERI3`) are the three
contractions the mean-field spin-orbit operator needs, with a SYMMETRIC
density `D`:

    J_k(mn)  = SUM_ls D_ls W_k(mn|ls)      both gradients on the output pair
    K_k(mn)  = SUM_ls D_ls W_k(ml|sn)      one on m, one on the contracted l
    K'_k(mn) = SUM_ls D_ls W_k(sn|ml) = -K_k(nm)
    W_k(mn|P) = ((nabla m x nabla n)_k | P)    libcint's `int3c2e_pvxp1`

`J_k` is antisymmetric in `(m, n)`. The exchange kernel writes `K_k`
itself; the caller forms `K_k - K_k^T` (= `K_k + K'_k`). `so_k_prime` is
`K'` from its own definition, so `K' = -K^T` is a check, not a rule.

THE ROUTE, independent of the kernels'. A kernel differentiates the pair
distribution (`(nabla m x nabla n)_k = -eps_kmn d_r,n d_A,m (mn)`: one
centre derivative, one raise, the issue's note); here each gradient acts on
its own function by the Cartesian rule, as shifted-`l` classes of the
host ERI (`eri.eri.eri_block`, held to libcint since milestone 4):

    d_m phi_i = i_m phi_{i - 1_m} - 2 alpha phi_{i + 1_m}

per primitive. The raise is the shell at `l + 1` with coefficients
`-2 alpha c` (our coefficients multiply UNNORMALISED primitives,
`ao/shell.py`, so nothing else changes) and the lower the shell at
`l - 1` with `c`, its row weighted by `i_m`. So one SO quartet is four
Cartesian ERI classes -- `(l_a +- 1, l_b +- 1 | l_c, l_d)` -- mapped onto
`(a, b)` per axis pair `(m, n)`, `m != n` (the cross product never puts both
gradients on one axis). The three-centre class is the same on
`eri.density_fit.eri3.eri3_block`.

`so_eri` evaluates EVERY ordered shell quartet; nothing is mirrored, so the
pair symmetries are checks on it (test_so_host.py). `so_j`, `so_k` and
`so_k_prime` contract the tensor, or a `W` the caller already holds.

`[p|q]` is INJECTED (`pq`, `reference.pq.pq` in the tests), as in
`eri.eri`. numpy, in float64: the host oracle in the device's precision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from felizjueves.ao.shell import Basis, Shell, cartesians
from felizjueves.eri.density_fit.eri3 import eri3_block
from felizjueves.eri.eri import eri_block

__all__ = [
    "CROSS",
    "so_eri",
    "so_eri3",
    "so_eri3_block",
    "so_j",
    "so_k",
    "so_k_prime",
    "so_quartet",
]

Ang = tuple[int, int, int]
Vec = tuple[float, float, float]
PQ = Callable[[Ang, Ang, Vec, float], float]

# (k, m, n, sign): (u x v)_k = SUM eps_kmn u_m v_n, the two nonzero terms
# of each component, k outermost.
CROSS: tuple[tuple[int, int, int, float], ...] = (
    (0, 1, 2, 1.0), (0, 2, 1, -1.0),
    (1, 2, 0, 1.0), (1, 0, 2, -1.0),
    (2, 0, 1, 1.0), (2, 1, 0, -1.0),
)


def _shifted(s: Shell) -> list[tuple[Shell, Callable[[int], np.ndarray]]]:
    """The shells `d_m s` is built from, each with `T(m)`, the map
    `T[i, i']` from `s`'s Cartesians onto the shifted shell's:
    `d_m phi_i = SUM_i' T(m)[i, i'] phi'_i'` (module docstring)."""
    carts = cartesians(s.l)
    out = []
    up = Shell(s.l + 1, s.centre, s.exponents,
               tuple(-2.0 * a * c for a, c in zip(s.exponents, s.coefficients,
                                                  strict=True)))
    up_at = {v: i for i, v in enumerate(cartesians(s.l + 1))}

    def t_up(m: int) -> np.ndarray:
        T = np.zeros((len(carts), len(up_at)))
        for i, v in enumerate(carts):
            w = list(v)
            w[m] += 1
            T[i, up_at[tuple(w)]] = 1.0
        return T

    out.append((up, t_up))
    if s.l > 0:
        down = Shell(s.l - 1, s.centre, s.exponents, s.coefficients)
        down_at = {v: i for i, v in enumerate(cartesians(s.l - 1))}

        def t_down(m: int) -> np.ndarray:
            T = np.zeros((len(carts), len(down_at)))
            for i, v in enumerate(carts):
                if v[m]:
                    w = list(v)
                    w[m] -= 1
                    T[i, down_at[tuple(w)]] = float(v[m])
            return T

        out.append((down, t_down))
    return out


def _cross(sa: Shell, sb: Shell, block: Callable[[Shell, Shell], np.ndarray]
           ) -> np.ndarray:
    """`eps_kmn (d_m a d_n b | X)` for `block(a', b') -> [na', nb', ...]`
    (the ket `X` the caller's), `[3, na, nb, ...]`."""
    out = None
    for ua, ta in _shifted(sa):
        for ub, tb in _shifted(sb):
            raw = block(ua, ub)
            if out is None:
                out = np.zeros((3, sa.n_cart, sb.n_cart) + raw.shape[2:])
            for k, m, n, sign in CROSS:
                out[k] += sign * np.einsum("ai,bj,ij...->ab...",
                                           ta(m), tb(n), raw)
    return out


def so_quartet(sa: Shell, sb: Shell, sc: Shell, sd: Shell, *,
               pq: PQ) -> np.ndarray:
    """`W_k(ab|cd)` of the ORDERED shell quartet `(sa sb|sc sd)`,
    `[3, na, nb, nc, nd]`, each index in `cartesians` order."""
    nc, nd = sc.n_cart, sd.n_cart

    def block(ua: Shell, ub: Shell) -> np.ndarray:
        return np.array(eri_block((ua, ub), (sc, sd), pq=pq)).reshape(
            ua.n_cart, ub.n_cart, nc, nd)

    return _cross(sa, sb, block)


def so_eri(basis: Basis, *, pq: PQ) -> np.ndarray:
    """`W_k(mn|ls)` over every AO quartet, `[3, n, n, n, n]`: every ORDERED
    shell quartet evaluated, none mirrored."""
    sh, off, n = basis.shells, basis.offsets, basis.n_ao
    W = np.zeros((3, n, n, n, n))
    for i, a in enumerate(sh):
        for j, b in enumerate(sh):
            for k, c in enumerate(sh):
                for m, d in enumerate(sh):
                    W[:, off[i]:off[i] + a.n_cart, off[j]:off[j] + b.n_cart,
                      off[k]:off[k] + c.n_cart,
                      off[m]:off[m] + d.n_cart] = so_quartet(a, b, c, d,
                                                             pq=pq)
    return W


def _density(basis: Basis, D) -> np.ndarray:
    D = np.asarray(D, dtype=np.float64)
    n = basis.n_ao
    if D.shape != (n, n):
        raise ValueError(f"density {D.shape} for a basis of {n} AOs")
    if not np.array_equal(D, D.T):
        raise ValueError("the spin-orbit contractions take a symmetric "
                         "density (K' = -K^T rests on it)")
    return D


def _tensor(basis: Basis, pq: PQ, W) -> np.ndarray:
    if W is None:
        return so_eri(basis, pq=pq)
    W = np.asarray(W, dtype=np.float64)
    n = basis.n_ao
    if W.shape != (3, n, n, n, n):
        raise ValueError(f"W {W.shape} for a basis of {n} AOs")
    return W


def so_j(basis: Basis, D, *, pq: PQ, W=None) -> np.ndarray:
    """`J_k(mn) = SUM_ls D_ls W_k(mn|ls)`, `[3, n, n]`."""
    D = _density(basis, D)
    return np.einsum("xmnls,ls->xmn", _tensor(basis, pq, W), D)


def so_k(basis: Basis, D, *, pq: PQ, W=None) -> np.ndarray:
    """`K_k(mn) = SUM_ls D_ls W_k(ml|sn)`, `[3, n, n]`: one gradient on the
    output index m, one on the contracted l."""
    D = _density(basis, D)
    return np.einsum("xmlsn,ls->xmn", _tensor(basis, pq, W), D)


def so_k_prime(basis: Basis, D, *, pq: PQ, W=None) -> np.ndarray:
    """`K'_k(mn) = SUM_ls D_ls W_k(sn|ml)`, `[3, n, n]`, from its own
    definition: `-K_k(nm)` for a symmetric `D`, which is checked, not
    assumed."""
    D = _density(basis, D)
    return np.einsum("xsnml,ls->xmn", _tensor(basis, pq, W), D)


def so_eri3_block(sa: Shell, sb: Shell, sP: Shell, *, pq: PQ) -> np.ndarray:
    """`W_k(ab|P)` of the ordered triple `(sa sb|sP)`, `[3, na, nb, nP]`."""
    nP = sP.n_cart

    def block(ua: Shell, ub: Shell) -> np.ndarray:
        return np.array(eri3_block(ua, ub, sP, pq=pq)).reshape(
            ua.n_cart, ub.n_cart, nP)

    return _cross(sa, sb, block)


def so_eri3(basis: Basis, aux: Basis, *, pq: PQ,
            aux_range: Sequence[int] | None = None) -> np.ndarray:
    """`W_k(mn|P)` for every AO pair and the aux functions `[P0, P1)`
    (`aux_range`, default every one), `[3, n, n, P1 - P0]`. The range must
    fall on aux shell boundaries. Every ordered AO shell pair is
    evaluated; none is mirrored."""
    aoff = (*aux.offsets, aux.n_ao)
    p0, p1 = (0, aux.n_ao) if aux_range is None else map(int, aux_range)
    if p0 not in aoff or p1 not in aoff or not p0 < p1:
        raise ValueError(f"aux range [{p0}, {p1}) does not fall on the aux "
                         f"shell boundaries {aoff}")
    sh, off, n = basis.shells, basis.offsets, basis.n_ao
    W = np.zeros((3, n, n, p1 - p0))
    for q, sP in enumerate(aux.shells):
        c0 = aux.offsets[q]
        if not p0 <= c0 < p1:
            continue
        cs = slice(c0 - p0, c0 - p0 + sP.n_cart)
        for i, a in enumerate(sh):
            for j, b in enumerate(sh):
                W[:, off[i]:off[i] + a.n_cart, off[j]:off[j] + b.n_cart,
                  cs] = so_eri3_block(a, b, sP, pq=pq)
    return W
