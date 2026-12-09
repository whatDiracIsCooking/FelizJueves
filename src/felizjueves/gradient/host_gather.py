"""The host reference of the Gamma-gather (#798, #795 part 3): the nuclear
gradient of a packed spherical slab's pass contracted with a weight `Gam`.

    target_weights(basis, term, Gam, rows=None, scale=1.0, *, harmonics)
                                        -> W[m, n, l, s]   spherical
    cartesian_weights(basis, W, *, harmonics)
                                        -> Wc[a, b, c, d]  Cartesian
    quartet_derivatives(sa, sb, sc, sd, *, one_centre, absolute=False)
                                        -> d[4, 3, na, nb, nc, nd]
    gather_gradient(basis, nuclei, term, Gam, rows=None, scale=1.0, *,
                    one_centre, harmonics, absolute=False)
                                        -> G[n_atom][3]
    gather_arrays(cls, basis, nuclei)   -> the gather's additions to a
                                           ScatterClass's launch arrays

THE FUNCTIONAL. A scatter pass (`eri.full_eri.packed`, THE SCATTER PASSES)
adds `scale` times its TERM's integral into every element of a row range
of the packed lower triangle, the slab `[n_row, n_col]`. The gather is its
adjoint: with `Gam` a slab of the same shape,

    E(R) = scale SUM_{row in range, col <= row} Gam[row - row0, col]
                 T(pair_of(row), pair_of(col))

where `T((m n), (l s))` is the term at the ORIENTED target (`m >= n`, `l >=
s`): `(mn|ls)`, `(ml|ns)` or `(ms|nl)`, in real solid harmonics
(`kernel_eri3.aux_harmonics`' convention, INJECTED as `harmonics(l) ->
c[m][cart]`: the AO layer imports no builder). Each term is symmetric under
the target's transpose, so which of the two pairs is the row is immaterial.
`G[A, k] = dE / dR_{A,k}`.

THIS IS DEFINED FROM THE SLAB, NOT FROM THE TASKS: `target_weights` walks
every element of the range and adds `scale Gam` into the four-index
spherical weight `W[m, n, l, s]` such that `E = SUM W[m, n, l, s] (mn|ls)`
-- no shell pair, task, role or ownership rule is consulted, so the
kernel's staging (`packed.scatter_classes`, one owner per target block) is
checked against the definition, not restated. `cartesian_weights` carries
`W` to Cartesians on all four indices (`Wc = W x C x C x C x C`), and
`gather_gradient` sums every ORDERED shell quartet whose `Wc` block is not
zero:

    G[atom(X), k] += SUM_abcd Wc[a, b, c, d] d(ab|cd)/dX_k,  X = A, B, C, D

THE DERIVATIVES (`quartet_derivatives`) are all four centres', each by the
Cartesian rule on its own side's Hermite expansion -- `d/dA` on the bra's
`E^{ab}` raised in `a`, `d/dB` raised in `b`, `d/dC`, `d/dD` likewise on the
ket's `E^{cd}` -- so translational invariance (the kernel's `D = -(A + B +
C)`) is a CHECK here, not a rule:

    (ab|cd) = SUM_{rec i, rec k} s_i s_k SUM_p E^{ab}_p SUM_q (-1)^|q|
              E^{cd}_q [p + q]^(0)(P_i - Q_k)
    dA_k E^{ab}_p = 2 alpha E^{a + 1_k, b}_p - a_k E^{a - 1_k, b}_p

`[r]^(0)` is `one_centre(r, 0, P - Q, theta)`, `theta^2 = zeta eta / (zeta
+ eta)`, INJECTED (`reference.pq.one_centre` in the tests). `absolute=True`
takes every factor in `|.|` with both terms of the rule added: the
round-off scale (one array per centre, so a caller can build a
split-centre scale).

numpy, in float64: the host oracle in the device's precision.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from felizjueves.ao.pairs import OneCentre, primitive_pairs
from felizjueves.ao.shell import Basis, Shell, cartesians
from felizjueves.eri.full_eri.packed import (
    COULOMB,
    EXCHANGE_L,
    EXCHANGE_S,
    ScatterClass,
    n_functions,
    pair_of,
    row_range,
)
from felizjueves.gradient.host import shell_atoms
from felizjueves.mmd.hermite import e_axis, hermite_order
from felizjueves.one_electron.potential import Nucleus

__all__ = [
    "cartesian_weights",
    "gather_arrays",
    "gather_gradient",
    "in_class",
    "quartet_derivatives",
    "target_weights",
]

Harmonics = Callable[[int], Sequence[Sequence[float]]]

# each term's integral at the oriented target ((m n), (l s)), as the
# positions of m, n, l, s in the chemist's (ab|cd)
_ORDER = {COULOMB: (0, 1, 2, 3), EXCHANGE_L: (0, 2, 1, 3),
          EXCHANGE_S: (0, 3, 2, 1)}


def target_weights(basis: Basis, term: str, Gam, rows=None,
                   scale: float = 1.0) -> np.ndarray:
    """`W[m, n, l, s]`, spherical, with `E = SUM W (mn|ls)` (module
    docstring, THE FUNCTIONAL): every element `(row, col)`, `col <= row`,
    of the range's slab adds `scale Gam` at the term's index order."""
    if term not in _ORDER:
        raise ValueError(f"term {term!r} is not one of {tuple(_ORDER)}")
    _, n = n_functions(basis, True)
    r0, n_row, n_col = row_range(basis, rows, True)
    Gam = np.asarray(Gam, dtype=np.float64)
    if Gam.shape != (n_row, n_col):
        raise ValueError(f"Gam is {Gam.shape}, the slab is {(n_row, n_col)}")
    pm, pn = pair_of(n)
    W = np.zeros((n, n, n, n))
    pos = _ORDER[term]
    for i in range(n_row):
        row = r0 + i
        for col in range(row + 1):
            g = Gam[i, col]
            if g == 0.0:
                continue
            f = (pm[row], pn[row], pm[col], pn[col])  # m, n, l, s
            idx = [0, 0, 0, 0]
            for k in range(4):
                idx[pos[k]] = f[k]
            W[tuple(idx)] += scale * g
    return W


def _C(basis: Basis, harmonics: Harmonics) -> np.ndarray:
    """The block-diagonal `C[spherical, cartesian]` of the basis."""
    offs, ns = n_functions(basis, True)
    C = np.zeros((ns, basis.n_ao))
    for s, o, oc in zip(basis.shells, offs, basis.offsets, strict=True):
        c = np.asarray(harmonics(s.l), dtype=np.float64)
        C[o:o + 2 * s.l + 1, oc:oc + s.n_cart] = c
    return C


def cartesian_weights(basis: Basis, W: np.ndarray, *,
                      harmonics: Harmonics) -> np.ndarray:
    """`Wc[a, b, c, d] = SUM W[m, n, l, s] C[m, a] C[n, b] C[l, c] C[s,
    d]`, the weight of the Cartesian `(ab|cd)`."""
    C = _C(basis, harmonics)
    return np.einsum("mnls,ma,nb,lc,sd->abcd", W, C, C, C, C, optimize=True)


def _tables(zeta: float, P, A, B, imax: int, jmax: int) -> list:
    return [[[e_axis(i, j, zeta, P[d] - A[d], P[d] - B[d])
              for j in range(jmax + 1)] for i in range(imax + 1)]
            for d in range(3)]


def _e(tab, d: int, i: int, j: int, t: int) -> float:
    if i < 0 or j < 0:
        return 0.0
    row = tab[d][i][j]
    return row[t] if t < len(row) else 0.0


def _side(tab, la: int, lb: int, ea: float, eb: float, hs, absolute: bool
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`E[ab, p]` over `hs` and its two derivatives `dA[k, ab, p]`,
    `dB[k, ab, p]` (the Cartesian rule; `absolute`: `|.|`, both terms
    added)."""
    f = abs if absolute else float
    rows = [(a, b) for a in cartesians(la) for b in cartesians(lb)]
    E = np.zeros((len(rows), len(hs)))
    dA = np.zeros((3, len(rows), len(hs)))
    dB = np.zeros((3, len(rows), len(hs)))
    sub = 1.0 if absolute else -1.0
    for r, (a, b) in enumerate(rows):
        for h, t in enumerate(hs):
            ex = [f(_e(tab, d, a[d], b[d], t[d])) for d in range(3)]
            E[r, h] = ex[0] * ex[1] * ex[2]
            for k in range(3):
                others = math.prod(ex[d] for d in range(3) if d != k)
                ia, ib, tk = a[k], b[k], t[k]
                dA[k, r, h] = others * (
                    2.0 * ea * f(_e(tab, k, ia + 1, ib, tk))
                    + sub * ia * f(_e(tab, k, ia - 1, ib, tk)))
                dB[k, r, h] = others * (
                    2.0 * eb * f(_e(tab, k, ia, ib + 1, tk))
                    + sub * ib * f(_e(tab, k, ia, ib - 1, tk)))
    return E, dA, dB


def quartet_derivatives(sa: Shell, sb: Shell, sc: Shell, sd: Shell, *,
                        one_centre: OneCentre, absolute: bool = False
                        ) -> np.ndarray:
    """`d[X, k, a, b, c, d] = d(ab|cd)/dX_k` of one shell quartet, `X` = A,
    B, C, D, Cartesian (module docstring, THE DERIVATIVES); with
    `absolute` the twin of every term in `|.|`."""
    la, lb, lc, ld = sa.l, sb.l, sc.l, sd.l
    lp, lq = la + lb, lc + ld
    ps, qs = hermite_order(lp + 1), hermite_order(lq + 1)
    sign = np.array([1.0 if absolute or sum(q) % 2 == 0 else -1.0
                     for q in qs])
    na, nb, nc, nd = (len(cartesians(x)) for x in (la, lb, lc, ld))
    out = np.zeros((4, 3, na * nb, nc * nd))
    f = abs if absolute else float
    kets = []
    for pp in primitive_pairs(sc, sd):
        s = (sc.coefficients[pp.i] * sd.coefficients[pp.j]
             * (math.pi / pp.zeta) ** 1.5)
        tab = _tables(pp.zeta, pp.P, sc.centre, sd.centre, lc + 1, ld + 1)
        E, dC, dD = _side(tab, lc, ld, sc.exponents[pp.i],
                          sd.exponents[pp.j], qs, absolute)
        kets.append((pp.zeta, pp.P, f(s), E * sign, dC * sign, dD * sign))
    for pp in primitive_pairs(sa, sb):
        s = (sa.coefficients[pp.i] * sb.coefficients[pp.j]
             * (math.pi / pp.zeta) ** 1.5)
        tab = _tables(pp.zeta, pp.P, sa.centre, sb.centre, la + 1, lb + 1)
        E, dA, dB = _side(tab, la, lb, sa.exponents[pp.i],
                          sb.exponents[pp.j], ps, absolute)
        for eta, Q, sk, F, dC, dD in kets:
            theta = math.sqrt(pp.zeta * eta / (pp.zeta + eta))
            PQ = tuple(pp.P[d] - Q[d] for d in range(3))
            Rm = np.array([[f(one_centre((p[0] + q[0], p[1] + q[1],
                                          p[2] + q[2]), 0, PQ, theta))
                            for q in qs] for p in ps])
            w = f(s) * sk
            for k in range(3):
                out[0, k] += w * dA[k] @ Rm @ F.T
                out[1, k] += w * dB[k] @ Rm @ F.T
                out[2, k] += w * E @ Rm @ dC[k].T
                out[3, k] += w * E @ Rm @ dD[k].T
    return out.reshape(4, 3, na, nb, nc, nd)


def in_class(ls: Sequence[int], am: Sequence[int]) -> bool:
    """Is the integral `(ab|cd)` of shell momenta `ls` one that a launch of
    the staged class `am = (la, lb, lc, ld)` evaluates: its two pairs'
    momenta, each sorted, are the class's two pair classes in either
    order. Read from the integral alone, never from a task."""
    p1, p2 = tuple(sorted(ls[:2])), tuple(sorted(ls[2:]))
    return sorted((p1, p2)) == sorted((tuple(am[:2]), tuple(am[2:])))


def gather_gradient(basis: Basis, nuclei: Sequence[Nucleus], term: str, Gam,
                    rows=None, scale: float = 1.0, *, one_centre: OneCentre,
                    harmonics: Harmonics, absolute: bool = False,
                    am: Sequence[int] | None = None) -> np.ndarray:
    """`G[A, k] = dE/dR_{A,k}` (module docstring) over every ordered shell
    quartet whose Cartesian weight block is not zero -- or, with `am`, only
    those `in_class(am)`: one class's launch's share. `absolute`: the twin
    with every factor in `|.|` (`|Wc|` from `|W|` and `|C|`), per centre
    position: shape `[4, n_atom, 3]`, position `X`'s terms onto its own
    atom, so a caller can fold them as it needs."""
    W = target_weights(basis, term, Gam, rows, scale)
    if absolute:
        Wc = cartesian_weights(basis, np.abs(W),
                               harmonics=lambda l: np.abs(np.asarray(  # noqa: E741
                                   harmonics(l), dtype=np.float64)))
    else:
        Wc = cartesian_weights(basis, W, harmonics=harmonics)
    atoms = shell_atoms(basis, nuclei)
    sh, off = basis.shells, basis.offsets
    G = np.zeros((4, len(nuclei), 3))
    n = len(sh)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for m in range(n):
                    blk = Wc[off[i]:off[i] + sh[i].n_cart,
                             off[j]:off[j] + sh[j].n_cart,
                             off[k]:off[k] + sh[k].n_cart,
                             off[m]:off[m] + sh[m].n_cart]
                    if not blk.any() or (am is not None and not in_class(
                            [sh[x].l for x in (i, j, k, m)], am)):
                        continue
                    d = quartet_derivatives(sh[i], sh[j], sh[k], sh[m],
                                            one_centre=one_centre,
                                            absolute=absolute)
                    g = np.einsum("xkabcd,abcd->xk", d, blk)
                    for x, sx in enumerate((i, j, k, m)):
                        G[x, atoms[sx]] += g[x]
    return G if absolute else G.sum(axis=0)


def gather_arrays(cls: ScatterClass, basis: Basis,
                  nuclei: Sequence[Nucleus]) -> dict[str, list]:
    """What `kernel_ggather` reads beside one pass's `ScatterClass.arrays()`
    (its staging is the pass's, unchanged): each bra record's exponents
    `ea_ab` (`alpha`, on the staged pair's first shell) and `eb_ab`
    (`beta`), each ket record's `ec_cd` (`gamma`), in `primitive_pairs`
    order -- `schwarz_classes`' record order -- and the atom of each shell
    of each pair, `atom_a`, `atom_b`, `atom_c`, `atom_d`."""
    atoms = shell_atoms(basis, nuclei)
    sh = basis.shells
    out: dict[str, list] = {k: [] for k in (
        "ea_ab", "eb_ab", "ec_cd", "atom_a", "atom_b", "atom_c", "atom_d")}
    for a, b in cls.bra.pairs:
        for pp in primitive_pairs(sh[a], sh[b]):
            out["ea_ab"].append(sh[a].exponents[pp.i])
            out["eb_ab"].append(sh[b].exponents[pp.j])
        out["atom_a"].append(atoms[a])
        out["atom_b"].append(atoms[b])
    for c, d in cls.ket.pairs:
        for pp in primitive_pairs(sh[c], sh[d]):
            out["ec_cd"].append(sh[c].exponents[pp.i])
        out["atom_c"].append(atoms[c])
        out["atom_d"].append(atoms[d])
    assert len(out["ea_ab"]) == cls.bra.n_rec
    assert len(out["ec_cd"]) == cls.ket.n_rec
    return out
