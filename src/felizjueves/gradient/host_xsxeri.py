"""The host reference of the scatter kernel at first derivative (#811,
`kernel_xsxeri`): one pass's term, differentiated by each of its four
functions' centres, uncontracted, in a row and column window.

    spherical_derivatives(basis, *, one_centre, harmonics, absolute=False,
                          am=None)       -> D[4, 3, n, n, n, n]  spherical
    window(basis, term, rows, cols, scale=1.0, *, one_centre, harmonics,
           absolute=False, am=None, row_pair=False)
                                         -> out[12 | 6, n_row, n_col]
    is_diagonal(rows, cols)              -> bool
    xsxeri_arrays(cls, basis)            -> the kernel's additions to a
                                            ScatterClass's launch arrays

THE DEFINITION, FROM THE SQUARE (`kernel_xsxeri`'s module docstring). With
`M[r, c]` one pass's term over the whole packed square, `r = pidx(m, n)`,
`c = pidx(l, s)`, `(m, n) = pair_of(r)`, `(l, s) = pair_of(c)` -- the
oriented target, `m >= n`, `l >= s` -- and `T((m n), (l s))` the term's
integral there (`(mn|ls)`, `(ml|ns)` or `(ms|nl)`),

    out[3 X + k, r - row0, c - col0] = scale dT/dR_k(centre of function X)

for `X` = m, n, l, s, each the derivative of that one factor (two factors
when two of the functions coincide are two derivatives). A DIAGONAL WINDOW
(`rows == cols`) carries the m and n slots alone, the l and s slots zero.
THE ROW-PAIR FORM (`row_pair=True`, FreeBreakfast#3206's Layout B) is the
m and n slots alone, `out[6, n_row, n_col]`, at every window: the same
definition at every place of the square, above the diagonal too.
Nothing here reads a task, a role, an owner or a shell pair of
`packed.scatter_classes`: the kernel's staging, its ownership, its
orientation at a place and at its transpose are checked against the
definition, not restated.

THE DERIVATIVES are `host_gather.quartet_derivatives` -- every centre by the
Cartesian rule on its own side, held to central differences and to
libcint's `int2e_ip1_cart` in test/test_kernel_ggather.py -- per ordered
shell quartet, carried to real solid harmonics on all four indices by
`harmonics(l) -> c[m][cart]` (INJECTED: `kernel_eri3.aux_harmonics` in the
tests; the AO layer imports no builder). With `am`, only the quartets a
launch of the staged class `am` evaluates (`host_gather.in_class`): one
class's share. `absolute=True` is the round-off scale: every factor and
coefficient in `|.|`, both terms of the rule added.

numpy, in float64: the host oracle in the device's precision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from felizjueves.ao.pairs import OneCentre, primitive_pairs
from felizjueves.ao.shell import Basis
from felizjueves.eri.full_eri.packed import (
    COULOMB,
    EXCHANGE_L,
    EXCHANGE_S,
    ScatterClass,
    n_functions,
    pair_of,
)
from felizjueves.gradient.host_gather import in_class, quartet_derivatives

__all__ = [
    "is_diagonal",
    "spherical_derivatives",
    "window",
    "xsxeri_arrays",
]

Harmonics = Callable[[int], Sequence[Sequence[float]]]

# each term's integral at the oriented target ((m n), (l s)), as the
# positions of m, n, l, s in the chemist's (ab|cd) (`host_gather._ORDER`)
_ORDER = {COULOMB: (0, 1, 2, 3), EXCHANGE_L: (0, 2, 1, 3),
          EXCHANGE_S: (0, 3, 2, 1)}


def spherical_derivatives(basis: Basis, *, one_centre: OneCentre,
                          harmonics: Harmonics, absolute: bool = False,
                          am: Sequence[int] | None = None) -> np.ndarray:
    """`D[X, k, a, b, c, d] = d(ab|cd)/dR_k(X)`, `X` = 0..3 the position
    in the chemist's `(ab|cd)`, every index a spherical function of the
    basis (module docstring, THE DERIVATIVES); with `am`, the quartets
    `in_class(am)` alone, zero elsewhere."""
    sh = basis.shells
    off, n = n_functions(basis, True)
    out = np.zeros((4, 3, n, n, n, n))

    def c_of(l: int) -> np.ndarray:  # noqa: E741
        c = np.asarray(harmonics(l), dtype=np.float64)
        return np.abs(c) if absolute else c

    ns = len(sh)
    for q in np.ndindex(ns, ns, ns, ns):
        quartet = [sh[x] for x in q]
        if am is not None and not in_class([s.l for s in quartet], am):
            continue
        d = quartet_derivatives(*quartet, one_centre=one_centre,
                                absolute=absolute)
        ca, cb, cc, cd = (c_of(s.l) for s in quartet)
        blk = np.einsum("xkabcd,ma,nb,lc,sd->xkmnls", d, ca, cb, cc, cd,
                        optimize=True)
        out[(slice(None), slice(None), *(slice(off[x], off[x] + 2
                                               * sh[x].l + 1)
                                         for x in q))] = blk
    return out


def is_diagonal(rows: tuple[int, int], cols: tuple[int, int]) -> bool:
    """A DIAGONAL WINDOW: its rows are its columns."""
    return tuple(rows) == tuple(cols)


def window(basis: Basis, term: str, rows: tuple[int, int],
           cols: tuple[int, int], scale: float = 1.0, *,
           one_centre: OneCentre, harmonics: Harmonics,
           absolute: bool = False, am: Sequence[int] | None = None,
           D: np.ndarray | None = None,
           row_pair: bool = False) -> np.ndarray:
    """`out[3 X + k, r - row0, c - col0]` over the window `rows` x `cols`
    (each `(start, stop)` of packed pairs), from the square (module
    docstring, THE DEFINITION); with `row_pair`, the m and n slots alone,
    `out[6, ...]`. `D`, when given, is `spherical_derivatives` of the same
    arguments, reused."""
    if term not in _ORDER:
        raise ValueError(f"term {term!r} is not one of {tuple(_ORDER)}")
    _, n = n_functions(basis, True)
    n_pp = n * (n + 1) // 2
    (r0, r1), (c0, c1) = rows, cols
    if not (0 <= r0 < r1 <= n_pp and 0 <= c0 < c1 <= n_pp):
        raise ValueError(f"window {rows} x {cols} is not inside {n_pp}")
    if D is None:
        D = spherical_derivatives(basis, one_centre=one_centre,
                                  harmonics=harmonics, absolute=absolute,
                                  am=am)
    pm, pn = pair_of(n)
    pos = _ORDER[term]
    slots = 2 if row_pair or is_diagonal(rows, cols) else 4
    out = np.zeros((6 if row_pair else 12, r1 - r0, c1 - c0))
    f = abs(scale) if absolute else scale
    for r in range(r0, r1):
        for c in range(c0, c1):
            fn = (pm[r], pn[r], pm[c], pn[c])  # m, n, l, s
            idx = [0, 0, 0, 0]
            for x in range(4):
                idx[pos[x]] = fn[x]
            for x in range(slots):
                out[3 * x:3 * x + 3, r - r0, c - c0] = f * D[
                    (pos[x], slice(None), *idx)]
    return out


def xsxeri_arrays(cls: ScatterClass, basis: Basis) -> dict[str, list]:
    """What `kernel_xsxeri` reads beside one pass's `ScatterClass.arrays()`
    (its staging is the pass's, unchanged): each bra record's exponents
    `ea_ab` (`alpha`, on the staged pair's first shell) and `eb_ab`
    (`beta`), each ket record's `ec_cd` (`gamma`) and `ed_cd` (`delta`), in
    `primitive_pairs` order -- `schwarz_classes`' record order."""
    sh = basis.shells
    out: dict[str, list] = {k: [] for k in ("ea_ab", "eb_ab", "ec_cd",
                                            "ed_cd")}
    for a, b in cls.bra.pairs:
        for pp in primitive_pairs(sh[a], sh[b]):
            out["ea_ab"].append(sh[a].exponents[pp.i])
            out["eb_ab"].append(sh[b].exponents[pp.j])
    for c, d in cls.ket.pairs:
        for pp in primitive_pairs(sh[c], sh[d]):
            out["ec_cd"].append(sh[c].exponents[pp.i])
            out["ed_cd"].append(sh[d].exponents[pp.j])
    assert len(out["ea_ab"]) == cls.bra.n_rec
    assert len(out["ec_cd"]) == cls.ket.n_rec
    return out
