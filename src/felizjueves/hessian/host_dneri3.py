"""The host reference of `kernel_dneri3`: the contracted nuclear derivative
of the three-center DF integral `(mn|P)` at ANY order `n >= 1`.

    eri3_derivative(basis, aux, Gam, nuclei, order, *, pq, ...)  -> T
    components(order)                    -> the canonical slot multisets
    permutations(component)              -> its distinct orderings

`T` is `[n_atom, 3] * order` as nested lists,

    T[X1][k1]...[Xn][kn] = SUM_mnP Gam_mnP d^n(mn|P) / dR_{X1,k1}...dR_{Xn,kn}

over every cell (an AO shell pair `i <= j` crossed with an aux shell), or
over `cells=` only, every centre of every cell on its atom. `order = 2` is
`hessian.host_eri3.eri3_hessian`, `order = 1` is
`gradient.host_df.eri3_gradient` (test/test_hessian_host_dneri3.py holds
both, and each order to the central difference of the one below). The
weights, the sweep, the atoms (`atoms=`, `aux_atoms=`) and the injected
`[t|tau]` (`pq=`) are `host_eri3`'s.

THE ROUTE IS `host_eri3`'s, `n` times: every centre, the aux one included,
is differentiated as a FUNCTION. A Cartesian `v` with exponent `a` on `A`
moves to the list `d_centre(a, v, k) = [(2a, v + 1_k), (-v_k, v - 1_k)]`,
applied once per slot on `A`, and every term is the ordinary three-center
integral of the moved Cartesians on the per-axis `E` `n` indices above the
class and the single-center `E` `n` above the aux shell. A COMPONENT is a
sorted multiset of `n` slots `(centre, axis)`, `centre` 0, 1, 2 for `A`,
`B`, `C`: derivatives on different centres commute, as do two on one
centre, so a component's value is one number, scattered into every
distinct ordering of its slots (`permutations`) at the cell's atoms. The
kernel moves the aux centre by the Hermite shift instead; the two are one
number, so agreement checks both.

NO TRANSLATIONAL INVARIANCE IS USED: every centre is differentiated on its
own, so `SUM_X1 T[X1, k1, ...] = 0` and the full permutation symmetry of
`T` are checks.

`absolute=True` is the same sum with every factor in `|.|`: a round-off
scale for the kernel's interpreted test, as `host_eri3`'s.

Pure Python floats: `src/felizjueves` has no runtime dependencies.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from functools import cache

from felizjueves.ao.pairs import primitive_pairs
from felizjueves.ao.shell import Basis, cartesians
from felizjueves.eri.density_fit.metric import aux_records
from felizjueves.hessian.host_1e import Terms, d_centre
from felizjueves.hessian.host_eri3 import (
    PQ,
    Cells,
    _cell_weights,
    _rows,
)
from felizjueves.mmd.hermite import e_axis, hermite_order
from felizjueves.one_electron.potential import Nucleus

__all__ = ["components", "eri3_derivative", "permutations"]

Ang = tuple[int, int, int]
Vec = tuple[float, float, float]
Slot = tuple[int, int]  # (centre 0 A / 1 B / 2 C, axis)
SLOTS: tuple[Slot, ...] = tuple((c, k) for c in range(3) for k in range(3))


@cache
def components(order: int) -> tuple[tuple[Slot, ...], ...]:
    """Every sorted multiset of `order` slots, lexicographic: `C(9 + n - 1,
    n)` of them (45 at d2, 165 at d3, 495 at d4)."""
    if type(order) is not int or order < 1:
        raise ValueError(f"order {order!r} is not a positive int")
    return tuple(itertools.combinations_with_replacement(SLOTS, order))


@cache
def permutations(component: tuple[Slot, ...]) -> tuple[tuple[Slot, ...], ...]:
    """The distinct orderings of `component`'s slots, sorted."""
    return tuple(sorted(set(itertools.permutations(component))))


def dn_centre(expo: float, v: Ang, axes: Sequence[int]) -> Terms:
    """`d^n / dA_{k1} ... dA_{kn}` of `v` (exponent `expo`): `d_centre`
    once per axis, its terms not merged (so the absolute twin bounds each
    as `host_eri3`'s does)."""
    out: Terms = [(1.0, v)]
    for k in axes:
        out = [(c1 * c2, w) for c1, u in out for c2, w in d_centre(expo, u, k)]
    return out


class _Record:
    """One primitive pair crossed with one aux record: `X(u, v | x)` of
    moved Cartesians, cached (`host_eri3._Record`, `order` indices up)."""

    def __init__(self, zeta: float, P: Vec, A: Vec, B: Vec, la: int,
                 lb: int, gamma: float, C: Vec, lP: int, order: int,
                 pq: PQ, f: Callable[[float], float]) -> None:
        self.f = f
        self.ab = [[[e_axis(i, j, zeta, P[d] - A[d], P[d] - B[d])
                     for j in range(lb + order + 1)]
                    for i in range(la + order + 1)] for d in range(3)]
        self.c = [e_axis(i, 0, gamma, 0.0, 0.0) for i in range(lP + order + 1)]
        R = (P[0] - C[0], P[1] - C[1], P[2] - C[2])
        theta = math.sqrt(zeta * gamma / (zeta + gamma))
        self.m = {(t, tau): f(pq(t, tau, R, theta))
                  for t in hermite_order(la + lb + order)
                  for tau in hermite_order(lP + order)}
        self.cache: dict[tuple[Ang, Ang, Ang], float] = {}

    def __call__(self, u: Ang, v: Ang, x: Ang) -> float:
        key = (u, v, x)
        if key not in self.cache:
            f = self.f
            e = [self.ab[d][u[d]][v[d]] for d in range(3)]
            g = [self.c[x[d]] for d in range(3)]
            ts = [((tx, ty, tz), f(ex) * f(ey) * f(ez))
                  for tx, ex in enumerate(e[0]) for ty, ey in enumerate(e[1])
                  for tz, ez in enumerate(e[2])]
            taus = [((sx, sy, sz), f(gx) * f(gy) * f(gz))
                    for sx, gx in enumerate(g[0]) for sy, gy in enumerate(g[1])
                    for sz, gz in enumerate(g[2])]
            acc = 0.0
            for t, et in ts:
                if not et:
                    continue
                for tau, es in taus:
                    if es:
                        acc += et * self.m[t, tau] * es
            self.cache[key] = acc
        return self.cache[key]


def _zeros(n_atom: int, order: int):
    if order == 0:
        return 0.0
    return [[_zeros(n_atom, order - 1) for _ in range(3)]
            for _ in range(n_atom)]


def _add(T, at: Sequence[int], value: float) -> None:
    for i in at[:-1]:
        T = T[i]
    T[at[-1]] += value


def eri3_derivative(basis: Basis, aux: Basis, Gam,
                    nuclei: Sequence[Nucleus], order: int, *, pq: PQ,
                    cells: Cells = None,
                    atoms: Sequence[int] | None = None,
                    aux_atoms: Sequence[int] | None = None,
                    absolute: bool = False):
    """`T[X1][k1]...[Xn][kn] = SUM_mnP Gam_mnP d^n(mn|P) / dR...dR`
    (module docstring); `Gam` is indexed `[m][n][P]`."""
    comps = components(order)
    sh, ash = basis.shells, aux.shells
    rows = _rows(basis, nuclei, atoms)
    arows = _rows(aux, nuclei, aux_atoms)
    n_atom = max(len(nuclei), max((*rows, *arows), default=-1) + 1)
    T = _zeros(n_atom, order)
    f: Callable[[float], float] = abs if absolute else float
    if cells is None:
        cells = [(i, j, n) for i in range(len(sh)) for j in range(i, len(sh))
                 for n in range(len(ash))]
    for i, j, n in cells:
        if not (0 <= i <= j < len(sh) and 0 <= n < len(ash)):
            raise ValueError(f"cell ({i}, {j} | {n}) is not i <= j over "
                             "the two bases")
        sa, sb, sp = sh[i], sh[j], ash[n]
        atom = (rows[i], rows[j], arows[n])
        w = _cell_weights(Gam, basis, aux, i, j, n)
        rows_ab = [(a, b) for a in cartesians(sa.l) for b in cartesians(sb.l)]
        cq = cartesians(sp.l)
        acc = [0.0] * len(comps)
        for pp in primitive_pairs(sa, sb):
            alpha, beta = sa.exponents[pp.i], sb.exponents[pp.j]
            sab = (sa.coefficients[pp.i] * sb.coefficients[pp.j]
                   * (math.pi / pp.zeta) ** 1.5)
            for c in aux_records(sp):
                X = _Record(pp.zeta, pp.P, sa.centre, sb.centre, sa.l, sb.l,
                            c.alpha, c.A, sp.l, order, pq, f)
                expo = (alpha, beta, c.alpha)
                s = f(sab) * f(c.s)
                for r, (a, b) in enumerate(rows_ab):
                    for q, x in enumerate(cq):
                        if not w[r][q]:
                            continue
                        sw = s * f(w[r][q])
                        base = (a, b, x)
                        for ci, comp in enumerate(comps):
                            moved = [dn_centre(expo[e], base[e],
                                               [k for cc, k in comp
                                                if cc == e])
                                     for e in range(3)]
                            acc[ci] += sw * sum(
                                f(c1) * f(c2) * f(c3) * X(u, v, y)
                                for c1, u in moved[0] for c2, v in moved[1]
                                for c3, y in moved[2])
        for ci, comp in enumerate(comps):
            if not acc[ci]:
                continue
            for perm in permutations(comp):
                _add(T, [ix for cc, k in perm for ix in (atom[cc], k)],
                     acc[ci])
    return T
