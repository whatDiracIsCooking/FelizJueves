"""The host references of the d3 kernels: the Coulomb and exchange
energies' third nuclear derivatives (#809).

    coulomb_cubic(basis, D, nuclei, one_centre=)    -> T   d3 E_J / dR dR dR
    exchange_cubic(basis, D, nuclei, one_centre=)   -> T   d3 E_K / dR dR dR
    ket_second_derivative_records(basis, D, lc, ld) -> d2dq's output
    coulomb_d2kets(basis, D, nuclei)                -> {(C, l, D, m): [DKet]}
    bra_slots(), components(n), orderings(comp)     -> the slot multisets

`T` is `3 n_atom x 3 n_atom x 3 n_atom` as nested lists, `T[3X + k][3Y +
l][3Z + m] = d3 E / dR_{X,k} dR_{Y,l} dR_{Z,m}`, for a FIXED symmetric `D`
(no response): `E_J = 1/2 SUM D_ab D_cd (ab|cd)`, `E_K = 1/2 SUM D_ab D_cd
(ac|bd)` (`hessian.host`'s energies, one order up). The RHF factors and
the response terms are the caller's.

THE SPLIT, three orders up. Every derivative `d/dR_X` is the sum of the
bra's and the ket's (the functions on `X` in either), so a third
derivative is eight assignments of `(bra, ket)` to its three slots. Over
every ordered quartet the renaming `(ab) <-> (cd)` (for K `(ac) <-> (bd)`,
`D` symmetric) maps an assignment onto its complement, so the half of `E`
cancels against the pairs and

    d3 E / dx dy dz = SUM D D [bbb + bbk + bkb + bkk](x, y, z)

the four assignments with `x` on the bra. With `BBK(x, y; z)` the term
`d_bra^x d_bra^y d_ket^z` (symmetric in `x, y`) and `BKK(x; y, z)` the
term `d_bra^x d_ket^y d_ket^z` (symmetric in `y, z`),

    T[x, y, z] = BBB(x, y, z) + BBK(x, y; z) + BBK(x, z; y) + BKK(x; y, z).

No term is symmetric in all three slots by itself; the sum over every
quartet is (a check, test/test_hessian_host_d3.py).

THE RULE, any number of times. On one axis a WORD of sides (`"AAB"`: two
derivatives on the first centre and one on the second, the letters sorted
since they commute) is the rule applied once per letter, the last letter
last: `dA f^{ij} = 2 alpha f^{i+1,j} - i f^{i-1,j}`, `dB` likewise with `2
beta` and `j` (`hessian.host._Axes`, one letter further). A SLOT is
`(side, axis)`; a COMPONENT a sorted multiset of slots; its per-axis word
is the sorted letters of its slots on that axis, and its density
`SUM_r w_r PROD_d (word_d E)^{a_d b_d}_{t_d}`.

COULOMB, the J chain three orders up (`hessian.host.coulomb_hessian`'s
split, one further). Per bra record (`s`, `P`, `zeta`, weights `w_r` at
`M = D`):

- BBB: `J3_t`, the bra's `J_p` at Hermite order `L + 3` over the plain
  kets, against each of the 56 bra components of three slots, scattered
  into every distinct ordering of the component's slots;
- BBK: per atom `C` and axis `l`, `J_p` at `L + 2` over the DERIVATIVE
  KETS of `C` (`hessian.host.coulomb_dkets`), against each of the 21 bra
  components of two slots `(s1, s2)`: into `T[s1, s2, (C, l)]` and `T[s1,
  (C, l), s2]`, both orderings of `(s1, s2)`;
- BKK: per ordered pair of atom-axes `((C, l), (D, m))`, `J_p` at `L + 1`
  over the SECOND-DERIVATIVE KETS of that pair (`coulomb_d2kets`), against
  each bra slot `s`: into `T[s, (C, l), (D, m)]`.

THE SECOND-DERIVATIVE KETS. Per unique ket shell pair `c <= d` and
primitive pair, the ket's own components of two slots (`(side, l)`,
`side` the shell `c` or `d`), its density `s_cd SUM_r w_r (word E^{cd})_q`
at `|q| <= Lket + 2` (`D_cd + D_dc` off the diagonal in `w_r`, as for the
first-derivative kets), is a ket of `((atom of side1, l1), (atom of side2,
l2))` and, when the two slots differ, of the swapped pair too: `d/dR_C
d/dR_D` of a ket is the sum of its centres' derivatives on `C` and on `D`.

EXCHANGE, `hessian.host.exchange_hessian` one order up, per ordered shell
quartet and (bra record, ket record), `[r]^(0)` at `P - Q` to `|r| <= lp
+ lq + 3`, per `(b, d)` row the folds

    I0[p]       = SUM_q (-1)^|q| [p+q] s_bd E^{bd}_q          |p| <= lp + 3
    I1^{z}[p]   = SUM_q (-1)^|q| [p+q] s_bd (z E^{bd})_q      |p| <= lp + 2
    I2^{zz'}[p] = SUM_q (-1)^|q| [p+q] s_bd (z z' E^{bd})_q   |p| <= lp + 1

(`z` a ket slot, `zz'` a ket component of two), and per `(a, c)` row,
`W = D_ab D_cd`, `s_ac W SUM_p (bra component E^{ac})_p` against `I0`
(three bra slots), each `I1` (two) and each `I2` (one), scattered as
Coulomb's.

`absolute=True` is the same sum with every factor -- each `E` entry, each
derivative term, each weight, `s`, `J_t` and `[r]` -- in `|.|`: the
kernel tests' round-off scale. Pure Python floats.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from functools import cache

from felizjueves.ao.density import checked_density
from felizjueves.ao.pairs import OneCentre
from felizjueves.ao.shell import Basis, Shell
from felizjueves.gradient.host import (
    class_pairs,
    coulomb_jp,
    coulomb_kets,
    pair_weights,
)
from felizjueves.hessian.host import (
    DKet,
    _atoms,
    _fold_q,
    _records,
    _rows,
    _unique_pairs,
    coulomb_dkets,
)
from felizjueves.mmd.hermite import e_axis, hermite_order
from felizjueves.one_electron.potential import Nucleus

__all__ = [
    "bra_slots",
    "components",
    "coulomb_cubic",
    "coulomb_d2kets",
    "exchange_cubic",
    "ket_second_derivative_records",
    "orderings",
    "words",
]

Ang = tuple[int, int, int]
Slot = tuple[str, int]  # (side "A" / "B", axis)
Cubic = list[list[list[float]]]
Pairs = Sequence[tuple[int, int]] | None
Quartets = Sequence[tuple[int, int, int, int]] | None


@cache
def bra_slots() -> tuple[Slot, ...]:
    """The six slots of a pair, sorted: `(A, 0) ... (B, 2)`."""
    return tuple((s, k) for s in "AB" for k in range(3))


@cache
def components(n: int) -> tuple[tuple[Slot, ...], ...]:
    """Every sorted multiset of `n` slots of a pair: 6, 21, 56 at n = 1, 2,
    3."""
    return tuple(itertools.combinations_with_replacement(bra_slots(), n))


@cache
def orderings(comp: tuple[Slot, ...]) -> tuple[tuple[Slot, ...], ...]:
    """The distinct orderings of `comp`'s slots, sorted."""
    return tuple(sorted(set(itertools.permutations(comp))))


def words(comp: Sequence[Slot]) -> tuple[str, str, str]:
    """The per-axis word of a component: its slots' sides on each axis,
    sorted (`""` where none)."""
    return tuple("".join(sorted(s for s, k in comp if k == d))
                 for d in range(3))  # type: ignore[return-value]


class _WordAxes:
    """One primitive pair's per-axis `E^{ij}_t` operated by any word
    (module docstring, THE RULE), the tables `i <= imax`, `j <= jmax`;
    `absolute`, every entry and every term in `|.|`."""

    def __init__(self, zeta: float, P, A, B, imax: int, jmax: int,
                 alpha: float, beta: float, absolute: bool = False) -> None:
        f = abs if absolute else float
        self.tab = [[[tuple(f(v) for v in e_axis(i, j, zeta, P[d] - A[d],
                                                  P[d] - B[d]))
                      for j in range(jmax + 1)] for i in range(imax + 1)]
                    for d in range(3)]
        self.two = {"A": 2.0 * alpha, "B": 2.0 * beta}
        self.plus = absolute
        self.memo: dict[tuple[str, int, int, int], tuple[float, ...]] = {}

    def op(self, word: str, d: int, i: int, j: int) -> tuple[float, ...]:
        key = (word, d, i, j)
        got = self.memo.get(key)
        if got is not None:
            return got
        if not word:
            out = self.tab[d][i][j]
        else:
            rest, side = word[:-1], word[-1]
            if side == "A":
                up, n, lo = self.op(rest, d, i + 1, j), i, (i - 1, j)
            else:
                up, n, lo = self.op(rest, d, i, j + 1), j, (i, j - 1)
            c = self.two[side]
            acc = [c * v for v in up]
            if n:
                for t, v in enumerate(self.op(rest, d, *lo)):
                    acc[t] += n * v if self.plus else -n * v
            out = tuple(acc)
        self.memo[key] = out
        return out


def _at(f: Sequence[float], t: int) -> float:
    return f[t] if t < len(f) else 0.0


def _row_values(ax: _WordAxes, a: Ang, b: Ang, comp: Sequence[Slot],
                ts: Sequence[Ang]) -> list[float]:
    """One row's `PROD_d (word_d E)^{a_d b_d}_{t_d}` over `ts`."""
    wd = words(comp)
    f = [ax.op(wd[d], d, a[d], b[d]) for d in range(3)]
    return [_at(f[0], t[0]) * _at(f[1], t[1]) * _at(f[2], t[2]) for t in ts]


def _density(ax: _WordAxes, rows: list[tuple[Ang, Ang]], w: Sequence[float],
             comp: Sequence[Slot], ts: Sequence[Ang]) -> list[float]:
    """`SUM_r w_r PROD_d (word_d E)^{a_d b_d}_{t_d}` over `ts`."""
    out = [0.0] * len(ts)
    for wr, (a, b) in zip(w, rows, strict=True):
        if not wr:
            continue
        for n, v in enumerate(_row_values(ax, a, b, comp, ts)):
            out[n] += wr * v
    return out


def _zeros(n: int) -> Cubic:
    return [[[0.0] * n for _ in range(n)] for _ in range(n)]


def _dot(x: Sequence[float], y: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(x, y, strict=True))


def _ket_d2(basis: Basis, rows, c: int, d: int, absolute: bool = False):
    """Per primitive pair of ket shell pair `(c, d)`: `(P, eta, {comp:
    density})` over the 21 components of two slots (module docstring,
    THE SECOND-DERIVATIVE KETS), `|q| <= Lket + 2`."""
    sc, sd = basis.shells[c], basis.shells[d]
    fix = abs if absolute else float
    w = [fix(v) for v in pair_weights(rows, c, d, basis)]
    qs = hermite_order(sc.l + sd.l + 2)
    prs = _rows(sc, sd)
    for zeta, P, s, gamma, delta in _records(sc, sd):
        ax = _WordAxes(zeta, P, sc.centre, sd.centre, sc.l + 2, sd.l + 2,
                       gamma, delta, absolute)
        yield P, zeta, {comp: [fix(s) * v for v in _density(ax, prs, w, comp,
                                                            qs)]
                        for comp in components(2)}


def ket_second_derivative_records(basis: Basis, D, lc: int, ld: int, *,
                                  pairs: Pairs = None
                                  ) -> list[list[list[float]]]:
    """`d2dq`'s output for ket class `(lc, ld)`: `[21][n_rec][n_q2]`, slab
    `n` the `n`-th of `components(2)` (`A` the shell `c`, `B` the shell
    `d`), records in `gradient.host.class_pairs` then `primitive_pairs`
    order, `n_q2 = len(hermite_order(lc + ld + 2))`."""
    rows = checked_density(basis, D)
    out: list[list[list[float]]] = [[] for _ in components(2)]
    for c, d in (class_pairs(basis, lc, ld) if pairs is None else pairs):
        for _, _, dens in _ket_d2(basis, rows, c, d):
            for n, comp in enumerate(components(2)):
                out[n].append(dens[comp])
    return out


def coulomb_d2kets(basis: Basis, D, nuclei: Sequence[Nucleus], *,
                   atoms: Sequence[int] | None = None,
                   absolute: bool = False
                   ) -> dict[tuple[int, int, int, int], list[DKet]]:
    """The second-derivative kets of every ordered pair of atom-axes
    `(C, l, D, m)` (module docstring), over every unique ket pair `c <= d`;
    a pair with no ket is absent."""
    at, _ = _atoms(basis, nuclei, atoms)
    rows = checked_density(basis, D)
    out: dict[tuple[int, int, int, int], list[DKet]] = {}
    for c, d in _unique_pairs(basis):
        cen = {"A": at[c], "B": at[d]}
        qs = hermite_order(basis.shells[c].l + basis.shells[d].l + 2)
        for P, eta, dens in _ket_d2(basis, rows, c, d, absolute):
            for comp, dq in dens.items():
                for (s1, l1), (s2, l2) in orderings(comp):
                    out.setdefault((cen[s1], l1, cen[s2], l2), []).append(
                        DKet(tuple(P), eta, qs, tuple(dq)))
    return out


def _scatter_bbb(T: Cubic, cen: dict[str, int], comp, v: float) -> None:
    for perm in orderings(comp):
        x, y, z = (3 * cen[s] + k for s, k in perm)
        T[x][y][z] += v


def _scatter_bbk(T: Cubic, cen: dict[str, int], comp, z: int,
                 v: float) -> None:
    for (s1, k1), (s2, k2) in orderings(comp):
        x, y = 3 * cen[s1] + k1, 3 * cen[s2] + k2
        T[x][y][z] += v
        T[x][z][y] += v


def coulomb_cubic(basis: Basis, D, nuclei: Sequence[Nucleus], *,
                  one_centre: OneCentre, pairs: Pairs = None,
                  atoms: Sequence[int] | None = None, kets=None,
                  dkets=None, d2kets=None, parts: str = "all",
                  absolute: bool = False) -> Cubic:
    """`d3 E_J / dR dR dR` (module docstring, COULOMB) over every unique bra
    shell pair or `pairs=` (`i <= j`); `parts` "all", or "bbb", "bbk",
    "bkk" for one of the three bra terms (`bbk` holds both `BBK` slots).
    `kets`, `dkets`, `d2kets` are `gradient.host.coulomb_kets`,
    `hessian.host.coulomb_dkets` and `coulomb_d2kets` of the same `D`,
    passed when the caller has them (with `absolute=True`, the caller's
    are used as given: pass `coulomb_d2kets(..., absolute=True)`)."""
    if parts not in ("all", "bbb", "bbk", "bkk"):
        raise ValueError(f"parts = {parts!r} is not 'all', 'bbb', 'bbk' or "
                         "'bkk'")
    fix = abs if absolute else float
    at, n_rows = _atoms(basis, nuclei, atoms)
    rows = checked_density(basis, D)
    if kets is None:
        kets = coulomb_kets(basis, rows)
    if dkets is None:
        dkets = coulomb_dkets(basis, rows, nuclei, atoms=atoms)
    if d2kets is None:
        d2kets = coulomb_d2kets(basis, rows, nuclei, atoms=atoms,
                                absolute=absolute)
    T = _zeros(3 * n_rows)
    for i, j in (_unique_pairs(basis) if pairs is None else pairs):
        if not 0 <= i <= j < len(basis.shells):
            raise ValueError(f"shell pair ({i}, {j}) is not i <= j")
        sa, sb = basis.shells[i], basis.shells[j]
        L = sa.l + sb.l
        w = [fix(v) for v in pair_weights(rows, i, j, basis)]
        prs = _rows(sa, sb)
        cen = {"A": at[i], "B": at[j]}
        for zeta, P, s, alpha, beta in _records(sa, sb):
            s = fix(s)
            ax = _WordAxes(zeta, P, sa.centre, sb.centre, sa.l + 3,
                           sb.l + 3, alpha, beta, absolute)
            if parts in ("all", "bbb"):
                j3 = [fix(v) for v in coulomb_jp(P, zeta, L + 3, kets,
                                                 one_centre=one_centre)]
                ts = hermite_order(L + 3)
                for comp in components(3):
                    v = s * _dot(_density(ax, prs, w, comp, ts), j3)
                    _scatter_bbb(T, cen, comp, v)
            if parts in ("all", "bbk"):
                ts = hermite_order(L + 2)
                dens = {comp: _density(ax, prs, w, comp, ts)
                        for comp in components(2)}
                for (C, l), ks in dkets.items():  # noqa: E741
                    if not ks:
                        continue
                    j2 = [fix(v) for v in coulomb_jp(P, zeta, L + 2, ks,
                                                     one_centre=one_centre)]
                    for comp, H in dens.items():
                        _scatter_bbk(T, cen, comp, 3 * C + l,
                                     s * _dot(H, j2))
            if parts in ("all", "bkk"):
                ts = hermite_order(L + 1)
                dens1 = {comp: _density(ax, prs, w, comp, ts)
                         for comp in components(1)}
                for (C, l, Dt, m), ks in d2kets.items():  # noqa: E741
                    j1 = [fix(v) for v in coulomb_jp(P, zeta, L + 1, ks,
                                                     one_centre=one_centre)]
                    for ((side, k),), H in dens1.items():
                        T[3 * cen[side] + k][3 * C + l][3 * Dt + m] += (
                            s * _dot(H, j1))
    return T


def _exchange_quartet(T: Cubic, cb: dict[str, int], ck: dict[str, int],
                      sa: Shell, sc: Shell, sb: Shell, sd: Shell, Dab, Dcd,
                      *, one_centre: OneCentre, parts: str,
                      absolute: bool) -> None:
    """One ordered shell quartet's `SUM D_ab D_cd [bbb + bbk + bkb + bkk]
    (ac|bd)` into `T` (module docstring, EXCHANGE). `cb` / `ck` map the
    letters `A` (the first shell) and `B` (the second) of the bra `(a,
    c)` and the ket `(b, d)` to atom rows."""
    fix = abs if absolute else float
    lp, lq = sa.l + sc.l, sb.l + sd.l
    p3, p2, p1 = (hermite_order(lp + n) for n in (3, 2, 1))
    q0, q1, q2 = (hermite_order(lq + n) for n in (0, 1, 2))
    rows_ac, rows_bd = _rows(sa, sc), _rows(sb, sd)
    nc, nd = sc.n_cart, sd.n_cart
    want3 = parts in ("all", "bbb")
    want2 = parts in ("all", "bbk")
    want1 = parts in ("all", "bkk")
    kets = []
    for eta, Q, s_bd, beta, delta in _records(sb, sd):
        ax = _WordAxes(eta, Q, sb.centre, sd.centre, sb.l + 2, sd.l + 2,
                       beta, delta, absolute)
        sq = fix(s_bd)
        plain = [[sq * v for v in _row_values(ax, b, e, (), q0)]
                 for b, e in rows_bd] if want3 else None
        first = {comp: [[sq * v for v in _row_values(ax, b, e, comp, q1)]
                        for b, e in rows_bd]
                 for comp in components(1)} if want2 else {}
        second = {comp: [[sq * v for v in _row_values(ax, b, e, comp, q2)]
                         for b, e in rows_bd]
                  for comp in components(2)} if want1 else {}
        kets.append((eta, Q, plain, first, second))

    for zeta, P, s_ac, alpha, gamma in _records(sa, sc):
        ax = _WordAxes(zeta, P, sa.centre, sc.centre, sa.l + 3, sc.l + 3,
                       alpha, gamma, absolute)
        b3 = {comp: [_row_values(ax, a, c, comp, p3) for a, c in rows_ac]
              for comp in components(3)} if want3 else {}
        b2 = {comp: [_row_values(ax, a, c, comp, p2) for a, c in rows_ac]
              for comp in components(2)} if want2 else {}
        b1 = {comp: [_row_values(ax, a, c, comp, p1) for a, c in rows_ac]
              for comp in components(1)} if want1 else {}
        acc3 = dict.fromkeys(b3, 0.0)
        acc2 = {(c2, z): 0.0 for c2 in b2 for z in components(1)}
        acc1 = {(c1, zz): 0.0 for c1 in b1 for zz in components(2)}
        for eta, Q, plain, first, second in kets:
            theta = math.sqrt(zeta * eta / (zeta + eta))
            PQv = (P[0] - Q[0], P[1] - Q[1], P[2] - Q[2])
            R = {r: fix(one_centre(r, 0, PQv, theta))
                 for r in hermite_order(lp + lq + 3)}
            for rbd in range(len(rows_bd)):
                ib, id_ = divmod(rbd, nd)
                I0 = (_fold_q(R, plain[rbd], p3, q0, absolute)
                      if want3 else None)
                I1 = {z: _fold_q(R, rws[rbd], p2, q1, absolute)
                      for z, rws in first.items()}
                I2 = {zz: _fold_q(R, rws[rbd], p1, q2, absolute)
                      for zz, rws in second.items()}
                for rac in range(len(rows_ac)):
                    ia, ic = divmod(rac, nc)
                    wgt = fix(Dab[ia][ib]) * fix(Dcd[ic][id_])
                    if not wgt:
                        continue
                    for comp, rws in b3.items():
                        acc3[comp] += wgt * _dot(rws[rac], I0)
                    for comp, rws in b2.items():
                        for z, col in I1.items():
                            acc2[comp, z] += wgt * _dot(rws[rac], col)
                    for comp, rws in b1.items():
                        for zz, col in I2.items():
                            acc1[comp, zz] += wgt * _dot(rws[rac], col)
        sf = fix(s_ac)
        for comp, v in acc3.items():
            _scatter_bbb(T, cb, comp, sf * v)
        for (comp, ((ys, l),)), v in acc2.items():  # noqa: E741
            _scatter_bbk(T, cb, comp, 3 * ck[ys] + l, sf * v)
        for (((xs, k),), zz), v in acc1.items():
            x = 3 * cb[xs] + k
            for (y1, l1), (y2, l2) in orderings(zz):
                T[x][3 * ck[y1] + l1][3 * ck[y2] + l2] += sf * v


def exchange_cubic(basis: Basis, D, nuclei: Sequence[Nucleus], *,
                   one_centre: OneCentre, quartets: Quartets = None,
                   atoms: Sequence[int] | None = None, parts: str = "all",
                   absolute: bool = False) -> Cubic:
    """`d3 E_K / dR dR dR`, `E_K = 1/2 SUM D_ab D_cd (ac|bd)` (module
    docstring, EXCHANGE), over every ordered shell quartet or `quartets=`
    `(i, k, j, l)`: bra `(i, k)`, ket `(j, l)`, K's Hermite pairing
    (`gradient.host.class_quartets`). `D` must be symmetric; `parts` and
    `absolute` are `coulomb_cubic`'s."""
    if parts not in ("all", "bbb", "bbk", "bkk"):
        raise ValueError(f"parts = {parts!r} is not 'all', 'bbb', 'bbk' or "
                         "'bkk'")
    at, n_rows = _atoms(basis, nuclei, atoms)
    rows = checked_density(basis, D)
    sh, off = basis.shells, basis.offsets
    n = len(sh)
    if quartets is None:
        quartets = [(i, k, j, m) for i in range(n) for k in range(n)
                    for j in range(n) for m in range(n)]

    def block(x: int, y: int) -> list[list[float]]:
        return [[rows[off[x] + i][off[y] + j] for j in range(sh[y].n_cart)]
                for i in range(sh[x].n_cart)]

    T = _zeros(3 * n_rows)
    for i, k, j, m in quartets:
        if not all(0 <= x < n for x in (i, k, j, m)):
            raise ValueError(f"shell quartet {(i, k, j, m)} is out of range")
        _exchange_quartet(T, {"A": at[i], "B": at[k]},
                          {"A": at[j], "B": at[m]}, sh[i], sh[k], sh[j],
                          sh[m], block(i, j), block(k, m),
                          one_centre=one_centre, parts=parts,
                          absolute=absolute)
    return T
