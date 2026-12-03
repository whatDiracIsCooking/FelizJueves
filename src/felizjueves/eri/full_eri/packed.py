"""The packed AO ERI matrix, host-side: the staging, the reference, and `J`.

    pair_index(n_ao)               -> pidx[m][n], the packed index of (m, n)
    n_functions(basis, spherical=False) -> (per-shell offsets, n)
    row_range(basis, rows=None, spherical=False)
                                   -> (row0, n_row, n_col), checked
    eri_classes(basis, rows=None, spherical=False)
                                   -> the `kernel_eri` launches, per class
    packed_eri(basis, *, pq)       -> ERI_pp, n_pp x n_pp, the reference
    packed_eri_and_scale(basis, *, pq, keep=None, rows=None,
                         harmonics=None)
                                   -> (the row range's slab, its |.| scale)
    owned(basis, keep=None, rows=None, spherical=False)
                                   -> which slab elements are written
    mirror(slab)                   -> ERI_pp from every row's lower triangle
    pack_density(D) / unpack(Jp, n_ao)
    coulomb_from_packed(eri, D)    -> J[m][n] = SUM_ls (mn|ls) D_ls
    pair_of(n_ao)                  -> (pm, pn), the AO pair of each index
    exchange_packed(eri)           -> X_pp, the exchange-ordered matrix
    exchange_from_packed(X, D)     -> K[m][n] = SUM_ls (ml|ns) D_ls

THE PACKING. AO pairs `m >= n` are numbered `pidx(m, n) = m (m + 1) / 2 + n`,
and `pidx` is symmetric (`pidx[m][n] == pidx[n][m]`), so the eight-fold
permutational symmetry of `(mn|ls)` leaves one `n_pp x n_pp` matrix,
`n_pp = n_ao (n_ao + 1) / 2`, symmetric itself (`(mn|ls) = (ls|mn)`):

    ERI_pp[pidx(m, n), pidx(l, s)] = (mn|ls).

THE GEMV. `J_mn = SUM_ls (mn|ls) D_ls`, and for a symmetric `D` the two
orders of an off-diagonal pair carry one integral, so

    J_pp = ERI_pp Dp,   Dp[pidx(l, s)] = D_ls + D_sl  (l != s),  D_ll,

and `J_mn = J_pp[pidx(m, n)]`. For a non-symmetric `D` the same sum is `J` of
its symmetric part, which is what `(mn|ls)`'s symmetry makes `J` anyway.

THE EXCHANGE GEMV. For a symmetric `D`, `K_mn = SUM_ls (ml|ns) D_ls` is

    K_pp = X_pp Dp,   X_pp[pidx(l, s), pidx(m, n)] = 0.5 ((ml|ns) + (ms|nl)),

with the same `Dp`; `X_pp` is a symmetric `n_pp x n_pp` matrix gathered from
`ERI_pp` once (`kernel_kperm`), so `K` is the Coulomb GEMV over it. A
non-symmetric `D` is out of scope (RHF).

THE STAGING (`eri_classes`) reuses `eri.schwarz.schwarz_classes`' pair
classes unchanged: every shell pair `i <= j` once, staged `l_A <= l_B`, its
primitive pairs one contiguous record range. A full-ERI class pairs a bra pair
class `X` with a ket pair class `Y` not before it (in `schwarz_classes`'
order), `am = (la, lb, lc, ld)`, and its TASKS are the shell-pair quartets it
owns: every (bra pair, ket pair) when `X != Y`, and `bra >= ket` when
`X == Y`. So every unordered pair of shell pairs is one task, once -- the
eight-fold symmetry, with the four-fold one inside a pair handled by the
scatter (a diagonal shell pair writes its lower triangle only, as
`kernel_schwarz`'s does) and the bra-ket one by the LOWER TRIANGLE: element
`(pr, pc)` of a task is stored once, at `(max(pr, pc), min(pr, pc))`, and
nothing above the diagonal is written. A task that pairs a shell pair with
itself holds both `(pr, pc)` and `(pc, pr)`: the one with `pc <= pr` owns
the place.

THE ROW RANGE. A launch writes the rows `[row0, row0 + n_row)` of that lower
triangle (packed row pairs, any contiguous range; every row when `rows` is
None), into a LOCAL slab `eri[n_row, n_col]`, `n_col = row0 + n_row` (the
columns a lower-triangle row of the range reaches): element `(row, col)` is
`eri[row - row0, col]`, flat `(row - row0) n_col + col`, so the int32 bound
is `n_row n_col < 2^31` PER LAUNCH (`row_range` refuses past it), not
`n_pp^2`, and there is no cap on `n_ao` (`n_pp` itself must fit). The
staging over a range lists the tasks with an element whose row
`max(pr, pc)` is in it -- a task can straddle a range boundary, and the
kernel stores only its in-range elements -- and drops a class with none.
Launches over disjoint ranges write disjoint slabs whose rows together are
the whole triangle; a task that straddles a boundary is computed by each
range it reaches.

THE REFERENCE is `eri.eri.eri_block` per task, placed by the kernel's rule:
`eri.eri` is witnessed against libcint (test/test_ao_eri.py). `pq` is
INJECTED; nothing here imports `reference/`.

`mirror` turns the whole triangle (`rows=None`'s slab) into the symmetric
`n_pp x n_pp` matrix `kernel_kperm` and `kernel_gemv` take.

SPHERICAL PAIRS (`spherical=True`; FreeBreakfast#2320). The same packing,
staging, row range and scatter counted in real solid harmonics: a shell of
`l` holds `2 l + 1` functions (`n_functions`), every AO offset and `pidx`
counts them, and `n_pp = n_sph (n_sph + 1) / 2`. The shell pairs, classes,
tasks and records are the Cartesian staging's; only the offsets in the
launch record (`off_a` .. `off_d`) change. s and p are the identity (`2 l
+ 1` is the Cartesian count, in the same order), so a basis through p
stages identically. The reference takes the transform by INJECTION,
`harmonics(l) -> c[m][cart]` (`kernel_eri3.aux_harmonics`, FreeBreakfast's
`spherical_transform_matrix` block; the AO layer does not import a
builder): each task's `eri.eri` block is contracted on all four indices,

    (mu nu|lam sig) = SUM_abcd c[mu][a] c[nu][b] c[lam][c] c[sig][d] (ab|cd),

and its scale by `|c|` on the same four, so `scale` still bounds the sum
of the absolute values of every term.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from felizjueves.ao.shell import Basis
from felizjueves.eri.eri import PQ, eri_block_and_scale
from felizjueves.eri.schwarz import SchwarzClass, schwarz_classes

INT32_MAX = 2 ** 31 - 1
Matrix = list[list[float]]


def n_packed(n_ao: int) -> int:
    """`n_pp = n_ao (n_ao + 1) / 2`."""
    return n_ao * (n_ao + 1) // 2


def pair_index(n_ao: int) -> list[list[int]]:
    """`pidx[m][n] = M (M + 1) / 2 + N`, `M = max(m, n)`, `N = min(m, n)`."""
    return [[max(m, n) * (max(m, n) + 1) // 2 + min(m, n)
             for n in range(n_ao)] for m in range(n_ao)]


@dataclass(frozen=True)
class EriClass:
    """One `kernel_eri` launch: a bra and a ket pair class, and the tasks.

    `task_bra[t]` indexes `bra.pairs`, `task_ket[t]` `ket.pairs`."""

    bra: SchwarzClass
    ket: SchwarzClass
    task_bra: tuple[int, ...]
    task_ket: tuple[int, ...]

    @property
    def am(self) -> tuple[int, int, int, int]:
        return (self.bra.la, self.bra.lb, self.ket.la, self.ket.lb)

    @property
    def n_task(self) -> int:
        return len(self.task_bra)

    def arrays(self) -> dict[str, list]:
        """The kernel's array parameters except `pidx` and the output, in its
        parameter order (`kernel_eri.RECORD_ARRAYS` and friends), as lists."""
        b, k = self.bra.arrays(), self.ket.arrays()
        return {
            "zeta_ab": b["zeta_ab"], "P": b["P"], "XPA": b["XPA"],
            "XPB": b["XPB"], "s_ab": b["s_ab"],
            "zeta_cd": k["zeta_ab"], "Q": k["P"], "XQC": k["XPA"],
            "XQD": k["XPB"], "s_cd": k["s_ab"],
            "brec0": b["rec0"], "brec1": b["rec1"],
            "off_a": b["off_a"], "off_b": b["off_b"],
            "krec0": k["rec0"], "krec1": k["rec1"],
            "off_c": k["off_a"], "off_d": k["off_b"],
            "task_bra": list(self.task_bra), "task_ket": list(self.task_ket),
        }


def n_functions(basis: Basis, spherical: bool = False
                ) -> tuple[tuple[int, ...], int]:
    """Each shell's first function and the count: `basis.offsets` and
    `basis.n_ao`, or with `spherical` `2 l + 1` functions a shell (module
    docstring, SPHERICAL PAIRS)."""
    if not spherical:
        return basis.offsets, basis.n_ao
    off, n = [], 0
    for s in basis.shells:
        off.append(n)
        n += 2 * s.l + 1
    return tuple(off), n


def _width(shell, spherical: bool) -> int:
    return 2 * shell.l + 1 if spherical else shell.n_cart


def row_range(basis: Basis, rows: tuple[int, int] | None = None,
              spherical: bool = False) -> tuple[int, int, int]:
    """`(row0, n_row, n_col)` of the packed rows `[r0, r1)` (every row when
    None; module docstring, THE ROW RANGE), pairs counted in spherical
    functions with `spherical`; refuses an empty or outside range, an
    `n_pp` past `int32`, and a slab whose `n_row n_col` is."""
    n_pp = n_packed(n_functions(basis, spherical)[1])
    if n_pp > INT32_MAX:
        raise ValueError(f"n_pp = {n_pp} passes int32 (the kernel's pair "
                         "index)")
    r0, r1 = (0, n_pp) if rows is None else rows
    if not (type(r0) is int and type(r1) is int and 0 <= r0 < r1 <= n_pp):
        raise ValueError(f"rows {rows!r} is not a nonempty range of "
                         f"0..{n_pp}")
    n_row = r1 - r0
    if n_row * r1 > INT32_MAX:
        raise ValueError(f"rows {r0}..{r1}: {n_row} rows x {r1} columns "
                         "passes int32 (the kernel's flat index); split the "
                         "range")
    return r0, n_row, r1


def _pair_rows(basis: Basis, pc: SchwarzClass, spherical: bool
               ) -> list[list[int]]:
    """Each shell pair's packed indices, the lower triangle of a diagonal
    pair only."""
    sh = basis.shells
    off, n = n_functions(basis, spherical)
    pidx = pair_index(n)
    return [[pidx[off[i] + a][off[j] + b]
             for a, b in _lower(_width(sh[i], spherical),
                                _width(sh[j], spherical), i == j)]
            for i, j in pc.pairs]


def eri_classes(basis: Basis, rows: tuple[int, int] | None = None,
                spherical: bool = False) -> tuple[EriClass, ...]:
    """Every full-ERI class of `basis` with its tasks over the packed rows
    `rows` (every row when None; module docstring, THE STAGING and THE ROW
    RANGE), sorted by `am`; a class with no task in the range is left
    out. `spherical` counts pairs and offsets in solid harmonics (module
    docstring, SPHERICAL PAIRS)."""
    r0, n_row, _ = row_range(basis, rows, spherical)
    r1 = r0 + n_row
    pcs = schwarz_classes(basis)
    if spherical:
        off = n_functions(basis, True)[0]
        pcs = tuple(replace(X, off_a=tuple(off[a] for a, _ in X.pairs),
                            off_b=tuple(off[b] for _, b in X.pairs))
                    for X in pcs)
    # per pair: its least packed index, and its greatest one in the range
    least: list[list[int]] = []
    top: list[list[int | None]] = []
    for X in pcs:
        idx = _pair_rows(basis, X, spherical)
        least.append([min(p) for p in idx])
        top.append([max((x for x in p if r0 <= x < r1), default=None)
                    for p in idx])

    def reaches(i: int, b: int, j: int, k: int) -> bool:
        # an element's row max(pr, pc) is in the range iff a bra index in it
        # is >= the ket's least, or a ket index in it >= the bra's least
        tb, tk = top[i][b], top[j][k]
        return ((tb is not None and tb >= least[j][k])
                or (tk is not None and tk >= least[i][b]))

    out = []
    for i, X in enumerate(pcs):
        for j in range(i, len(pcs)):
            Y = pcs[j]
            if X is Y:
                pairs = [(b, k) for b in range(X.n_pair)
                         for k in range(b + 1)]
            else:
                pairs = [(b, k) for b in range(X.n_pair)
                         for k in range(Y.n_pair)]
            pairs = [(b, k) for b, k in pairs if reaches(i, b, j, k)]
            if pairs:
                out.append(EriClass(X, Y, tuple(b for b, _ in pairs),
                                    tuple(k for _, k in pairs)))
    return tuple(out)


def _lower(n_cart: int, nb: int, diagonal: bool):
    """The rows `(a, b)` a pair writes: all, or `a >= b` when diagonal."""
    return [(a, b) for a in range(n_cart) for b in range(nb)
            if not (diagonal and b > a)]


def _place(basis: Basis, value, keep=None, rows=None,
           spherical: bool = False) -> Matrix:
    """`value(sa, sb, sc, sd)`'s block of every task over `rows`, placed by
    the kernel's scatter into the range's `n_row x n_col` slab, task by
    task in `eri_classes` order; only the classes whose `am` is in `keep`
    when it is given, 0.0 elsewhere. With `spherical` the block is in
    solid harmonics and placed by spherical pairs."""
    sh = basis.shells
    off, n = n_functions(basis, spherical)
    pidx = pair_index(n)
    r0, n_row, n_col = row_range(basis, rows, spherical)
    out = [[0.0] * n_col for _ in range(n_row)]
    for c in eri_classes(basis, rows, spherical):
        if keep is not None and c.am not in keep:
            continue
        for tb, tk in zip(c.task_bra, c.task_ket, strict=True):
            a_, b_ = c.bra.pairs[tb]
            c_, d_ = c.ket.pairs[tk]
            same = (a_, b_) == (c_, d_)
            blk = value(sh[a_], sh[b_], sh[c_], sh[d_])
            nb, nd = _width(sh[b_], spherical), _width(sh[d_], spherical)
            for a, b in _lower(_width(sh[a_], spherical), nb, a_ == b_):
                pr = pidx[off[a_] + a][off[b_] + b]
                for cc, d in _lower(_width(sh[c_], spherical), nd,
                                    c_ == d_):
                    pc = pidx[off[c_] + cc][off[d_] + d]
                    if same and pc > pr:
                        continue  # its (pc, pr) twin owns the place
                    hi = max(pr, pc)
                    if r0 <= hi < r0 + n_row:
                        out[hi - r0][min(pr, pc)] = \
                            blk[a * nb + b][cc * nd + d]
    return out


Harmonics = Callable[[int], Sequence[Sequence[float]]]


def _to_spherical(blk, ls: tuple[int, int, int, int], harmonics: Harmonics,
                  absolute: bool) -> Matrix:
    """`blk`, rows `(a, b)` and columns `(c, d)` Cartesian, contracted by
    `harmonics(l)[m][cart]` on all four indices (by `|c|` when
    `absolute`), one index at a time; rows `(mu, nu)`, columns `(lam,
    sig)`."""
    cs = []
    for l_ in ls:
        c = harmonics(l_)
        cs.append([[(i, abs(x) if absolute else x) for i, x in enumerate(r)
                    if x != 0.0] for r in c])
    na, nb, nc, nd = (len(harmonics(l_)[0]) for l_ in ls)
    ma, mb, mc, md = (len(c) for c in cs)
    # the ket: each row's (c, d) -> (lam, sig)
    half = []
    for row in blk:
        t = [[sum(x * row[ci * nd + d] for ci, x in cs[2][lam])
              for d in range(nd)] for lam in range(mc)]
        half.append([sum(x * t[lam][di] for di, x in cs[3][sig])
                     for lam in range(mc) for sig in range(md)])
    # the bra: each column's (a, b) -> (mu, nu)
    n_col = mc * md
    out = [[0.0] * n_col for _ in range(ma * mb)]
    for k in range(n_col):
        t = [[sum(x * half[ai * nb + b][k] for ai, x in cs[0][mu])
              for b in range(nb)] for mu in range(ma)]
        for mu in range(ma):
            for nu in range(mb):
                out[mu * mb + nu][k] = sum(x * t[mu][bi]
                                           for bi, x in cs[1][nu])
    assert na * nb == len(blk) and nc * nd == len(blk[0])
    return out


def packed_eri_and_scale(basis: Basis, *, pq: PQ, keep=None, rows=None,
                         harmonics: Harmonics | None = None
                         ) -> tuple[Matrix, Matrix]:
    """The slab of `ERI_pp`'s lower triangle over `rows` (every row when
    None) and `eri.eri`'s absolute-value scale of each element; only the
    classes in `keep` (a set of `am`) when it is given. With `harmonics`
    injected, in spherical pairs (module docstring, SPHERICAL PAIRS)."""
    cache: dict = {}

    def both(sa, sb, sc, sd):
        key = (id(sa), id(sb), id(sc), id(sd))
        if key not in cache:
            v, s = eri_block_and_scale((sa, sb), (sc, sd), pq=pq)
            if harmonics is not None:
                ls = (sa.l, sb.l, sc.l, sd.l)
                v = _to_spherical(v, ls, harmonics, False)
                s = _to_spherical(s, ls, harmonics, True)
            cache[key] = (v, s)
        return cache[key]

    sph = harmonics is not None
    return (_place(basis, lambda *s: both(*s)[0], keep, rows, sph),
            _place(basis, lambda *s: both(*s)[1], keep, rows, sph))


def owned(basis: Basis, keep=None, rows=None,
          spherical: bool = False) -> list[list[bool]]:
    """Which elements of the slab over `rows` the classes in `keep` (every
    class when None) write, in spherical pairs with `spherical`."""
    def ones(sa, sb, sc, sd):
        return ([[1.0] * (_width(sc, spherical) * _width(sd, spherical))]
                * (_width(sa, spherical) * _width(sb, spherical)))
    return [[x == 1.0 for x in row]
            for row in _place(basis, ones, keep, rows, spherical)]


def mirror(tri: Sequence[Sequence[float]]) -> Matrix:
    """The symmetric `n_pp x n_pp` matrix whose lower triangle is `tri`'s,
    `tri` the slab of every row (`rows=None`); its upper triangle is not
    read."""
    n = len(tri)
    if any(len(r) != n for r in tri):
        raise ValueError("not the slab of every row: it is not square")
    return [[tri[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)]


def packed_eri(basis: Basis, *, pq: PQ) -> Matrix:
    """`ERI_pp[pidx(m, n), pidx(l, s)] = (mn|ls)`, `n_pp x n_pp`, the
    `mirror` of the whole triangle."""
    return mirror(packed_eri_and_scale(basis, pq=pq)[0])


def pack_density(D: Sequence[Sequence[float]]) -> list[float]:
    """`Dp[pidx(l, s)] = D_ls + D_sl` for `l > s`, `D_ll` on the diagonal."""
    n = len(D)
    return [D[m][k] + D[k][m] if m != k else D[m][m]
            for m in range(n) for k in range(m + 1)]


def unpack(Jp: Sequence[float], n_ao: int) -> Matrix:
    """`J[m][n] = Jp[pidx(m, n)]`, symmetric."""
    pidx = pair_index(n_ao)
    return [[Jp[pidx[m][k]] for k in range(n_ao)] for m in range(n_ao)]


def coulomb_from_packed(eri: Sequence[Sequence[float]],
                        D: Sequence[Sequence[float]]) -> Matrix:
    """`J = unpack(ERI_pp @ pack_density(D))`, the GEMV on the host."""
    Dp = pack_density(D)
    Jp = [sum(e * d for e, d in zip(row, Dp, strict=True)) for row in eri]
    return unpack(Jp, len(D))


def pair_of(n_ao: int) -> tuple[list[int], list[int]]:
    """`(pm, pn)`: packed index `i` is the AO pair `m = pm[i] >= n = pn[i]`,
    the inverse of `pair_index`."""
    pm = [m for m in range(n_ao) for _ in range(m + 1)]
    pn = [k for m in range(n_ao) for k in range(m + 1)]
    return pm, pn


def exchange_packed(eri: Sequence[Sequence[float]]) -> Matrix:
    """`X_pp[pidx(l, s)][pidx(m, n)] = 0.5 * ((ml|ns) + (ms|nl))`, read from
    `ERI_pp` in `kernel_kperm`'s order, so bitwise the kernel's."""
    n_pp = len(eri)
    n_ao = (math.isqrt(8 * n_pp + 1) - 1) // 2
    if n_packed(n_ao) != n_pp:
        raise ValueError(f"{n_pp} is not n_ao (n_ao + 1) / 2")
    pidx = pair_index(n_ao)
    pm, pn = pair_of(n_ao)
    out = [[0.0] * n_pp for _ in range(n_pp)]
    for i in range(n_pp):
        m, n = pm[i], pn[i]
        for j in range(n_pp):
            ll, s = pm[j], pn[j]
            a = eri[pidx[m][ll]][pidx[n][s]]
            b = eri[pidx[m][s]][pidx[n][ll]]
            out[j][i] = 0.5 * (a + b)
    return out


def exchange_from_packed(X: Sequence[Sequence[float]],
                         D: Sequence[Sequence[float]]) -> Matrix:
    """`K = unpack(X_pp @ pack_density(D))`, the GEMV on the host, for a
    symmetric `D`."""
    return coulomb_from_packed(X, D)
