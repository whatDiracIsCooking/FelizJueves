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
    exchange_packed(eri, rows=None) -> X_pp, the exchange-ordered matrix,
                                      or its row batch's slab
    exchange_from_packed(X, D)     -> K[m][n] = SUM_ls (ml|ns) D_ls
    Pass, G_PASSES, X_PASSES, TERMS
                                   the scatter passes of each slab
    scatter_classes(basis, term, rows=None, spherical=False)
                                   -> one pass's launches, per class
    scatter_target(f, role, pidx)  -> an element's place, or None
    place_scatter(basis, term, value, rows=None, spherical=False)
                                   -> the host's twin of one pass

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
`(pr, pc)` of a task is added once, at `(max(pr, pc), min(pr, pc))`, and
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
`n_pp x n_pp` matrix `kernel_kperm` and `kernel_gemv` take; their host
twins read the triangle itself (`exchange_packed`, which also gives a row
batch of `X`, the slab the scatter passes are held to).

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

THE SCATTER PASSES (FreeBreakfast#2322; its docs/conventional_eri.md, "The
build"). The slabs the conventional mode stores are not `ERI_pp` but

    G = A - X / 2,   X[(mn), (ls)] = 0.5 ((ml|ns) + (ms|nl)),

`A = ERI_pp`, each a symmetric `n_pp x n_pp` matrix kept as THE ROW RANGE's
lower triangle, and each is built as a sequence of PASSES over the same
class kernels (`kernel_eri.build_scatter_kernel`), a pass being a TERM
and a scale (`Pass`), each added onto the batch the caller zeroed before
the first (`kernel_eri`, THE ACCUMULATION):

    G += (mn|ls),  G += -0.25 (ml|ns),  G += -0.25 (ms|nl)      G_PASSES
    X += 0.5 (ml|ns),  X += 0.5 (ms|nl)                          X_PASSES

A TERM names the integral a target element `((m n), (l s))` -- ORIENTED,
`m >= n`, `l >= s` -- receives: `(mn|ls)`, `(ml|ns)` or `(ms|nl)`, so its
pairing (which two of the integral's indices form the target's row pair)
read from the target's side. Every term is symmetric under the target's
transpose, so its lower triangle is all of it, and `X` is the definition
above at every element, `l == s` and `m == n` included.

THE STAGING (`scatter_classes`) is TARGET-CENTRED: ONE TASK PER TARGET
BLOCK -- an unordered pair of oriented shell pairs `(M, N)`, `(L, S)`,
`M >= N`, `L >= S`, with an element in the range -- and the task is the
staged shell quartet holding the term's integral block (`(ML|NS)` for
`(ml|ns)`: the shell pairs `{M, L}` and `{N, S}` as `schwarz_classes`
stages them, the earlier pair class the bra), launched by its class. Its
ROLES `task_role = (pos_m, pos_n, pos_l, pos_s, diag)` say which block
position (0..3 = a, b, c, d) holds each target index, and `diag` whether
the target row block is its column block. Every target element lies in
one target block, so EVERY TARGET BLOCK HAS ONE OWNER IN EACH PASS, and a
pass's launches write disjoint elements, each added into atomically
(`kernel_eri`, THE ACCUMULATION, so a task's sub-tasks add their shares),
and the passes of a slab add in order onto the zeroed batch.

THE OWNERSHIP RULE (`scatter_target`, the kernel's guard). A task
evaluates its WHOLE block -- every `(a, b, c, d)`, the canonical
diagonal-pair skips of `eri_classes` do not apply -- and the element `f`
with `m = f[pos_m]` .. `s = f[pos_s]` writes `(pidx(m, n), pidx(l, s))` at
`(max, min)`, in the range, when

  - `m >= n` and `l >= s` -- A SHELL PAIR WITH ITSELF (`M == N`, `L ==
    S`): the block holds both orders, and only the oriented one receives
    the term (for an exchange term the other order holds the OTHER term
    there: `(nl|ms)` is `(ms|nl)` at the oriented target);
  - `pidx(m, n) >= pidx(l, s)` when `diag` -- A ROW BLOCK EQUAL TO ITS
    COLUMN BLOCK: the block holds an element and its transpose, the same
    integral, and the lower one writes.

THE TWO EXCHANGE TERMS COINCIDING (`l == s` or `m == n`: `(ml|ns)` and
`(ms|nl)` one integral; at the shell level `L == S` or `M == N`, the two
exchange passes staging the same quartet) needs NO skip here: each
exchange pass writes its own term once, so `X` gets `0.5 + 0.5` of the one
integral, its definition there. THE DECISION: TWO PASSES, not one thread
evaluating both terms. A task is one shell quartet and `(ML|NS)` and
`(MS|NL)` are two quartets wherever `L != S` and `M != N`, so one thread
evaluating both would hold two record loops and a second ket frame per
task, while the pass form keeps the class kernel's one quartet a task,
one kernel a class whatever the pass, and one owner per element in each
pass with no skip between the terms. Its price is evaluating a quartet
twice where the two coincide at the shell level.

ONE TASK FOR BOTH EXCHANGE TERMS where they coincide (#773): NOT DONE, by
measurement of its ceiling. At a target `l > s` of an `L == S` block the
two terms are elements `(m l|n s)` and `(m s|n l)` of the one quartet, in
two bra rows (or, `M == N`, two rows `(n s)`, `(n l)`), so under the
low-stack form's one row a thread they are two threads' writes to one
element: one task writing both needs atomics or a thread holding every row
of the shared index (the `n_b`-rows form, measured up to 5x slower on
sparse launches; kernel_eri, THE LOW-STACK FORM). And what it could save is
small: on hexane/cc-pVDZ (`measure/measure_scatter_cuts.py`, GH200) the
second exchange pass's coinciding tasks are 4.1% of its tasks and 5.0% of
its record-pair work; launched alone they take 35.5 of the pass's 165.2 ms,
an upper bound inflated by their sparse launches. At most ~5% of one
exchange pass -- ~2.5% of `X`, ~1.7% of `G` -- before the dearer mapping.

`place_scatter` is the host's twin of one pass's scatter, the same rule
over the same tasks; the numbers are held to `exchange_packed` of `A`'s
whole triangle, which reads any element at `(max, min)` and gives a row
batch of `X` in THE ROW RANGE's slab.
"""

from __future__ import annotations

import itertools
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


def exchange_packed(eri: Sequence[Sequence[float]],
                    rows: tuple[int, int] | None = None) -> Matrix:
    """`X_pp[pidx(l, s)][pidx(m, n)] = 0.5 * ((ml|ns) + (ms|nl))`, each
    element read at `(max, min)` of its pair indices -- so `eri` is either
    the whole symmetric `ERI_pp` (`mirror`'s) or the whole triangle
    (`rows=None`'s slab), the same values -- in `kernel_kperm`'s order, so
    bitwise the kernel's. With `rows = (r0, r1)` the ROW BATCH of `X`'s
    lower triangle, THE ROW RANGE's slab `r1 - r0` by `r1` (0.0 above the
    diagonal), which the scatter passes are held to; with None the whole
    symmetric `n_pp x n_pp` matrix `kernel_kperm` writes."""
    n_pp = len(eri)
    n_ao = (math.isqrt(8 * n_pp + 1) - 1) // 2
    if n_packed(n_ao) != n_pp:
        raise ValueError(f"{n_pp} is not n_ao (n_ao + 1) / 2")
    pidx = pair_index(n_ao)
    pm, pn = pair_of(n_ao)

    def at(p: int, q: int) -> float:
        return eri[max(p, q)][min(p, q)]

    def x(i: int, j: int) -> float:
        m, n = pm[i], pn[i]
        ll, s = pm[j], pn[j]
        a = at(pidx[m][ll], pidx[n][s])
        b = at(pidx[m][s], pidx[n][ll])
        return 0.5 * (a + b)

    if rows is None:
        out = [[0.0] * n_pp for _ in range(n_pp)]
        for i in range(n_pp):
            for j in range(n_pp):
                out[j][i] = x(i, j)
        return out
    r0, r1 = rows
    if not (type(r0) is int and type(r1) is int and 0 <= r0 < r1 <= n_pp):
        raise ValueError(f"rows {rows!r} is not a nonempty range of "
                         f"0..{n_pp}")
    return [[x(c, r) if c <= r else 0.0 for c in range(r1)]
            for r in range(r0, r1)]


def exchange_from_packed(X: Sequence[Sequence[float]],
                         D: Sequence[Sequence[float]]) -> Matrix:
    """`K = unpack(X_pp @ pack_density(D))`, the GEMV on the host, for a
    symmetric `D`."""
    return coulomb_from_packed(X, D)


# ---------------------------------------------------------------------------
# The scatter passes (FreeBreakfast#2322)
# ---------------------------------------------------------------------------

# A pass's TERM: which integral of the target element `((m n), (l s))`,
# `m >= n`, `l >= s`, it writes -- the pairing, from the target's side.
COULOMB = "mn|ls"
EXCHANGE_L = "ml|ns"
EXCHANGE_S = "ms|nl"
TERMS = (COULOMB, EXCHANGE_L, EXCHANGE_S)
# Each term's two integral pairs, as roles 0..3 = m, n, l, s.
_TERM_PAIRS = {COULOMB: ((0, 1), (2, 3)), EXCHANGE_L: ((0, 2), (1, 3)),
               EXCHANGE_S: ((0, 3), (1, 2))}


@dataclass(frozen=True)
class Pass:
    """One scatter pass: `slab += scale term` over every target element of
    a row batch, the slab zeroed before its first pass."""

    term: str
    scale: float


# The slabs of the milestone's design (FreeBreakfast docs/conventional_eri.md,
# "The build"): G = A - X / 2 and X, each a sequence of passes.
G_PASSES = (Pass(COULOMB, 1.0), Pass(EXCHANGE_L, -0.25),
            Pass(EXCHANGE_S, -0.25))
X_PASSES = (Pass(EXCHANGE_L, 0.5), Pass(EXCHANGE_S, 0.5))


@dataclass(frozen=True)
class ScatterClass(EriClass):
    """One scatter launch: `EriClass`'s bra and ket pair classes and tasks
    -- each task one staged shell quartet, its whole block evaluated --
    and per task `task_role[t] = (pos_m, pos_n, pos_l, pos_s, diag)`: the
    block position (0..3 = a, b, c, d) holding each index of the target
    element, and whether the task's target row block is its column block
    (module docstring, THE SCATTER PASSES)."""

    task_role: tuple[tuple[int, int, int, int, int], ...] = ()

    def arrays(self) -> dict[str, list]:
        return {**super().arrays(),
                "task_role": [list(r) for r in self.task_role]}


def scatter_classes(basis: Basis, term: str,
                    rows: tuple[int, int] | None = None,
                    spherical: bool = False) -> tuple[ScatterClass, ...]:
    """The launches of one pass of `term` over the packed rows `rows`
    (every row when None): ONE TASK PER TARGET BLOCK -- an unordered pair
    of oriented shell pairs `(M, N)`, `(L, S)`, `M >= N`, `L >= S` -- with
    an element in the range, each the staged shell quartet holding the
    term's integral block and its roles (module docstring, THE SCATTER
    PASSES), grouped by class in `eri_classes`' order."""
    if term not in _TERM_PAIRS:
        raise ValueError(f"term {term!r} is not one of {TERMS}")
    r0, n_row, _ = row_range(basis, rows, spherical)
    r1 = r0 + n_row
    sh = basis.shells
    off, n = n_functions(basis, spherical)
    pidx = pair_index(n)
    pcs = schwarz_classes(basis)
    if spherical:
        pcs = tuple(replace(X, off_a=tuple(off[a] for a, _ in X.pairs),
                            off_b=tuple(off[b] for _, b in X.pairs))
                    for X in pcs)
    staged = {frozenset(p): (i, k, p) for i, X in enumerate(pcs)
              for k, p in enumerate(X.pairs)}
    # the oriented target shell pairs, each with its packed indices
    tps = [(M, N) for M in range(len(sh)) for N in range(M + 1)]
    idx = [[pidx[off[M] + a][off[N] + b] for a, b in _lower(
        _width(sh[M], spherical), _width(sh[N], spherical), M == N)]
        for M, N in tps]
    least = [min(p) for p in idx]
    top = [max((x for x in p if r0 <= x < r1), default=None) for p in idx]
    first, second = _TERM_PAIRS[term]
    tasks: dict[tuple[int, int], list] = {}
    for u in range(len(tps)):
        for v in range(u, len(tps)):
            tu, tv = top[u], top[v]
            if not ((tu is not None and tu >= least[v])
                    or (tv is not None and tv >= least[u])):
                continue
            shells = (*tps[u], *tps[v])  # the shells of m, n, l, s
            p1 = tuple(shells[r] for r in first)
            p2 = tuple(shells[r] for r in second)
            bra = (*staged[frozenset(p1)], first)
            ket = (*staged[frozenset(p2)], second)
            if bra[0] > ket[0]:  # the bra is the earlier pair class
                bra, ket = ket, bra
            (i1, k1, s1, r1_), (i2, k2, s2, r2_) = bra, ket
            pos = [0] * 4
            for base, roles, st in ((0, r1_, s1), (2, r2_, s2)):
                ra, rb = roles
                if shells[ra] == st[0]:
                    pos[ra], pos[rb] = base, base + 1
                else:
                    pos[ra], pos[rb] = base + 1, base
            tasks.setdefault((i1, i2), []).append(
                (k1, k2, (*pos, int(u == v))))
    out = []
    for (i, j), ts in sorted(tasks.items()):
        out.append(ScatterClass(pcs[i], pcs[j], tuple(t[0] for t in ts),
                                tuple(t[1] for t in ts),
                                tuple(t[2] for t in ts)))
    return tuple(out)


def scatter_target(f: Sequence[int], role: Sequence[int],
                   pidx: Sequence[Sequence[int]]) -> tuple[int, int] | None:
    """THE OWNERSHIP RULE of one element of a scatter task: `f` the
    element's four functions `(a, b, c, d)`, `role` the task's
    `task_role`; the target `(row, col)` of the lower triangle it writes,
    or None when it is not the owner -- `m >= n`, `l >= s`, and on a
    target block equal to its own transpose `pidx(m, n) >= pidx(l, s)`."""
    m, n_, l_, s = (f[role[k]] for k in range(4))
    if n_ > m or s > l_:
        return None
    pr, pc = pidx[m][n_], pidx[l_][s]
    if role[4] and pc > pr:
        return None
    return max(pr, pc), min(pr, pc)


def place_scatter(basis: Basis, term: str, value,
                  rows: tuple[int, int] | None = None,
                  spherical: bool = False) -> tuple[list, list[list[int]]]:
    """The host's twin of one pass's scatter: `value(f)` of every element
    `f = (a, b, c, d)` (its four functions) of every task's whole block
    over `rows`, placed by `scatter_target` into the range's slab (None
    where nothing is written), and how many writes each element got."""
    sh = basis.shells
    off, n = n_functions(basis, spherical)
    pidx = pair_index(n)
    r0, n_row, n_col = row_range(basis, rows, spherical)
    out: list = [[None] * n_col for _ in range(n_row)]
    count = [[0] * n_col for _ in range(n_row)]
    for c in scatter_classes(basis, term, rows, spherical):
        for tb, tk, role in zip(c.task_bra, c.task_ket, c.task_role,
                                strict=True):
            quartet = (*c.bra.pairs[tb], *c.ket.pairs[tk])
            ranges = [range(off[q], off[q] + _width(sh[q], spherical))
                      for q in quartet]
            for f in itertools.product(*ranges):
                at = scatter_target(f, role, pidx)
                if at is None or not r0 <= at[0] < r0 + n_row:
                    continue
                out[at[0] - r0][at[1]] = value(f)
                count[at[0] - r0][at[1]] += 1
    return out, count
