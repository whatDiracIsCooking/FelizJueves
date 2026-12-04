"""`full_eri`: the packed full ERI (`Target.ERI`), `J` and `K` by GEMV, interpreted.

THE WITNESS is `eri.full_eri.packed` (`eri.eri.eri_block` with
`reference.pq.pq` injected, placed by the kernel's scatter), and through the
fixtures PySCF's `get_jk` Coulomb matrix: `J` from the interpreted GEMV over
the interpreted packed ERI is held to the fixture's `vj` directly.

ROUND-OFF, NOT BITWISE, for the ERI (`kernel_eri`'s module docstring): per
element `|ERI - host| <= TOL_ULPS * eps * scale`, `scale` being `eri.eri`'s
absolute-value twin of the same sum, `TOL_ULPS = 16` as test_kernel_schwarz's.
The GEMV is bitwise a left fold, so it is held `==` to one.

`K` BY GEMV: `kernel_kperm` gathers the exchange-ordered `X_pp` from
`ERI_pp`, held `==` to the host's `exchange_packed` (the same two loads, one
add, one exact halving) and bitwise symmetric; `K` is then the same GEMV
kernel over `X_pp`, held to PySCF's `vk` at `J_TOL`, and the host's packed
`K` to a dense `einsum` over the unpacked tensor for a random symmetric `D`.

COVERAGE: every element must be written. The kernel adds into a slab the
caller zeroes (`kernel_eri`, THE ACCUMULATION), so the output starts with
the launched classes' owned elements zero and every other one NaN: an
element no launched task owns must come back NaN, every owned one within
the bound of the host's value.
The kernel writes a ROW RANGE OF THE LOWER TRIANGLE (`packed`, THE ROW
RANGE) into a slab of its own, so everything above the diagonal comes back
NaN too, and a store outside the range's rows would leave the slab -- which
the interpreter refuses (every subscript bounds-checked). A split into
several ranges is held, slab by slab, to the host's slab of each.

SCOPE: classes with L <= FAST_L_MAX = 4 (tiers.py) on a synthetic s/p/d
basis, and H2 and H2O in STO-3G whole. Nothing compiles, nothing launches.
"""

from __future__ import annotations

import itertools
import math
from functools import cache

import numpy as np
import pytest
from eri_full_driver import (
    interpret,
    interpret_gemv,
    interpret_kperm,
    interpret_scatter,
    lower,
    zeroed,
)
from oracle import basis as ob
from oracle import manifest
from tiers import split_by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.full_eri import (
    kernel_dense,
    kernel_eri,
    kernel_gemv,
    kernel_kperm,
)
from felizjueves.eri.full_eri.packed import (
    COULOMB,
    EXCHANGE_L,
    EXCHANGE_S,
    G_PASSES,
    TERMS,
    X_PASSES,
    coulomb_from_packed,
    eri_classes,
    exchange_from_packed,
    exchange_packed,
    mirror,
    n_packed,
    owned,
    pack_density,
    packed_eri,
    packed_eri_and_scale,
    pair_index,
    pair_of,
    place_scatter,
    row_range,
    scatter_classes,
    scatter_target,
    unpack,
)
from felizjueves.ir import Assign, AtomicAdd, Decl, Index, Inline, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd import e_fragment as ef
from felizjueves.mmd.recurrence import node_name
from felizjueves.reference.pq import pq
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52
TOL_ULPS = 16
L_MAX = 4  # FAST_L_MAX: correctness here is for la + lb + lc + ld <= 4
J_TOL = 1e-12  # x max |vj|

A = (0.0, 0.0, 0.0)
B = (0.3, -0.7, 1.1)
C = (-1.2, 0.4, 0.25)
# The p shell BEFORE the s shell on A (so (ps) pairs are staged swapped), two
# s and two p shells (diagonal and off-diagonal pairs of each la == lb
# class), contracted shells, and one d shell.
SYNTHETIC = Basis((
    Shell(1, A, (1.9, 0.45), (0.38, 0.71)),
    Shell(0, A, (3.4, 0.62, 0.17), (0.15, 0.53, 0.44)),
    Shell(0, B, (1.3, 0.21), (0.6, 0.47)),
    Shell(1, B, (0.9,), (1.0,)),
    Shell(2, C, (0.7,), (1.0,)),
    Shell(0, C, (2.0,), (1.0,)),
))
SYNTHETIC_CLASSES = sorted(c.am for c in eri_classes(SYNTHETIC)
                           if sum(c.am) <= L_MAX)
MOLECULES = ("h2_sto3g_j", "h2o_sto3g_j")
K_MOLECULES = ("h2_sto3g_k", "h2o_sto3g_k")
# SYNTHETIC without its d shell: every class at L <= 4, the whole tensor
SP = Basis(tuple(s for s in SYNTHETIC.shells if s.l < 2))


@cache
def _fixture(name: str):
    return manifest.load(manifest.FIXTURES / f"{name}.json")


def _check(eri, basis, keep, label):
    want, scale = (np.array(x) for x in packed_eri_and_scale(
        basis, pq=pq, keep=keep))
    mine = np.array(owned(basis, keep))
    assert np.all(np.isfinite(eri[mine])), label
    assert np.all(np.isnan(eri[~mine])), label
    err = np.abs(eri[mine] - want[mine])
    worst = float(np.max(err / (EPS * np.maximum(scale[mine], 1e-300))))
    print(f"\n{label}: max |ERI - host| = {err.max():.2e}, worst "
          f"{worst:.2f} eps scale")
    assert np.all(err <= TOL_ULPS * EPS * scale[mine]), label
    assert np.all(np.isnan(eri[np.triu_indices_from(eri, 1)])), label


# ---------------------------------------------------------------------------
# The staging
# ---------------------------------------------------------------------------


def test_every_unordered_pair_of_shell_pairs_is_one_task():
    sh = SYNTHETIC.shells
    seen = []
    for c in eri_classes(SYNTHETIC):
        la, lb, lc, ld = c.am
        assert la <= lb and lc <= ld and (la, lb) <= (lc, ld)
        for tb, tk in zip(c.task_bra, c.task_ket, strict=True):
            p, q = c.bra.pairs[tb], c.ket.pairs[tk]
            assert (sh[p[0]].l, sh[p[1]].l, sh[q[0]].l, sh[q[1]].l) == c.am
            seen.append(frozenset((frozenset(p), frozenset(q))))
    n = len(sh)
    pairs = [frozenset((i, j)) for i in range(n) for j in range(i, n)]
    want = {frozenset((p, q)) for p, q in
            itertools.combinations_with_replacement(pairs, 2)}
    assert len(seen) == len(set(seen)) == len(want)
    assert set(seen) == want


def test_the_synthetic_basis_reaches_swapped_and_diagonal_pairs():
    # every quartet of pair classes with L <= 4 the basis can form
    pcs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    assert SYNTHETIC_CLASSES == sorted(
        (*x, *y) for i, x in enumerate(pcs) for y in pcs[i:]
        if sum(x) + sum(y) <= L_MAX)
    by = {(c.bra.la, c.bra.lb): c.bra for c in eri_classes(SYNTHETIC)}
    assert any(a > b for a, b in by[(0, 1)].pairs)  # staged swapped
    for cls in ((0, 0), (1, 1)):
        assert any(a == b for a, b in by[cls].pairs)
        assert any(a != b for a, b in by[cls].pairs)


def test_the_packing_and_the_row_range():
    pidx = pair_index(4)
    assert sorted({pidx[m][n] for m in range(4) for n in range(4)}) == list(
        range(n_packed(4)))
    assert all(pidx[m][n] == pidx[n][m] for m in range(4) for n in range(4))
    D = [[1.0, 2.0], [3.0, 4.0]]
    assert pack_density(D) == [1.0, 5.0, 4.0]
    assert unpack([1.0, 2.0, 3.0], 2) == [[1.0, 2.0], [2.0, 3.0]]
    assert mirror([[1.0, 9.0], [2.0, 3.0]]) == [[1.0, 2.0], [2.0, 3.0]]
    n_pp = n_packed(SYNTHETIC.n_ao)
    assert row_range(SYNTHETIC) == (0, n_pp, n_pp)
    assert row_range(SYNTHETIC, (5, 12)) == (5, 7, 12)
    for bad in ((3, 3), (-1, 4), (0, n_pp + 1), (4, 2)):
        with pytest.raises(ValueError, match="nonempty range"):
            row_range(SYNTHETIC, bad)
    # no cap on n_ao: only a launch's slab is held to int32
    big = Basis(tuple(Shell(0, (float(i), 0.0, 0.0), (1.0,), (1.0,))
                      for i in range(400)))
    assert n_packed(400) ** 2 > 2 ** 31
    with pytest.raises(ValueError, match="split the range"):
        row_range(big)
    assert row_range(big, (70_000, 80_200)) == (70_000, 10_200, 80_200)
    with pytest.raises(ValueError, match="split the range"):
        row_range(big, (50_000, 80_200))


def _brute(basis: Basis, rows) -> set:
    """The tasks (as shell quartets) with an element whose row max(pr, pc)
    is in `rows`, element by element."""
    sh, off = basis.shells, basis.offsets
    pidx = pair_index(basis.n_ao)
    r0, n_row, _ = row_range(basis, rows)
    out = set()
    for c in eri_classes(basis):
        for tb, tk in zip(c.task_bra, c.task_ket, strict=True):
            (i, j), (k, q) = c.bra.pairs[tb], c.ket.pairs[tk]
            pr = {pidx[off[i] + a][off[j] + b] for a in range(sh[i].n_cart)
                  for b in range(sh[j].n_cart)}
            pc = {pidx[off[k] + a][off[q] + b] for a in range(sh[k].n_cart)
                  for b in range(sh[q].n_cart)}
            if any(r0 <= max(x, y) < r0 + n_row for x in pr for y in pc):
                out.add((i, j, k, q))
    return out


def _tasks(classes) -> set:
    return {(*c.bra.pairs[tb], *c.ket.pairs[tk]) for c in classes
            for tb, tk in zip(c.task_bra, c.task_ket, strict=True)}


SPLITS = ((0, 9), (9, 40), (40, 41), (41, 120))  # SYNTHETIC: n_pp = 120


def test_a_range_stages_exactly_the_tasks_that_reach_it():
    assert n_packed(SYNTHETIC.n_ao) == SPLITS[-1][1]
    every = _tasks(eri_classes(SYNTHETIC))
    union = set()
    for rows in (*SPLITS, (17, 83), None):
        got = eri_classes(SYNTHETIC, rows)
        assert all(c.n_task for c in got)
        assert _tasks(got) == _brute(SYNTHETIC, rows), rows
        union |= _tasks(got)
    assert union == every
    assert _tasks(eri_classes(SYNTHETIC, (0, 1))) < every


# ---------------------------------------------------------------------------
# The kernel, interpreted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", SYNTHETIC_CLASSES,
                         ids=lambda c: "".join(map(str, c)))
def test_one_launch_over_the_class_agrees_with_the_host(cls):
    classes = [c for c in eri_classes(SYNTHETIC) if c.am == cls]
    eri = interpret(classes, SYNTHETIC.n_ao, init=zeroed(SYNTHETIC, {cls}))
    _check(eri, SYNTHETIC, {cls}, f"({''.join(map(str, cls))}), synthetic")


@pytest.mark.parametrize("name", MOLECULES)
def test_the_whole_matrix_and_j_by_gemv_against_pyscf(name):
    fx = _fixture(name)
    basis = ob.from_fixture(fx)
    classes = eri_classes(basis)
    assert max(sum(c.am) for c in classes) <= L_MAX  # s and p: all of it
    tri = interpret(classes, basis.n_ao, init=zeroed(basis))
    _check(tri, basis, None, name)
    eri = np.array(mirror(tri.tolist()))
    J = interpret_gemv(eri, fx.density)
    host = np.array(coulomb_from_packed(eri.tolist(), fx.density))
    assert np.array_equal(J, host)  # the GEMV is the host's left fold
    ref = fx.arrays[manifest.J_ARRAY]
    rel = float(np.max(np.abs(J - ref)) / np.max(np.abs(ref)))
    print(f"{name}: max |J_gemv - vj| / max |vj| = {rel:.2e}")
    assert rel < J_TOL
    assert np.array_equal(J, J.T)


def test_the_gemv_is_a_left_fold_by_column():
    rng = np.random.default_rng(7)
    n = 11
    M = rng.standard_normal((n, n))
    M = M + M.T
    x = rng.standard_normal(n)
    grid, block = kernel_gemv.launch_shape(n, 4)
    got = Interpreter(kernel_gemv.build_gemv_kernel(),
                      launch=Launch(grid, block, 1)).run(
        n_pp=n, eri=M, Dp=x, Jp=np.zeros(n))[kernel_gemv.OUT]
    want = []
    for i in range(n):
        acc = 0.0
        for k in range(n):
            acc = acc + float(M[k, i]) * float(x[k])
        want.append(acc)
    assert got.tolist() == want


# ---------------------------------------------------------------------------
# K by GEMV: the exchange-ordered matrix, and K over it
# ---------------------------------------------------------------------------


def _dense(eri: np.ndarray, n_ao: int) -> np.ndarray:
    """`(mn|ls)` as an `n_ao^4` tensor from `ERI_pp`."""
    pidx = np.array(pair_index(n_ao))
    return eri[pidx[:, :, None, None], pidx[None, None, :, :]]


def test_pair_of_inverts_the_packing():
    pidx = pair_index(5)
    pm, pn = pair_of(5)
    assert [pidx[m][n] for m, n in zip(pm, pn, strict=True)] == list(
        range(n_packed(5)))
    assert all(m >= n for m, n in zip(pm, pn, strict=True))


def test_k_by_the_packed_gemv_is_the_dense_exchange():
    eri = np.array(packed_eri(SP, pq=pq))
    rng = np.random.default_rng(11)
    D = rng.standard_normal((SP.n_ao, SP.n_ao))
    D = D + D.T
    X = np.array(exchange_packed(eri.tolist()))
    assert np.array_equal(X, X.T)
    K = np.array(exchange_from_packed(X.tolist(), D.tolist()))
    want = np.einsum("mlns,ls->mn", _dense(eri, SP.n_ao), D)
    err = float(np.max(np.abs(K - want)) / np.max(np.abs(want)))
    print(f"\nSP basis: max |K_gemv - K_dense| / max |K| = {err:.2e}")
    assert err < 1e-14
    assert np.array_equal(K, K.T)
    # and J's packed GEMV over the same tensor is the dense Coulomb sum
    J = np.array(coulomb_from_packed(eri.tolist(), D.tolist()))
    wj = np.einsum("mnls,ls->mn", _dense(eri, SP.n_ao), D)
    assert np.max(np.abs(J - wj)) < 1e-14 * np.max(np.abs(wj))


def test_the_permute_is_the_host_bitwise_and_exactly_symmetric():
    eri = np.array(packed_eri(SP, pq=pq))
    X = interpret_kperm(eri)
    assert np.array_equal(X, np.array(exchange_packed(eri.tolist())))
    assert np.array_equal(X, X.T)


@pytest.mark.parametrize("name", K_MOLECULES)
def test_k_by_gemv_against_pyscf(name):
    fx = _fixture(name)
    basis = ob.from_fixture(fx)
    classes = eri_classes(basis)
    assert max(sum(c.am) for c in classes) <= L_MAX
    tri = interpret(classes, basis.n_ao, init=zeroed(basis))
    _check(tri, basis, None, name)
    eri = np.array(mirror(tri.tolist()))
    X = interpret_kperm(eri)
    assert np.array_equal(X, np.array(exchange_packed(eri.tolist())))
    K = interpret_gemv(X, fx.density)
    host = np.array(exchange_from_packed(X.tolist(), fx.density))
    assert np.array_equal(K, host)
    ref = fx.arrays[manifest.K_ARRAY]
    rel = float(np.max(np.abs(K - ref)) / np.max(np.abs(ref)))
    print(f"{name}: max |K_gemv - vk| / max |vk| = {rel:.2e}")
    assert rel < J_TOL
    assert np.array_equal(K, K.T)


# ---------------------------------------------------------------------------
# What the kernel is built from, and its key
# ---------------------------------------------------------------------------


def test_the_recurrence_is_the_j_quartets_and_both_e_blocks_are_inlined():
    cls = (0, 1, 1, 1)
    dag, _ = kernel_eri.eri_plan(cls)
    assert kernel_eri.quartet_spec(cls) == Spec(Operator.COULOMB, 0, cls,
                                                Target.J)
    k = kernel_eri.build_eri_kernel(cls)
    decls = {s.name for s in walk(k.body) if isinstance(s, Decl)}
    nodes = {node_name(n) for n in dag.parents} | {
        node_name(n) for n in dag.targets}
    assert decls & nodes
    inl = [s for s in walk(k.body, into_inline=False) if isinstance(s, Inline)]
    assert [s.fragment for s in inl] == [ef.block_fragment(0, 1),
                                         ef.block_fragment(1, 1)]
    assert _accumulates(k)
    assert k.name == "eri_0111"


def test_the_key_and_its_refusals():
    spec = kernel_eri.eri_spec(0, 1, 1, 1)
    assert spec.key() == "coulomb/d0/(0,1|1,1)/b1/eri/literal"
    assert math.isclose(spec.total_am, 3)
    with pytest.raises(ValueError, match="unbatched by decision"):
        Spec(Operator.COULOMB, 0, (1, 1, 1, 1), Target.ERI, n_batches=3)
    with pytest.raises(ValueError):
        Spec(Operator.COULOMB, 0, (1, 1, 1, 1), Target.ERI,
             engine=Engine.HGP)
    with pytest.raises(ValueError, match="takes no levers"):
        kernel_eri.build_eri_kernel(Spec(Operator.COULOMB, 0, (1, 1, 1, 1),
                                         Target.ERI, ("recycle",)))
    with pytest.raises(ValueError, match="not a Target.ERI key"):
        kernel_eri.build_eri_kernel(Spec(Operator.COULOMB, 0, (1, 1, 1, 1),
                                         Target.J))
    with pytest.raises(ValueError):
        kernel_eri.launch_shape(0)
    with pytest.raises(ValueError):
        kernel_gemv.launch_shape(0)
    with pytest.raises(ValueError):
        kernel_kperm.launch_shape(0)
    with pytest.raises(ValueError, match="n_ao"):
        exchange_packed([[0.0] * 2] * 2)
    assert kernel_kperm.build_kperm_kernel().name == "eri_kperm"


# ---------------------------------------------------------------------------
# The low-stack form (f, and forced at any class)
# ---------------------------------------------------------------------------

U = 2.0 ** -53
BOYS_REL = 1e-13  # test_kernel_device.BOYS_REL, the card's Boys tolerance
D_ = (0.9, 1.3, -0.6)
# One shell of each l, s to f, the s and p contracted: every one of the 55
# classes through (ff|ff), one pair per pair class (so (ll) pairs are
# diagonal, and an (ll|ll) task pairs a shell pair with itself).
F_BASIS = Basis((
    Shell(3, A, (0.8,), (1.0,)),
    Shell(2, B, (0.9,), (1.0,)),
    Shell(1, C, (1.4, 0.35), (0.45, 0.66)),
    Shell(0, D_, (2.6, 0.5), (0.3, 0.8)),
))
F_CLASSES = sorted(c.am for c in eri_classes(F_BASIS))
# Two f shells: off-diagonal (ff) pairs, and (ff|ff) tasks that pair an
# off-diagonal shell pair with itself.
FF_BASIS = Basis((Shell(3, A, (0.8,), (1.0,)),
                  Shell(3, C, (1.1,), (1.0,))))


def _gamma(n: int) -> float:
    return n * U / (1.0 - n * U)


def gamma_n(c, tb: int, tk: int) -> int:
    """test_eri_full_device's `N` for one task: every term's roundings."""
    from felizjueves.mmd.hermite import hermite_order

    la, lb, lc, ld = c.am
    lp, lq = la + lb, lc + ld
    kb = c.bra.rec1[tb] - c.bra.rec0[tb]
    kk = c.ket.rec1[tk] - c.ket.rec0[tk]
    return ((4 * lp + 8) + (4 * lq + 8) + (3 * (lp + lq) + 12)
            + len(hermite_order(lp)) + len(hermite_order(lq)) + 3 + kb * kk)


def packed_bound(basis: Basis, keep=None, rows=None) -> np.ndarray:
    """Each element's `2 gamma_N + delta` (test_eri_full_device's analysis,
    which the low-stack form keeps: the same E entries, one [p+q]^(0) at
    order L, the two folds over n_p and n_q terms -- now nested over the
    row's reach and the axes -- the products by E and w, and the record
    fold), placed as the kernel places it, the slab of `rows`."""
    sh, off = basis.shells, basis.offsets
    n = basis.n_ao
    pidx = np.array(pair_index(n))
    tol = np.zeros((n_packed(n),) * 2)
    for c in eri_classes(basis):
        if keep is not None and c.am not in keep:
            continue
        for tb, tk in zip(c.task_bra, c.task_ket, strict=True):
            t = 2 * _gamma(gamma_n(c, tb, tk)) + BOYS_REL
            a_, b_ = c.bra.pairs[tb]
            c_, d_ = c.ket.pairs[tk]
            rows_ = pidx[off[a_]:off[a_] + sh[a_].n_cart,
                         off[b_]:off[b_] + sh[b_].n_cart].ravel()
            cols = pidx[off[c_]:off[c_] + sh[c_].n_cart,
                        off[d_]:off[d_] + sh[d_].n_cart].ravel()
            tol[np.ix_(rows_, cols)] = t
            tol[np.ix_(cols, rows_)] = t
    r0, n_row, n_col = row_range(basis, rows)
    return tol[r0:r0 + n_row, :n_col]


BASES = {"f": F_BASIS, "ff": FF_BASIS, "synthetic": SYNTHETIC, "sp": SP}


@cache
def packed_host(name: str, keep: frozenset | None = None, rows=None):
    """`(slab, scale, owned, tol)` of the host over a named basis, the slab
    of `rows` (every row when None)."""
    basis = BASES[name]
    want, scale = (np.array(x) for x in packed_eri_and_scale(
        basis, pq=pq, keep=keep, rows=rows))
    return (want, scale, np.array(owned(basis, keep, rows)),
            packed_bound(basis, keep, rows) * scale)


def check_bound(eri: np.ndarray, name: str, keep: frozenset | None,
                *, zero_elsewhere: bool = False, rows=None) -> float:
    """`eri`, the slab of `rows`, against the host within the analytic
    bound, every owned element written (NaN, or 0.0, elsewhere -- above
    the diagonal too); the worst ratio."""
    want, _, mine, tol = packed_host(name, keep, rows)
    assert eri.shape == want.shape, name
    assert np.all(np.isfinite(eri[mine])), name
    if zero_elsewhere:
        assert np.all(eri[~mine] == 0.0), name
    else:
        assert np.all(np.isnan(eri[~mine])), name
    err = np.abs(eri[mine] - want[mine])
    worst = float(np.max(err / np.maximum(tol[mine], 1e-300)))
    assert np.all(err <= tol[mine]), (name, worst)
    return worst


def _ids(c) -> str:
    return "".join(map(str, c))


def test_the_low_stack_rule_and_the_sp_text():
    assert kernel_eri.LOWSTACK_MIN_L == 2
    for c in F_CLASSES:
        assert kernel_eri.eri_lowstack(c) is (max(c) >= 2)
        assert kernel_eri.eri_lowstack(kernel_eri.eri_spec(*c)) is \
            kernel_eri.eri_lowstack(c)
        assert kernel_eri.task_threads(c, False) == 1
        assert kernel_eri.task_threads(c) == (
            kernel_eri.task_threads(c, True) if max(c) >= 2 else 1)
    # the default is the low-stack text from d, the one-thread-per-task
    # text through (pp|pp)
    for c in SYNTHETIC_CLASSES + [(2, 2, 2, 2)]:
        assert kernel_eri.build_eri_kernel(c) == kernel_eri.build_eri_kernel(
            c, lowstack=max(c) >= 2)
    with pytest.raises(ValueError, match="rows"):
        kernel_eri.launch_shape(4, 32, rows=0)
    with pytest.raises(ValueError, match="int32"):
        kernel_eri.launch_shape(2 ** 30, 32, rows=10)
    assert kernel_eri.launch_shape(5, 4, rows=3) == (4, (4, 1))


def _accumulates(k) -> bool:
    """Every write into `eri` is an `AtomicAdd`, and there is one
    (`kernel_eri`, THE ACCUMULATION)."""
    body = list(walk(k.body))
    adds = [s for s in body if isinstance(s, AtomicAdd)
            and s.dst.array == kernel_eri.OUT]
    stores = [s for s in body if isinstance(s, Assign)
              and isinstance(s.dst, Index) and s.dst.array == kernel_eri.OUT]
    return bool(adds) and not stores


def _local_doubles(k) -> int:
    return sum(math.prod(x.value for x in s.shape) for s in walk(k.body)
               if isinstance(s, Decl) and s.shape)


def test_the_ff_ff_low_stack_frame_is_its_arrays():
    """No accumulator block: the frame is R (455), G (84), the row's E
    (27), six per-axis tables (6 x 112) and the Boys F_m (13), the same at
    (ff|ff) for the packed and the dense kernels."""
    k = kernel_eri.build_eri_kernel((3, 3, 3, 3))
    assert _local_doubles(k) == 455 + 84 + 27 + 6 * 112 + 13
    for lay in ("j", "k"):
        assert _local_doubles(kernel_dense.build_dense_kernel(
            (3, 3, 3, 3), lay)) == _local_doubles(k)
    assert _accumulates(k)
    assert kernel_eri.task_threads((3, 3, 3, 3)) == 100
    assert kernel_dense.task_threads((3, 3, 3, 3)) == 10
    assert kernel_dense.task_threads((3, 2, 0, 0)) == 10
    assert kernel_dense.task_threads((2, 2, 2, 2)) == 6
    assert kernel_dense.task_threads((1, 1, 1, 1)) == 1


@pytest.mark.parametrize("cls", SYNTHETIC_CLASSES, ids=_ids)
def test_the_forced_low_stack_form_through_l4_agrees_with_the_host(cls):
    classes = [c for c in eri_classes(SYNTHETIC) if c.am == cls]
    eri = interpret(classes, SYNTHETIC.n_ao, init=zeroed(SYNTHETIC, {cls}),
                    lowstack=True)
    worst = check_bound(eri, "synthetic", frozenset({cls}))
    print(f"\n({_ids(cls)}) low-stack, synthetic: worst / bound "
          f"{worst:.2e}")


def _by_l(classes):
    return split_by_l(classes, sum, _ids)


@pytest.mark.parametrize("cls", _by_l(F_CLASSES))
def test_every_class_through_ff_ff_low_stack_agrees_with_the_host(cls):
    """Every class of the s-to-f basis in the low-stack form (the default
    for each with a d or f shell, forced below), one launch, against
    `eri.eri` within the analytic bound."""
    classes = [c for c in eri_classes(F_BASIS) if c.am == cls]
    eri = interpret(classes, F_BASIS.n_ao, init=zeroed(F_BASIS, {cls}),
                    lowstack=True)
    worst = check_bound(eri, "f", frozenset({cls}))
    print(f"\n({_ids(cls)}) low-stack, s-to-f: worst / bound {worst:.2e}")


@pytest.mark.slow
def test_ff_ff_over_two_f_shells_agrees_with_the_host():
    """Off-diagonal (ff) pairs, and tasks pairing one with itself: the
    larger packed index owns each element and its mirror."""
    (c,) = eri_classes(FF_BASIS)
    assert c.am == (3, 3, 3, 3) and c.n_task == 6
    eri = interpret([c], FF_BASIS.n_ao, init=zeroed(FF_BASIS, {c.am}))
    worst = check_bound(eri, "ff", frozenset({c.am}))
    print(f"\n(ff|ff), two f shells: worst / bound {worst:.2e}")


# ---------------------------------------------------------------------------
# Row ranges: a split into several, each a slab of its own, NaN-poisoned
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("lowstack", "spherical"),
                         ((False, False), (True, False), (None, True)),
                         ids=("one-thread", "low-stack", "spherical"))
def test_sub_pairs_add_up_to_the_whole_tasks(lowstack, spherical):
    """Every pair of SYNTHETIC's classes at L <= 4 cut into one-record
    SUB-PAIRS (`split_pairs`, FreeBreakfast#2538), each task named once per
    sub-pair of each side: the adds into the zeroed slab are within the
    host's bound, and they write the whole launch's elements and no other
    (`kernel_eri`, THE ACCUMULATION)."""
    keep = frozenset(SYNTHETIC_CLASSES)
    n = 14 if spherical else SYNTHETIC.n_ao
    classes = [c for c in eri_classes(SYNTHETIC, spherical=spherical)
               if c.am in keep]
    out = [interpret(classes, n, init=zeroed(SYNTHETIC, keep, None,
                                             spherical),
                     lowstack=lowstack, spherical=spherical, split=split)
           for split in (None, 1)]
    whole, split = out
    check = check_spherical if spherical else check_bound
    worst = check(split, "synthetic", keep)
    assert np.array_equal(np.isnan(whole), np.isnan(split))
    print(f"\nsub-pairs, synthetic: worst / bound {worst:.2e}")


def test_sub_pairs_build_g_and_x():
    """SP's G and X over a range cutting shell pairs, every pair cut into
    one-record sub-pairs: the scatter passes' adds are the host's."""
    for slab in ("X", "G"):
        got = interpret_scatter(BASES["sp"],
                                X_PASSES if slab == "X" else G_PASSES,
                                init=lower(BASES["sp"], (13, 45)),
                                rows=(13, 45), split=1)
        worst = check_scatter(got, "sp", (13, 45), slab)
        print(f"\n{slab} sub-pairs, sp: worst / bound {worst:.2e}")


@pytest.mark.parametrize("lowstack", (False, True),
                         ids=("one-thread", "low-stack"))
def test_a_split_into_row_ranges_is_the_whole_triangle(lowstack):
    """SYNTHETIC's classes at L <= 4, split into four ranges (one a single
    row, the boundaries inside shell pairs) and one off-centre range, each
    launched alone into its own NaN slab: every owned element within the
    bound, everything else -- above the diagonal included -- still NaN, and
    the slabs stacked are the one launch's triangle within the bound."""
    keep = frozenset(SYNTHETIC_CLASSES)
    slabs = []
    for rows in (*SPLITS, (17, 83)):
        classes = [c for c in eri_classes(SYNTHETIC, rows) if c.am in keep]
        eri = interpret(classes, SYNTHETIC.n_ao,
                        init=zeroed(SYNTHETIC, keep, rows),
                        lowstack=lowstack,
                        span=row_range(SYNTHETIC, rows))
        worst = check_bound(eri, "synthetic", keep, rows=rows)
        print(f"\nrows {rows}: worst / bound {worst:.2e}")
        if rows in SPLITS:
            slabs.append(eri)
    n_pp = SPLITS[-1][1]
    whole = np.full((n_pp, n_pp), np.nan)
    for (r0, r1), slab in zip(SPLITS, slabs, strict=True):
        whole[r0:r1, :r1] = slab
    check_bound(whole, "synthetic", keep)


@pytest.mark.slow
def test_a_task_straddling_ranges_stores_only_its_range():
    """(ff|ff) over two f shells -- off-diagonal pairs, and tasks pairing
    one with itself -- with ranges cutting through its blocks: the
    interpreter's bounds check is the witness that no row outside a slab
    is stored, NaN that nothing above the diagonal is."""
    n_pp = n_packed(FF_BASIS.n_ao)
    for rows in ((0, 100), (100, 101), (101, 160), (160, n_pp)):
        classes = eri_classes(FF_BASIS, rows)
        assert [c.am for c in classes] == [(3, 3, 3, 3)]
        eri = interpret(classes, FF_BASIS.n_ao,
                        init=zeroed(FF_BASIS, None, rows),
                        span=row_range(FF_BASIS, rows))
        worst = check_bound(eri, "ff", None, rows=rows)
        print(f"\nrows {rows}, {classes[0].n_task} tasks: worst / bound "
              f"{worst:.2e}")


# ---------------------------------------------------------------------------
# The spherical output (`seri_`, FreeBreakfast#2320): every index in real
# solid harmonics, the packing counting spherical functions
# ---------------------------------------------------------------------------
#
# THE HOST: `packed_eri_and_scale(..., harmonics=aux_harmonics)` against the
# Cartesian reference unpacked to `(mn|ls)` and contracted by the same
# harmonics on all four indices with numpy. Both sides transform the same
# `eri.eri` numbers, each index a product and a fold of at most `n_cart`
# nonzero terms (zeros add exactly), so per element
#
#     |host_sph - T(host_cart)| <= 2 gamma_{4 (1 + n_cart(l_max))} S,
#
# `S` the spherical scale (the Cartesian scale contracted by `|c|`).
#
# THE KERNEL: per element, test_eri_full_device's Cartesian analysis with
# `X` more roundings (`spherical_extra`) -- the kernel's bra row (one
# coefficient product, its product with `E`, a fold over at most `n_a n_b`
# Cartesian rows) and ket (a product and a fold of at most `n_c`, then `n_d`
# terms) and a host transform of `4 + n_a + n_b + n_c + n_d` -- and the Boys
# tolerance once per side:
#
#     |ERI_sph - T(ERI_cart)| <= (2 gamma_{N + X} + 2 delta) S.
#
# Held between the interpreted (or card) spherical kernel and the spherical
# host reference here, and in test_eri_full_device between the card's
# spherical kernel and the card's CARTESIAN kernel transformed on the host.


def _harmonics():
    from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
    return aux_harmonics


def spherical_extra(am) -> int:
    """`X`: the roundings the spherical kernel and a host transform add to
    a term (block comment above)."""
    na, nb, nc, nd = (len(ef.cartesians(x)) for x in am)
    return (2 + na * nb) + (2 + nc + nd) + (4 + na + nb + nc + nd)


def spherical_bound(basis: Basis, keep=None, rows=None) -> np.ndarray:
    """Each element's `2 gamma_{N + X} + 2 delta`, placed in the spherical
    slab of `rows` as the kernel places it."""
    from felizjueves.eri.full_eri.packed import n_functions

    sh = basis.shells
    off, n = n_functions(basis, True)
    pidx = np.array(pair_index(n))
    tol = np.zeros((n_packed(n),) * 2)
    for c in eri_classes(basis, spherical=True):
        if keep is not None and c.am not in keep:
            continue
        for tb, tk in zip(c.task_bra, c.task_ket, strict=True):
            t = (2 * _gamma(gamma_n(c, tb, tk) + spherical_extra(c.am))
                 + 2 * BOYS_REL)
            a_, b_ = c.bra.pairs[tb]
            c_, d_ = c.ket.pairs[tk]
            w = [2 * sh[s].l + 1 for s in (a_, b_, c_, d_)]
            rows_ = pidx[off[a_]:off[a_] + w[0],
                         off[b_]:off[b_] + w[1]].ravel()
            cols = pidx[off[c_]:off[c_] + w[2],
                        off[d_]:off[d_] + w[3]].ravel()
            tol[np.ix_(rows_, cols)] = t
            tol[np.ix_(cols, rows_)] = t
    r0, n_row, n_col = row_range(basis, rows, True)
    return tol[r0:r0 + n_row, :n_col]


@cache
def spherical_host(name: str, keep: frozenset | None = None, rows=None):
    """`(slab, scale, owned, tol)` of the spherical host over a named
    basis, the slab of `rows` (every row when None)."""
    basis = BASES[name]
    want, scale = (np.array(x) for x in packed_eri_and_scale(
        basis, pq=pq, keep=keep, rows=rows, harmonics=_harmonics()))
    return (want, scale, np.array(owned(basis, keep, rows, spherical=True)),
            spherical_bound(basis, keep, rows) * scale)


def check_spherical(eri: np.ndarray, name: str, keep: frozenset | None,
                    *, rows=None, nan_elsewhere: bool = True) -> float:
    """`eri`, the spherical slab of `rows`, against the spherical host
    within the bound, every owned element written and every other one NaN
    (above the diagonal too); the worst ratio."""
    want, _, mine, tol = spherical_host(name, keep, rows)
    assert eri.shape == want.shape, name
    assert np.all(np.isfinite(eri[mine])), name
    if nan_elsewhere:
        assert np.all(np.isnan(eri[~mine])), name
    err = np.abs(eri[mine] - want[mine])
    worst = float(np.max(err / np.maximum(tol[mine], 1e-300)))
    assert np.all(err <= tol[mine]), (name, worst)
    return worst


def spherical_matrix(basis: Basis) -> np.ndarray:
    """`C[sph, cart]`, block diagonal: each shell's `aux_harmonics(l)`."""
    from felizjueves.eri.full_eri.packed import n_functions

    off_s, n_s = n_functions(basis, True)
    C = np.zeros((n_s, basis.n_ao))
    for s, os_, oc in zip(basis.shells, off_s, basis.offsets, strict=True):
        C[os_:os_ + 2 * s.l + 1, oc:oc + s.n_cart] = np.array(
            _harmonics()(s.l))
    return C


def transform_packed(tri: np.ndarray, basis: Basis) -> np.ndarray:
    """The Cartesian packed triangle (every row) contracted on all four
    indices by `spherical_matrix`, as the spherical packed triangle (the
    upper half 0)."""
    n = basis.n_ao
    full = np.array(mirror(tri.tolist()))
    pidx = np.array(pair_index(n))
    T = full[pidx[:, :, None, None], pidx[None, None, :, :]]
    C = spherical_matrix(basis)
    for _ in range(4):  # contract the leading index, it moves to the back
        T = np.tensordot(T, C, axes=([0], [1]))
    n_s = C.shape[0]
    ps = np.array(pair_index(n_s))
    out = np.zeros((n_packed(n_s),) * 2)
    for m in range(n_s):
        for k in range(m + 1):
            out[ps[m, k], :] = T[m, k][np.tril_indices(n_s)[0],
                                       np.tril_indices(n_s)[1]]
    return np.tril(out)


def test_the_spherical_packing_and_staging():
    from felizjueves.eri.full_eri.packed import n_functions

    assert n_functions(SYNTHETIC, True) == ((0, 3, 4, 5, 8, 13), 14)
    assert n_functions(SYNTHETIC) == (SYNTHETIC.offsets, SYNTHETIC.n_ao)
    assert row_range(SYNTHETIC, None, True) == (0, 105, 105)
    # the same tasks and records, only the offsets differ
    cart, sph = eri_classes(SYNTHETIC), eri_classes(SYNTHETIC, spherical=True)
    assert [c.am for c in cart] == [c.am for c in sph]
    for c, s in zip(cart, sph, strict=True):
        assert (c.task_bra, c.task_ket) == (s.task_bra, s.task_ket)
        assert c.bra.zeta_ab == s.bra.zeta_ab and c.ket.s_ab == s.ket.s_ab
    # through p, spherical is Cartesian
    assert eri_classes(SP) == eri_classes(SP, spherical=True)


def test_the_spherical_host_is_eri_eri_transformed():
    """The packed reference in spherical pairs against `eri.eri`'s
    Cartesian tensor contracted by numpy, through f (block comment
    above): within `2 gamma_{4 (1 + n_cart(3))} S`."""
    for name, basis in (("synthetic", SYNTHETIC), ("f", F_BASIS)):
        cart = np.array(packed_eri_and_scale(basis, pq=pq)[0])
        want = transform_packed(cart, basis)
        got, scale, mine, _ = spherical_host(name)
        assert np.all(mine == np.tril(np.ones_like(mine, dtype=bool)))
        tol = 2 * _gamma(4 * (1 + 10)) * scale
        err = np.abs(got - want)
        worst = float(np.max(err[mine] / np.maximum(tol[mine], 1e-300)))
        print(f"\n{name}: max |host_sph - T(host_cart)| = {err.max():.2e}, "
              f"worst / bound {worst:.2e}")
        assert np.all(err <= tol), name


def test_the_spherical_text():
    """s and p are the identity: through (pp|pp) the `seri_` kernel is the
    Cartesian one renamed, in either form; from d it exists in the
    low-stack form only, with `(2 la + 1)(2 lb + 1)` threads a task, its
    CSR tables in global memory and no atomics."""
    for c in SYNTHETIC_CLASSES:
        if max(c) >= 2:
            continue
        for ls in (False, True):
            k = kernel_eri.build_eri_kernel(c, lowstack=ls, spherical=True)
            assert k.name == kernel_eri.spherical_name(c) == \
                "seri_" + _ids(c)
            assert k == kernel_eri.build_eri_kernel(c, lowstack=ls,
                                                    name=k.name)
    with pytest.raises(ValueError, match="low-stack"):
        kernel_eri.build_eri_kernel((0, 0, 0, 2), lowstack=False,
                                    spherical=True)
    k = kernel_eri.build_eri_kernel((3, 3, 3, 3), spherical=True)
    assert k.consts and all(t.global_memory for t in k.consts)
    assert all(t.name.startswith("seri_3333_hc3_") for t in k.consts)
    assert _accumulates(k)
    assert kernel_eri.task_threads((3, 3, 3, 3), spherical=True) == 49
    assert kernel_eri.task_threads((1, 2, 0, 3), spherical=True) == 15
    assert kernel_eri.task_threads((1, 1, 0, 0), spherical=True) == 1
    # (ff|ff)'s frame: Er over every |p| <= 6 (84), Vk (100), Tl (10)
    assert _local_doubles(k) == 455 + 84 + 84 + 6 * 112 + 13 + 100 + 10


@pytest.mark.parametrize("cls", SYNTHETIC_CLASSES, ids=_ids)
def test_the_spherical_kernel_through_l4_agrees_with_the_host(cls):
    classes = [c for c in eri_classes(SYNTHETIC, spherical=True)
               if c.am == cls]
    eri = interpret(classes, 14, init=zeroed(SYNTHETIC, {cls}, None, True),
                    lowstack=max(cls) >= 2 or None, spherical=True)
    worst = check_spherical(eri, "synthetic", frozenset({cls}))
    print(f"\n({_ids(cls)}) spherical, synthetic: worst / bound "
          f"{worst:.2e}")


@pytest.mark.parametrize("cls", _by_l(F_CLASSES))
def test_every_spherical_class_through_ff_ff_agrees_with_the_host(cls):
    """Every class of the s-to-f basis, spherical, one launch, against the
    spherical host within the bound."""
    classes = [c for c in eri_classes(F_BASIS, spherical=True)
               if c.am == cls]
    eri = interpret(classes, 16, init=zeroed(F_BASIS, {cls}, None, True),
                    spherical=True)
    worst = check_spherical(eri, "f", frozenset({cls}))
    print(f"\n({_ids(cls)}) spherical, s-to-f: worst / bound {worst:.2e}")


def test_a_spherical_split_into_row_ranges_is_the_whole_triangle():
    """SYNTHETIC's classes at L <= 4, spherical (n_pp = 105), split into
    ranges whose boundaries cut shell pairs, each into its own NaN slab."""
    keep = frozenset(SYNTHETIC_CLASSES)
    splits = ((0, 6), (6, 50), (50, 51), (51, 105))
    whole = np.full((105, 105), np.nan)
    for rows in splits:
        span = row_range(SYNTHETIC, rows, True)
        classes = [c for c in eri_classes(SYNTHETIC, rows, spherical=True)
                   if c.am in keep]
        eri = interpret(classes, 14, init=zeroed(SYNTHETIC, keep, rows, True),
                        span=span, spherical=True)
        worst = check_spherical(eri, "synthetic", keep, rows=rows)
        print(f"\nspherical rows {rows}: worst / bound {worst:.2e}")
        whole[rows[0]:rows[1], :rows[1]] = eri
    check_spherical(whole, "synthetic", keep)


@pytest.mark.slow
def test_spherical_ff_ff_over_two_f_shells_agrees_with_the_host():
    """Off-diagonal (ff) pairs, and tasks pairing one with itself."""
    (c,) = eri_classes(FF_BASIS, spherical=True)
    eri = interpret([c], 14, init=zeroed(FF_BASIS, {c.am}, None, True),
                    spherical=True)
    worst = check_spherical(eri, "ff", frozenset({c.am}))
    print(f"\n(ff|ff) spherical, two f shells: worst / bound {worst:.2e}")



# ---------------------------------------------------------------------------
# The scatter passes (FreeBreakfast#2322)
# ---------------------------------------------------------------------------
#
# THE STAGING AND THE OWNERSHIP RULE, exactly: every element of a pass's
# slab is given the LABEL of the integral it receives -- its four
# functions up to the eight-fold symmetry -- by `packed.place_scatter`
# (the host's twin of the kernel's scatter, the same `scatter_target`
# rule), and every element of the lower triangle in the range must be
# written exactly once with the label of its pass's term, nothing above
# the diagonal at all.
#
# THE NUMBERS: X built by its passes against `exchange_packed` of the
# spherical host's whole triangle A, and G against `A - X / 2`, element by
# element within THE PASS COUNT TIMES the largest device bound
# (`spherical_bound`, its scale) of the A elements the element's terms
# read: X = 0.5 t1 + 0.5 t2 errs by at most 0.5 e1 + 0.5 e2 plus the
# roundings of the scale, the add and the halving, each a relative u, and
# G = A - 0.25 t1 - 0.25 t2 by e0 + 0.25 (e1 + e2) and as many; 2 and 3
# times the largest bound hold both with room.


def _label(f) -> tuple:
    a, b, c, d = f
    return tuple(sorted((tuple(sorted((a, b))), tuple(sorted((c, d))))))


def _want_label(term: str, r: int, c: int, pm, pn) -> tuple:
    m, n, l_, s = pm[r], pn[r], pm[c], pn[c]
    return {COULOMB: _label((m, n, l_, s)), EXCHANGE_L: _label((m, l_, n, s)),
            EXCHANGE_S: _label((m, s, n, l_))}[term]


SCATTER_BASES = {"synthetic": SYNTHETIC, "f": F_BASIS, "ff": FF_BASIS}


@pytest.mark.parametrize("spherical", (False, True),
                         ids=("cartesian", "spherical"))
@pytest.mark.parametrize("name", tuple(SCATTER_BASES))
def test_each_pass_writes_every_element_once_with_its_term(name, spherical):
    from felizjueves.eri.full_eri.packed import n_functions

    basis = SCATTER_BASES[name]
    n = n_functions(basis, spherical)[1]
    n_pp = n_packed(n)
    pm, pn = pair_of(n)
    for rows in (None, (3, 20), (n_pp - 7, n_pp)):
        r0, n_row, n_col = row_range(basis, rows, spherical)
        for term in TERMS:
            got, count = place_scatter(basis, term, _label, rows, spherical)
            for r in range(r0, r0 + n_row):
                for c in range(n_col):
                    k = count[r - r0][c]
                    assert k == (c <= r), (term, rows, r, c, k)
                    if c <= r:
                        assert got[r - r0][c] == _want_label(
                            term, r, c, pm, pn), (term, r, c)


def _rejected(basis: Basis, term: str, rule: str
              ) -> tuple[int, int, int]:
    """Over every task of a pass: how many elements `rule` alone turns
    away, how many of their targets another element of the same task
    keeps, and how many of those with the same label (the same
    integral)."""
    from felizjueves.eri.full_eri.packed import n_functions

    off, n = n_functions(basis, True)
    pidx = pair_index(n)
    sh = basis.shells
    seen = twins = same = 0
    for c in scatter_classes(basis, term, None, True):
        for tb, tk, role in zip(c.task_bra, c.task_ket, c.task_role,
                                strict=True):
            q = (*c.bra.pairs[tb], *c.ket.pairs[tk])
            elems = list(itertools.product(*(
                range(off[x], off[x] + 2 * sh[x].l + 1) for x in q)))
            kept = {scatter_target(f, role, pidx): _label(f) for f in elems
                    if scatter_target(f, role, pidx) is not None}
            for f in elems:
                m, n_, l_, s = (f[role[k]] for k in range(4))
                pr, pc = pidx[m][n_], pidx[l_][s]
                if rule == "pair" and n_ > m and s <= l_ and not (
                        role[4] and pc > pr):
                    pass
                elif rule == "block" and role[4] and pc > pr and \
                        n_ <= m and s <= l_:
                    pass
                else:
                    continue
                seen += 1
                at = (max(pr, pc), min(pr, pc))
                twins += at in kept
                same += kept.get(at) == _label(f)
    return seen, twins, same


@pytest.mark.parametrize("term", TERMS)
def test_the_skip_rule_of_a_shell_pair_with_itself(term):
    """A target shell pair `(M, M)`: an element with `n > m` is turned
    away, and another element of the same task writes its place. For the
    Coulomb term the two are one integral (a second store); for an
    exchange term the turned-away one is the OTHER term there (`(ml|ns)`
    at the oriented `((n m), (l s))` is its `(ms|nl)`), so writing it
    would be wrong, not only twice. F_BASIS (one shell of each l) and
    FF_BASIS."""
    for basis in (F_BASIS, FF_BASIS):
        seen, twins, same = _rejected(basis, term, "pair")
        assert seen > 0 and twins == seen, (term, seen, twins)
        if term == COULOMB:
            assert same == seen, (term, seen, same)
        else:
            assert same < seen, (term, seen, same)


@pytest.mark.parametrize("term", TERMS)
def test_the_skip_rule_of_a_row_block_equal_to_its_column_block(term):
    """A task whose target row block is its column block (`diag`): an
    element above the diagonal is turned away, and its transpose (the
    same task, the same integral) writes it."""
    for basis in (F_BASIS, FF_BASIS):
        seen, twins, same = _rejected(basis, term, "block")
        assert seen > 0 and twins == same == seen, (term, seen, twins, same)


def test_the_two_exchange_terms_coinciding():
    """`l == s` or `m == n`: `(ml|ns)` and `(ms|nl)` are one integral. In
    the two-pass form NO skip: each exchange pass writes it once, so X
    gets `0.5 + 0.5` of it, which is `X`'s definition there (the
    single-integral `X_pp[(ll), (mn)] = (ml|nl)`); and where the two
    passes stage the same shell quartet (`L == S` or `M == N`) each still
    owns its own elements."""
    from felizjueves.eri.full_eri.packed import n_functions

    for basis in (F_BASIS, FF_BASIS, SYNTHETIC):
        n = n_functions(basis, True)[1]
        pm, pn = pair_of(n)
        lab, cnt = {}, {}
        for term in (EXCHANGE_L, EXCHANGE_S):
            lab[term], cnt[term] = place_scatter(basis, term, _label, None,
                                                 True)
        same = 0
        for r in range(n_packed(n)):
            for c in range(r + 1):
                if pm[c] == pn[c] or pm[r] == pn[r]:
                    same += 1
                    assert lab[EXCHANGE_L][r][c] == lab[EXCHANGE_S][r][c]
                    assert cnt[EXCHANGE_L][r][c] == cnt[EXCHANGE_S][r][c] \
                        == 1
        assert same > 0
    # and the shell quartets coincide: one task of each pass per target
    # block, the same quartet when L == S
    one = {(c.am, tb, tk) for t in (EXCHANGE_L,)
           for c in scatter_classes(FF_BASIS, t, None, True)
           for tb, tk in zip(c.task_bra, c.task_ket, strict=True)}
    two = {(c.am, tb, tk) for t in (EXCHANGE_S,)
           for c in scatter_classes(FF_BASIS, t, None, True)
           for tb, tk in zip(c.task_bra, c.task_ket, strict=True)}
    assert one & two


def test_the_scatter_staging_refuses_an_unknown_term():
    with pytest.raises(ValueError, match="term"):
        scatter_classes(F_BASIS, "mn|sl")


def test_exchange_packed_reads_the_triangle_and_gives_a_row_batch():
    """`exchange_packed` of the whole triangle is that of its mirror; its
    row batch is the batch's slab of the whole `X`, 0.0 above the
    diagonal."""
    tri = np.array(packed_eri_and_scale(SP, pq=pq)[0])
    full = np.array(exchange_packed(mirror(tri.tolist())))
    assert np.array_equal(np.array(exchange_packed(tri.tolist())), full)
    n_pp = tri.shape[0]
    for r0, r1 in ((0, 5), (5, 17), (17, n_pp)):
        slab = np.array(exchange_packed(tri.tolist(), (r0, r1)))
        want = np.tril(full[r0:r1, :r1], r0)
        assert np.array_equal(slab, want), (r0, r1)
    with pytest.raises(ValueError):
        exchange_packed(tri.tolist(), (3, 3))


def test_the_scatter_text():
    """`sxeri_`: the low-stack form at every class, one thread per
    spherical bra row (no diagonal skip: the whole block), `scale` among
    its scalars, `task_role` per task, every write an `AtomicAdd`; through p
    the spherical text is the Cartesian one renamed."""
    k = kernel_eri.build_scatter_kernel((3, 3, 3, 3))
    assert k.name == kernel_eri.scatter_name((3, 3, 3, 3)) == "sxeri_3333"
    names = [p.name for p in k.params]
    assert names[:len(kernel_eri.SCATTER_SCALARS) + 1] == [
        *kernel_eri.SCATTER_SCALARS, "scale"]
    assert names[-3:] == [kernel_eri.ROLE, "pidx", kernel_eri.OUT]
    assert _accumulates(k)
    assert all(t.name.startswith("sxeri_3333_hc3_") for t in k.consts)
    c = (0, 1, 0, 1)
    assert kernel_eri.build_scatter_kernel(c) == \
        kernel_eri.build_scatter_kernel(c, spherical=False,
                                        name="sxeri_0101")
    # the existing kernels do not move
    assert "scale" not in [p.name for p in kernel_eri.build_eri_kernel(
        (3, 3, 3, 3), spherical=True).params]


def scatter_bound(tol_a: np.ndarray, rows, n: int, n_pass: int,
                  terms: tuple[str, ...]) -> np.ndarray:
    """THE PASS COUNT TIMES the largest bound of the A elements the
    element's `terms` read (block comment above), the slab of `rows`;
    `tol_a` the whole triangle's per-element bound."""
    pm, pn = (np.array(x) for x in pair_of(n))
    P = np.array(pair_index(n))
    n_pp = n_packed(n)
    r0, r1 = (0, n_pp) if rows is None else rows
    r = np.arange(r0, r1)[:, None]
    c = np.arange(r1)[None, :]
    m, n_, l_, s = pm[r], pn[r], pm[c], pn[c]

    def at(p, q):
        return tol_a[np.maximum(p, q), np.minimum(p, q)]
    pick = {COULOMB: (P[m, n_], P[l_, s]), EXCHANGE_L: (P[m, l_], P[n_, s]),
            EXCHANGE_S: (P[m, s], P[n_, l_])}
    worst = np.max([at(*pick[t]) for t in terms], axis=0)
    return n_pass * np.tril(worst, r0)


def scatter_want(a: np.ndarray, rows, slab: str) -> np.ndarray:
    """The reference slab of `rows`: `X = exchange_packed(A)`'s batch, or
    `G = A - X / 2`'s, `a` the whole triangle."""
    n_pp = a.shape[0]
    r0, r1 = (0, n_pp) if rows is None else rows
    x = np.array(exchange_packed(a.tolist(), (r0, r1)))
    return x if slab == "X" else np.tril(a[r0:r1, :r1], r0) - 0.5 * x


def check_scatter(got: np.ndarray, name: str, rows, slab: str) -> float:
    """`got`, slab `slab` ("G" or "X") of `rows` built by its passes,
    against `scatter_want` within `scatter_bound`, every element of the
    lower triangle written and every other one NaN; the worst ratio."""
    a, _, _, tol_a = spherical_host(name)
    n = int(math.isqrt(8 * a.shape[0] + 1) - 1) // 2
    passes, terms = ((X_PASSES, (EXCHANGE_L, EXCHANGE_S)) if slab == "X"
                     else (G_PASSES, TERMS))
    want = scatter_want(a, rows, slab)
    tol = scatter_bound(tol_a, rows, n, len(passes), terms)
    r0 = 0 if rows is None else rows[0]
    low = np.tril(np.ones(want.shape, dtype=bool), r0)
    assert got.shape == want.shape, (name, rows)
    assert np.all(np.isnan(got[~low])), (name, rows, slab)
    assert np.all(np.isfinite(got[low])), (name, rows, slab)
    err = np.abs(got[low] - want[low])
    worst = float(np.max(err / np.maximum(tol[low], 1e-300)))
    assert np.all(err <= tol[low]), (name, rows, slab, worst)
    return worst


def _scatter_case(name: str, rows, slab: str) -> float:
    basis = BASES[name]
    got = interpret_scatter(basis, X_PASSES if slab == "X" else G_PASSES,
                            init=lower(basis, rows), rows=rows)
    return check_scatter(got, name, rows, slab)


@pytest.mark.parametrize(("slab", "rows"), (("X", (0, 13)), ("X", (13, 45)),
                                            ("G", (13, 45))))
def test_the_passes_build_x_and_g_over_row_ranges(slab, rows):
    """s and p shells (SP, n_pp = 45), ranges cutting shell pairs: X and G
    by their passes against the host's exchange_packed of A, interpreted
    (block comment above); the slow test below and the card's Part 7 take
    every range of a basis with d and f."""
    worst = _scatter_case("sp", rows, slab)
    print(f"\n{slab} rows {rows}, sp: worst / bound {worst:.2e}")


@pytest.mark.parametrize("rows", ((0, 13), (13, 45)))
def test_skipping_the_idle_rows_changes_no_element(rows):
    """`skip_idle` (#773, off): the threads it returns are the Coulomb
    pass's rows `n > m` of a diagonal bra pair, which write nothing, so G
    is BIT-IDENTICAL with and without it (SP's (pp) bra pairs are
    diagonal), and the G check above holds."""
    basis = BASES["sp"]
    off, on = (interpret_scatter(basis, G_PASSES, init=lower(basis, rows),
                                 rows=rows, skip_idle=skip)
               for skip in (False, True))
    assert np.array_equal(off, on, equal_nan=True), rows
    check_scatter(on, "sp", rows, "G")
    assert "AN IDLE ROW" in str(kernel_eri.build_scatter_kernel(
        (1, 1, 1, 1), skip_idle=True))
    assert "AN IDLE ROW" not in str(kernel_eri.build_scatter_kernel(
        (1, 1, 1, 1)))


@pytest.mark.slow
@pytest.mark.parametrize("slab", ("X", "G"))
def test_the_passes_through_d_over_row_ranges(slab):
    """SYNTHETIC (a d shell, swapped and diagonal pairs; n_pp = 105) in
    three ranges cutting shell pairs."""
    for rows in ((0, 21), (21, 64), (64, 105)):
        worst = _scatter_case("synthetic", rows, slab)
        print(f"\n{slab} rows {rows}, synthetic: worst / bound {worst:.2e}")


# ---------------------------------------------------------------------------
# g: the ladder's top, (gg|gg) at L = 16 (FreeBreakfast#2321)
# ---------------------------------------------------------------------------
#
# The bounds are the ones above, unchanged: `gamma_n` and `spherical_extra`
# are written in L, n_p, n_q and the Cartesian counts, so they read at L = 16
# as at L = 12. The card's Boys tolerance (BOYS_REL) is held to the `[p|q]`
# ladder's top, L = 16, by the Schwarz kernels' (gg|gg).

# Two g shells (an off-diagonal (gg) pair, and (gg|gg) tasks that pair a
# shell pair with itself) and a contracted p: six classes, (gg|gg) and the
# mixed (pp|pg), (pp|gg), (pg|pg), (pg|gg) among them.
G_BASIS = Basis((Shell(4, A, (0.7,), (1.0,)),
                 Shell(1, B, (1.4, 0.35), (0.45, 0.66)),
                 Shell(4, C, (1.1,), (1.0,))))
BASES["g"] = G_BASIS


def test_the_g_classes_and_the_gg_gg_frame():
    """The g basis reaches (gg|gg); its frame is R (969), G (165), the
    row's E (48), six per-axis tables (6 x 225) and the Boys F_m (17), and
    the spherical one widens Er to n_t(8) (165) and adds Vk (225) and Tl
    (15), as at (ff|ff)."""
    assert [c.am for c in eri_classes(G_BASIS)] == [
        (1, 1, 1, 1), (1, 1, 1, 4), (1, 1, 4, 4), (1, 4, 1, 4), (1, 4, 4, 4),
        (4, 4, 4, 4)]
    k = kernel_eri.build_eri_kernel((4, 4, 4, 4))
    assert _local_doubles(k) == 969 + 165 + 48 + 6 * 225 + 17
    assert kernel_eri.task_threads((4, 4, 4, 4)) == 225
    s = kernel_eri.build_eri_kernel((4, 4, 4, 4), spherical=True)
    assert _local_doubles(s) == (969 + 165 + 165 + 6 * 225 + 17 + 225
                                 + 15)
    assert kernel_eri.task_threads((4, 4, 4, 4), spherical=True) == 81
    assert all(t.global_memory for t in s.consts)
    for x in (k, s):
        assert _accumulates(x)


@pytest.mark.parametrize("spherical", (False, True),
                         ids=("cartesian", "spherical"))
def test_a_mixed_g_class_agrees_with_the_host(spherical):
    """(pp|pg) over the g basis, one launch into a NaN slab, against the
    host (`eri.eri`, transformed when spherical) within the bound; (gg|gg)
    itself is the card's (test_eri_full_device, Part 7)."""
    cls = (1, 1, 1, 4)
    classes = [c for c in eri_classes(G_BASIS, spherical=spherical)
               if c.am == cls]
    n = 21 if spherical else 33
    eri = interpret(classes, n, init=zeroed(G_BASIS, {cls}, None, spherical),
                    spherical=spherical)
    check = check_spherical if spherical else check_bound
    worst = check(eri, "g", frozenset({cls}))
    print(f"\n(pp|pg) {'spherical' if spherical else 'Cartesian'}, g basis: "
          f"worst / bound {worst:.2e}")
