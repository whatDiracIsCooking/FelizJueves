"""The octopole, `Target.OCTOPOLE`, on all three engines, interpreted.

The raw third moments `<a| q (r - C)_d (r - C)_e (r - C)_f |b>`, the ten
components xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
(`cartesians(3)` order), into `MU[10, n_ao, n_ao]`:

- MMD, `kernel_mu.build_oct_kernel` (`oct_{la}{lb}`): the dipole's kernel at
  `e = 3`. Per class, one launch over every record of the class is
  `np.array_equal` with `multipole_block(..., e=3)` placed by `kernel_jab`'s
  rule (kernel_mu's docstring, "WHY `==`"), at both origins and three
  charges; the whole matrix against `multipole_matrix(e=3)` off the diagonal
  shell pairs bitwise, on them within `DIAG_BOUND` eps (test_kernel_mu.py's
  bound and reason).
- HGP, `kernel_hgp` (`hoct_`), and Rys, `kernel_rys` (`roct_`, a drop-in
  for `hoct_`: the parameter blocks equal): against the MMD host on a
  synthetic off-axis basis through d (fast) and f (`slow`), and each other.
- LIBCINT: `int1e_rrr_cart` on `hf_ccpvtz_dipole` (HF/cc-pVTZ with its f
  shells) at the parent's origin (`manifest.octopole_integrals`), every
  engine over `one_electron_launch`'s plan, and `walk_one_electron`'s
  octopole: the shell-pair blocks with `la + lb <= FAST_L_MAX` in the fast
  tier, the whole matrix `slow`. At `C = 0` through the origin shift.
- THE ORIGIN SHIFT on the interpreted output, every term an MMD kernel's:
  `O_def(C') = O_def(C) + dl_d Q_ef + dl_e Q_df + dl_f Q_de + dl_d dl_e mu_f
  + dl_d dl_f mu_e + dl_e dl_f mu_d + dl_d dl_e dl_f q S`, `dl = C - C'`.

Nothing compiles and nothing launches on a card.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from oracle import basis as ob
from oracle import manifest
from test_kernel_mu import _diag_mask, _pairs_of, _run
from test_kernel_v import _records
from tiers import FAST_L_MAX, by_l, split_by_l

from felizjueves.ao.pairs import overlap_bound
from felizjueves.ao.shell import Basis, Shell
from felizjueves.emit import cuda, hip
from felizjueves.eri.j_coulomb.launch import one_electron_launch, walk_one_electron
from felizjueves.ir import AtomicAdd, Boys, Decl, If, Inline, Rys, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd import e_fragment as ef
from felizjueves.one_electron import kernel_hgp as kh
from felizjueves.one_electron import kernel_rys as kr
from felizjueves.one_electron.kernel_mu import (
    ORDER,
    build_mu_kernel,
    build_oct_kernel,
    build_quad_kernel,
    mu_spec,
    n_components,
    oct_name,
    oct_spec,
    quad_spec,
)
from felizjueves.one_electron.multipole import multipole_block, multipole_matrix
from felizjueves.performance.device import GFX1200, SM_86
from felizjueves.reference.boys import boys
from felizjueves.rys.roots import roots_weights
from felizjueves.spec import Engine, Operator, Spec, Target

OCT = Target.OCTOPOLE
NCOMP = 10
LMAX = 3  # every engine's octopole is built and checked through (ff)
CLASSES = [(la, lb) for la in range(LMAX + 1) for lb in range(LMAX + 1)]
EPS = 2.0 ** -52
DIAG_BOUND = 16  # x eps max|O_k|: test_kernel_mu.py's bound
HOST_TOL = 1e-13  # of max|M|: two engines, a few dozen roundings apart
LIBCINT_TOL = 1e-12  # of max|rrr|: the one-electron kernels' acceptance bound
SHIFT_TOL = 1e-14  # of max|O|
ZERO = (0.0, 0.0, 0.0)
ORIGIN = (0.3, -0.7, 1.1)
TRIPLES = [(d, e, f) for d in range(3) for e in range(d, 3)
           for f in range(e, 3)]

A = (0.05, -0.02, 0.11)
B = (0.94, 0.13, -0.31)
C = (-0.41, 0.88, -0.27)


def _synthetic(lmax: int) -> Basis:
    """Contracted and uncontracted shells of every l <= lmax on three
    off-axis centres (test_kernel_rys_one_e.py's)."""
    shells: list[Shell] = []
    for ell in range(lmax + 1):
        shells += [Shell(ell, A, (5.4, 1.2, 0.31), (0.15, 0.53, 0.44)),
                   Shell(ell, B, (0.9,), (1.0,)),
                   Shell(ell, C, (2.2, 0.55), (0.4, 0.8))]
    return Basis(tuple(shells))


def _rel(got, want) -> float:
    want = np.asarray(want)
    return float(np.max(np.abs(np.asarray(got) - want))
                 / np.max(np.abs(want)))


def _zeros(basis, ncomp=NCOMP):
    n = basis.n_ao
    return np.zeros((ncomp, n, n))


def _classes_of(basis):
    sh = basis.shells
    return sorted({(a.l, b.l) for k, a in enumerate(sh) for b in sh[k:]})


@cache
def _witness():
    w = manifest.octopole_integrals()
    return w, ob.from_fixture(w.parent.fixture)


# --- the three engines' builds -------------------------------------------------


def _mmd_launch(cls, basis, pairs, M, C, q=1.0):
    return _run(build_oct_kernel(cls), _records(basis, pairs), basis.n_ao,
                M, C, q)


def _mmd(basis, C, q=1.0, keep=lambda la, lb: True):
    """The MMD octopole of every class `keep` admits, one launch per class
    over `one_electron_launch`'s plan (tau = 0)."""
    plan = one_electron_launch(basis, (), tau=0.0, bound=overlap_bound)
    M = _zeros(basis)
    for c in plan:
        if not keep(c.la, c.lb):
            continue
        rec = {k: np.asarray(v, dtype=np.int32 if k.startswith("off")
                             else float)
               for k, v in c.arrays(OCT).items()}
        M = _run(build_mu_kernel(c.spec(OCT)), rec, basis.n_ao, M, C, q)
    return M


def _pair_engine(basis, engine, C, q=1.0, keep=lambda la, lb: True,
                 threads=3):
    """The HGP or Rys octopole, one launch per class `keep` admits over the
    plan's HGP staging (`OneEClass.hgp_arrays`)."""
    plan = one_electron_launch(basis, (), tau=0.0, bound=overlap_bound)
    M = _zeros(basis)
    for c in plan:
        if not keep(c.la, c.lb):
            continue
        arrays = {k: np.asarray(v, dtype=np.int32
                                if k.startswith(("off", "rec")) else float)
                  for k, v in c.hgp_arrays(OCT, basis).items()}
        k = (kr.build_rys_kernel((OCT, c.la, c.lb)) if engine is Engine.RYS
             else kh.build_hgp_kernel((OCT, c.la, c.lb)))
        grid, block = kh.launch_shape(len(c.blocks), threads)
        M = Interpreter(k, launch=Launch(grid, block, 1), boys=boys,
                        rys=roots_weights).run(
            n_pair=len(c.blocks), n_rec=len(c.recs), n_ao=basis.n_ao,
            C_x=float(C[0]), C_y=float(C[1]), C_z=float(C[2]), q=float(q),
            **arrays, MU=M)["MU"]
    return M


def _build(engine, basis, C, q=1.0, keep=lambda la, lb: True):
    if engine is Engine.MMD:
        return _mmd(basis, C, q, keep)
    return _pair_engine(basis, engine, C, q, keep)


def _host_blocks(basis, pairs, C, q=1.0):
    """`multipole_block(e=3)` placed into a fresh `MU` by `kernel_jab`'s
    rule (the MMD kernel's bitwise witness)."""
    sh, off = basis.shells, basis.offsets
    M = _zeros(basis)
    for i, j in pairs:
        blk = multipole_block(sh[i], sh[j], C, e=3, q=q)
        for k in range(NCOMP):
            for r in range(sh[i].n_cart):
                for c in range(sh[j].n_cart):
                    if i == j and c > r:
                        continue  # diagonal: the lower triangle, mirrored
                    M[k, off[i] + r, off[j] + c] = blk[k][r][c]
                    M[k, off[j] + c, off[i] + r] = blk[k][r][c]
    return M


ENGINES = [pytest.param(e, id=e.value) for e in Engine]


# ---------------------------------------------------------------------------
# The keys, the names, the shapes
# ---------------------------------------------------------------------------


def test_the_keys_and_the_names() -> None:
    assert oct_spec(2, 1) == Spec(Operator.OCTOPOLE, 0, (2, 1), OCT)
    assert oct_spec(2, 1).key() == "octopole/d0/(2,1)/b1/octopole/literal"
    assert kh.hgp_spec(OCT, 2, 3).key() == \
        "octopole/d0/(2,3)/b1/octopole.hgp/literal"
    assert kr.rys_spec(OCT, 3, 1).key() == \
        "octopole/d0/(3,1)/b1/octopole.rys/literal"
    assert oct_name((2, 1)) == build_oct_kernel((2, 1)).name == "oct_21"
    assert build_mu_kernel(oct_spec(2, 1)).name == "oct_21"
    assert kh.hgp_name((OCT, 3, 2)) == "hoct_32"
    assert kr.rys_name((OCT, 3, 2)) == "roct_32"
    assert ORDER[OCT] == 3
    assert n_components(e=3) == kh.n_components(OCT) == NCOMP
    assert ef.multipole_components(3) == tuple(
        tuple(t.count(d) for d in range(3)) for t in TRIPLES)
    assert kh._OCT == tuple(TRIPLES)
    assert kh.l_max(OCT) == LMAX


def test_the_mmd_parameter_block_is_the_dipoles() -> None:
    o, mu = build_oct_kernel((1, 2)), build_mu_kernel((1, 2))
    assert [p.name for p in o.params] == [p.name for p in mu.params]
    assert o.params[-1].shape[0].value == NCOMP


def test_rys_is_a_drop_in_for_hoct() -> None:
    for la, lb in CLASSES:
        assert kr.build_rys_kernel((OCT, la, lb)).params == \
            kh.build_hgp_kernel((OCT, la, lb)).params
        assert kh.build_hgp_kernel((OCT, la, lb)).params[-1].shape[0].value \
            == NCOMP


def test_the_refusals() -> None:
    with pytest.raises(ValueError, match="dipole's alone"):
        build_mu_kernel(oct_spec(1, 1), with_overlap=True)
    with pytest.raises(ValueError, match="not a Target.OCTOPOLE key"):
        build_oct_kernel(mu_spec(1, 1))
    with pytest.raises(ValueError, match="not a Target.OCTOPOLE key"):
        build_oct_kernel(quad_spec(1, 1))
    with pytest.raises(ValueError, match="not an MMD key"):
        build_oct_kernel(kh.hgp_spec(OCT, 1, 1))
    with pytest.raises(ValueError, match="shells through f only"):
        kh.hgp_name((OCT, 4, 0))
    with pytest.raises(ValueError, match="shells through f only"):
        kr.rys_name((OCT, 0, 4))
    with pytest.raises(ValueError):
        Spec(Operator.OCTOPOLE, 0, (1, 1), OCT, n_batches=3)
    with pytest.raises(ValueError):
        Spec(Operator.QUADRUPOLE, 0, (1, 1), OCT)
    with pytest.raises(ValueError):  # d0 only: no derivative is built
        Spec(Operator.OCTOPOLE, 1, (1, 1), OCT)


@pytest.mark.parametrize("cls", split_by_l(CLASSES, sum, ids=str))
def test_the_mmd_kernel_one_inline_one_atomic_add_per_value(cls) -> None:
    la, lb = cls
    k = build_oct_kernel(cls)
    assert sum(isinstance(s, Inline) for s in walk(k.body)) == 1
    na, nb = len(ef.cartesians(la)), len(ef.cartesians(lb))
    ifs = [s for s in walk(k.body, into_inline=True)
           if isinstance(s, If) and s.then and isinstance(s.then[0], AtomicAdd)]
    assert len(ifs) == NCOMP * na * nb
    assert {s.then[0].dst.at[0].value for s in ifs} == set(range(NCOMP))


@pytest.mark.parametrize("cls", split_by_l(CLASSES, sum, ids=str))
def test_hgp_and_rys_reach_three_up_with_no_atomic(cls) -> None:
    _, bounds = kh.contracted_tables(OCT, *cls)
    assert max(sum(b) for b in bounds[0]) == sum(cls) + 3
    for k in (kh.build_hgp_kernel((OCT, *cls)),
              kr.build_rys_kernel((OCT, *cls))):
        stmts = list(walk(k.body))
        assert not any(isinstance(s, (AtomicAdd, Boys, Rys)) for s in stmts)
        accs = {s.name for s in stmts if isinstance(s, Decl)
                and s.name.startswith("acc0_")}
        assert max(sum(map(int, a[5:].split("_"))) for a in accs) \
            == sum(cls) + 3


@pytest.mark.parametrize("cls", [(0, 0), (1, 2), (2, 2)], ids=str)
def test_both_backends_emit_every_engine(cls) -> None:
    for k in (build_oct_kernel(cls), kh.build_hgp_kernel((OCT, *cls)),
              kr.build_rys_kernel((OCT, *cls))):
        for text in (cuda.emit(k, SM_86), hip.emit(k, GFX1200)):
            assert f"void {k.name}(" in text


def test_the_quadrupole_kernels_are_untouched() -> None:
    # the octopole is a new target: the e = 2 builds still name and size
    # their own outputs
    assert build_quad_kernel((1, 1)).params[-1].shape[0].value == 6
    assert kh.n_components(Target.QUADRUPOLE) == 6


# ---------------------------------------------------------------------------
# MMD: bitwise against the host block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", split_by_l(CLASSES, sum, ids=str))
def test_one_mmd_launch_over_the_class_equals_the_host_block(cls) -> None:
    basis = _synthetic(LMAX)
    if cls[0] > cls[1]:  # l descending, so pairs i <= j reach (la > lb)
        basis = Basis(tuple(reversed(basis.shells)))
    pairs = _pairs_of(basis, cls)
    for Cc in (ORIGIN, ZERO):
        got = _mmd_launch(cls, basis, pairs, _zeros(basis), Cc)
        assert np.array_equal(got, _host_blocks(basis, pairs, Cc)), Cc
        assert np.array_equal(got, got.transpose(0, 2, 1))
    for q in (-1.0, 0.75):
        got = _mmd_launch(cls, basis, pairs, _zeros(basis), ORIGIN, q)
        assert np.array_equal(got, _host_blocks(basis, pairs, ORIGIN, q))


@pytest.mark.parametrize("lmax", [by_l(2, 4, "spd"), by_l(3, 6, "spdf")])
def test_the_mmd_whole_matrix_against_multipole_matrix(lmax) -> None:
    basis = _synthetic(lmax)
    sh = basis.shells
    every = [(i, j) for i in range(len(sh)) for j in range(i, len(sh))]
    diag = _diag_mask(basis)
    M = _mmd(basis, ORIGIN)
    assert np.array_equal(M, _host_blocks(basis, every, ORIGIN))
    R = np.array(multipole_matrix(basis, ORIGIN, e=3))
    for k in range(NCOMP):
        assert np.array_equal(M[k][~diag], R[k][~diag])
        scale = np.max(np.abs(R[k]))
        assert np.all(np.abs(M[k] - R[k])[diag] <= DIAG_BOUND * EPS * scale)


# ---------------------------------------------------------------------------
# HGP and Rys: against the MMD host, and each other
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", [Engine.HGP, Engine.RYS], ids=str)
@pytest.mark.parametrize("lmax", [by_l(2, 4, "spd"), by_l(3, 6, "spdf")])
def test_hgp_and_rys_are_the_mmd_host(engine, lmax) -> None:
    basis = _synthetic(lmax)
    got = _pair_engine(basis, engine, ORIGIN)
    assert _rel(got, multipole_matrix(basis, ORIGIN, e=3)) <= HOST_TOL
    # each element is stored once, its mirror the same value
    assert np.array_equal(got, np.swapaxes(got, -1, -2))


def test_rys_is_hoct() -> None:
    basis = _synthetic(2)
    assert _rel(_pair_engine(basis, Engine.RYS, ORIGIN),
                _pair_engine(basis, Engine.HGP, ORIGIN)) <= HOST_TOL


@pytest.mark.parametrize("engine", [Engine.HGP, Engine.RYS], ids=str)
def test_the_charge_is_an_exact_factor(engine) -> None:
    basis = _synthetic(1)
    one = _pair_engine(basis, engine, ORIGIN)
    assert np.array_equal(_pair_engine(basis, engine, ORIGIN, q=-1.0), -one)


# ---------------------------------------------------------------------------
# libcint, directly: int1e_rrr_cart on HF/cc-pVTZ with its f shells
# ---------------------------------------------------------------------------


def _block_mask(basis, keep) -> np.ndarray:
    sh, off = basis.shells, basis.offsets
    m = np.zeros((basis.n_ao, basis.n_ao), bool)
    for i, a in enumerate(sh):
        for j, b in enumerate(sh):
            if keep(min(a.l, b.l), max(a.l, b.l)):
                m[off[i]:off[i] + a.n_cart, off[j]:off[j] + b.n_cart] = True
    return m


def _fast(la: int, lb: int) -> bool:
    return la + lb <= FAST_L_MAX


@pytest.mark.parametrize("engine", ENGINES)
def test_the_fast_blocks_are_libcints_int1e_rrr_cart(engine) -> None:
    w, basis = _witness()
    got = _build(engine, basis, w.origin, keep=_fast)
    m = _block_mask(basis, _fast)
    scale = float(np.max(np.abs(w.rrr)))
    assert np.max(np.abs(got - w.rrr)[:, m]) <= LIBCINT_TOL * scale
    assert not np.any(got[:, ~m])  # the classes not launched are untouched


@pytest.mark.slow
@pytest.mark.l_cut
@pytest.mark.parametrize("engine", ENGINES)
def test_the_whole_matrix_is_libcints_int1e_rrr_cart(engine) -> None:
    w, basis = _witness()
    assert max(s.l for s in basis.shells) == LMAX
    assert _rel(_build(engine, basis, w.origin), w.rrr) <= LIBCINT_TOL


@pytest.mark.slow
@pytest.mark.l_cut
def test_the_walk_is_libcints_and_the_hosts() -> None:
    w, basis = _witness()
    plan = one_electron_launch(basis, (), tau=0.0, bound=overlap_bound)
    walked = np.array(walk_one_electron(plan, basis, OCT, origin=w.origin))
    assert _rel(walked, w.rrr) <= LIBCINT_TOL
    assert np.array_equal(walked,
                          np.array(multipole_matrix(basis, w.origin, e=3)))


def test_the_walk_refuses_an_octopole_without_an_origin() -> None:
    basis = _synthetic(1)
    plan = one_electron_launch(basis, (), tau=0.0, bound=overlap_bound)
    with pytest.raises(ValueError, match="octopole needs its origin"):
        walk_one_electron(plan, basis, OCT)


# ---------------------------------------------------------------------------
# The origin shift, every term an interpreted kernel's
# ---------------------------------------------------------------------------


def _mmd_lower(basis, C, q, keep=lambda la, lb: True):
    """`[q S, mu]` (the dipole's `with_overlap`) and `Q` from the MMD
    kernels, interpreted, over the classes `keep` admits."""
    dip, quad = _zeros(basis, 4), _zeros(basis, 6)
    for cls in _classes_of(basis):
        if not keep(*cls):
            continue
        rec = _records(basis, _pairs_of(basis, cls))
        dip = _run(build_mu_kernel(cls, with_overlap=True), rec, basis.n_ao,
                   dip, C, q)
        quad = _run(build_quad_kernel(cls), rec, basis.n_ao, quad, C, q)
    return dip[0], dip[1:], quad


@pytest.mark.parametrize("engine", ENGINES)
def test_the_origin_shift(engine) -> None:
    basis, q = _synthetic(2), 0.75
    C1, C2 = np.asarray(ORIGIN), np.array((-1.1, 0.25, 0.6))
    dl = C1 - C2
    qS, mu, quad = _mmd_lower(basis, C1, q)
    qi = {pr: n for n, pr in enumerate(
        (d, e) for d in range(3) for e in range(d, 3))}

    def Q(a, b):
        return quad[qi[tuple(sorted((a, b)))]]

    at1 = _build(engine, basis, C1, q)
    at2 = _build(engine, basis, C2, q)
    want = np.array([
        at1[k] + dl[d] * Q(e, f) + dl[e] * Q(d, f) + dl[f] * Q(d, e)
        + dl[d] * dl[e] * mu[f] + dl[d] * dl[f] * mu[e]
        + dl[e] * dl[f] * mu[d] + dl[d] * dl[e] * dl[f] * qS
        for k, (d, e, f) in enumerate(TRIPLES)])
    assert _rel(at2, want) <= SHIFT_TOL


def test_libcint_at_zero_by_the_shift() -> None:
    # the witness records C only: the MMD octopole at C = 0, shifted to C by
    # the interpreted lower moments at 0, is held to libcint at C
    w, basis = _witness()
    Cc = np.asarray(w.origin)
    at0 = _build(Engine.MMD, basis, ZERO, keep=_fast)
    qS, mu, quad = _mmd_lower(basis, ZERO, 1.0, keep=_fast)
    qi = {pr: n for n, pr in enumerate(
        (d, e) for d in range(3) for e in range(d, 3))}

    def Q(a, b):
        return quad[qi[tuple(sorted((a, b)))]]

    dl = -Cc  # C' = C, from C = 0
    shifted = np.array([
        at0[k] + dl[d] * Q(e, f) + dl[e] * Q(d, f) + dl[f] * Q(d, e)
        + dl[d] * dl[e] * mu[f] + dl[d] * dl[f] * mu[e]
        + dl[e] * dl[f] * mu[d] + dl[d] * dl[e] * dl[f] * qS
        for k, (d, e, f) in enumerate(TRIPLES)])
    m = _block_mask(basis, _fast)
    scale = float(np.max(np.abs(w.rrr)))
    assert np.max(np.abs(shifted - w.rrr)[:, m]) <= LIBCINT_TOL * scale
