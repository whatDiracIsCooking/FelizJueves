"""`kernel_hsok`: the spin-orbit exchange matrix `K_k(ab) = SUM_cd D_cd
W_k(ac|db)` on the HGP recurrence (`Target.SOK` on `Engine.HGP`, #823),
interpreted, held to `gradient.host_so` (#817, itself held to libcint) and
to its MMD twin `sok_` (#820).

- PER K CLASS, every `(la, lc | lb, ld)` with each `l <= 2` (81) on a
  THREE-centre s, p, d basis (`SPD3`, two primitives on some shells; on two
  centres every distribution sits on one axis and an s-only class's `W_k`,
  an axial vector, vanishes, so the s classes would be held to round-off)
  and a random symmetric density: one interpreted `hsok` launch per
  contraction-degree group of the class's ordered bra pairs `(a, c)` and
  ket pairs `(b, d)`, against the host's `K_k` restricted to the same
  ordered quartets (`host_so.so_quartet`), AND against `sok_`'s
  interpreted launch of the same class (test_kernel_sok.py's `sok_launch`).
- LIBCINT DIRECTLY: each of the witness's 36 recorded `int2e_p1vxp1`
  quartets (H2O/STO-3G plus a d on O), contracted with its RHF density,
  against the launch restricted to that quartet's bra and ket shell pairs.
- WHOLE, every class of the s, p pair summed, against `host_so.so_k` and
  `sok_matrix` (`slow`).

THE BARS. Against the host: the host suite's own, `F64_REL` (1e-12) of the
comparison's largest |want| (test/test_so_host.py; test_kernel_hsoj.py's).
Against the MMD twin: test/test_hgp_eri.py's cross-engine bound, `TOL =
1e-12` of the larger side's max, carried through the linear contraction
(test_kernel_ghj.py's and test_kernel_hsoj.py's bar).

THE L CUT: a class is `slow` when its RAISED total, `la + lc + lb + ld +
2`, is above `FAST_L_MAX` -- the VRR it builds is two orders up.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from oracle import manifest
from oracle.tolerance import F64_REL
from test_gradient_host import PAIR_SP, _fixture
from test_kernel_sok import _abs_quartet, sok_launch, sok_matrix
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.fock.kernel_f import pack
from felizjueves.eri.hjk.walk_hjk import pair_record
from felizjueves.gradient import host_so
from felizjueves.gradient import kernel_hsok as HS
from felizjueves.hgp import hrr, vrr
from felizjueves.ir import AtomicAdd, Intent, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq
from felizjueves.spec import Engine, Operator, Spec, Target

LMAX = 2
TOL = 1e-12  # test_hgp_eri.py's cross-engine bound
CLASSES = [(la, lc, lb, ld) for la in range(LMAX + 1)
           for lc in range(LMAX + 1) for lb in range(LMAX + 1)
           for ld in range(LMAX + 1)]

_A, _B, _C = (0.0, 0.1, -0.2), (1.1, -0.4, 0.6), (-0.5, 0.9, 0.7)
SPD3 = (Basis((Shell(0, _A, (1.2, 0.4), (0.6, 0.5)), Shell(1, _A, (0.9,), (1.1,)),
               Shell(2, _A, (0.7, 0.3), (0.8, 0.4)), Shell(1, _B, (1.3, 0.5),
                                                           (0.7, 0.6)),
               Shell(0, _B, (0.6,), (0.9,)), Shell(2, _C, (0.8,), (1.0,)),
               Shell(0, _C, (1.0,), (0.8,)))),
        ((2.0, _A), (1.0, _B), (1.5, _C)))


def _density(n: int) -> np.ndarray:
    X = np.random.default_rng(13).standard_normal((n, n))
    return X @ X.T / n


@cache
def _case(name: str):
    """`(basis, nuclei, D)`."""
    if name == "witness":
        w = manifest.so_witness()
        basis, nuclei = _fixture(w.parent.name)
        return basis, nuclei, np.asarray(w.parent.density, dtype=float)
    basis, nuclei = {"spd3": SPD3, "pair_sp": PAIR_SP}[name]
    return basis, nuclei, _density(basis.n_ao)


# --- the interpreted driver ----------------------------------------------------


def _ordered_pairs(basis, l0: int, l1: int, only=None) -> dict[int, list]:
    """Every ordered shell pair of class `(l0, l1)` (or of the set `only`),
    by its contraction degree (`kernel_f.pack` takes one degree per
    launch)."""
    sh = basis.shells
    out: dict[int, list] = {}
    for a, sa in enumerate(sh):
        for b, sb in enumerate(sh):
            if (sa.l, sb.l) == (l0, l1) and (only is None or (a, b) in only):
                n = len(sa.exponents) * len(sb.exponents)
                out.setdefault(n, []).append((a, b))
    return out


@cache
def _kernel(cls: tuple[int, int, int, int]):
    return HS.build_hsok_kernel(cls)


def launch_hsok(basis, D: np.ndarray, cls, K: np.ndarray, *,
                threads: int = 4, bra_pairs=None, ket_pairs=None
                ) -> np.ndarray:
    """Every ordered quartet of K class `cls = (la, lc, lb, ld)` (or only
    those of the shell pairs `bra_pairs` `(a, c)` / `ket_pairs` `(b, d)`)
    through interpreted `hsok` launches, added into `K`; returns it."""
    sh = basis.shells
    kern = _kernel(tuple(cls))
    la, lc, lb, ld = cls
    for bra in _ordered_pairs(basis, la, lc, bra_pairs).values():
        for ket in _ordered_pairs(basis, lb, ld, ket_pairs).values():
            pb = pack([pair_record(basis, a, c, G=0.0) for a, c in bra])
            pk = pack([pair_record(basis, b, d, G=0.0) for b, d in ket])
            arrs = {
                "bra_prim": np.array(pb.prim),
                "bra_exp": np.array([(x, y) for a, c in bra
                                     for x in sh[a].exponents
                                     for y in sh[c].exponents]),
                "AB": np.array(pb.sep), "ket_prim": np.array(pk.prim),
                "CD": np.array(pk.sep),
                "bra_ao": np.array(pb.ao, dtype=np.int32),
                "ket_ao": np.array(pk.ao, dtype=np.int32)}
            grid, block = HS.launch_shape(pb.n, threads)
            K = Interpreter(kern, launch=Launch(grid, block, threads),
                            boys=boys).run(
                n_bra=pb.n, n_ket=pk.n, k_ab=pb.degree, k_cd=pk.degree,
                n_ao=basis.n_ao, D=D, K=K,
                **{p.name: arrs[p.name] for p in kern.params
                   if p.name in arrs})["K"]
    return K


def interpreted_hsok(name: str) -> np.ndarray:
    """`K[3, n, n]` from every K class of the case's basis."""
    basis, _, D = _case(name)
    K = np.zeros((3, basis.n_ao, basis.n_ao))
    ls = sorted({s.l for s in basis.shells})
    for cls in ((a, c, b, d) for a in ls for c in ls for b in ls for d in ls):
        K = launch_hsok(basis, np.asarray(D, dtype=np.float64), cls, K)
    return K


# --- the host, restricted to a class -------------------------------------------


@cache
def _quartet(i: int, k: int, m: int, j: int) -> np.ndarray:
    sh = SPD3[0].shells
    return host_so.so_quartet(sh[i], sh[k], sh[m], sh[j], pq=pq)


def _host_class(cls) -> np.ndarray:
    """The host's `K_k(ab) = SUM_cd D_cd W_k(ac|db)` over the ordered
    quartets of K class `cls` on `SPD3`."""
    basis, _, D = _case("spd3")
    sh, off = basis.shells, basis.offsets
    la, lc, lb, ld = cls
    out = np.zeros((3, basis.n_ao, basis.n_ao))
    for bras in _ordered_pairs(basis, la, lc).values():
        for i, k in bras:
            ra = slice(off[i], off[i] + sh[i].n_cart)
            for kets in _ordered_pairs(basis, lb, ld).values():
                for j, m in kets:
                    rb = slice(off[j], off[j] + sh[j].n_cart)
                    Dcd = D[off[k]:off[k] + sh[k].n_cart,
                            off[m]:off[m] + sh[m].n_cart]
                    out[:, ra, rb] += np.einsum(
                        "xacdb,cd->xab", _quartet(i, k, m, j), Dcd)
    return out


def _within(got: np.ndarray, want: np.ndarray, what: str,
            tol: float = F64_REL) -> float:
    scale = float(np.abs(want).max())
    assert scale > 0.0, what
    err = float(np.abs(got - want).max())
    assert err <= tol * scale, (
        f"{what}: max |got - want| = {err:.3e} > {tol:.0e} x {scale:.3e}")
    return err / scale


def _cross(got: np.ndarray, twin: np.ndarray, what: str) -> float:
    """test_hgp_eri.py's cross-engine bound: `TOL` of the larger side's
    max."""
    scale = max(float(np.abs(got).max()), float(np.abs(twin).max()))
    assert scale > 0.0, what
    err = float(np.abs(got - twin).max())
    assert err <= TOL * scale, (
        f"{what}: max |hsok - sok| = {err:.3e} > {TOL:.0e} x {scale:.3e}")
    return err / scale


# --- per K class, against the host and the MMD twin ----------------------------


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 2,
                                      id=HS.hsok_name(c)[5:])
                                 for c in CLASSES])
def test_each_class_is_the_host_and_the_mmd_twin_restricted_to_it(cls
                                                                  ) -> None:
    basis, nuclei, D = _case("spd3")
    assert all(_ordered_pairs(basis, *p) for p in (cls[:2], cls[2:])), cls
    n = basis.n_ao
    K = launch_hsok(basis, D, cls, np.zeros((3, n, n)))
    rel = _within(K, _host_class(cls), f"class {cls} against the host")
    mmd = sok_launch(basis, nuclei, D, cls, np.zeros((3, n, n)))
    x = _cross(K, mmd, f"class {cls} against sok_")
    print(f"\n{cls}: {rel / 2.0 ** -52:.2f} eps (host), "
          f"{x / 2.0 ** -52:.2f} eps (sok_) of max")


# --- libcint directly -----------------------------------------------------------


def _witness_ls(q) -> tuple[int, ...]:
    return tuple(manifest.so_witness().parent.converted.shells[i].l
                 for i in q)


# libcint's recorded quartets W_k(ij|kl), one per class through (dd|dd):
# the launch of K class (l_i, l_j | l_l, l_k) restricted to the bra pair
# (i, j) and the ket pair (l, k) is SUM_jk D_jk W_k(ij|kl) in (i, l)
WITNESS = [by_l(q, sum(_witness_ls(q)) + 2,
                id="".join(map(str, _witness_ls(q))) + "-"
                + "_".join(map(str, q)))
           for q in sorted(manifest.so_witness().quartets)]


@pytest.mark.parametrize("q", WITNESS)
def test_a_witness_quartet_is_libcints(q) -> None:
    w = manifest.so_witness()
    basis, _, D = _case("witness")
    i, j, k, m = q
    sh, off, n = basis.shells, basis.offsets, basis.n_ao
    am = (sh[i].l, sh[j].l, sh[m].l, sh[k].l)
    K = launch_hsok(basis, D, am, np.zeros((3, n, n)),
                    bra_pairs={(i, j)}, ket_pairs={(m, k)})
    a = slice(off[i], off[i] + sh[i].n_cart)
    b = slice(off[m], off[m] + sh[m].n_cart)
    Djk = D[off[j]:off[j] + sh[j].n_cart, off[k]:off[k] + sh[k].n_cart]
    want = np.einsum("xacdb,cd->xab", w.quartets[q], Djk)
    outside = K.copy()
    outside[:, a, b] = 0.0
    assert not outside.any()  # the launch wrote the (i, l) block only
    # sok_'s witness bar: F64_REL of the |.|-term round-off scale, since
    # four quartets contract to exactly 0 (their |.| scale too: the launch
    # must then be exactly 0)
    scale = float(np.einsum("xacdb,cd->xab", _abs_quartet(
        sh[i], sh[j], sh[k], sh[m]), np.abs(Djk)).max())
    err = float(np.abs(K[:, a, b] - want).max())
    assert err <= F64_REL * scale, (
        f"{q}: {err:.3e} > {F64_REL:.0e} x {scale:.3e}")
    if scale > 0.0:
        print(f"\nwitness {q}: {err / scale / 2.0 ** -52:.2f} eps of scale")


# --- whole, against the host and the MMD twin ------------------------------------


@pytest.mark.slow  # the (pp|pp) class is above FAST_L_MAX raised
def test_the_whole_matrix_of_an_sp_pair_is_the_hosts_and_the_mmd_twins(
        ) -> None:
    basis, nuclei, D = _case("pair_sp")
    K = interpreted_hsok("pair_sp")
    rel = _within(K, host_so.so_k(basis, D, pq=pq), "K_k against the host")
    x = _cross(K, sok_matrix(basis, nuclei, D), "K_k against sok_")
    print(f"\npair_sp: {rel:.2e} (host), {x:.2e} (sok_) of max")


# --- the key, the name, the refusals --------------------------------------------


def test_the_key_is_ks_hermite_pairing_on_hgp() -> None:
    s = HS.hsok_spec(2, 1, 1, 0)
    assert (s.target, s.engine, s.derivative_order, s.am, s.levers) == (
        Target.SOK, Engine.HGP, 0, (2, 1, 1, 0), ())
    assert s.key() == "coulomb/d0/(2,1|1,0)/b1/sok.hgp/literal"
    assert HS.hsok_name(s) == HS.hsok_name((2, 1, 1, 0)) == "hsok_21_10"
    assert HS.build_hsok_kernel(s).name == "hsok_21_10"
    assert HS.hsok_name((0, 11, 0, 0)) == "hsok_0_11_0_0"


def test_the_builder_refuses_another_key_and_a_lever() -> None:
    with pytest.raises(TypeError):
        HS.build_hsok_kernel((0, 0))  # type: ignore[arg-type]
    mmd = Spec(Operator.COULOMB, 0, (0, 0, 0, 0), Target.SOK)
    with pytest.raises(ValueError, match="Engine.HGP at order 0 only"):
        HS.build_hsok_kernel(mmd)
    k = Spec(Operator.COULOMB, 0, (0, 0, 0, 0), Target.K, engine=Engine.HGP)
    with pytest.raises(ValueError, match="Engine.HGP at order 0 only"):
        HS.build_hsok_kernel(k)
    # the key itself refuses a lever (levers.DEFAULT_REFUSALS["sok.hgp"])
    with pytest.raises(ValueError, match="no option surface"):
        Spec(Operator.COULOMB, 0, (0, 0, 0, 0), Target.SOK, ("ordered",),
             engine=Engine.HGP)


def test_the_rys_key_is_not_this_builders() -> None:
    # SOK on Rys is rsok_'s (#826), lifted there; this builder refuses it
    rys = Spec(Operator.COULOMB, 0, (1, 0, 0, 0), Target.SOK, engine=Engine.RYS)
    with pytest.raises(ValueError, match="Engine.HGP at order 0 only"):
        HS.build_hsok_kernel(rys)


# --- the structure ---------------------------------------------------------------


@pytest.mark.parametrize("cls", [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 1, 0),
                                 (1, 1, 0, 1), (2, 1, 1, 2)])
def test_the_recurrences_are_four_shifted_hrrs_on_one_vrr(cls) -> None:
    la, lc, lb, ld = cls
    roles = HS.hrr_classes(cls)
    assert roles["++"] == (la + 1, lc + 1, lb, ld)
    assert ("+-" in roles) == (lc > 0) and ("-+" in roles) == (la > 0)
    assert ("--" in roles) == (la > 0 and lc > 0)
    dags = HS.hrr_dags(cls)
    assert {r: d.cls for r, d in dags.items()} == roles
    # each HRR is its class cut to what the curl reads: an s bra pair's
    # "++" role never raises both on one axis, (1_i, 1_j), i != j
    for r, d in dags.items():
        assert set(d.targets) <= set(hrr.build(roles[r]).targets)
    if (la, lc) == (0, 0):
        assert all(a != c for a, c, _, _ in dags["++"].targets)
        assert len(dags["++"].targets) == 6 * len(hrr.targets((0, 0, lb, ld)))
    dag = HS.vrr_dag(cls)
    for d in dags.values():
        assert {(e, f, 0) for e, f in d.boundary} <= dag.nodes
    for n in dag.nodes:
        assert all(t.child in dag.nodes for t in vrr.reduce(n))
    assert max(n[2] for n in dag.nodes) == sum(cls) + 2


def test_the_kernel_takes_no_screen_and_adds_three_per_ab_element() -> None:
    cls = (1, 2, 1, 0)
    k = HS.build_hsok_kernel(cls)
    names = tuple(p.name for p in k.params)
    assert names == HS.params_of(cls)
    assert not {"tau", "Dsh", "G_ab", "G_cd", "CD", "perm"} & set(names)
    assert "CD" in HS.params_of((0, 0, 0, 1))
    K = next(p for p in k.params if p.name == HS.K_OUT)
    assert K.intent is Intent.OUT and K.shape[0].value == 3
    adds = [s for s in walk(k.body) if isinstance(s, AtomicAdd)]
    # 3 components x n_a x n_b, the c and d of the class contracted
    assert len(adds) == 3 * 3 * 3 and {a.dst.array for a in adds} == {"K"}
