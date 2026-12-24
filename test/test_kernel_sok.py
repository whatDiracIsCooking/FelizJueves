"""`kernel_sok`: the spin-orbit exchange matrix kernel (`Target.SOK` on
MMD, #820), interpreted.

THE WITNESS is `gradient.host_so` (held to libcint's `int2e_p1vxp1`
through `oracle.manifest.so_witness`, test/test_so_host.py). The two share
the records and nothing of the arithmetic: the host builds each gradient
as shifted-`l` classes of the host ERI and runs `reference.pq`'s `[r]`;
the kernel applies the curl to compact tables one index up on both bra
functions and runs the plan's recurrence two bra orders up
(`sok_pq_spec`).

- PER CLASS, one launch over every ordered bra record of `(la, lc)`
  against every ordered ket record of `(lb, ld)` (`host_kx.kx_records`),
  against `K_k(ab) += SUM_cd D_cd W_k(ac|db)` from `host_so.so_quartet`
  over `gradient.host.class_quartets`: every K class with every shell s or
  p on test_gradient_host.py's two-atom s, p basis, and every class with a
  d shell through `(dd|dd)` on test_kernel_gk.py's two-atom s, p, d basis
  (classes above `FAST_L_MAX` `slow`, by `tiers.by_l` on the raised
  `L + 2`).
- LIBCINT DIRECTLY: each of the witness's 36 recorded `int2e_p1vxp1`
  quartets (H2O/STO-3G plus a d on O, one per class through (dd|dd)),
  contracted with its RHF density, against one launch restricted to that
  quartet's bra and ket shell pairs.
- THE WHOLE `K_k` of the s, p basis, the 16 class launches into one `X`,
  against `host_so.so_k` (`slow`). The witness's whole `K_k` is not
  interpreted: at three primitives a shell it takes hours.
- LANES: one lane, four and 32 per warp give the same `X` to round-off.

THE BAR is the host suite's, `oracle.tolerance.F64_REL` (1e-12), of a
round-off scale: the host's contraction with every term of the cross
product and of both derivative rules in `|.|` (`_abs_quartet`), so a class
whose `K_k` cancels to round-off (two s shells on one line) is held to the
size of its terms, not of its sum. Measured at most 1.2 eps of that scale
over the fast classes (2026-12-23).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from oracle import manifest
from oracle.tolerance import F64_REL
from test_gradient_host import PAIR_SP, _fixture
from test_kernel_gk import _case, _density, _only
from tiers import by_l

from felizjueves.ao.shell import Basis
from felizjueves.eri.eri import eri_block
from felizjueves.gradient import host as ghost
from felizjueves.gradient import host_so
from felizjueves.gradient.kernel_sok import (
    build_sok_kernel,
    launch_shape,
    params,
    sok_name,
    sok_pq_spec,
    sok_spec,
)
from felizjueves.hessian import host_kx
from felizjueves.ir import AtomicAdd, Intent, WarpReduce, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd.kernel import split
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq
from felizjueves.spec import Engine, Operator, Spec, Target


def _system(name: str) -> tuple[Basis, tuple, np.ndarray]:
    if name == "witness":
        w = manifest.so_witness()
        basis, nuclei = _fixture(w.parent.name)
        return basis, nuclei, np.asarray(w.parent.density, dtype=float)
    basis, nuclei = _case(name)
    return basis, nuclei, _density(name)


def sok_launch(basis: Basis, nuclei, D: np.ndarray, am, X: np.ndarray, *,
               lanes: int = 4, bra_pairs=None, ket_pairs=None) -> np.ndarray:
    """One interpreted `sok_` launch of K class `am` over every ordered
    bra and ket record of `basis` (or only those of the shell pairs
    `bra_pairs` / `ket_pairs`), `X[3, n, n]` carried in and returned (the
    HGP and Rys twins' comparison point, as `kx1_`'s is)."""
    bra, ket = host_kx.kx_records(basis, nuclei, am)
    off = basis.offsets
    if bra_pairs is not None:
        bra = _only(bra, ("off_a", "off_c"),
                    {(off[i], off[k]) for i, k in bra_pairs})
    if ket_pairs is not None:
        ket = _only(ket, ("off_b", "off_d"),
                    {(off[j], off[m]) for j, m in ket_pairs})
    n_bra, n_ket = len(bra["s_ac"]), len(ket["s_bd"])
    if n_bra == 0 or n_ket == 0:
        return X
    arrays = {k: np.array(v, dtype=np.int32 if k.startswith("off")
                          else np.float64) for k, v in {**bra, **ket}.items()}
    grid, block = launch_shape(n_bra, lanes)
    return Interpreter(build_sok_kernel(am), launch=Launch(grid, block, lanes),
                       boys=boys).run(n_bra=n_bra, n_ket=n_ket,
                                      n_ao=basis.n_ao, M=D, X=X,
                                      **arrays)["X"]


def sok_matrix(basis: Basis, nuclei, D: np.ndarray, *, lanes: int = 4
               ) -> np.ndarray:
    """The whole `K_k[3, n, n]`: one launch per K class the basis's `l`s
    reach, sorted, into one zeroed `X`."""
    ls = sorted({s.l for s in basis.shells})
    n = basis.n_ao
    X = np.zeros((3, n, n))
    for am in ((a, c, b, d) for a in ls for c in ls for b in ls for d in ls):
        X = sok_launch(basis, nuclei, D, am, X, lanes=lanes)
    return X


def _abs_quartet(sa, sc, sd, sb) -> np.ndarray:
    """`W_k(ac|db)`'s round-off scale: `host_so`'s route with every term
    in `|.|` (the cross product's two, both rules' raise and lower)."""
    out = None
    for ua, ta in host_so._shifted(sa):
        for uc, tc in host_so._shifted(sc):
            raw = np.abs(np.array(eri_block((ua, uc), (sd, sb), pq=pq))
                         ).reshape(ua.n_cart, uc.n_cart, sd.n_cart,
                                   sb.n_cart)
            if out is None:
                out = np.zeros((3, sa.n_cart, sc.n_cart, sd.n_cart,
                                sb.n_cart))
            for k, m, n, _ in host_so.CROSS:
                out[k] += np.einsum("ai,cj,ij...->ac...", np.abs(ta(m)),
                                    np.abs(tc(n)), raw)
    return out


def _host(basis: Basis, D: np.ndarray, am) -> tuple[np.ndarray, float]:
    """`K_k` of the class's quartets from `host_so.so_quartet`, and its
    round-off scale."""
    sh, off, n = basis.shells, basis.offsets, basis.n_ao
    want, scale = np.zeros((3, n, n)), np.zeros((3, n, n))
    for i, k, j, m in ghost.class_quartets(basis, am):
        a = slice(off[i], off[i] + sh[i].n_cart)
        b = slice(off[j], off[j] + sh[j].n_cart)
        Dcd = D[off[k]:off[k] + sh[k].n_cart, off[m]:off[m] + sh[m].n_cart]
        W = host_so.so_quartet(sh[i], sh[k], sh[m], sh[j], pq=pq)
        want[:, a, b] += np.einsum("xacdb,cd->xab", W, Dcd)
        scale[:, a, b] += np.einsum("xacdb,cd->xab",
                                    _abs_quartet(sh[i], sh[k], sh[m], sh[j]),
                                    np.abs(Dcd))
    return want, float(scale.max())


def _classes(lmax: int, *, need: int = 0):
    r = range(lmax + 1)
    return [c for c in ((a, b, c, d) for a in r for b in r for c in r
                        for d in r) if max(c) >= need]


CASES = [*(by_l(("pair_sp", am), sum(am) + 2, id=f"pair_sp-{sok_name(am)}")
           for am in _classes(1)),
         *(by_l(("spd", am), sum(am) + 2, id=f"spd-{sok_name(am)}")
           for am in _classes(2, need=2))]


@pytest.mark.parametrize("case", CASES)
def test_one_launch_over_the_class_is_the_host_matrix(case) -> None:
    name, am = case
    basis, nuclei, D = _system(name)
    assert ghost.class_quartets(basis, am), am
    n = basis.n_ao
    X = sok_launch(basis, nuclei, D, am, np.zeros((3, n, n)))
    want, scale = _host(basis, D, am)
    assert scale > 0
    err = float(np.abs(X - want).max())
    assert err <= F64_REL * scale, (
        f"{sok_name(am)}: {err:.3e} > {F64_REL:.0e} x {scale:.3e} "
        f"({err / scale / 2.0 ** -52:.2f} eps of scale)")


@cache
def _so_k_pair_sp() -> np.ndarray:
    basis, _, D = _system("pair_sp")
    return host_so.so_k(basis, D, pq=pq)


@pytest.mark.slow
def test_the_classes_assemble_the_whole_k_k() -> None:
    basis, nuclei, D = _system("pair_sp")
    got = sok_matrix(basis, nuclei, D)
    want = _so_k_pair_sp()
    assert np.abs(want).max() > 1e-2
    assert np.abs(got - want).max() <= F64_REL * np.abs(want).max()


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
    basis, nuclei, D = _system("witness")
    i, j, k, m = q
    sh, off, n = basis.shells, basis.offsets, basis.n_ao
    am = (sh[i].l, sh[j].l, sh[m].l, sh[k].l)
    X = sok_launch(basis, nuclei, D, am, np.zeros((3, n, n)),
                   bra_pairs={(i, j)}, ket_pairs={(m, k)})
    a = slice(off[i], off[i] + sh[i].n_cart)
    b = slice(off[m], off[m] + sh[m].n_cart)
    Djk = D[off[j]:off[j] + sh[j].n_cart, off[k]:off[k] + sh[k].n_cart]
    want = np.einsum("xacdb,cd->xab", w.quartets[q], Djk)
    outside = X.copy()
    outside[:, a, b] = 0.0
    assert not outside.any()  # the launch wrote the (i, l) block only
    scale = float(np.einsum("xacdb,cd->xab", _abs_quartet(
        sh[i], sh[j], sh[k], sh[m]), np.abs(Djk)).max())
    err = float(np.abs(X[:, a, b] - want).max())
    assert err <= F64_REL * scale, (
        f"{q}: {err:.3e} > {F64_REL:.0e} x {scale:.3e}")


@pytest.mark.parametrize("lanes", [1, 32])
def test_the_lane_count_is_a_reassociation(lanes: int) -> None:
    basis, nuclei = PAIR_SP
    D = _density("pair_sp")
    n = basis.n_ao
    am = (1, 1, 0, 1)
    ref = sok_launch(basis, nuclei, D, am, np.zeros((3, n, n)))
    got = sok_launch(basis, nuclei, D, am, np.zeros((3, n, n)), lanes=lanes)
    _, scale = _host(basis, D, am)
    assert np.abs(got - ref).max() <= F64_REL * scale


# --- the kernel's shape -------------------------------------------------------


def test_the_key_the_name_and_the_plan_class() -> None:
    s = sok_spec(2, 1, 1, 0)
    assert s.key() == "coulomb/d0/(2,1|1,0)/b1/sok/literal"
    assert s.engine is Engine.MMD
    assert sok_name((2, 1, 1, 0)) == build_sok_kernel(s).name == "sok_21_10"
    pqs = sok_pq_spec(2, 1, 1, 0)
    assert pqs.target is Target.K and pqs.derivative_order == 0
    assert pqs.am == (3, 2, 1, 0) and split(pqs) == (5, 1)


def test_the_prefix_collides_with_no_other_unit() -> None:
    for other in ("gk_", "ghk_", "hk_", "hkx_", "k_", "kb_", "kbr_", "kbrc_",
                  "kbd_", "kbrt_", "kbs_", "rk_", "f_", "gf_", "kx1_",
                  "kxc_", "soj_", "soeri3_", "hsok_", "rsok_", "s_"):
        assert not "sok_".startswith(other) and not other.startswith("sok_")


@pytest.mark.parametrize("spec", [
    Spec(Operator.COULOMB, 0, (1, 0, 0, 0), Target.K),
    Spec(Operator.COULOMB, 0, (1, 0, 0, 0), Target.SOK, n_batches=3),
], ids=["k", "batched"])
def test_what_is_not_a_one_batch_sok_key_is_refused(spec) -> None:
    with pytest.raises(ValueError, match="not a Target.SOK key|one batch"):
        build_sok_kernel(spec)


def test_the_target_is_lifted_on_every_engine() -> None:
    sok_spec(1, 0, 1, 1)  # builds
    # HGP lifted by #823 (test_kernel_hsok.py), Rys by #826
    # (test_kernel_rsok.py): no engine is refused any more
    for e in (Engine.HGP, Engine.RYS):
        s = Spec(Operator.COULOMB, 0, (1, 0, 1, 1), Target.SOK, engine=e)
        assert s.engine is e


def test_the_parameters_the_one_output_and_the_scatter() -> None:
    k = build_sok_kernel((1, 0, 1, 1))
    assert tuple(p.name for p in k.params) == params()
    out = [p for p in k.params if p.intent is Intent.OUT]
    assert [p.name for p in out] == ["X"]
    stmts = list(walk(k.body))
    adds = [s for s in stmts if isinstance(s, AtomicAdd)]
    assert len(adds) == 3 and all(a.dst.array == "X" for a in adds)
    assert not any(isinstance(s, WarpReduce) for s in stmts)


def test_both_bra_functions_are_held_one_index_up() -> None:
    body = repr(build_sok_kernel((1, 2, 0, 0)).body)
    assert "i <= 2, j <= 3" in body and "L + 2 = 5" in body
