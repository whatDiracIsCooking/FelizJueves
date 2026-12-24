"""`kernel_rsok`: the spin-orbit exchange matrix on Rys quadrature
(`Target.SOK` on `Engine.RYS`, #826), interpreted, against
`gradient.host_so`, the MMD twin `sok_` and libcint's witness.

THE QUANTITY. `K_k(ab) += SUM_cd D_cd W_k(ac|db)` into `X[3, n, n]`, in
`kernel_sok`'s parameters, records and launch (`test_kernel_sok.
sok_launch`'s staging, the builder swapped: `rsok_launch` below).

THE WITNESSES:

- the host, `host_so.so_quartet` over `gradient.host.class_quartets`
  (`test_kernel_sok._host`), every K class with every shell s or p on
  test_gradient_host.py's two-atom s, p basis and every class with a d
  shell through `(dd|dd)` on test_kernel_gk.py's two-atom s, p, d basis,
  one launch per class, within `TOL = 16 eps` of `sok_`'s round-off scale
  (the host's contraction with every term in `|.|`, `test_kernel_sok.
  _abs_quartet`: a class whose `K_k` cancels to round-off is held to its
  terms) at `L + 2 <= 4` and `HIGH_TOL = 64 eps` above (test_kernel_rgeri3
  .py's two bars for the Rys engine's differentiated kernels). Classes
  above `FAST_L_MAX` are `slow`, by `tiers.by_l` on `L + 2`, as `sok_`'s;
- the MMD twin `sok_` (#820), interpreted on the same records, within
  `CROSS_TOL = 32 eps` of the same scale (`2 TOL`, the Rys suites'
  cross-engine bar);
- libcint, through #817's witness (`oracle.manifest.so_witness`): each of
  its 36 recorded `int2e_p1vxp1` quartets contracted with its density
  against one launch restricted to that quartet's shell pairs, at
  `oracle.tolerance.F64_REL` of the scale (`test_kernel_sok`'s bar);
- the whole `K_k` of the s, p basis against `host_so.so_k` (`slow`).

THE RULE IS EXACT: a class built on the `L + 2` rule (`nodes=`) gives
the `L + 1` rule's `X` to round-off (the module docstring's cancellation).

LANES: one lane, four and 32 per warp give the same `X` to round-off.
"""

from __future__ import annotations

import numpy as np
import pytest
from oracle import manifest
from oracle.tolerance import F64_REL
from test_gradient_host import PAIR_SP
from test_kernel_gk import _density, _only
from test_kernel_sok import (
    WITNESS,
    _abs_quartet,
    _classes,
    _host,
    _so_k_pair_sp,
    _system,
    sok_launch,
)
from tiers import by_l

from felizjueves.ao.shell import Basis
from felizjueves.gradient import host as ghost
from felizjueves.gradient.kernel_rsok import (
    RSOK_L_MAX,
    build_rsok_kernel,
    launch_shape,
    n_roots_of,
    params,
    rsok_name,
    rsok_spec,
)
from felizjueves.gradient.kernel_sok import build_sok_kernel
from felizjueves.hessian import host_kx
from felizjueves.ir import AtomicAdd, Intent, Raw, Rys, WarpReduce, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.rys.roots import N_MAX, n_roots, roots_weights
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52
TOL = 16 * EPS  # of the round-off scale, L + 2 <= 4
HIGH_TOL = 64 * EPS  # above
CROSS_TOL = 2 * TOL  # against the MMD twin


def _L(am) -> int:
    return sum(am) + 2


def _tol(am) -> float:
    return TOL if _L(am) <= 4 else HIGH_TOL


def rsok_launch(basis: Basis, nuclei, D: np.ndarray, am, X: np.ndarray, *,
                lanes: int = 4, bra_pairs=None, ket_pairs=None,
                nodes: int | None = None) -> np.ndarray:
    """One interpreted `rsok_` launch of K class `am`, staged exactly as
    `test_kernel_sok.sok_launch` stages `sok_` (its arguments and return);
    `nodes` the rule's size override."""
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
    return Interpreter(build_rsok_kernel(am, nodes=nodes),
                       launch=Launch(grid, block, lanes), boys=boys,
                       rys=roots_weights).run(
        n_bra=n_bra, n_ket=n_ket, n_ao=basis.n_ao, M=D, X=X,
        **arrays)["X"]


def rsok_matrix(basis: Basis, nuclei, D: np.ndarray, *, lanes: int = 4
                ) -> np.ndarray:
    """The whole `K_k[3, n, n]`: one launch per K class the basis's `l`s
    reach, into one zeroed `X` (`test_kernel_sok.sok_matrix`'s)."""
    ls = sorted({s.l for s in basis.shells})
    n = basis.n_ao
    X = np.zeros((3, n, n))
    for am in ((a, c, b, d) for a in ls for c in ls for b in ls for d in ls):
        X = rsok_launch(basis, nuclei, D, am, X, lanes=lanes)
    return X


def _close(got, want, scale: float, tol: float, what: str) -> None:
    err = float(np.abs(got - want).max())
    print(f"\n{what}: {err / scale / EPS:.2f} eps of scale")
    assert err <= tol * scale, f"{what}: {err / scale / EPS:.1f} eps of scale"


CASES = [*(by_l(("pair_sp", am), _L(am), id=f"pair_sp-{rsok_name(am)}")
           for am in _classes(1)),
         *(by_l(("spd", am), _L(am), id=f"spd-{rsok_name(am)}")
           for am in _classes(2, need=2))]


# --- the host and the MMD twin, every class -----------------------------------


@pytest.mark.parametrize("case", CASES)
def test_one_launch_over_the_class_is_the_host_and_the_mmd_matrix(
        case) -> None:
    name, am = case
    basis, nuclei, D = _system(name)
    assert ghost.class_quartets(basis, am), am
    n = basis.n_ao
    X = rsok_launch(basis, nuclei, D, am, np.zeros((3, n, n)))
    want, scale = _host(basis, D, am)
    assert scale > 0
    _close(X, want, scale, _tol(am), f"{rsok_name(am)} vs host")
    mmd = sok_launch(basis, nuclei, D, am, np.zeros((3, n, n)))
    _close(X, mmd, scale, CROSS_TOL, f"{rsok_name(am)} vs sok_")


# classes of even L, where the L + 2 rule is one node larger and still
# reached (N <= N_MAX); at odd L the two rules are one size
EXACT = [(0, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0), (1, 1, 1, 1),
         (2, 1, 1, 0), (2, 2, 1, 1)]


@pytest.mark.parametrize("am", [by_l(c, _L(c), id=rsok_name(c))
                                for c in EXACT])
def test_the_l_plus_1_rule_is_the_l_plus_2_rule(am) -> None:
    name = "spd" if max(am) == 2 else "pair_sp"
    basis, nuclei, D = _system(name)
    n = basis.n_ao
    lo = n_roots_of(am)
    hi = n_roots(sum(am) + 2)
    assert lo < hi <= N_MAX
    got = rsok_launch(basis, nuclei, D, am, np.zeros((3, n, n)))
    ref = rsok_launch(basis, nuclei, D, am, np.zeros((3, n, n)), nodes=hi)
    _, scale = _host(basis, D, am)
    _close(got, ref, scale, TOL, f"{rsok_name(am)} N = {lo} vs {hi}")


@pytest.mark.slow
def test_the_classes_assemble_the_whole_k_k() -> None:
    basis, nuclei, D = _system("pair_sp")
    got = rsok_matrix(basis, nuclei, D)
    want = _so_k_pair_sp()
    assert np.abs(want).max() > 1e-2
    assert np.abs(got - want).max() <= F64_REL * np.abs(want).max()


@pytest.mark.parametrize("q", WITNESS)
def test_a_witness_quartet_is_libcints(q) -> None:
    w = manifest.so_witness()
    basis, nuclei, D = _system("witness")
    i, j, k, m = q
    sh, off, n = basis.shells, basis.offsets, basis.n_ao
    am = (sh[i].l, sh[j].l, sh[m].l, sh[k].l)
    X = rsok_launch(basis, nuclei, D, am, np.zeros((3, n, n)),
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
    ref = rsok_launch(basis, nuclei, D, am, np.zeros((3, n, n)))
    got = rsok_launch(basis, nuclei, D, am, np.zeros((3, n, n)), lanes=lanes)
    _, scale = _host(basis, D, am)
    assert np.abs(got - ref).max() <= TOL * scale


# --- the kernel's shape -------------------------------------------------------


def test_the_key_the_name_and_the_rule() -> None:
    s = rsok_spec(2, 1, 1, 0)
    assert s.key() == "coulomb/d0/(2,1|1,0)/b1/sok.rys/literal"
    assert s.engine is Engine.RYS and s.target is Target.SOK
    assert rsok_name((2, 1, 1, 0)) == build_rsok_kernel(s).name == "rsok_21_10"
    assert n_roots_of((2, 1, 1, 0)) == n_roots(5) == 3
    assert RSOK_L_MAX == 8 and n_roots_of((2, 2, 2, 2)) == N_MAX


def test_the_rule_is_one_rys_node_set_of_its_size() -> None:
    for am in ((0, 0, 0, 0), (1, 1, 0, 1), (2, 2, 2, 2)):
        rys = [s for s in walk(build_rsok_kernel(am).body)
               if isinstance(s, Rys)]
        assert len(rys) == 1 and rys[0].n == n_roots_of(am), am


def test_the_prefix_collides_with_no_other_unit() -> None:
    for other in ("rk_", "rj_", "grk_", "rsoeri3_", "rsoj_", "sok_", "hsok_",
                  "k_", "hk_", "f_", "frys_", "reri3_", "rmetric_", "s_"):
        assert not "rsok_".startswith(other) and not other.startswith("rsok_")


@pytest.mark.parametrize("spec", [
    Spec(Operator.COULOMB, 0, (1, 0, 0, 0), Target.K, engine=Engine.RYS),
    Spec(Operator.COULOMB, 0, (1, 0, 0, 0), Target.SOK),
    Spec(Operator.COULOMB, 0, (1, 0, 0, 0), Target.SOK, n_batches=3,
         engine=Engine.RYS),
], ids=["k", "mmd", "batched"])
def test_what_is_not_a_one_batch_rys_sok_key_is_refused(spec) -> None:
    with pytest.raises(ValueError, match="not a Rys Target.SOK key|one batch"):
        build_rsok_kernel(spec)


def test_a_class_past_the_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="rys.roots stops at N = 5"):
        build_rsok_kernel((3, 2, 2, 2))


@pytest.mark.parametrize("nodes", [2, 6, 3.0])
def test_a_rule_size_outside_its_range_is_refused(nodes) -> None:
    with pytest.raises(ValueError, match="outside 3..5"):
        build_rsok_kernel((1, 1, 1, 1), nodes=nodes)


def test_the_target_is_lifted_on_rys() -> None:
    assert rsok_spec(1, 0, 1, 1).engine is Engine.RYS


@pytest.mark.parametrize("am", [(0, 0, 0, 0), (1, 0, 1, 1), (2, 1, 0, 2)])
def test_the_parameters_are_sok_s(am) -> None:
    k, mmd = build_rsok_kernel(am), build_sok_kernel(am)
    assert tuple(p.name for p in k.params) == params()
    assert k.params == mmd.params
    out = [p for p in k.params if p.intent is Intent.OUT]
    assert [p.name for p in out] == ["X"]


@pytest.mark.parametrize("am", [(0, 0, 0, 0), (1, 0, 1, 1), (2, 1, 0, 2)])
def test_the_scatter_is_three_atomics_per_output_element(am) -> None:
    from felizjueves.hgp.vrr import cartesians
    stmts = list(walk(build_rsok_kernel(am).body))
    adds = [s for s in stmts if isinstance(s, AtomicAdd)]
    na, nb = len(cartesians(am[0])), len(cartesians(am[2]))
    assert len(adds) == 3 * na * nb and all(a.dst.array == "X" for a in adds)
    assert not any(isinstance(s, (WarpReduce, Raw)) for s in stmts)
