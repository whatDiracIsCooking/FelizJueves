"""`kernel_d2dq` and `kernel_d3jab`: the Coulomb energy's third-derivative
kernels (`Target.DQ` at d2, `Target.JAB` at d3, #809), interpreted.

THE WITNESS is `hessian.host_d3` (held to finite differences of
`hessian.host.coulomb_hessian`, test/test_hessian_host_d3.py).

- `d2dq`, PER KET CLASS, every ordered class through (dd) on
  test_kernel_hessian.py's three-atom `SPD` basis: one launch over every
  record against `host_d3.ket_second_derivative_records` (measured
  bitwise; held to 4 eps of the slab's largest entry, the per-axis
  product's association being the one freedom).
- `d3jab`, PER BRA CLASS, the same classes and basis: one launch, `Jp3`,
  `Jk1` and `Jk2` the host's (`gradient.host.coulomb_jp` over the kets,
  `hessian.host.coulomb_dkets` and `host_d3.coulomb_d2kets`), against
  `coulomb_cubic(..., pairs=)` of the class's pairs.
- THE CHAIN: every `J` from the INTERPRETED d0 `[p|q]` kernel
  (`eri.j_coulomb.drive.KernelJP`) -- `Jp3` over the J chain's kets, `Jk1`
  over `hdq`'s output and `Jk2` over `d2dq`'s, each gathered per atom-axis
  (pair) the host's way -- then `d3jab` over every bra class: the whole
  `d3 E_J` of the two-atom s, p basis, against the host.

ROUND-OFF: `|T_kernel - T_host| <= TOL max(scale)`, `TOL = 16 eps`, `scale`
the host's absolute twin (`coulomb_cubic(..., absolute=True)`), as
test_kernel_hessian.py does one order down: measured <= 0.08 eps through
(dd). The chain's `J`s are the plan's recurrence, not `reference.pq`'s:
`CHAIN_TOL = 64 eps`.

TIERS: a class's L is its bra (ket) plus three (two), so `by_l` puts every
class past (pp) (past (sp)) in `slow`.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from test_kernel_hessian import (
    SPD,
    _arrays,
    _bras,
    _case,
    _density,
    _dkets,
    _hdq,
    _ket_classes,
    _kets,
    _lq,
)
from tiers import by_l

from felizjueves.eri.j_coulomb.drive import KernelJP
from felizjueves.gradient import host as gh
from felizjueves.hessian import host_d3
from felizjueves.hessian.kernel_d2dq import (
    KET_COMPONENTS,
    build_d2dq_kernel,
    d2dq_name,
    d2dq_spec,
    n_q2,
)
from felizjueves.hessian.kernel_d3jab import (
    BRA_COMPONENTS,
    OPS3,
    build_d3jab_kernel,
    d3jab_name,
    d3jab_pq1_spec,
    d3jab_pq2_spec,
    d3jab_pq3_spec,
    d3jab_spec,
    launch_shape,
    n_p,
    orderings,
)
from felizjueves.ir import AtomicAdd, Intent, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd.hermite import hermite_order
from felizjueves.mmd.kernel import split
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre
from felizjueves.spec import Operator, Spec, Target

EPS = 2.0 ** -52
TOL = 16 * EPS
D2DQ_TOL = 4 * EPS
CHAIN_TOL = 64 * EPS
LMAX = 2
CLASSES = [(la, lb) for la in range(LMAX + 1) for lb in range(LMAX + 1)]

assert _case("spd") is SPD


def _d2dq(name: str, lc: int, ld: int) -> tuple[dict, np.ndarray]:
    """One interpreted `d2dq` launch over every record of ket class `(lc,
    ld)`: the records and `D2[21, n_rec, n_q2]`."""
    basis, nuclei = _case(name)
    rec = gh.records(basis, nuclei, lc, ld)
    n = len(rec["s_ab"])
    grid, block = launch_shape(n, 3)
    D2 = np.full((21, n, n_q2(lc, ld)), np.nan)  # every element is stored
    D2 = Interpreter(build_d2dq_kernel((lc, ld)),
                     launch=Launch(grid, block, 1)).run(
        n_rec=n, n_ao=basis.n_ao, M=_density(basis.n_ao), D2=D2,
        **_arrays(rec, atoms=False))["D2"]
    return rec, D2


@cache
def _d2kets(name: str, absolute: bool = False):
    basis, nuclei = _case(name)
    return host_d3.coulomb_d2kets(basis, _density(basis.n_ao), nuclei,
                                  absolute=absolute)


def _host_jps(name: str, la: int, lb: int, rec):
    nat = len(_case(name)[1])
    bras = _bras(rec)

    def jp(n, kets):
        return [gh.coulomb_jp(P, z, la + lb + n, kets, one_centre=one_centre)
                for P, z in bras]

    jp3 = np.array(jp(3, _kets(name)))
    jk1 = np.zeros((nat, 3, len(bras), n_p(la, lb, 2)))
    for (C, l), ks in _dkets(name).items():  # noqa: E741
        if ks:
            jk1[C, l] = jp(2, ks)
    jk2 = np.zeros((nat, 3, nat, 3, len(bras), n_p(la, lb, 1)))
    for (C, l, E, m), ks in _d2kets(name).items():  # noqa: E741
        jk2[C, l, E, m] = jp(1, ks)
    return jp3, jk1, jk2


def _chain_jps(name: str, la: int, lb: int, rec):
    """`Jp3`, `Jk1` and `Jk2` from the interpreted `[p|q]` kernel, one ket
    class at a time over `hdq`'s and `d2dq`'s gathered output."""
    nat = len(_case(name)[1])
    bras = _bras(rec)
    jp = KernelJP(boys=boys)
    jp3 = np.zeros((len(bras), n_p(la, lb, 3)))
    by_lq: dict[int, list] = {}
    for k in _kets(name):
        by_lq.setdefault(_lq(len(k.qs)), []).append((k.Q, k.eta, k.dq))
    for lq, kets in sorted(by_lq.items()):
        assert split(d3jab_pq3_spec(la, lb, lq, 0)) == (la + lb + 3, lq)
        jp3 += jp((la + 3, lb), (lq, 0), bras, kets)
    jk1 = np.zeros((nat, 3, len(bras), n_p(la, lb, 2)))
    jk2 = np.zeros((nat, 3, nat, 3, len(bras), n_p(la, lb, 1)))
    for lc, ld in _ket_classes(name):
        lq = lc + ld
        assert split(d3jab_pq2_spec(la, lb, lc, ld)) == (la + lb + 2, lq + 1)
        assert split(d3jab_pq1_spec(la, lb, lc, ld)) == (la + lb + 1, lq + 2)
        krec, D1 = _hdq(name, lc, ld)
        _, D2 = _d2dq(name, lc, ld)
        g1: dict = {}
        g2: dict = {}
        for r in range(len(krec["s_ab"])):
            Q = (krec["p_x"][r], krec["p_y"][r], krec["p_z"][r])
            z = krec["zeta_ab"][r]
            cen = {"A": krec["atom_a"][r], "B": krec["atom_b"][r]}
            for side in (0, 1):
                for l in range(3):  # noqa: E741
                    g1.setdefault((cen["AB"[side]], l), []).append(
                        (Q, z, D1[3 * side + l, r]))
            for n, comp in enumerate(KET_COMPONENTS):
                for (s1, l1), (s2, l2) in orderings(comp):
                    g2.setdefault((cen[s1], l1, cen[s2], l2), []).append(
                        (Q, z, D2[n, r]))
        for (C, l), kets in g1.items():  # noqa: E741
            jk1[C, l] += jp((la + 2, lb), (lq + 1, 0), bras, kets)
        for (C, l, E, m), kets in g2.items():  # noqa: E741
            jk2[C, l, E, m] += jp((la + 1, lb), (lq + 2, 0), bras, kets)
    return jp3, jk1, jk2


def _launch(name: str, la: int, lb: int, T, *, chain: bool = False):
    basis, nuclei = _case(name)
    rec = gh.records(basis, nuclei, la, lb)
    n = len(rec["s_ab"])
    jp3, jk1, jk2 = (_chain_jps if chain else _host_jps)(name, la, lb, rec)
    grid, block = launch_shape(n, 3)
    return Interpreter(build_d3jab_kernel((la, lb)),
                       launch=Launch(grid, block, 1)).run(
        n_rec=n, n_ao=basis.n_ao, n_atom=len(nuclei), n_rows=n, Jp3=jp3,
        Jk1=jk1, Jk2=jk2, M=_density(basis.n_ao), T=T,
        row=np.arange(n, dtype=np.int32), **_arrays(rec))["T"]


def _host(name: str, pairs=None, absolute: bool = False) -> np.ndarray:
    basis, nuclei = _case(name)
    nat = len(nuclei)
    return np.array(host_d3.coulomb_cubic(
        basis, _density(basis.n_ao), nuclei, one_centre=one_centre,
        pairs=pairs, kets=_kets(name), dkets=_dkets(name),
        d2kets=_d2kets(name, absolute), absolute=absolute)).reshape(
            (nat, 3) * 3)


def _zeros(name: str) -> np.ndarray:
    return np.zeros((len(_case(name)[1]), 3) * 3)


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 2, id=f"{c[0]}{c[1]}")
                                 for c in CLASSES])
def test_d2dq_is_the_hosts_second_derivative_densities(cls) -> None:
    basis, _ = _case("spd")
    _, D2 = _d2dq("spd", *cls)
    want = np.array(host_d3.ket_second_derivative_records(
        basis, _density(basis.n_ao), *cls))
    assert D2.shape == want.shape and not np.isnan(D2).any()
    for n in range(21):
        sc = max(np.abs(want[n]).max(), 1e-300)
        assert np.abs(D2[n] - want[n]).max() <= D2DQ_TOL * sc, (cls, n)


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 3, id=f"{c[0]}{c[1]}")
                                 for c in CLASSES])
def test_one_launch_over_the_bra_class_is_the_host_cubic(cls) -> None:
    basis, _ = _case("spd")
    pairs = gh.class_pairs(basis, *cls)
    assert pairs, cls
    T = _launch("spd", *cls, _zeros("spd"))
    want = _host("spd", pairs)
    sc = np.abs(_host("spd", pairs, absolute=True)).max()
    assert sc > 0.0
    err = np.abs(T - want).max()
    assert err <= TOL * sc, f"{cls}: {err / sc / EPS:.2f} eps of scale"


def test_the_chain_through_the_pq_kernel_is_the_coulomb_cubic() -> None:
    name = "pair_sp"
    T = _zeros(name)
    for la, lb in _ket_classes(name):
        T = _launch(name, la, lb, T, chain=True)
    want = _host(name)
    sc = np.abs(_host(name, absolute=True)).max()
    err = np.abs(T - want).max()
    assert err <= CHAIN_TOL * sc, f"{err / sc / EPS:.1f} eps of scale"
    m = 3 * len(_case(name)[1])
    Tm = T.reshape(m, m, m)
    for p in ((1, 0, 2), (0, 2, 1), (2, 1, 0)):
        assert np.abs(Tm - Tm.transpose(p)).max() <= 1e-13 * np.abs(Tm).max()


# --- the kernels' shape -------------------------------------------------------


def test_the_keys_the_names_and_the_pq_classes() -> None:
    assert d3jab_spec(2, 1).key() == "coulomb/d3/(2,1)/b1/jab/literal"
    assert d2dq_spec(2, 1).key() == "coulomb/d2/(2,1)/b1/dq/literal"
    assert d3jab_name((2, 1)) == build_d3jab_kernel((2, 1)).name == "d3jab_21"
    assert d2dq_name((1, 0)) == build_d2dq_kernel((1, 0)).name == "d2dq_10"
    for pqs, want in ((d3jab_pq3_spec(2, 1, 1, 0), (6, 1)),
                      (d3jab_pq2_spec(2, 1, 1, 0), (5, 2)),
                      (d3jab_pq1_spec(2, 1, 1, 0), (4, 3))):
        assert pqs.target is Target.J and pqs.derivative_order == 0
        assert split(pqs) == want
    assert [n_p(2, 1, n) for n in (1, 2, 3)] == [
        len(hermite_order(L)) for L in (4, 5, 6)]
    assert n_q2(1, 1) == len(hermite_order(4))
    assert [len(BRA_COMPONENTS[n]) for n in (1, 2, 3)] == [6, 21, 56]
    assert len(KET_COMPONENTS) == 21 and len(OPS3) == 10
    assert list(KET_COMPONENTS) == list(host_d3.components(2))
    assert list(BRA_COMPONENTS[3]) == list(host_d3.components(3))


def test_the_wrong_keys_are_refused() -> None:
    with pytest.raises(ValueError, match="not a d3 Target.JAB key"):
        build_d3jab_kernel(Spec(Operator.COULOMB, 2, (1, 0), Target.JAB))
    with pytest.raises(ValueError, match="not a d2 Target.DQ key"):
        build_d2dq_kernel(Spec(Operator.COULOMB, 1, (1, 0), Target.DQ))
    with pytest.raises(ValueError):
        Spec(Operator.COULOMB, 4, (1, 0), Target.JAB)


def test_the_parameters_and_the_one_output() -> None:
    k = build_d3jab_kernel((1, 2))
    assert [p.name for p in k.params] == [
        "n_rec", "n_ao", "n_atom", "n_rows", "zeta_ab", "XPA", "XPB", "s",
        "ea_bra", "eb_ket", "off_a", "off_b", "row", "atom_a", "atom_b",
        "Jp3", "Jk1", "Jk2", "M", "T"]
    assert [p.name for p in k.params if p.intent is Intent.OUT] == ["T"]
    shapes = {p.name: p.shape for p in k.params}
    assert shapes["Jp3"][1].value == n_p(1, 2, 3)
    assert shapes["Jk1"][3].value == n_p(1, 2, 2)
    assert shapes["Jk2"][5].value == n_p(1, 2, 1)
    adds = [s for s in walk(k.body) if isinstance(s, AtomicAdd)]
    assert adds and all(a.dst.array == "T" for a in adds)

    d = build_d2dq_kernel((1, 2))
    assert [p.name for p in d.params] == [
        "n_rec", "n_ao", "zeta_ab", "XPA", "XPB", "s", "ea_bra", "eb_ket",
        "off_a", "off_b", "M", "D2"]
    assert [p.name for p in d.params if p.intent is Intent.OUT] == ["D2"]
    assert {p.name: p.shape for p in d.params}["D2"][2].value == n_q2(1, 2)
    assert not any(isinstance(s, AtomicAdd) for s in walk(d.body))
