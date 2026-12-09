"""`kernel_d3kx`: the exchange energy's third-derivative kernel (`Target.K`
at d3, #809), interpreted.

THE WITNESS is `hessian.host_d3.exchange_cubic` (held to finite differences
of `hessian.host.exchange_hessian`, test/test_hessian_host_d3.py). The two
share the records and the rule and nothing of the arithmetic's order: the
host differentiates `E^{ac}` and `E^{bd}` before the fold and runs
`reference.pq`'s `[r]^(0)`; the kernel composes the rule on the shifted
rows at run time and runs the plan's recurrence three bra orders up
(`d3kx_pq_spec`).

- PER CLASS, one launch over every ordered bra record of `(la, lc)`
  against every ordered ket record of `(lb, ld)`, the kets grouped by atom
  pair (`hessian.host.exchange_hessian_records`), against
  `exchange_cubic(quartets=gradient.host.class_quartets)`: every K class
  with every shell s or p on test_gradient_host.py's two-atom s, p basis
  (by `tiers.by_l` on the raised `L + 3`: all but five `slow`; (pp|pp)
  ~200 s interpreted).
- (dd|dd), and the mixed (dp|pd), on test_hkx_device.py's TRI_SPDF: one
  bra pair `(l_a on A, l_c on B)` against one ket pair `(l_b on B, l_d on
  C)`, three centres, every term live (`slow`).
- LANES: one lane and four give the same `T` to round-off.

ROUND-OFF: `|T_kernel - T_host| <= TOL max(scale)`, `TOL = 16 eps`, `scale`
the host's `absolute=True` twin. Measured <= 0.25 eps of the scale through
(pp|pp).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from test_gradient_host import PAIR_SP
from test_hkx_device import TRI_SPDF, _tri_density
from test_hkx_device import _pairs as _tri_pairs
from tiers import by_l

from felizjueves.gradient import host as gh
from felizjueves.hessian import host, host_d3
from felizjueves.hessian.kernel_d3kx import (
    PARAMS,
    arrangements,
    build_d3kx_kernel,
    d3kx_name,
    d3kx_pq_spec,
    d3kx_spec,
    launch_shape,
)
from felizjueves.ir import AtomicAdd, Intent, WarpReduce, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd.kernel import split
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre
from felizjueves.spec import Operator, Spec, Target

EPS = 2.0 ** -52
TOL = 16 * EPS


@cache
def _density(n: int) -> np.ndarray:
    X = np.random.default_rng(11).standard_normal((n, n))
    return X @ X.T / n


def _run(basis, nuclei, am, D, *, lanes: int = 4, bra_pairs=None,
         ket_pairs=None) -> np.ndarray:
    kw = {} if bra_pairs is None else dict(bra_pairs=bra_pairs,
                                          ket_pairs=ket_pairs)
    bra, ket, seg = host.exchange_hessian_records(basis, nuclei, am, **kw)
    arrays = {k: np.array(v, dtype=np.int32
                          if k.startswith(("off", "atom", "seg"))
                          else np.float64)
              for k, v in {**bra, **ket, **seg}.items()}
    n_bra, n_ket = len(bra["s_ac"]), len(ket["s_bd"])
    n = len(nuclei)
    grid, block = launch_shape(n_bra, lanes)
    return Interpreter(build_d3kx_kernel(am), launch=Launch(grid, block, lanes),
                       boys=boys).run(
        n_bra=n_bra, n_ket=n_ket, n_seg=len(seg["seg_b"]), n_ao=basis.n_ao,
        n_atom=n, M=D, T=np.zeros((n, 3) * 3), **arrays)["T"]


def _host(basis, nuclei, D, quartets, absolute: bool = False) -> np.ndarray:
    n = len(nuclei)
    return np.array(host_d3.exchange_cubic(
        basis, D, nuclei, one_centre=one_centre, quartets=quartets,
        absolute=absolute)).reshape((n, 3) * 3)


def _check(T, want, twin, am) -> None:
    sc = float(np.abs(twin).max())
    assert sc > 0.0 and float(np.abs(want).max()) > 1e-4 * sc, am
    err = float(np.abs(T - want).max())
    assert err <= TOL * sc, f"{am}: {err / sc / EPS:.2f} eps of scale"


def _classes(lmax: int):
    r = range(lmax + 1)
    return [(a, b, c, d) for a in r for b in r for c in r for d in r]


@pytest.mark.parametrize("am", [by_l(am, sum(am) + 3, id=d3kx_name(am))
                                for am in _classes(1)])
def test_one_launch_over_the_class_is_the_host_cubic(am) -> None:
    basis, nuclei = PAIR_SP
    D = _density(basis.n_ao)
    q = gh.class_quartets(basis, am)
    assert q, am
    _check(_run(basis, nuclei, am, D), _host(basis, nuclei, D, q),
           _host(basis, nuclei, D, q, absolute=True), am)


@pytest.mark.parametrize("am", [by_l(am, sum(am) + 3, id=d3kx_name(am))
                                for am in ((2, 2, 2, 2), (2, 1, 1, 2))])
def test_one_quartet_at_d_is_the_host_cubic(am) -> None:
    basis, nuclei = TRI_SPDF
    bras, kets = _tri_pairs(am)
    bras, kets = bras[:1], kets[:1]
    D = _tri_density()
    T = _run(basis, nuclei, am, D, bra_pairs=bras, ket_pairs=kets)
    q = [bras[0] + kets[0]]
    _check(T, _host(basis, nuclei, D, q),
           _host(basis, nuclei, D, q, absolute=True), am)


def test_the_lanes_agree() -> None:
    basis, nuclei = PAIR_SP
    D = _density(basis.n_ao)
    am = (0, 0, 0, 0)
    one, four = (_run(basis, nuclei, am, D, lanes=n) for n in (1, 4))
    assert np.abs(one - four).max() <= 4 * EPS * np.abs(one).max()


# --- the kernel's shape -------------------------------------------------------


def test_the_key_the_name_and_the_pq_class() -> None:
    assert d3kx_spec(2, 1, 0, 1).key() == "coulomb/d3/(2,1|0,1)/b1/k/literal"
    assert d3kx_name((2, 1, 0, 1)) == "d3kx_21_01"
    assert build_d3kx_kernel((0, 1, 0, 0)).name == "d3kx_01_00"
    pq = d3kx_pq_spec(1, 0, 1, 1)
    assert pq.target is Target.K and pq.derivative_order == 0
    assert sum(split(pq)) == 3 + 3
    with pytest.raises(ValueError, match="not a d3 Target.K key"):
        build_d3kx_kernel(Spec(Operator.COULOMB, 2, (1, 0, 0, 0), Target.K))
    with pytest.raises(ValueError):
        Spec(Operator.COULOMB, 4, (1, 0, 0, 0), Target.K)


def test_the_arrangements_reach_every_ordering_once() -> None:
    assert sorted(arrangements("AAC")) == sorted(
        set(arrangements("AAC")))
    assert len(arrangements("AAC")) == 3 and len(arrangements("AAA")) == 1
    assert len(arrangements("AC")) == 2


def test_the_parameters_the_one_output_and_the_rolled_scatter() -> None:
    k = build_d3kx_kernel((1, 1, 0, 1))
    assert tuple(p.name for p in k.params) == PARAMS
    assert [p.name for p in k.params if p.intent is Intent.OUT] == ["T"]
    stmts = list(walk(k.body))
    adds = [s for s in stmts if isinstance(s, AtomicAdd)]
    assert adds and all(a.dst.array == "T" for a in adds)
    assert len(adds) < 64  # rolled: not one per canonical component
    assert any(isinstance(s, WarpReduce) for s in stmts)
