"""The F12 operators on the HGP engine (#816): `(P|Q)` and `(mn|P)` of the
Yukawa `exp(-g r12)/r12` and the Slater `exp(-g r12)`, interpreted.

THE KEYS. `Operator.YUKAWA` / `Operator.SLATER` on `Target.METRIC` /
`Target.ERI3` at derivative order 0, engine HGP; every other pairing is
refused with its reason, and every Coulomb key, kernel and IR is unchanged
(`COULOMB_IR_SHA256`: the 24 `hmetric_` / `heri3_` kernels through d,
hashed by `repr` before this issue and after).

THE WITNESSES. There is no libcint oracle (PySCF's `libcgto` carries none
of `int2e_stg` / `int2e_yp`; libcint needs `WITH_F12`). So:

- THE HOST is `eri.density_fit.metric` / `eri3` with
  `reference.pq.operator_pq` injected -- the MMD route with the fundamental
  swapped, its `G_m` from the 40-digit route (`rys.yukawa_exact`), the Slater
  difference formed in decimal.
- THE HOST IS HELD TO: the Coulomb host at `g = 0` (Yukawa), a fourth-order
  central difference in `g` of the Yukawa host (Slater `= -d/dg` Yukawa),
  and the s-shell closed forms in `erfc` for both operators.
- THE KERNELS are held to the host at two `g` (0.9 and its double, the
  `[[f12, T], f12]` pair) with `rys.yukawa.moments` injected, element by
  element, `|X - host| <= ULPS * eps * scale`, `scale` the host's own
  absolute-value twin over the F12 tower twin (`_tower`, the Coulomb
  suite's `pq_tower` with `|[0]^(m)|` of the operator): `YUKAWA_ULPS = 16`
  (the HGP DF suite's bar; measured worst 7.75), `SLATER_ULPS = 128`
  (measured worst 54.3: the fp64 `G_(m-1) - G_m` of the
  boundary-value branch near `U = 3` loses a digit, `test_yukawa.py`); and
  the Yukawa kernel at `g = 0` to the Coulomb kernel (`fj_yukawa` at `U =
  0` is `F_m`, round-off, not bitwise).

SCOPE: s and p shells (`HGP_DF_L_MAX = 1`), the Coulomb suite's bases.
Nothing compiles, nothing launches (`test_emit_hgp_f12.py` compiles).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
import test_kernel_hgp_df as th
import test_kernel_metric as tm

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.density_fit import eri3 as host3
from felizjueves.eri.density_fit import metric as host
from felizjueves.eri.density_fit.eri3_drive import eri3_tensor_kernel
from felizjueves.eri.density_fit.kernel_hgp import (
    G_PARAM,
    build_heri3_kernel,
    build_hmetric_kernel,
    heri3_name,
    heri3_spec,
    hmetric_name,
    hmetric_spec,
)
from felizjueves.eri.density_fit.metric_drive import metric_matrix_kernel
from felizjueves.ir import Boys, Yukawa, walk
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import operator_fundamental, operator_pq
from felizjueves.reference.pq import pq as coulomb_pq
from felizjueves.rys.yukawa import moments
from felizjueves.spec import (
    F12_OPERATORS,
    Engine,
    Operator,
    Spec,
    Target,
)

EPS = 2.0 ** -52
YUKAWA_ULPS, SLATER_ULPS = 16, 128
ULPS = {Operator.YUKAWA: YUKAWA_ULPS, Operator.SLATER: SLATER_ULPS}
GS = (0.9, 1.8)  # g and 2g: f12 / r12 and f12^2, [[f12, T], f12]
HGP = Engine.HGP
COULOMB_IR_SHA256 = (
    "f6a491c06c904320527c406ebb7612a55ec58885091c597e552b77691cfff0a9")

AUX, BASIS, BASIS_AUX = th.AUX, th.BASIS, th.BASIS_AUX
METRIC, ERI3 = th.METRIC, th.ERI3


# --- the keys ------------------------------------------------------------------


def test_the_f12_keys_and_their_refusals() -> None:
    for op in F12_OPERATORS:
        assert hmetric_spec(1, 1, op).key() == f"{op}/d0/(1,1)/b1/metric.hgp/literal"
        assert heri3_spec(0, 1, 1, op).key() == f"{op}/d0/(0,1|1)/b1/eri3.hgp/literal"
        with pytest.raises(ValueError, match="density-fitted only"):
            Spec(op, 0, (0, 0, 0, 0), Target.J)
        with pytest.raises(ValueError, match="density-fitted only"):
            Spec(op, 0, (0, 0), Target.S)
        with pytest.raises(ValueError, match="derivative order 0 only"):
            Spec(op, 1, (0, 1), Target.METRIC, engine=HGP)
        # MMD takes them since #815 (test_kernel_f12.py); Rys is #814's
        with pytest.raises(ValueError, match="#814"):
            Spec(op, 0, (0, 1), Target.METRIC, engine=Engine.RYS)
    assert hmetric_spec(1, 1).key() == "coulomb/d0/(1,1)/b1/metric.hgp/literal"
    with pytest.raises(ValueError, match="built from operator"):
        Spec(Operator.OVERLAP, 0, (0, 1), Target.METRIC)


def _coulomb_kernels():
    out = [build_hmetric_kernel((p, q)) for p in range(3) for q in range(p, 3)]
    out += [build_heri3_kernel((a, b, p)) for a in range(3)
            for b in range(a, 3) for p in range(3)]
    return out


def test_every_coulomb_kernel_is_byte_identical() -> None:
    ks = _coulomb_kernels()
    h = hashlib.sha256()
    for k in ks:
        h.update(repr(k).encode())
        assert not any(isinstance(s, Yukawa) for s in walk(k.body))
        assert G_PARAM not in {p.name for p in k.params}
    assert len(ks) == 24 and h.hexdigest() == COULOMB_IR_SHA256


@pytest.mark.parametrize("op", F12_OPERATORS, ids=str)
def test_an_f12_kernel_is_the_coulomb_one_with_g_and_its_seed(op) -> None:
    letter = "y" if op is Operator.YUKAWA else "s"
    for cls, build, spec, name in (
            ((1, 1), build_hmetric_kernel, hmetric_spec, hmetric_name),
            ((0, 1, 1), build_heri3_kernel, heri3_spec, heri3_name)):
        k, c = build(spec(*cls, op)), build(cls)
        assert k.name == name(spec(*cls, op)) == "h" + letter + c.name[1:]
        names = [p.name for p in k.params]
        coul = [p.name for p in c.params]
        n = sum(1 for p in c.params if not p.array)  # the counts
        assert names == [*coul[:n], G_PARAM, *coul[n:]]
        assert not any(isinstance(s, Boys) for s in walk(k.body))
        fills = [s for s in walk(k.body) if isinstance(s, Yukawa)]
        assert len(fills) == 1 and fills[0].slater is (op is Operator.SLATER)


# --- the host and what it is held to -------------------------------------------


def _tower(operator: str, g: float):
    """`test_kernel_metric.pq_tower` with the F12 fundamental: the raising
    recursion over `|X_d|` and `|[0]^(m)|`, the yardstick that sees the
    cancellation inside the tower (that docstring says why the per-target
    `|[t+tau]|` is unsound)."""

    def twin(p, q, R, theta):
        X = tuple(abs(x) for x in R)
        memo: dict = {}

        def tower(r, m):
            if any(x < 0 for x in r):
                return 0.0
            if (r, m) not in memo:
                if r == (0, 0, 0):
                    v = abs(operator_fundamental(m, R, theta,
                                                 operator=operator, g=g))
                else:
                    d = next(k for k in range(3) if r[k] > 0)
                    r1 = list(r)
                    r1[d] -= 1
                    r2 = list(r1)
                    r2[d] -= 1
                    v = (r1[d] * tower(tuple(r2), m + 1)
                         + X[d] * tower(tuple(r1), m + 1))
                memo[r, m] = v
            return memo[r, m]

        return tower(tuple(a + b for a, b in zip(p, q, strict=True)), 0)

    return twin


def _metric_host(aux: Basis, pq, twin=None):
    n = aux.n_ao
    W, S = [[0.0] * n for _ in range(n)], [[0.0] * n for _ in range(n)]
    for c in host.metric_classes(aux):
        for k, (p, q) in enumerate(c.pairs):
            b = host.metric_block_and_scale(aux.shells[p], aux.shells[q],
                                            pq=pq)[0]
            sc = host.metric_block_and_scale(aux.shells[p], aux.shells[q],
                                             pq=twin or pq)[1]
            host.place_staged(c, k, b, W)
            host.place_staged(c, k, sc, S)
    return np.array(W), np.array(S)


def _eri3_host(basis: Basis, aux: Basis, pq, twin=None):
    n, na = basis.n_ao, aux.n_ao
    W = [[[0.0] * na for _ in range(n)] for _ in range(n)]
    S = [[[0.0] * na for _ in range(n)] for _ in range(n)]
    sh, ash = basis.shells, aux.shells
    for c in host3.eri3_classes(basis, aux):
        for k, (a, b, p) in enumerate(c.cells):
            host3.place_staged(c, k, host3.class_block(c, k, pq=pq), W)
            host3.place_staged(c, k, host3.eri3_block_and_scale(
                sh[a], sh[b], ash[p], pq=twin or pq)[1], S)
    return np.array(W), np.array(S)


def test_the_yukawa_host_at_g_zero_is_the_coulomb_host() -> None:
    W, _ = _metric_host(AUX, operator_pq("yukawa", 0.0))
    C, _ = _metric_host(AUX, coulomb_pq)
    assert np.array_equal(W, C)


@pytest.mark.parametrize("g", GS)
def test_the_slater_host_is_minus_d_dg_of_the_yukawa_host(g) -> None:
    h = 1e-3
    Y = {d: _metric_host(AUX, operator_pq("yukawa", g + d * h))[0]
         for d in (-2, -1, 1, 2)}
    deriv = (Y[-2] - 8 * Y[-1] + 8 * Y[1] - Y[2]) / (12 * h)
    S, _ = _metric_host(AUX, operator_pq("slater", g))
    err = np.max(np.abs(S + deriv)) / np.max(np.abs(S))
    print(f"\nSlater vs -dY/dg, g = {g}: {err:.2e} of max")
    assert err <= 1e-10


def _ss(a: float, b: float, R: float) -> tuple[Basis, float, float]:
    """Two unnormalised s primitives `exp(-a r^2)`, `exp(-b r^2)`, `R`
    apart on z, their pair factor and `rho`."""
    aux = Basis((Shell(0, (0.0, 0.0, 0.0), (a,), (1.0,)),
                 Shell(0, (0.0, 0.0, R), (b,), (1.0,))))
    pair = (math.pi / a) ** 1.5 * (math.pi / b) ** 1.5
    return aux, pair, a * b / (a + b)


@pytest.mark.parametrize("a, b, R, g", [(0.8, 1.3, 0.7, 1.1),
                                        (2.5, 0.4, 1.9, 0.6),
                                        (1.0, 1.0, 0.3, 2.4)])
def test_the_s_shell_closed_forms(a, b, R, g) -> None:
    """`(s|s)` in `erfc` (re-derived, #816): with `beta = g / (2 sqrt rho)`
    and `x = sqrt(rho) R`, Yukawa `= pair / (2R) [e^(U - gR) erfc(beta -
    x) - e^(U + gR) erfc(beta + x)]`, `U = beta^2`; Slater, its `-d/dg`, `=
    -pair / (2R) [(g/(2 rho) - R) e^(U - gR) erfc(beta - x) - (g/(2 rho) + R)
    e^(U + gR) erfc(beta + x)]` (the Gaussian terms cancel)."""
    aux, pair, rho = _ss(a, b, R)
    beta, x = g / (2 * math.sqrt(rho)), math.sqrt(rho) * R
    U = beta * beta
    lo = math.exp(U - g * R) * math.erfc(beta - x)
    hi = math.exp(U + g * R) * math.erfc(beta + x)
    yuk = pair / (2 * R) * (lo - hi)
    w = g / (2 * rho)
    sla = -pair / (2 * R) * ((w - R) * lo - (w + R) * hi)
    for op, want in (("yukawa", yuk), ("slater", sla)):
        M = host.metric_matrix(aux, pq=operator_pq(op, g))
        assert M[0][1] == pytest.approx(want, rel=1e-13), op
        k = metric_matrix_kernel(aux, boys=boys, engine=HGP,
                                 operator=Operator(op), g=g, yukawa=moments)
        assert k.M[0, 1] == pytest.approx(want, rel=1e-13), op


# --- the kernels against the host ----------------------------------------------


def _check(X, want, scale, ulps, label):
    err = np.abs(X - want)
    pos = scale > 0
    worst = float(np.max(err[pos] / (EPS * scale[pos])))
    print(f"\n{label}: worst {worst:.2f} eps scale")
    assert np.all(err <= ulps * EPS * scale), label


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("op", F12_OPERATORS, ids=str)
def test_the_metric_kernels_agree_with_the_host(op, g) -> None:
    run = metric_matrix_kernel(AUX, boys=boys, engine=HGP, operator=op, g=g,
                               yukawa=moments, threads=3)
    assert set(run.ran) == set(METRIC)
    want, scale = _metric_host(AUX, operator_pq(op.value, g),
                               _tower(op.value, g))
    _check(run.M, want, scale, ULPS[op], f"h{op} metric, g = {g}")
    assert np.array_equal(run.M, run.M.T)


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("op", F12_OPERATORS, ids=str)
def test_the_eri3_kernels_agree_with_the_host(op, g) -> None:
    run = eri3_tensor_kernel(BASIS, BASIS_AUX, boys=boys, engine=HGP,
                             operator=op, g=g, yukawa=moments, threads=3)
    assert set(run.ran) == set(ERI3)
    want, scale = _eri3_host(BASIS, BASIS_AUX, operator_pq(op.value, g),
                             _tower(op.value, g))
    _check(run.T, want, scale, ULPS[op], f"h{op} eri3, g = {g}")
    assert np.array_equal(run.T, run.T.transpose(1, 0, 2))


def test_the_yukawa_kernels_at_g_zero_are_the_coulomb_kernels() -> None:
    y = metric_matrix_kernel(AUX, boys=boys, engine=HGP,
                             operator=Operator.YUKAWA, g=0.0, yukawa=moments)
    c = metric_matrix_kernel(AUX, boys=boys, engine=HGP)
    _, scale, _ = tm._host(AUX, set(METRIC))
    _check(y.M, c.M, scale, YUKAWA_ULPS, "hymetric at g = 0 vs hmetric")
    y3 = eri3_tensor_kernel(BASIS, BASIS_AUX, boys=boys, engine=HGP,
                            operator=Operator.YUKAWA, g=0.0, yukawa=moments)
    c3 = eri3_tensor_kernel(BASIS, BASIS_AUX, boys=boys, engine=HGP)
    rel = np.max(np.abs(y3.T - c3.T)) / np.max(np.abs(c3.T))
    print(f"\nhyeri3 at g = 0 vs heri3: {rel:.2e} of max")
    assert rel <= 1e-15


def test_an_f12_kernel_needs_its_evaluator_and_its_engine() -> None:
    from felizjueves.ir.interp import InterpError
    with pytest.raises(InterpError, match="yukawa="):
        metric_matrix_kernel(AUX, boys=boys, engine=HGP,
                             operator=Operator.SLATER, g=1.0)
    # MMD takes an F12 operator since #815; Rys does not yet (#814)
    with pytest.raises(ValueError, match="F12 operator"):
        metric_matrix_kernel(AUX, boys=boys, engine=Engine.RYS,
                             operator=Operator.YUKAWA, g=1.0, yukawa=moments)
