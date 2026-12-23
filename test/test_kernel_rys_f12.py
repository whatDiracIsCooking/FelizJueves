"""The F12 twins of the Rys DF kernels (#814): the Yukawa and Slater metric
`(P|Q)` (`rymetric_` / `rsmetric_`) and `(mn|P)` (`ryeri3_` / `rseri3_`),
interpreted.

THE HOST is #816's: the MMD route on `reference.pq` with the fundamental
swapped (`reference.pq.operator_pq`, `G_m` from `rys.yukawa_exact` in
decimal). THERE IS NO LIBCINT ORACLE FOR F12; besides #816's own checks it
is held here three ways:

1. Yukawa at `g = 0` against the Coulomb host (`reference.pq.pq`) and,
   through it, libcint's `int2c2e_cart` on the tracked jkfit set;
2. Slater against a central difference in `g` of the Yukawa host (`Slater =
   -d/dg Yukawa`), to the difference's own `h^2` error;
3. the s-shell metric against the `erfc` closed form: on unit s primitives
   only the fundamental differs from Coulomb's, so `Yukawa / Coulomb =
   G_0(T, U) / F_0(T)`.

THE KERNELS run through the Coulomb Rys adapters (`metric_drive`,
`eri3_drive`, `engine=Engine.RYS`) with `operator=`, `g=` and the fp64 F12 rule
`rys.roots.roots_weights_f12` injected as `rys_f12=` (the device routine's
own operation order, test_rys_f12.py). THE BOUND, per element, is the
Coulomb Rys twins' `16 eps` of a tower-twin scale (`f12_tower`, the
Coulomb `pq_tower` over `|[0]^(m)|` of the operator) times `KAPPA`, the
F12 rule's condition factor `1 + U + psi_max`, allowed as 4 -- the rule's
weights carry `1.4e-14 kappa` (rys.roots' F12 section) where the Coulomb
rule's carry a few eps. Measured worst at writing 19.50 eps scale,
Yukawa (s|f) at g = 2.2, against the bound's 64.
Both operators, `g = 1.1` and `g = 2.2` (a `2g` pair). Yukawa at `g = 0`
is the Coulomb Rys kernel BITWISE (the rule hands `U = 0` to `fj_rys`).

SCOPE: every metric class `lP + lQ <= tiers.FAST_L_MAX` on the MMD tests'
synthetic basis, and every `(mn|P)` class `la + lb + lP <= 4` on theirs
(all fast, `tiers.by_l`; the whole file runs in ~20 s on 4 workers),
and the Coulomb IR / text pin (~3 s). Nothing compiles, nothing launches.
"""

from __future__ import annotations

import hashlib
import math
from functools import cache

import numpy as np
import pytest
import test_kernel_eri3 as te
import test_kernel_metric as tm
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.emit import cuda, hip
from felizjueves.eri.density_fit import eri3 as he
from felizjueves.eri.density_fit import eri3_drive, kernel_hgp, metric_drive
from felizjueves.eri.density_fit import metric as hm
from felizjueves.eri.density_fit.eri3_drive import eri3_tensor_kernel
from felizjueves.eri.density_fit.kernel_hgp import build_heri3_kernel, heri3_spec
from felizjueves.eri.density_fit.kernel_reri3 import (
    build_reri3_kernel,
    reri3_name,
    reri3_spec,
)
from felizjueves.eri.density_fit.kernel_rmetric import (
    build_rmetric_kernel,
    rmetric_name,
    rmetric_spec,
)
from felizjueves.eri.density_fit.metric_drive import metric_matrix_kernel
from felizjueves.ir import Boys, Param, Rys, RysF12, Scalar, walk
from felizjueves.performance.device import by_name
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import operator_fundamental, operator_pq
from felizjueves.reference.pq import pq as coulomb_pq
from felizjueves.rys.roots import n_roots, roots_weights, roots_weights_f12
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52
TOL_ULPS = 16
KAPPA = 4.0  # the condition allowance; measured worst 19.5 eps, under 16 x 4
RYS = Engine.RYS
Y, S = Operator.YUKAWA, Operator.SLATER
OPS = (Y, S)
GS = (1.1, 2.2)

METRIC_CLASSES = [(a, b) for a in range(5) for b in range(a, 5) if a + b <= 4]
ERI3_CLASSES = te.CLASSES


def _param(c):
    return by_l(c, sum(c), id="".join(map(str, c)))


# --- the scale ------------------------------------------------------------------


@cache
def f12_tower(op: str, g: float):
    """`test_kernel_metric.pq_tower` over the operator's fundamental."""

    def tower_pq(p, q, R, theta):
        X = tuple(abs(x) for x in R)

        @cache
        def tower(r, m):
            if any(x < 0 for x in r):
                return 0.0
            if r == (0, 0, 0):
                return abs(operator_fundamental(m, R, theta, operator=op, g=g))
            d = next(k for k in range(3) if r[k] > 0)
            r1 = list(r)
            r1[d] -= 1
            r2 = list(r1)
            r2[d] -= 1
            return (r1[d] * tower(tuple(r2), m + 1)
                    + X[d] * tower(tuple(r1), m + 1))

        return tower((p[0] + q[0], p[1] + q[1], p[2] + q[2]), 0)

    return tower_pq


# --- the hosts ------------------------------------------------------------------


def _metric_host(basis, ran, pq, spq):
    n = basis.n_ao
    want, scale = [[0.0] * n for _ in range(n)], [[0.0] * n for _ in range(n)]
    owned = np.zeros((n, n), bool)
    for c in hm.metric_classes(basis):
        if (c.lP, c.lQ) not in ran:
            continue
        for k, (p, q) in enumerate(c.pairs):
            blk = hm.class_block(c, k, pq=pq)
            sc = hm.metric_block_and_scale(basis.shells[p], basis.shells[q],
                                           pq=spq)[1]
            hm.place_staged(c, k, blk, want)
            hm.place_staged(c, k, np.array(sc), scale)
            op, oq = c.off_p[k], c.off_q[k]
            owned[op:op + len(blk), oq:oq + len(blk[0])] = True
    return np.array(want), np.array(scale), owned | owned.T


def _eri3_host(basis, aux, ran, pq, spq):
    n, naux = basis.n_ao, aux.n_ao
    want = [[[0.0] * naux for _ in range(n)] for _ in range(n)]
    scale = [[[0.0] * naux for _ in range(n)] for _ in range(n)]
    owned = [[[0.0] * naux for _ in range(n)] for _ in range(n)]
    sh, ash = basis.shells, aux.shells
    for c in he.eri3_classes(basis, aux):
        if (c.la, c.lb, c.lP) not in ran:
            continue
        for k, (a, b, p) in enumerate(c.cells):
            blk = he.class_block(c, k, pq=pq)
            he.place_staged(c, k, blk, want)
            he.place_staged(c, k, he.eri3_block_and_scale(
                sh[a], sh[b], ash[p], pq=spq)[1], scale)
            he.place_staged(c, k, [[[1.0] * len(r) for r in pl] for pl in blk],
                            owned)
    return np.array(want), np.array(scale), np.array(owned) == 1.0


def _check(X, want, scale, owned, label):
    err = np.abs(X - want)
    pos = owned & (scale > 0)
    worst = float(np.max(err[pos] / (EPS * scale[pos]))) if pos.any() else 0.0
    print(f"\n{label}: worst {worst:.2f} eps scale (bound "
          f"{TOL_ULPS * KAPPA:.0f})")
    assert np.all(err[owned] <= TOL_ULPS * KAPPA * EPS * scale[owned]), label
    assert np.all(X[~owned] == 0.0)


def _metric(basis, classes, op, g):
    return metric_matrix_kernel(basis, boys=boys, classes=classes, threads=3,
                                engine=RYS, rys=roots_weights, operator=op, g=g,
                                rys_f12=roots_weights_f12)


def _eri3(basis, aux, classes, op, g):
    return eri3_tensor_kernel(basis, aux, boys=boys, classes=classes,
                              threads=3, engine=RYS, rys=roots_weights,
                              operator=op, g=g, rys_f12=roots_weights_f12)


# --- the host, held -------------------------------------------------------------


def test_the_yukawa_host_at_g_zero_is_the_coulomb_host_and_libcints() -> None:
    aux = tm._aux()
    keep = [k for k, s in enumerate(aux.shells) if s.l <= 1]
    sub = Basis(tuple(aux.shells[k] for k in keep))
    rows = [aux.offsets[k] + a for k in keep
            for a in range(aux.shells[k].n_cart)]
    y = np.array(hm.metric_matrix(sub, pq=operator_pq("yukawa", 0.0)))
    c = np.array(hm.metric_matrix(sub, pq=coulomb_pq))
    ref = tm._ms().metric[np.ix_(rows, rows)]
    big = float(np.max(np.abs(tm._ms().metric)))
    assert float(np.max(np.abs(y - c))) <= 1e-14 * float(np.max(np.abs(c)))
    assert float(np.max(np.abs(y - ref))) <= 1e-12 * big


@pytest.mark.parametrize("g", GS)
def test_slater_is_minus_the_g_derivative_of_yukawa(g) -> None:
    b = Basis(tm.SYNTHETIC.shells[:4])
    h = 1e-4

    def yuk(gg):
        return np.array(hm.metric_matrix(b, pq=operator_pq("yukawa", gg)))

    d = -(yuk(g + h) - yuk(g - h)) / (2 * h)
    s = np.array(hm.metric_matrix(b, pq=operator_pq("slater", g)))
    worst = float(np.max(np.abs(d - s))) / float(np.max(np.abs(s)))
    print(f"\nSlater vs -dY/dg (h = {h}): {worst:.2e} of max|S|")
    assert worst <= 1e-7  # the difference's h^2 error, ~1e-9 measured


def _erfcx(z: float) -> float:
    return math.exp(z * z) * math.erfc(z)


@pytest.mark.parametrize("g", (*GS, 9.0))
@pytest.mark.parametrize("r", (0.0, 0.6, 2.5))
def test_the_s_shell_metric_is_the_erfc_closed_form(g, r) -> None:
    a, b = 0.9, 1.7
    shells = (Shell(0, (0.0, 0.0, 0.0), (a,), (1.0,)),
              Shell(0, (0.0, 0.0, r), (b,), (1.0,)))
    yk = hm.metric_block(*shells, pq=operator_pq("yukawa", g))[0][0]
    co = hm.metric_block(*shells, pq=coulomb_pq)[0][0]
    rho = a * b / (a + b)
    T, U = rho * r * r, g * g / (4 * rho)
    al, be = math.sqrt(T), math.sqrt(U)
    if T == 0.0:
        # G_0(0, U) = INT_0^1 exp(-U(1-t^2)/t^2) dt = 1 - sqrt(pi U) erfcx(sqrt U)
        g0 = 1.0 - math.sqrt(math.pi * U) * _erfcx(be)
        f0 = 1.0
    else:
        g0 = (math.sqrt(math.pi) / (4 * al) * math.exp(-T)
              * (_erfcx(be - al) - _erfcx(be + al)))
        f0 = math.sqrt(math.pi) / (2 * al) * math.erf(al)
    assert abs(yk / co - g0 / f0) <= 1e-13 * (1 + U) * g0 / f0, (g, r)


# --- the kernels ----------------------------------------------------------------


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("cls", [_param(c) for c in METRIC_CLASSES])
def test_the_metric_twin_agrees_with_the_host(cls, op, g) -> None:
    run = _metric(tm.SYNTHETIC, {cls}, op, g)
    assert run.ran == (cls,)
    want, scale, owned = _metric_host(tm.SYNTHETIC, {cls},
                                      operator_pq(str(op), g),
                                      f12_tower(str(op), g))
    _check(run.M, want, scale, owned, f"{op} metric {cls} g={g}")
    assert np.array_equal(run.M, run.M.T)


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("cls", [_param(c) for c in ERI3_CLASSES])
def test_the_eri3_twin_agrees_with_the_host(cls, op, g) -> None:
    run = _eri3(te.SYNTHETIC, te.SYNTHETIC_AUX, {cls}, op, g)
    want, scale, owned = _eri3_host(te.SYNTHETIC, te.SYNTHETIC_AUX, {cls},
                                    operator_pq(str(op), g),
                                    f12_tower(str(op), g))
    _check(run.T, want, scale, owned, f"{op} eri3 {cls} g={g}")
    assert np.array_equal(run.T, run.T.transpose(1, 0, 2))


def test_yukawa_at_g_zero_is_the_coulomb_kernel_bitwise() -> None:
    for cls in ((0, 0), (1, 2), (2, 2)):
        a = _metric(tm.SYNTHETIC, {cls}, Y, 0.0).M
        b = metric_matrix_kernel(tm.SYNTHETIC, boys=boys, classes={cls},
                                 threads=3, engine=RYS, rys=roots_weights).M
        assert np.array_equal(a, b), cls
    for cls in ((0, 0, 0), (0, 1, 1), (1, 1, 2)):
        a = _eri3(te.SYNTHETIC, te.SYNTHETIC_AUX, {cls}, Y, 0.0).T
        b = eri3_tensor_kernel(te.SYNTHETIC, te.SYNTHETIC_AUX, boys=boys,
                               classes={cls}, threads=3, engine=RYS,
                               rys=roots_weights).T
        assert np.array_equal(a, b), cls


def test_slater_at_g_zero_is_nan() -> None:
    M = _metric(tm.SYNTHETIC, {(0, 0)}, S, 0.0).M
    assert np.isnan(M[M != 0.0]).all() or np.isnan(M).any()


# --- what the kernels are built from --------------------------------------------


@pytest.mark.parametrize("op", OPS)
def test_names_params_and_rules(op) -> None:
    tag = {Y: "y", S: "s"}[op]
    for cls in ((0, 0), (1, 3), (4, 5)):
        k = build_rmetric_kernel(rmetric_spec(*cls, op))
        c = build_rmetric_kernel(cls)
        assert k.name == rmetric_name(rmetric_spec(*cls, op)) \
            == f"r{tag}metric_{cls[0]}{cls[1]}"
        assert k.params == kernel_hgp.metric_params(op)  # the HGP twins'
        assert Param("g", Scalar.F64) in k.params
        assert set(k.params) - {Param("g", Scalar.F64)} == set(c.params)
        assert [s.n for s in walk(k.body) if isinstance(s, RysF12)] \
            == [n_roots(sum(cls))]
        assert {s.op for s in walk(k.body) if isinstance(s, RysF12)} \
            == {str(op)}
        assert not [s for s in walk(k.body) if isinstance(s, (Rys, Boys))]
    for cls in ((0, 0, 0), (1, 2, 3), (3, 3, 3)):
        k = build_reri3_kernel(reri3_spec(*cls, op))
        c = build_reri3_kernel(reri3_spec(*cls))
        assert k.name == reri3_name(reri3_spec(*cls, op)) \
            == f"r{tag}eri3_{''.join(map(str, cls))}"
        assert k.params == build_heri3_kernel(heri3_spec(*cls, op)).params
        assert set(k.params) - {Param("g", Scalar.F64)} == set(c.params)
        assert [s.n for s in walk(k.body) if isinstance(s, RysF12)] \
            == [n_roots(sum(cls))]


def test_the_spec_admits_f12_at_d0_on_the_df_targets_only() -> None:
    for op in OPS:
        Spec(op, 0, (1, 1), Target.METRIC, engine=RYS)
        Spec(op, 0, (1, 1, 1), Target.ERI3, engine=RYS)
        with pytest.raises(ValueError, match="derivative order"):
            Spec(op, 1, (1, 1), Target.METRIC, engine=RYS)
        with pytest.raises(ValueError):
            Spec(op, 0, (0, 0, 0, 0), Target.J, engine=RYS)


def test_the_driver_builds_each_engines_f12_twin() -> None:
    # #816 (HGP), #815 (MMD), #814 (Rys): one key, three builders
    for t, am in ((Target.METRIC, (1, 1)), (Target.ERI3, (0, 1, 1))):
        for engine in (Engine.HGP, Engine.MMD, Engine.RYS):
            assert Spec(Y, 0, am, t, engine=engine).operator is Y
    assert build_rmetric_kernel(rmetric_spec(1, 1, Y)).name == "rymetric_11"
    assert metric_drive.metric_kernel(1, 1, engine=RYS, operator=Y).name == (
        "rymetric_11")
    assert eri3_drive.eri3_kernel(0, 1, 1, engine=RYS, operator=S).name == (
        "rseri3_011")


# --- the Coulomb keys are untouched ----------------------------------------------

# sha256 of the Coulomb Rys DF and fused-F IR (repr) and of its CUDA and
# HIP text, over 74 kernels, measured identical on origin/main (678f43d)
# before #814 and after it. A change here means a Coulomb kernel moved.
IR_SHA = "5c78fe1dd700f4ce9fac0169d90abd4cb1ba168cbd6014efd8550b354453017c"
TEXT_SHA = "73d3ccb7cfd6bab41416fdc8b2151a70ccaa3d0aaa7f2231475683f7ea6d72b7"


def _coulomb_rys_kernels():
    from felizjueves.eri.fock.kernel_frys import build_frys_kernel

    out = [build_rmetric_kernel((a, b)) for a in range(6)
           for b in range(a, 6) if a + b <= 9]
    out += [build_reri3_kernel((la, lb, lP)) for la in range(4)
            for lb in range(la, 4) for lP in range(5) if la + lb + lP <= 9]
    out += [build_frys_kernel(c) for c in ((0, 0, 0, 0), (1, 0, 1, 0),
                                            (1, 1, 1, 1), (2, 1, 1, 0),
                                            (2, 2, 2, 2))]
    return out


def test_every_coulomb_rys_kernel_is_byte_identical() -> None:
    ks = _coulomb_rys_kernels()
    assert len(ks) == 74
    ir, txt = hashlib.sha256(), hashlib.sha256()
    for k in ks:
        ir.update(repr(k).encode())
        txt.update(cuda.emit(k, by_name("sm_86")).encode())
        txt.update(hip.emit(k, by_name("gfx1200")).encode())
    assert ir.hexdigest() == IR_SHA
    assert txt.hexdigest() == TEXT_SHA
