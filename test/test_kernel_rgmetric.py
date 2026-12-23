"""`kernel_rgmetric`: the DF metric gradient kernel on Rys quadrature (d1),
interpreted.

THE WITNESSES are the HGP twin's (test_kernel_hgmetric.py):
`gradient.host_df.metric_gradient` (held to finite differences of the
libcint-witnessed `(P|Q)`, test/test_gradient_host_df.py) and, as
cross-engine pins, the MMD kernel `kernel_gmetric` and the HGP twin
`kernel_hgmetric` interpreted on the same staging; and libcint, the tracked
aux-i DF gradient witness (`oracle.manifest.df_gradient`, `int2c2e_ip1`;
test_kernel_df_grad_ladder.py), within `1e-12` of its largest class
`max |G|`, through (g|g), (f|h), (d|i). The Rys kernel runs with
`rys.roots.roots_weights` injected as the rule (`df_grad_launch.run_metric(
engine=Engine.RYS)`). Same system, weights and scale as
test_kernel_gmetric.py, whose `AUX` holds every l to g (so every class to
(g|g), (g|g) on its diagonal pair).

ROUND-OFF, NOT BITWISE: `|G - G_host| <= 16 eps max(scale)` and `|G -
G_twin| <= 32 eps max(scale)`, `scale` the split-centre scale of
test_kernel_gmetric.py, for `lP + lQ <= 4`; above it `128 eps`, the 2D
recurrence's round-off at N = 4, 5 where `2 alpha [a+1|b]` and `a [a-1|b]`
cancel. Measured at writing: worst 5.41 eps of the scale against the host
at `lP + lQ <= 4` ((d|d)) and 62.9 eps above it ((f|g), N = 5: 1.4e-14 of
`max |G|`; 28 eps with 40-digit nodes injected, so the recurrence's and not
the rule's). The classes whose pairs are all one-centre ((f|f), (g|g) in
`AUX`) have `G = 0` exactly, as the host's. Against libcint: worst
1.68e-14 of max ((p|d)), 5.2e-15 at (g|g).

SCOPE: every class `lP <= lQ <= 4`, `lP + lQ <= RYS_GRAD_METRIC_L_MAX = 8`
(L for the tier cut `lP + lQ + 1`, as test_kernel_gmetric.py's: above
`FAST_L_MAX` `slow`); the MMD pin at `lP + lQ <= 4` (its test's reach), the
HGP pin at `lP + lQ <= 4` too. Nothing compiles, nothing launches.
"""

from __future__ import annotations

import numpy as np
import pytest
import test_kernel_gmetric as tg
from df_grad_launch import run_metric
from test_kernel_df_grad_ladder import LIBCINT_TOL, _big, _witness
from tiers import by_l

from felizjueves.gradient import host_df, kernel_gmetric, kernel_hgmetric
from felizjueves.gradient.kernel_rgmetric import (
    RYS_GRAD_METRIC_L_MAX,
    build_rgmetric_kernel,
    rgmetric_name,
    rgmetric_spec,
)
from felizjueves.ir import AtomicAdd, Boys, Note, Raw, Rys, walk
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq
from felizjueves.rys.roots import n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = tg.EPS
TOL = 16 * EPS  # of max(scale), against the host
CROSS = 32 * EPS  # of max(scale), against the MMD kernel / the HGP twin
# above lP + lQ = 4: the 2D recurrence's round-off at N = 4, 5, the raised
# and lowered values cancelling (module docstring, ROUND-OFF)
HIGH_TOL = 128 * EPS
RYS = Engine.RYS

CLASSES = [(p, q) for p in range(5) for q in range(p, 5)
           if p + q <= RYS_GRAD_METRIC_L_MAX]


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=tg._id(c))
                                 for c in CLASSES])
def test_one_launch_over_the_class_is_the_host_and_the_twins(cls) -> None:
    G, ran = run_metric(tg.AUX, tg.NUCLEI, tg._w(), boys=boys,
                        classes={cls}, engine=RYS)
    assert ran == (cls,)
    pairs = tg._pairs(cls)
    want = np.array(host_df.metric_gradient(tg.AUX, tg._w(), tg.NUCLEI,
                                            pq=pq, pairs=pairs))
    scale = tg._scale(pairs)
    if scale == 0.0:  # one-centre pairs only: d/dA + d/dB on one atom
        assert np.all(want == 0.0) and np.all(G == 0.0), cls
        return
    err = float(np.abs(G - want).max())
    tol = TOL if sum(cls) <= tg.L_CAP else HIGH_TOL
    print(f"\nrgmetric {cls}: {err / scale / EPS:.2f} eps of scale")
    assert err <= tol * scale, f"rgmetric {cls}: {err / scale / EPS:.1f} eps"
    if sum(cls) <= tg.L_CAP:
        for engine in (Engine.MMD, Engine.HGP):
            twin, _ = run_metric(tg.AUX, tg.NUCLEI, tg._w(), boys=boys,
                                 classes={cls}, engine=engine)
            assert np.abs(G - twin).max() <= CROSS * scale, (cls, engine)
    # d/dB = -d/dA, added pair by pair: the rows sum to round-off.
    assert np.abs(G.sum(axis=0)).max() <= 4 * EPS * scale


def test_the_whole_gradient_of_an_spd_aux_basis() -> None:
    spd = tg.Basis(tuple(s for s in tg.AUX.shells if s.l <= 2))
    W = np.random.default_rng(9).standard_normal((spd.n_ao, spd.n_ao))
    G, ran = run_metric(spd, tg.NUCLEI, W, boys=boys, engine=RYS)
    assert sorted(ran) == [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    want = np.array(host_df.metric_gradient(spd, W, tg.NUCLEI, pq=pq))
    assert np.abs(G - want).max() <= TOL * np.abs(want).max() * 4


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=f"{c[0]}{c[1]}")
                                 for c in ((0, 1), (1, 2), (2, 6), (3, 5),
                                           (4, 4))])
def test_a_class_is_libcints(cls) -> None:
    """The aux-i witness (test_kernel_df_grad_ladder.py), to the top."""
    wit, _, aux, nuclei = _witness()
    G, ran = run_metric(aux, nuclei, wit.w(), boys=boys, classes={cls},
                        engine=RYS)
    assert ran == (cls,)
    w = float(np.abs(G - wit.gmetric[cls]).max()) / _big(wit.gmetric)
    print(f"\n{rgmetric_name(cls)} vs libcint: {w:.2e} of max")
    assert w <= LIBCINT_TOL


def test_g_is_added_to_not_overwritten() -> None:
    G0 = np.arange(9.0).reshape(3, 3)
    G, _ = run_metric(tg.AUX, tg.NUCLEI, tg._w(), boys=boys,
                      classes={(0, 1)}, G=G0.copy(), engine=RYS)
    want, _ = run_metric(tg.AUX, tg.NUCLEI, tg._w(), boys=boys,
                         classes={(0, 1)}, engine=RYS)
    assert np.abs(G - (G0 + want)).max() <= 8 * EPS * np.abs(G0).max()


def test_the_launcher_refuses_a_form_on_rys() -> None:
    with pytest.raises(ValueError, match="one form"):
        run_metric(tg.AUX, tg.NUCLEI, tg._w(), boys=boys, classes={(0, 0)},
                   engine=RYS, lowstack=True)


# --- the kernel's shape -------------------------------------------------------


def test_the_key_and_the_name() -> None:
    assert rgmetric_spec(1, 2).key() == \
        "coulomb/d1/(1,2)/b1/metric.rys/literal"
    assert rgmetric_name((1, 2)) == "rgmetric_12"
    assert build_rgmetric_kernel(rgmetric_spec(1, 2)).name == "rgmetric_12"
    assert RYS_GRAD_METRIC_L_MAX == 8


def test_another_key_and_a_class_past_the_rule_are_refused() -> None:
    for spec in (Spec(Operator.COULOMB, 0, (1, 0), Target.METRIC,
                      engine=RYS),
                 Spec(Operator.COULOMB, 1, (1, 0), Target.METRIC),
                 Spec(Operator.COULOMB, 1, (1, 0), Target.METRIC,
                      engine=Engine.HGP),
                 Spec(Operator.COULOMB, 1, (1, 0), Target.JAB)):
        with pytest.raises(ValueError, match="not a d1 Rys Target.METRIC"):
            build_rgmetric_kernel(spec)
    build_rgmetric_kernel((4, 4))
    with pytest.raises(ValueError, match="rys.roots stops at N = 5"):
        build_rgmetric_kernel((4, 5))


@pytest.mark.parametrize("cls", [(0, 0), (0, 1), (1, 1), (2, 3), (4, 4)],
                         ids=tg._id)
def test_one_rule_of_the_raised_class_and_no_boys(cls) -> None:
    nodes = list(walk(build_rgmetric_kernel(cls).body))
    assert [s.n for s in nodes if isinstance(s, Rys)] == [n_roots(sum(cls)
                                                                  + 1)]
    assert not any(isinstance(s, Boys) for s in nodes)


def test_the_parameters_notes_and_writes_are_the_twins() -> None:
    k = build_rgmetric_kernel((1, 1))
    assert k.params == kernel_gmetric.build_gmetric_kernel((1, 1)).params
    assert k.params == kernel_hgmetric.build_hgmetric_kernel((1, 1)).params
    nodes = list(walk(build_rgmetric_kernel((1, 2)).body))
    adds = [s for s in nodes if isinstance(s, AtomicAdd)]
    assert len(adds) == 6 and all(a.dst.array == "G" for a in adds)
    notes = {s.prov for s in nodes if isinstance(s, Note)}
    assert {kernel_hgmetric.ATOMIC_REASON, kernel_hgmetric.ZEROED_G} <= notes
    assert not any(isinstance(s, Raw) for s in nodes)
