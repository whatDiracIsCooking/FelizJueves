"""`kernel_rgeri3`: the three-center DF gradient kernel (d1) on Rys
quadrature, interpreted.

THE WITNESSES are the HGP twin's (test_kernel_hgeri3.py):
`gradient.host_df.eri3_gradient` (held to finite differences of the
libcint-witnessed `(mn|P)`), on test_kernel_geri3.py's bases (every l to g,
swapped and diagonal cells, one- and two-centre pairs) and its random
`Gam`; the MMD kernel `kernel_geri3` and the HGP twin `kernel_hgeri3`
interpreted on the same staging; and libcint, the tracked DF gradient
witness (`oracle.manifest.df_gradient`). The Rys kernel runs with
`rys.roots.roots_weights` injected as the rule (`df_grad_launch.run_eri3(
engine=Engine.RYS)`). Translational invariance is a check: the kernel
differentiates all three centres.

ROUND-OFF, NOT BITWISE: within `TOL = 16 eps` of the split-centre scale
(test_kernel_geri3.py's) for `la + lb + lP <= 4`, `2 TOL` against each
twin, `1e-12` of the witness's largest class `max |G|` against libcint;
above `L = 4`, `HIGH_TOL = 64 eps` against the host (the 2D recurrence's
round-off at N = 4, 5, as test_kernel_rgmetric.py's). Measured at writing:
worst 9.74 eps ((pd|p)) at L <= 4, 22.0 eps ((gg|s), N = 5) above it,
14.5 eps against the HGP twin, 6.01e-15 of max against libcint (to the
top, (df|f), (pp|i), (sf|h)).

SCOPE: every class `la <= lb`, `la + lb + lP <= 4` (`L` for the tier cut
`la + lb + lP + 1`, so `L = 4` is `slow`), and `HIGH`, a spread of classes
to `RYS_GRAD_ERI3_L_MAX = 8` on the same bases (`slow`).
"""

from __future__ import annotations

import numpy as np
import pytest
from df_grad_launch import run_eri3
from test_kernel_df_grad_ladder import LIBCINT_TOL, _big, _witness
from test_kernel_geri3 import AUX, BASIS, CLASSES, NUCLEI, _cells, _gam, _id
from test_kernel_geri3 import _scale as _split_scale
from tiers import by_l

from felizjueves.gradient import host_df
from felizjueves.gradient import kernel_hgeri3 as kh
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel
from felizjueves.gradient.kernel_rgeri3 import (
    RYS_GRAD_ERI3_L_MAX,
    build_rgeri3_kernel,
    rgeri3_name,
    rgeri3_spec,
)
from felizjueves.ir import AtomicAdd, Boys, Note, Raw, Rys, walk
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq
from felizjueves.rys.roots import n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52
TOL = 16 * EPS  # of max(scale): the module docstring
HIGH_TOL = 64 * EPS  # above L = 4
RYS = Engine.RYS

# Above L = 4: each side's l raised in turn, swapped and not, to L = 8.
HIGH = [(0, 1, 4), (0, 4, 1), (1, 2, 2), (2, 2, 1), (0, 3, 3), (1, 1, 4),
        (2, 3, 1), (2, 2, 3), (1, 3, 3), (2, 3, 2), (0, 4, 4), (2, 4, 2),
        (1, 3, 4), (3, 4, 1), (4, 4, 0)]


def _close(got, want, scale: float, tol: float, what: str) -> None:
    err = float(np.abs(got - want).max())
    print(f"\n{what}: {err / scale / EPS:.2f} eps of scale")
    assert err <= tol * scale, f"{what}: {err / scale / EPS:.1f} eps of scale"


def _host(cls, Gam):
    cells = _cells(BASIS, AUX, cls)
    want = np.array(host_df.eri3_gradient(BASIS, AUX, Gam, NUCLEI, pq=pq,
                                          cells=cells))
    return want, _split_scale(BASIS, AUX, NUCLEI, Gam, cells)


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=_id(c))
                                 for c in CLASSES]
                         + [pytest.param(c, id=_id(c),
                                         marks=(pytest.mark.slow,
                                                pytest.mark.l_cut))
                            for c in HIGH])
def test_one_launch_over_the_class_is_the_host_gradient(cls) -> None:
    Gam = _gam(BASIS, AUX)
    G, ran = run_eri3(BASIS, AUX, NUCLEI, Gam, boys=boys, classes={cls},
                      engine=RYS)
    assert ran == (cls,)
    want, scale = _host(cls, Gam)
    tol = TOL if sum(cls) <= 4 else HIGH_TOL
    _close(G, want, scale, tol, f"rgeri3 {cls}")
    # Three centres, each differentiated on its own: invariance is a check.
    assert np.abs(G.sum(axis=0)).max() <= tol * scale


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=_id(c))
                                 for c in CLASSES])
def test_the_rys_hgp_and_mmd_kernels_agree(cls) -> None:
    Gam = _gam(BASIS, AUX, seed=7)
    got, _ = run_eri3(BASIS, AUX, NUCLEI, Gam, boys=boys, classes={cls},
                      engine=RYS)
    scale = _split_scale(BASIS, AUX, NUCLEI, Gam, _cells(BASIS, AUX, cls))
    for engine in (Engine.MMD, Engine.HGP):
        want, _ = run_eri3(BASIS, AUX, NUCLEI, Gam, boys=boys,
                           classes={cls}, engine=engine)
        _close(got, want, scale, 2 * TOL, f"rgeri3 vs {engine} {cls}")


# test_kernel_hgeri3.py's libcint classes.
_LIBCINT = [(0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1), (0, 0, 2),
            (0, 2, 1), (1, 1, 2)]


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=_id(c))
                                 for c in _LIBCINT])
def test_a_class_is_libcints(cls) -> None:
    wit, basis, aux, nuclei = _witness()
    G, ran = run_eri3(basis, aux, nuclei, wit.gam(), boys=boys,
                      classes={cls}, engine=RYS)
    assert ran == (cls,) and np.abs(wit.eri3[cls]).max() > 0
    w = float(np.abs(G - wit.eri3[cls]).max()) / _big(wit.eri3)
    print(f"\n{rgeri3_name(cls)} vs libcint: {w:.2e} of max")
    assert w <= LIBCINT_TOL


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id="".join(map(str, c)))
                                 for c in ((2, 3, 3), (1, 1, 6), (0, 3, 5))])
def test_a_top_class_is_libcints(cls) -> None:
    """The ladder's top (`la + lb + lP = 8`, N = 5) on the aux-i witness."""
    wit, basis, aux, nuclei = _witness()
    G, ran = run_eri3(basis, aux, nuclei, wit.gam(), boys=boys,
                      classes={cls}, engine=RYS)
    assert ran == (cls,)
    w = float(np.abs(G - wit.eri3[cls]).max()) / _big(wit.eri3)
    print(f"\n{rgeri3_name(cls)} vs libcint: {w:.2e} of max")
    assert w <= LIBCINT_TOL


def test_g_is_added_to_not_overwritten() -> None:
    Gam = _gam(BASIS, AUX)
    G0 = np.arange(9.0).reshape(3, 3)
    G, _ = run_eri3(BASIS, AUX, NUCLEI, Gam, boys=boys, classes={(0, 1, 0)},
                    G=G0.copy(), engine=RYS)
    want, _ = run_eri3(BASIS, AUX, NUCLEI, Gam, boys=boys,
                       classes={(0, 1, 0)}, engine=RYS)
    assert np.abs(G - (G0 + want)).max() <= 8 * EPS * np.abs(G0).max()


def test_the_launcher_refuses_a_form_on_rys() -> None:
    for form in ({"lowstack": True}, {"shared": True}, {"spherical": True}):
        with pytest.raises(ValueError, match="one form"):
            run_eri3(BASIS, AUX, NUCLEI, _gam(BASIS, AUX), boys=boys,
                     classes={(0, 0, 0)}, engine=RYS, **form)


# --- the kernel's shape -------------------------------------------------------


def test_the_key_and_the_name() -> None:
    assert rgeri3_spec(0, 1, 2).key() == \
        "coulomb/d1/(0,1|2)/b1/eri3.rys/literal"
    assert rgeri3_name((0, 1, 2)) == "rgeri3_012"
    assert build_rgeri3_kernel(rgeri3_spec(0, 1, 2)).name == "rgeri3_012"
    assert RYS_GRAD_ERI3_L_MAX == 8


def test_another_key_and_a_class_past_the_rule_are_refused() -> None:
    for spec in (Spec(Operator.COULOMB, 0, (1, 0, 0), Target.ERI3,
                      engine=RYS),
                 Spec(Operator.COULOMB, 1, (1, 0, 0), Target.ERI3),
                 Spec(Operator.COULOMB, 1, (1, 0, 0), Target.ERI3,
                      engine=Engine.HGP),
                 Spec(Operator.COULOMB, 1, (1, 0), Target.METRIC,
                      engine=RYS)):
        with pytest.raises(ValueError, match="not a d1 Rys Target.ERI3 key"):
            build_rgeri3_kernel(spec)
    build_rgeri3_kernel((2, 3, 3))
    with pytest.raises(ValueError, match="rys.roots stops at N = 5"):
        build_rgeri3_kernel((3, 3, 3))


@pytest.mark.parametrize("cls", [(0, 0, 0), (0, 1, 0), (1, 1, 1), (0, 2, 3),
                                 (2, 3, 3)], ids=_id)
def test_one_rule_of_the_raised_classes_and_no_boys(cls) -> None:
    nodes = list(walk(build_rgeri3_kernel(cls).body))
    assert [s.n for s in nodes if isinstance(s, Rys)] == [
        n_roots(sum(cls) + 1)]
    assert not any(isinstance(s, Boys) for s in nodes)


def test_the_parameters_notes_and_writes_are_the_twins() -> None:
    for cls in ((0, 1, 1), (1, 1, 0), (2, 1, 2)):
        k = build_rgeri3_kernel(cls)
        assert k.params == build_geri3_kernel(cls).params
        assert k.params == kh.build_hgeri3_kernel(cls).params
        nodes = list(walk(k.body))
        adds = [s for s in nodes if isinstance(s, AtomicAdd)]
        assert len(adds) == 9 and all(a.dst.array == "G" for a in adds)
        notes = {s.prov for s in nodes if isinstance(s, Note)}
        assert {kh.ATOMIC_REASON, kh.ZEROED_G} <= notes
        assert not any(isinstance(s, Raw) for s in nodes)
