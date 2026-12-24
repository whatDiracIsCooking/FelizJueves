"""`gradient.kernel_grys`: the J, K and fused F nuclear gradients on Rys
quadrature (`Target.J`, `K`, `F` on `Engine.RYS` at d1), interpreted.

A `gr*_` unit is the HGP gradient unit of the same class (`ghj_`, `ghk_`,
`gf_`) with the primitive quartet's VRR replaced by the Rys rule and 2D
VRR, so the witnesses are the HGP kernels' own, run through the same
records and launches (`gradient.interpreted`'s `engine="rys"`):

- THE SEAM. Outside the innermost primitive loop the Rys kernel and its
  HGP twin are the SAME IR (parameters, staging, families, HRRs, deposit),
  the opening `Note` aside; inside it there is one `Rys` rule of `N =
  n_roots(L + 1)` nodes and no `Boys`. The HGP builders' default output is
  unchanged by the seam (every HGP golden still matches,
  test_emit_grad_hk.py / test_emit_grad_f.py).
- THE TWIN. Per class, the Rys deposit against the HGP twin's on the same
  launches, within `TWIN_TOL = 1e-13` of the twin's `max|G|`: two roundings
  of one exact quantity (a root sum against a Boys ladder).
- THE HOST, per class, at the HGP tests' own gates (test_kernel_ghj.py's
  per-group `1e-12` of the per-shell scale, test_kernel_ghk.py's 16 eps of
  the `absolute=True` twin, test_kernel_gf.py's per-quartet derivative
  integrals within `1e-13` of their absolute twin), every class through
  `(dd|dd)`, `slow` above `L + 1 = FAST_L_MAX` (`tiers.by_l`); and the
  fused F over whole synthetic bases against `coulomb - 1/2 exchange`.
- PYSCF. #550's gradient fixtures: the Coulomb term, the exchange term and
  their fused sum on H2O/STO-3G (and the d case, `slow`) within `ABS_TOL =
  1e-10` absolute (#565's bound).

Interpreter only: no compiler, no card.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import test_kernel_gf as TGF
import test_kernel_ghj as TGJ
import test_kernel_ghk as TGK
from oracle import basis as ob
from oracle import manifest
from tiers import by_l

from felizjueves.ao.shell import Basis
from felizjueves.eri.hjk import kernel_hj as HJ
from felizjueves.gradient import host, rhf
from felizjueves.gradient import interpreted as I
from felizjueves.gradient import kernel_gf as GF
from felizjueves.gradient import kernel_ghj as GHJ
from felizjueves.gradient import kernel_ghk as GHK
from felizjueves.gradient import kernel_grys as GR
from felizjueves.gradient.interpreted import (
    gf_gradient,
    gf_pair,
    gf_run,
    ghj_class_gradient,
    ghk_class_gradient,
    interpreted_runners,
)
from felizjueves.ir import Boys, For, Note, Rys, walk
from felizjueves.ir.interp import InterpError
from felizjueves.reference.boys import boys
from felizjueves.rys.roots import n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

TWIN_TOL = 1e-13
ABS_TOL = 1e-10
NET_TOL = 1e-12


def _id(am) -> str:
    return "".join(map(str, am))


# ---------------------------------------------------------------------------
# The keys, the names, the refusals
# ---------------------------------------------------------------------------


def test_the_keys_are_the_hgp_gradient_keys_on_rys() -> None:
    j, k, f = GR.grj_spec(1, 0, 0, 0), GR.grk_spec(2, 1, 1, 0), \
        GR.grf_spec(0, 1, 1, 1)
    assert j.key() == "coulomb/d1/(1,0|0,0)/b1/j.rys/literal"
    assert k.key() == "coulomb/d1/(2,1|1,0)/b1/k.rys/literal"
    assert f.key() == "coulomb/d1/(0,1|1,1)/b1/f.rys/literal"
    assert GR.hgp_twin(j) == GHJ.ghj_spec(1, 0, 0, 0)
    assert GR.hgp_twin(k) == GHK.ghk_spec(2, 1, 1, 0)
    assert GR.hgp_twin(f) == GF.gf_spec(0, 1, 1, 1)
    assert (GR.grj_name(j), GR.grk_name(k), GR.grf_name(f)) == (
        "grj_1000", "grk_21_10", "grf_0111")
    assert GR.grj_name((0, 1, 0, 0)) != GR.grj_name((1, 0, 0, 0))


def test_d0_d2_and_the_mmd_pairs_stay_refused() -> None:
    # Rys J / K / F at d2 are not built (HESSIAN_OFF_NATIVE has none)
    for t in (Target.J, Target.K, Target.F):
        with pytest.raises(ValueError, match="derivative order 2"):
            Spec(Operator.COULOMB, 2, (1, 0, 0, 0), t, engine=Engine.RYS)
    # MMD J at d1 is JAB's, through the J chain
    with pytest.raises(ValueError, match="derivative order 1"):
        Spec(Operator.COULOMB, 1, (1, 0, 0, 0), Target.J)


def test_the_builders_refuse_another_key_a_lever_and_the_reach() -> None:
    with pytest.raises(ValueError, match="Engine.RYS at derivative order 1"):
        GR.build_grj_kernel(GHJ.ghj_spec(0, 0, 0, 0))
    with pytest.raises(ValueError, match="Engine.RYS at derivative order 1"):
        GR.build_grk_kernel(Spec(Operator.COULOMB, 0, (0, 0, 0, 0), Target.K,
                                 engine=Engine.RYS))
    with pytest.raises(ValueError, match="Target.F"):
        GR.build_grf_kernel(GR.grj_spec(0, 0, 0, 0))
    lever = Spec(Operator.COULOMB, 1, (0, 0, 0, 0), Target.J, ("ordered",),
                 engine=Engine.RYS)
    with pytest.raises(ValueError, match="lever 'ordered'"):
        GR.build_grj_kernel(lever)
    # (dd|dd) is the reach: L + 1 = 9, five nodes; one more is six
    assert GR.n_roots_of(GR.grf_spec(2, 2, 2, 2)) == 5
    for build in (GR.build_grj_kernel, GR.build_grk_kernel,
                  GR.build_grf_kernel):
        with pytest.raises(ValueError, match="N = 5"):
            build((2, 2, 2, 3))
    with pytest.raises(TypeError):
        GR.build_grj_kernel((0, 0))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The seam: the HGP twin outside the innermost primitive loop
# ---------------------------------------------------------------------------


def _outside(body, inner: str):
    """`body` with the `inner` loop's body and every `Note` dropped."""
    out = []
    for s in body:
        if isinstance(s, Note):
            continue
        if isinstance(s, For) and s.var == inner:
            out.append(For(s.var, s.start, s.stop, s.step, ()))
        elif isinstance(s, For):
            out.append(replace(s, body=_outside(s.body, inner)))
        elif hasattr(s, "then"):
            out.append(replace(s, then=_outside(s.then, inner),
                               orelse=_outside(s.orelse, inner)))
        else:
            out.append(s)
    return tuple(out)


SEAM = [(Target.J, (0, 0, 0, 0)), (Target.J, (1, 0, 1, 1)),
        (Target.J, (0, 2, 1, 0)), (Target.K, (0, 0, 0, 0)),
        (Target.K, (1, 1, 0, 1)), (Target.K, (2, 0, 1, 1)),
        (Target.F, (0, 0, 0, 0)), (Target.F, (0, 1, 1, 1)),
        (Target.F, (1, 2, 0, 1))]
_BUILD = {Target.J: (GR.build_grj_kernel, GHJ.build_ghj_kernel, HJ.KCD),
          Target.K: (GR.build_grk_kernel, GHK.build_ghk_kernel, HJ.KCD),
          Target.F: (GR.build_grf_kernel, GF.build_gf_kernel, GF.KAB)}


@pytest.mark.parametrize("target,am", SEAM,
                         ids=[f"{t.value}-{_id(a)}" for t, a in SEAM])
def test_outside_the_primitive_quartet_it_is_the_hgp_kernel(target,
                                                            am) -> None:
    rys_b, hgp_b, inner = _BUILD[target]
    r, h = rys_b(am), hgp_b(am)
    assert r.name.startswith("gr") and r.name != h.name
    assert r.params == h.params
    assert _outside(r.body, inner) == _outside(h.body, inner)
    assert not any(isinstance(s, Boys) for s in walk(r.body))
    (rule,) = [s for s in walk(r.body) if isinstance(s, Rys)]
    assert rule.n == n_roots(sum(am) + 1)


def test_a_rys_kernel_without_its_rule_injected_raises(monkeypatch) -> None:
    """The drop-in is not silent: a Rys unit run without `rys=` stops."""
    monkeypatch.setattr(I, "_rule", lambda engine: None)
    basis, nuclei = TGJ.SPD
    with pytest.raises(InterpError, match="rys="):
        ghj_class_gradient(basis, nuclei, TGJ._density(basis.n_ao),
                           (0, 0, 0, 0), boys=boys, engine="rys")


# ---------------------------------------------------------------------------
# J: per class group against the host, and per class against the twin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group", TGJ.GROUPS)
def test_each_j_class_group_is_the_host_restricted_to_it(group) -> None:
    bra, ket = group
    basis, nuclei = TGJ.SPD
    D = TGJ._density(basis.n_ao)
    classes = [b + k for b in TGJ._ordered(bra) for k in TGJ._ordered(ket)]
    G = sum(ghj_class_gradient(basis, nuclei, D, c, boys=boys,
                               engine="rys") for c in classes)
    sc = TGJ._scale(bra, ket)
    assert sc > 0.0, group
    err = float(np.abs(G - TGJ._host(bra, ket)).max())
    assert err <= TGJ.TOL * sc, f"{group}: {err / sc:.2e} of scale"


def _classes(lmax: int, *, need: int = 0):
    return [c for c in np.ndindex(*(lmax + 1,) * 4) if max(c) >= need]


TWIN = [by_l(c, sum(c) + 1, id=_id(c))
        for c in (*_classes(1), *_classes(2, need=2))]


@pytest.mark.parametrize("cls", TWIN)
def test_each_j_class_is_its_hgp_twin(cls) -> None:
    basis, nuclei = TGJ.SPD
    D = TGJ._density(basis.n_ao)
    h = ghj_class_gradient(basis, nuclei, D, cls, boys=boys)
    r = ghj_class_gradient(basis, nuclei, D, cls, boys=boys, engine="rys")
    sc = float(np.abs(h).max())
    assert sc > 0.0
    assert float(np.abs(r - h).max()) <= TWIN_TOL * sc


# ---------------------------------------------------------------------------
# K: per class against the host and the twin
# ---------------------------------------------------------------------------


def _k(name: str, am, *, engine: str, threads: int = 2) -> np.ndarray:
    basis, nuclei = TGK._case(name)
    return ghk_class_gradient(basis, nuclei, TGK._density(name), am,
                              boys=boys, threads=threads, engine=engine)


@pytest.mark.parametrize("case", TGK.CASES)
def test_each_k_class_is_the_host_gradient(case) -> None:
    name, am = case
    basis, _ = TGK._case(name)
    q = host.class_quartets(basis, am)
    assert q, am
    G = _k(name, am, engine="rys")
    sc = float(TGK._host(name, q, absolute=True).max())
    assert sc > 0.0
    err = float(np.abs(G - TGK._host(name, q)).max())
    assert err <= TGK.TOL * sc, f"{am}: {err / sc / TGK.EPS:.2f} eps of scale"


@pytest.mark.parametrize("case", TGK.CASES)
def test_each_k_class_is_its_hgp_twin(case) -> None:
    name, am = case
    h, r = _k(name, am, engine="hgp"), _k(name, am, engine="rys")
    sc = float(np.abs(h).max())
    assert sc > 0.0
    assert float(np.abs(r - h).max()) <= TWIN_TOL * sc


@pytest.mark.parametrize("am", [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 1, 1)],
                         ids=_id)
def test_mixed_k_degrees_are_cut_into_launches(am) -> None:
    basis, _ = TGK.MIXED
    q = host.class_quartets(basis, am)
    G = _k("mixed", am, engine="rys")
    sc = float(TGK._host("mixed", q, absolute=True).max())
    err = float(np.abs(G - TGK._host("mixed", q)).max())
    assert err <= TGK.TOL * sc, f"{am}: {err / sc / TGK.EPS:.2f} eps"


# ---------------------------------------------------------------------------
# F: per class against the derivative integrals, whole bases, the twin
# ---------------------------------------------------------------------------


def _one_quartet(cls):
    basis = Basis(TGF._shells(cls))
    D = TGF._sym(basis.n_ao, sum(cls))
    atoms = (0, 1, 2, 3)
    return (basis, D, GF.pack([gf_pair(basis, atoms, 0, 1)]),
            GF.pack([gf_pair(basis, atoms, 2, 3)]))


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=GR.grf_name(c))
                                 for c in TGF.ORIENTED])
def test_each_f_class_is_the_derivative_integrals_contracted(cls) -> None:
    basis, D, bra, ket = _one_quartet(cls)
    G = gf_run(cls, 0, bra, ket, 4, D, np.zeros((4, 3)), boys=boys,
               engine="rys")
    want, scale = TGF._quartet_reference(cls, D, basis.offsets)
    assert np.max(np.abs(want)) > 0
    assert np.all(np.abs(G - want) <= TGF.TOL * np.maximum(scale, 1e-300))
    assert np.abs(G.sum(axis=0)).max() <= NET_TOL * np.abs(G).max()
    h = gf_run(cls, 0, bra, ket, 4, D, np.zeros((4, 3)), boys=boys)
    assert np.abs(G - h).max() <= TWIN_TOL * np.abs(h).max()


def test_a_wrong_f_weight_is_seen() -> None:
    cls = (0, 0, 0, 0)
    basis, D, bra, ket = _one_quartet(cls)
    kern = GR.build_grf_kernel(cls, weights=GF.GradWeights(2.0, -1.0))
    want, _ = TGF._quartet_reference(cls, D, basis.offsets)
    G = gf_run(cls, 0, bra, ket, 4, D, np.zeros((4, 3)), boys=boys,
               kernel=kern, engine="rys")
    assert np.abs(G - want).max() > 1e-3 * np.abs(want).max()


@pytest.mark.parametrize("l2", [by_l(0, 1, id="s"), by_l(1, 5, id="p"),
                                by_l(2, 9, id="d")])
def test_the_whole_basis_is_the_host_j_minus_half_k(l2: int) -> None:
    basis, nuc = TGF._synthetic(l2)
    D, want = TGF._host(basis, nuc, 11 + l2)
    G = gf_gradient(basis, nuc, D, boys=boys, engine="rys")
    scale = np.abs(want).max()
    assert scale > 0
    assert np.abs(G - want).max() <= TGF.TOL * scale
    assert np.abs(G.sum(axis=0)).max() <= NET_TOL * scale


# ---------------------------------------------------------------------------
# PySCF: each term, and the fused sum
# ---------------------------------------------------------------------------


@cache
def _fixture(name: str):
    fx = manifest.gradient_fixture(name)
    nuclei = tuple((float(x.charge), x.coord) for x in fx.atoms)
    return fx, ob.from_fixture(fx), nuclei


MOLECULES = [by_l("h2o_sto3g_grad", 5, id="h2o_sto3g"),
             by_l("h2o_sto3g_d_grad", 9, id="h2o_sto3g_d")]


@pytest.mark.parametrize("name", MOLECULES)
def test_the_rys_coulomb_and_exchange_terms_are_pyscfs(name: str) -> None:
    fx, basis, nuclei = _fixture(name)
    run = interpreted_runners(boys=boys, coulomb="rys", exchange="rys")
    for term, key, fn in (("coulomb", "grad:j", run.coulomb),
                          ("exchange", "grad:k", run.exchange)):
        G = rhf.SIGN[term] * np.asarray(fn(basis, nuclei, fx.density))
        err = float(np.abs(G - fx.arrays[key]).max())
        assert err <= ABS_TOL, f"{name} {term}: {err:.2e} from PySCF"


@pytest.mark.parametrize("name", MOLECULES)
def test_the_fused_rys_gradient_is_pyscfs_two_electron_term(name) -> None:
    fx, basis, nuclei = _fixture(name)
    want = fx.arrays["grad:j"] + fx.arrays["grad:k"]
    G = gf_gradient(basis, nuclei, fx.density, boys=boys, engine="rys")
    err = float(np.abs(G - want).max())
    assert err <= ABS_TOL, f"{err:.2e} from PySCF, over {ABS_TOL:g}"
    assert np.abs(G.sum(axis=0)).max() <= NET_TOL * np.abs(G).max()


def test_the_runners_refuse_an_unknown_engine() -> None:
    with pytest.raises(ValueError, match="coulomb"):
        interpreted_runners(boys=boys, coulomb="os")
    with pytest.raises(ValueError, match="exchange"):
        interpreted_runners(boys=boys, exchange="os")
    with pytest.raises(ValueError, match="engine"):
        gf_gradient(*TGF._synthetic(0), np.eye(4), boys=boys, engine="mmd")
