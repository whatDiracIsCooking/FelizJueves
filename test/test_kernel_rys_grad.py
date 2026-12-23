"""`kernel_rys_grad`: the one-electron nuclear gradients on the Rys engine
(`rgs_`, `rgt_`, `rgv_{la}{lb}`, `S` / `T` / `V` at d1 on `Engine.RYS`),
interpreted. Shells through f (`kernel_rys_grad.L_MAX = 3`).

THE WITNESSES, none of which shares the kernel's per-record body:

- THE MMD HOST, `gradient.host.overlap_gradient` / `kinetic_gradient` /
  `potential_gradient` (each held to finite differences of the
  libcint-witnessed matrix, test/test_gradient_host.py): per class, one
  launch over every shell pair `i <= j` of the class into a zeroed `G`,
  `M` non-symmetric, every ordered class (ss) through (ff) on HF/cc-pVTZ,
  within `TOL = 64 eps` of test_kernel_g1e.py's split-centre scale -- the
  HGP twins' gate (test_kernel_hgs.py / test_kernel_hgt.py say why it is
  not `gs_`'s 16: the HRR on contracted values). Measured (2026-12-23):
  worst against the host 41.4 eps (`T`, (sd)), `S` 16.9 (sd), `V` 4.2
  (fd); against the twin 17.4 (`T`, (ds)), 8.4 (`S`, (dd)), 6.1 (`V`,
  (dd)) -- the HGP twins' own figures, give or take: the contracted HRR
  they share dominates, not the record body.
- THE HGP TWIN of the same class (`hgs_`, `hgt_`, `ghv_`), interpreted, the
  same bound: the two engines' kernels agree with each other.
- PYSCF, through #550's gradient fixtures (test_rhf_gradient.py's
  `_witness`): the `overlap` (`M` the energy-weighted density, `rhf.SIGN`'s
  sign), `kinetic` and `potential` terms of H2O/STO-3G, 6-31G and
  `h2o_sto3g_d_grad` (a d shell), within `ABS_TOL = 1e-10` absolute
  (measured: `S` <= 1.9e-16, `T` <= 2.5e-15, `V` <= 7.8e-14).
- `V` on the synthetic off-axis basis with a bare fourth nucleus
  (test_kernel_hgp.py's), s and p, against the host: a Hellmann-Feynman row
  where no basis function is (measured: 9.1e-16 of `max|G|`, gate
  1e-13).

Plus translational invariance (rows sum to zero), `G` added to, and the
kernel's shape: the key and the name, the refusals, a DROP-IN for the HGP
twin (the parameter block equal, the IR outside the record loop equal once
the notes are set aside), every local read (#92's filter), six atomic adds
per pair (`V`: and three per nucleus), the Rys rule in `V` alone with the
node count of the raised boundary.

The Rys rule is injected as `rys=rys.roots.roots_weights` (the device
routine's host twin, test_rys_roots.py). `L` for the tier cut is `la + lb
+ 1` for all three, test_kernel_g1e.py's and test_kernel_hgt.py's (a whole
gradient's, `2 l_max + 1`, test_rhf_gradient.py's). Nothing compiles and
nothing launches on a card.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_kernel_g1e import EPS, _fixture, _m, _scale
from test_kernel_hgp import NUCLEI, SYNTHETIC
from test_rhf_gradient import ABS_TOL, _witness
from tiers import by_l

from felizjueves.gradient import host, rhf
from felizjueves.gradient import kernel_ghv as kv
from felizjueves.gradient import kernel_hgs as ks
from felizjueves.gradient import kernel_hgt as kt
from felizjueves.gradient import kernel_rys_grad as kr
from felizjueves.ir import (
    AtomicAdd,
    Call,
    Decl,
    For,
    If,
    Index,
    Note,
    Raw,
    Rys,
    Var,
    Weighted,
    walk,
)
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre
from felizjueves.rys.roots import n_roots, roots_weights
from felizjueves.spec import Engine, Operator, Spec, Target

TARGETS = kr.TARGETS
CLASSES = [(la, lb) for la in range(kr.L_MAX + 1)
           for lb in range(kr.L_MAX + 1)]
TOL = 64 * EPS  # of max(scale): the module docstring
WITNESSES = ("h2o_sto3g_grad", "h2o_631g_grad", "h2o_sto3g_d_grad")
_TERM = {Target.S: "overlap", Target.T: "kinetic", Target.V: "potential"}
_TWIN = {Target.S: ks.build_hgs_kernel, Target.T: kt.build_hgt_kernel,
         Target.V: kv.build_ghv_kernel}


def _l(cls) -> int:
    """The tier cut's L, test_kernel_hgt.py's: `la + lb + 1`."""
    return sum(cls) + 1


def launch(target, basis, nuclei, M, la, lb, G, *, engine=Engine.RYS,
           pairs=None, threads=3) -> np.ndarray:
    """One `rg{s,t,v}_` (or HGP twin) launch over the class's shell pairs,
    interpreted, adding into `G`."""
    kern = (kr.build_rys_grad_kernel((target, la, lb)) if engine is Engine.RYS
            else _TWIN[target]((la, lb)))
    rec = host.pair_records(basis, nuclei, la, lb, pairs=pairs)
    want = {p.name for p in kern.params if p.array}
    arrs = {k: np.array(v, dtype=np.int32 if k.startswith(
        ("off", "atom", "rec")) else float)
        for k, v in rec.items() if k in want}
    if target is Target.V:
        arrs["Z"] = np.array([z for z, _ in nuclei])
        arrs["Cnuc"] = np.array([c for _, c in nuclei], dtype=float)
    n_pair = len(arrs["rec0"])
    grid, block = kr.launch_shape(n_pair, threads)
    return Interpreter(kern, launch=Launch(grid, block, 1), boys=boys,
                       rys=roots_weights).run(
        n_pair=n_pair, n_rec=len(arrs["s_ab"]), n_ao=basis.n_ao,
        n_atom=len(nuclei), M=M, G=G, **arrs)["G"]


def _classes(basis) -> list[tuple[int, int]]:
    return sorted({(a.l, b.l) for k, a in enumerate(basis.shells)
                   for b in basis.shells[k:]})


def whole(target, basis, nuclei, M, **kw) -> np.ndarray:
    G = np.zeros((len(nuclei), 3))
    for la, lb in _classes(basis):
        G = launch(target, basis, nuclei, M, la, lb, G, **kw)
    return G


def _host(target, basis, nuclei, M, pairs=None) -> np.ndarray:
    if target is Target.S:
        g = host.overlap_gradient(basis, M, nuclei, pairs=pairs)
    elif target is Target.T:
        g = host.kinetic_gradient(basis, M, nuclei, pairs=pairs)
    else:
        g = host.potential_gradient(basis, M, nuclei, one_centre=one_centre,
                                    pairs=pairs)
    return np.array(g)


def _close(got, want, scale: float, what: str) -> None:
    if scale == 0.0:  # every term zero by parity (a one-centre p-f pair)
        assert np.all(got == 0.0) and np.all(want == 0.0), what
        return
    err = np.abs(got - want).max()
    assert err <= TOL * scale, f"{what}: {err / scale / EPS:.1f} eps of scale"


# ---------------------------------------------------------------------------
# Against the host, the HGP twin and PySCF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", [
    by_l((c, t), _l(c), id=f"{t.value}-{c[0]}{c[1]}")
    for t in TARGETS for c in CLASSES])
def test_one_launch_over_the_class_is_the_host_and_the_hgp_twin(
        case) -> None:
    cls, target = case
    basis, nuclei = _fixture("hf_ccpvtz")
    pairs = host.class_pairs(basis, *cls)
    assert pairs, cls
    M = _m(basis.n_ao)
    G = launch(target, basis, nuclei, M, *cls, np.zeros((len(nuclei), 3)))
    scale = _scale(target, basis, nuclei, M, pairs)
    _close(G, _host(target, basis, nuclei, M, pairs), scale,
           f"{target.value} {cls} against the host")
    twin = launch(target, basis, nuclei, M, *cls,
                  np.zeros((len(nuclei), 3)), engine=Engine.HGP)
    _close(G, twin, scale, f"{target.value} {cls} against the HGP twin")


@pytest.mark.parametrize("case", [
    by_l((n, t), 2 * (2 if n.endswith("_d_grad") else 1) + 1,
         id=f"{n}-{t.value}") for n in WITNESSES for t in TARGETS])
def test_the_whole_gradient_is_pyscfs(case) -> None:
    name, target = case
    w, basis, nuclei = _witness(name)
    term = _TERM[target]
    M = w.weighted if term == "overlap" else w.density
    G = rhf.SIGN[term] * whole(target, basis, nuclei, M)
    err = float(np.abs(G - w.terms[term]).max())
    assert err <= ABS_TOL, f"{name} {term}: {err:.2e} from PySCF"
    assert np.abs(G.sum(axis=0)).max() <= 1e-13 * np.abs(G).max()


def test_v_on_a_bare_nucleus_is_the_hosts() -> None:
    M = _m(SYNTHETIC.n_ao)
    G = whole(Target.V, SYNTHETIC, NUCLEI, M)
    want = _host(Target.V, SYNTHETIC, NUCLEI, M)
    assert np.abs(want[3]).max() > 0.0  # the bare nucleus has a row
    assert np.abs(G - want).max() <= 1e-13 * np.abs(want).max()
    assert np.abs(G.sum(axis=0)).max() <= 1e-13 * np.abs(G).max()


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: t.value)
def test_g_is_added_to_not_overwritten(target) -> None:
    basis, nuclei = _fixture("h2o_sto3g_j")
    M = _m(basis.n_ao)
    G0 = np.arange(9.0).reshape(3, 3)
    G = launch(target, basis, nuclei, M, 0, 1, G0.copy())
    want = launch(target, basis, nuclei, M, 0, 1, np.zeros((3, 3)))
    assert np.abs(G - (G0 + want)).max() <= 8 * EPS * np.abs(G0).max()
    assert not np.array_equal(G, want)


# ---------------------------------------------------------------------------
# The key, the name, the refusals
# ---------------------------------------------------------------------------


def test_the_keys_and_the_names() -> None:
    assert kr.rys_grad_spec(Target.S, 2, 1).key() == \
        "overlap/d1/(2,1)/b1/s.rys/literal"
    assert kr.rys_grad_spec(Target.T, 2, 1).key() == \
        "kinetic/d1/(2,1)/b1/t.rys/literal"
    assert kr.rys_grad_spec(Target.V, 2, 1).key() == \
        "nuclear/d1/(2,1)/b1/v.rys/literal"
    assert [kr.rys_grad_name((t, 2, 1)) for t in TARGETS] == [
        "rgs_21", "rgt_21", "rgv_21"]
    for t in TARGETS:
        assert kr.build_rys_grad_kernel(kr.rys_grad_spec(t, 1, 3)).name == \
            kr.rys_grad_name((t, 1, 3))
    names = {kr.rys_grad_name((t, *c)) for t in TARGETS for c in CLASSES}
    assert len(names) == len(TARGETS) * len(CLASSES)


@pytest.mark.parametrize("spec", [
    Spec(Operator.OVERLAP, 0, (1, 0), Target.S, engine=Engine.RYS),
    Spec(Operator.OVERLAP, 1, (1, 0), Target.S, engine=Engine.HGP),
    Spec(Operator.NUCLEAR, 1, (1, 0), Target.V),
    Spec(Operator.DIPOLE, 0, (1, 0), Target.DIPOLE, engine=Engine.RYS),
], ids=lambda s: s.key())
def test_another_key_is_refused(spec) -> None:
    with pytest.raises(ValueError, match="not a d1 Rys S / T / V key"):
        kr.build_rys_grad_kernel(spec)


def test_above_f_is_refused() -> None:
    for t in TARGETS:
        with pytest.raises(ValueError, match="through f only"):
            kr.build_rys_grad_kernel((t, kr.L_MAX + 1, 0))


def test_the_spec_admits_s_t_v_on_rys_at_order_one_only() -> None:
    for op, t in ((Operator.OVERLAP, Target.S), (Operator.KINETIC, Target.T),
                  (Operator.NUCLEAR, Target.V)):
        assert Spec(op, 1, (1, 0), t, engine=Engine.RYS).engine is Engine.RYS
        with pytest.raises(ValueError, match="second derivative"):
            Spec(op, 2, (1, 0), t, engine=Engine.RYS)
    with pytest.raises(ValueError, match="derivative order 1 on target"):
        Spec(Operator.DIPOLE, 1, (1, 0), Target.DIPOLE, engine=Engine.RYS)


# ---------------------------------------------------------------------------
# The shape: a drop-in for the HGP twin
# ---------------------------------------------------------------------------


def _skeleton(stmts):
    """`stmts` without its notes and with the record loop's body emptied:
    what the Rys and HGP units of one class must share."""
    out = []
    for s in stmts:
        if isinstance(s, Note):
            continue
        if isinstance(s, For) and s.var == "kr":
            s = For(s.var, s.start, s.stop, s.step, ())
        elif isinstance(s, For):
            s = For(s.var, s.start, s.stop, s.step, _skeleton(s.body))
        elif isinstance(s, If):
            s = If(s.cond, _skeleton(s.then), _skeleton(s.orelse))
        out.append(s)
    return tuple(out)


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: t.value)
@pytest.mark.parametrize("cls", [(0, 0), (1, 2), (3, 3)], ids=str)
def test_a_drop_in_for_the_hgp_twin(target, cls) -> None:
    rys = kr.build_rys_grad_kernel((target, *cls))
    hgp = _TWIN[target](cls)
    assert rys.params == hgp.params
    assert _skeleton(rys.body) == _skeleton(hgp.body)
    assert rys.body != hgp.body


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: t.value)
@pytest.mark.parametrize("cls", CLASSES, ids=str)
def test_every_local_is_read_the_rule_in_v_alone(target, cls) -> None:
    k = kr.build_rys_grad_kernel((target, *cls))
    stmts = list(walk(k.body))
    assert not any(isinstance(s, Raw) for s in stmts)
    adds = [s for s in stmts if isinstance(s, AtomicAdd)]
    assert len(adds) == (9 if target is Target.V else 6)
    assert all(a.dst.array == "G" for a in adds)
    rules = [s for s in stmts if isinstance(s, Rys)]
    if target is Target.V:
        assert len(rules) == 1 and rules[0].n == n_roots(sum(cls) + 1)
    else:
        assert not rules
    read: set[str] = set()

    def scan(e) -> None:
        if isinstance(e, Var):
            read.add(e.name)
        elif isinstance(e, Index):
            read.add(e.array)
            for x in e.at:
                scan(x)
        elif isinstance(e, Call):
            for x in e.args:
                scan(x)
        elif isinstance(e, Weighted):
            for t in e.terms:
                if t.g.name_in_kernel is not None:
                    read.add(t.g.name_in_kernel)
                scan(t.src)

    for s in stmts:  # test_kernel_hgt.py's scan
        for f in ("init", "value", "cond", "start", "stop", "step", "t"):
            v = getattr(s, f, None)
            if v is not None and not isinstance(v, (int, str)):
                scan(v)
        dst = getattr(s, "dst", None)
        if isinstance(dst, Index):
            scan(dst)
        if isinstance(s, Rys):
            read |= {s.nodes, s.weights}
    declared = {s.name for s in stmts if isinstance(s, Decl)}
    assert declared <= read, sorted(declared - read)
