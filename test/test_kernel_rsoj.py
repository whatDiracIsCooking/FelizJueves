"""`kernel_rsoj`: the spin-orbit Coulomb matrix `J_k(mn) = SUM_ls D_ls
W_k(mn|ls)` on Rys quadrature (`Target.SOJ` on `Engine.RYS`, #825),
interpreted, held to `gradient.host_so` (#817, itself held to libcint) and
to its MMD twin `soj_` (#819).

- PER ORDERED CLASS, every `(la lb | lc ld)` with each `l <= 2` (81) on
  a THREE-centre s, p, d basis (`SPD3`, two primitives on some shells): on
  two centres every distribution sits on one axis and an s-only class's
  `W_k`, an axial vector, vanishes. A random symmetric density: one
  interpreted `rsoj` launch per contraction-degree group of the class's
  ordered bra and ket pairs, against the host's `J_k` restricted to the
  same ordered quartets, built from `host_so.so_quartet`.
- THE RULE IS EXACT at `n_roots(L + 1)` (the cross product cancels the `L
  + 2` term, kernel_rsoj's docstring): a class built on the `L + 2` rule
  (`nodes=`) agrees with it, wherever that rule exists.
- WHOLE, every class of a basis summed: the s, p pair against
  `host_so.so_j`, `J_k = -J_k^T`, and against the MMD twin's interpreted
  output (`soj_`, test_kernel_soj.py's `launch_soj`, `Jp` the host's), on
  the pair and on `SPD3`; and the witness (H2O/STO-3G plus a d on O, its
  RHF density) against libcint's `J_k` (`slow`).

THE BARS. Against the host: the host suite's own, `F64_REL` (1e-12) of the
comparison's largest |want| (test/test_so_host.py, test_kernel_soj.py).
Against the MMD twin: test/test_hgp_eri.py's cross-engine bound, `TOL =
1e-12` of the larger side's max, carried through the linear contraction
(test_kernel_ghj.py's and test_kernel_grys.py's bar).

THE L CUT: a class is `slow` when its RAISED total, `la + lb + lc + ld +
2`, is above `FAST_L_MAX` -- the 2D integrals it builds reach two orders
up.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from oracle import basis as ob
from oracle import manifest
from oracle.tolerance import F64_REL
from test_gradient_host import PAIR_SP
from test_kernel_soj import _bras, _classes, launch_soj
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.fock.kernel_f import pack
from felizjueves.eri.hjk.walk_hjk import pair_record
from felizjueves.gradient import host as gh
from felizjueves.gradient import host_so
from felizjueves.gradient import kernel_rsoj as RS
from felizjueves.ir import AtomicAdd, Intent, Rys, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre, pq
from felizjueves.rys.roots import N_MAX, n_roots, roots_weights
from felizjueves.spec import Engine, Operator, Spec, Target

LMAX = 2
TOL = 1e-12  # test_hgp_eri.py's cross-engine bound
CLASSES = [(la, lb, lc, ld) for la in range(LMAX + 1)
           for lb in range(LMAX + 1) for lc in range(LMAX + 1)
           for ld in range(LMAX + 1)]

_A, _B, _C = (0.0, 0.1, -0.2), (1.1, -0.4, 0.6), (-0.5, 0.9, 0.7)
SPD3 = (Basis((Shell(0, _A, (1.2, 0.4), (0.6, 0.5)), Shell(1, _A, (0.9,), (1.1,)),
               Shell(2, _A, (0.7, 0.3), (0.8, 0.4)), Shell(1, _B, (1.3, 0.5),
                                                           (0.7, 0.6)),
               Shell(0, _B, (0.6,), (0.9,)), Shell(2, _C, (0.8,), (1.0,)),
               Shell(0, _C, (1.0,), (0.8,)))),
        ((2.0, _A), (1.0, _B), (1.5, _C)))


def _density(n: int) -> np.ndarray:
    X = np.random.default_rng(13).standard_normal((n, n))
    return X @ X.T / n


@cache
def _case(name: str):
    """`(basis, nuclei, D)`."""
    if name == "witness":
        w = manifest.so_witness()
        nuclei = tuple((float(a.charge), tuple(a.coord))
                       for a in w.parent.atoms)
        return ob.from_fixture(w.parent), nuclei, np.asarray(w.parent.density)
    basis, nuclei = {"spd3": SPD3, "pair_sp": PAIR_SP}[name]
    return basis, nuclei, _density(basis.n_ao)


# --- the interpreted driver ----------------------------------------------------


def _ordered_pairs(basis, la: int, lb: int) -> dict[int, list]:
    """Every ordered shell pair of class `(la, lb)`, by its contraction
    degree (`kernel_f.pack` takes one degree per launch)."""
    sh = basis.shells
    out: dict[int, list] = {}
    for a, sa in enumerate(sh):
        for b, sb in enumerate(sh):
            if (sa.l, sb.l) == (la, lb):
                n = len(sa.exponents) * len(sb.exponents)
                out.setdefault(n, []).append((a, b))
    return out


@cache
def _kernel(cls: tuple[int, int, int, int], nodes: int | None = None):
    return RS.build_rsoj_kernel(cls, nodes=nodes)


def launch_rsoj(basis, D: np.ndarray, cls, J: np.ndarray, *,
                threads: int = 4, nodes: int | None = None) -> np.ndarray:
    """Every ordered quartet of class `cls` through interpreted `rsoj`
    launches, added into `J`; returns it."""
    sh = basis.shells
    kern = _kernel(tuple(cls), nodes)
    la, lb, lc, ld = cls
    for bra in _ordered_pairs(basis, la, lb).values():
        for ket in _ordered_pairs(basis, lc, ld).values():
            pb = pack([pair_record(basis, a, b, G=0.0) for a, b in bra])
            pk = pack([pair_record(basis, c, d, G=0.0) for c, d in ket])
            arrs = {
                "bra_prim": np.array(pb.prim),
                "bra_exp": np.array([(x, y) for a, b in bra
                                     for x in sh[a].exponents
                                     for y in sh[b].exponents]),
                "AB": np.array(pb.sep), "ket_prim": np.array(pk.prim),
                "CD": np.array(pk.sep),
                "bra_ao": np.array(pb.ao, dtype=np.int32),
                "ket_ao": np.array(pk.ao, dtype=np.int32)}
            grid, block = RS.launch_shape(pb.n, threads)
            J = Interpreter(kern, launch=Launch(grid, block, threads),
                            boys=boys, rys=roots_weights).run(
                n_bra=pb.n, n_ket=pk.n, k_ab=pb.degree, k_cd=pk.degree,
                n_ao=basis.n_ao, D=D, J=J,
                **{p.name: arrs[p.name] for p in kern.params
                   if p.name in arrs})["J"]
    return J


def interpreted_rsoj(name: str) -> np.ndarray:
    """`J[3, n, n]` from every ordered class of the case's basis."""
    basis, _, D = _case(name)
    J = np.zeros((3, basis.n_ao, basis.n_ao))
    ls = sorted({s.l for s in basis.shells})
    for cls in ((a, b, c, d) for a in ls for b in ls for c in ls for d in ls):
        J = launch_rsoj(basis, np.asarray(D, dtype=np.float64), cls, J)
    return J


def interpreted_soj(name: str) -> np.ndarray:
    """The MMD twin's `J[3, n, n]` from every class of the case's basis,
    interpreted (test_kernel_soj.py's launch), `Jp` the host's."""
    basis, nuclei, D = _case(name)
    kets = gh.coulomb_kets(basis, D)
    J = np.zeros((3, basis.n_ao, basis.n_ao))
    for la, lb in _classes(basis):
        rec = gh.records(basis, nuclei, la, lb)
        jp = np.array([gh.coulomb_jp(P, z, la + lb + 2, kets,
                                     one_centre=one_centre)
                       for P, z in _bras(rec)])
        J = launch_soj(basis, nuclei, la, lb, J, jp)
    return J


# --- the host, restricted to a class -------------------------------------------


@cache
def _quartet(i: int, j: int, c: int, d: int) -> np.ndarray:
    sh = SPD3[0].shells
    return host_so.so_quartet(sh[i], sh[j], sh[c], sh[d], pq=pq)


def _host_class(cls) -> np.ndarray:
    """The host's `J_k` over the ordered quartets of class `cls` on
    `SPD3`."""
    basis, _, D = _case("spd3")
    sh, off = basis.shells, basis.offsets
    la, lb, lc, ld = cls
    out = np.zeros((3, basis.n_ao, basis.n_ao))
    for pairs in _ordered_pairs(basis, la, lb).values():
        for i, j in pairs:
            ri = slice(off[i], off[i] + sh[i].n_cart)
            rj = slice(off[j], off[j] + sh[j].n_cart)
            for kets in _ordered_pairs(basis, lc, ld).values():
                for c, d in kets:
                    Dcd = D[off[c]:off[c] + sh[c].n_cart,
                            off[d]:off[d] + sh[d].n_cart]
                    out[:, ri, rj] += np.einsum(
                        "xabcd,cd->xab", _quartet(i, j, c, d), Dcd)
    return out


def _within(got: np.ndarray, want: np.ndarray, what: str,
            tol: float = F64_REL) -> float:
    scale = float(np.abs(want).max())
    assert scale > 0.0, what
    err = float(np.abs(got - want).max())
    assert err <= tol * scale, (
        f"{what}: max |got - want| = {err:.3e} > {tol:.0e} x {scale:.3e}")
    return err / scale


# --- per ordered class, against the host ---------------------------------------


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 2, id="".join(map(str, c)))
                                 for c in CLASSES])
def test_each_ordered_class_is_the_host_restricted_to_it(cls) -> None:
    basis, _, D = _case("spd3")
    assert all(_ordered_pairs(basis, *p) for p in (cls[:2], cls[2:])), cls
    J = launch_rsoj(basis, D, cls, np.zeros((3, basis.n_ao, basis.n_ao)))
    rel = _within(J, _host_class(cls), f"class {cls}")
    print(f"\n{cls}: {rel:.2e} of max|want|")


# one class per even L whose L + 2 rule rys.roots still has: at odd L the
# two rules are one (n_roots(L + 1) == n_roots(L + 2))
_RAISED = [(0, 0, 0, 0), (1, 1, 0, 0), (1, 1, 1, 1), (2, 2, 1, 1)]


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 2, id="".join(map(str, c)))
                                 for c in _RAISED])
def test_the_l_plus_one_rule_is_the_l_plus_two_rule(cls) -> None:
    basis, _, D = _case("spd3")
    L = sum(cls)
    assert RS.n_roots_of(cls) == n_roots(L + 1) == n_roots(L + 2) - 1
    zero = np.zeros((3, basis.n_ao, basis.n_ao))
    lo = launch_rsoj(basis, D, cls, zero.copy())
    hi = launch_rsoj(basis, D, cls, zero.copy(), nodes=n_roots(L + 2))
    rel = _within(lo, hi, f"class {cls}, N = {n_roots(L + 1)} against "
                  f"{n_roots(L + 2)}")
    print(f"\n{cls}: {rel:.2e} of max|L + 2 rule|")


# --- whole, against the host, the MMD twin and libcint -------------------------


@pytest.mark.slow  # the (pp|pp) class is above FAST_L_MAX raised
def test_the_whole_matrix_of_an_sp_pair_is_the_hosts_and_the_mmd_twins(
        ) -> None:
    basis, _, D = _case("pair_sp")
    J = interpreted_rsoj("pair_sp")
    rel = _within(J, host_so.so_j(basis, D, pq=pq), "J_k against the host")
    assert np.abs(J + J.transpose(0, 2, 1)).max() <= 1e-13 * np.abs(J).max()
    x = _within(J, interpreted_soj("pair_sp"), "J_k against soj_", TOL)
    print(f"\npair_sp: {rel:.2e} (host), {x:.2e} (soj_) of max|want|")


@pytest.mark.slow  # every class through (dd|dd)
def test_the_whole_matrix_of_spd3_is_the_mmd_twins() -> None:
    J = interpreted_rsoj("spd3")
    x = _within(J, interpreted_soj("spd3"), "J_k against soj_", TOL)
    print(f"\nspd3: {x:.2e} of max|soj_|")


@pytest.mark.slow  # every class of the witness, d on O, through the interpreter
def test_the_witness_is_libcints_j() -> None:
    w = manifest.so_witness()
    J = interpreted_rsoj("witness")
    e = _within(J, w.j, "J_k against libcint")
    print(f"\nwitness: {e:.2e} of max|libcint|")


# --- the key, the name, the refusals --------------------------------------------


def test_the_key_is_the_bra_pair_on_rys() -> None:
    s = RS.rsoj_spec(2, 1)
    assert (s.target, s.engine, s.derivative_order, s.am, s.levers) == (
        Target.SOJ, Engine.RYS, 0, (2, 1), ())
    assert s.key() == "coulomb/d0/(2,1)/b1/soj.rys/literal"
    assert RS.rsoj_name(s, (1, 0)) == RS.rsoj_name((2, 1, 1, 0)) == "rsoj_2110"
    assert RS.build_rsoj_kernel(s, (1, 0)).name == "rsoj_2110"


def test_the_builder_refuses_another_key_a_lever_and_no_ket() -> None:
    with pytest.raises(TypeError, match="ket"):
        RS.build_rsoj_kernel(RS.rsoj_spec(0, 0))
    with pytest.raises(TypeError):
        RS.build_rsoj_kernel((0, 0))  # type: ignore[arg-type]
    mmd = Spec(Operator.COULOMB, 0, (0, 0), Target.SOJ)
    with pytest.raises(ValueError, match="Engine.RYS at order 0 only"):
        RS.build_rsoj_kernel(mmd, (0, 0))
    # the key itself refuses a lever (levers.DEFAULT_REFUSALS["soj.rys"])
    with pytest.raises(ValueError, match="no option surface"):
        Spec(Operator.COULOMB, 0, (0, 0), Target.SOJ, ("ordered",),
             engine=Engine.RYS)


def test_the_rule_reaches_dd_dd_and_no_further() -> None:
    assert RS.RSOJ_L_MAX == 8 and N_MAX == 5
    assert RS.n_roots_of((2, 2, 2, 2)) == 5
    k = RS.build_rsoj_kernel((0, 0, 0, 0))
    assert [s.n for s in walk(k.body) if isinstance(s, Rys)] == [1]
    with pytest.raises(ValueError, match="needs 6 Rys nodes"):
        RS.rsoj_name((3, 2, 2, 2))
    with pytest.raises(ValueError, match=r"outside 1\.\.5"):
        RS.build_rsoj_kernel((0, 0, 0, 0), nodes=0)


def test_the_kernel_takes_no_screen_and_adds_three_per_element() -> None:
    cls = (1, 2, 1, 0)
    k = RS.build_rsoj_kernel(cls)
    names = tuple(p.name for p in k.params)
    assert names == RS.params_of(cls)
    assert not {"tau", "Dsh", "G_ab", "G_cd", "CD", "bra_atom"} & set(names)
    assert "CD" in RS.params_of((0, 0, 0, 1))
    J = next(p for p in k.params if p.name == RS.J_OUT)
    assert J.intent is Intent.OUT and J.shape[0].value == 3
    adds = [s for s in walk(k.body) if isinstance(s, AtomicAdd)]
    assert len(adds) == 3 * 3 * 6 and {a.dst.array for a in adds} == {"J"}
