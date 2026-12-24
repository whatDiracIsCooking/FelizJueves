"""`kernel_soj`: the spin-orbit Coulomb matrix `J_k(mn) = SUM_ls D_ls
W_k(mn|ls)` as a generated kernel on MMD (`Target.SOJ`, #819), held in the
interpreter to `gradient.host_so` (#817), itself held to libcint.

- PER BRA CLASS, every ordered class through (dd) on a two-centre s, p, d
  basis whose shell order reaches all nine (`SPD`, two primitives on some
  shells), a random symmetric density: one interpreted `soj` launch over
  every record of the class, `Jp` the host's (`gradient.host.coulomb_jp`
  at `L + 2`), against the host's `J_k` on the same shell pairs and their
  mirrors, built from `host_so.so_quartet` over every ket quartet.
- THE CHAIN, interpreted: `Jp` from the INTERPRETED d0 `[p|q]` kernel of
  `soj_pq_spec`'s class (the bra raised by two) over the J chain's kets,
  every class of the s, p pair basis, against `host_so.so_j`.
- THE WITNESS (`slow`): every class of H2O/STO-3G plus a d on O
  (`oracle.manifest.so_witness`, its recorded RHF density) against
  libcint's `J_k` and against `host_so.so_j`.

THE BAR is the host suite's own (test/test_so_host.py): `F64_REL` (1e-12)
of the comparison's largest |want|. `interpreted_soj(...)` is the
interpreted-output API the HGP and Rys twins (#822, #825) compare against:
`J[3, n, n]` from every class of a basis.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from oracle import basis as ob
from oracle import manifest
from oracle.tolerance import F64_REL
from test_gradient_host import PAIR_SP
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.j_coulomb.drive import KernelJP
from felizjueves.gradient import host as gh
from felizjueves.gradient import host_so
from felizjueves.gradient.kernel_soj import (
    build_soj_kernel,
    launch_shape,
    n_p2,
    soj_name,
    soj_pq_spec,
    soj_spec,
)
from felizjueves.ir import AtomicAdd, If, Intent, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd.hermite import hermite_order
from felizjueves.mmd.kernel import split
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre, pq
from felizjueves.spec import Engine, Operator, Spec, Target

LMAX = 2
CLASSES = [(la, lb) for la in range(LMAX + 1) for lb in range(LMAX + 1)]

_A, _B = (0.0, 0.1, -0.2), (1.1, -0.4, 0.6)
# shell order puts every ordered class (la, lb), la, lb <= 2, in some i <= j
SPD = (Basis((Shell(0, _A, (1.2, 0.4), (0.6, 0.5)), Shell(1, _A, (0.9,), (1.1,)),
              Shell(2, _A, (0.7, 0.3), (0.8, 0.4)), Shell(2, _B, (0.8,), (1.0,)),
              Shell(1, _B, (1.3, 0.5), (0.7, 0.6)), Shell(0, _B, (0.6,), (0.9,)))),
       ((2.0, _A), (1.0, _B)))


def _density(n: int) -> np.ndarray:
    X = np.random.default_rng(11).standard_normal((n, n))
    return X @ X.T / n


@cache
def _case(name: str):
    """`(basis, nuclei, D)`."""
    if name == "witness":
        w = manifest.so_witness()
        nuclei = tuple((float(a.charge), tuple(a.coord))
                       for a in w.parent.atoms)
        return ob.from_fixture(w.parent), nuclei, np.asarray(w.parent.density)
    basis, nuclei = {"spd": SPD, "pair_sp": PAIR_SP}[name]
    return basis, nuclei, _density(basis.n_ao)


@cache
def _kets(name: str):
    basis, _, D = _case(name)
    return gh.coulomb_kets(basis, D)


def _arrays(rec) -> dict:
    return dict(
        zeta_ab=np.array(rec["zeta_ab"]),
        XPA=np.array([rec[f"pa_{a}"] for a in "xyz"]).T.copy(),
        XPB=np.array([rec[f"pb_{a}"] for a in "xyz"]).T.copy(),
        s=np.array(rec["s_ab"]), ea_bra=np.array(rec["ea_bra"]),
        **{k: np.array(rec[k], dtype=np.int32) for k in ("off_a", "off_b")})


def _bras(rec) -> list:
    return [((rec["p_x"][r], rec["p_y"][r], rec["p_z"][r]), rec["zeta_ab"][r])
            for r in range(len(rec["s_ab"]))]


def _classes(basis: Basis) -> list[tuple[int, int]]:
    sh = basis.shells
    return sorted({(sh[i].l, sh[j].l) for i in range(len(sh))
                   for j in range(i, len(sh))})


def _host_jp(name: str, la: int, lb: int, rec) -> np.ndarray:
    return np.array([gh.coulomb_jp(P, z, la + lb + 2, _kets(name),
                                   one_centre=one_centre)
                     for P, z in _bras(rec)])


def _lq(n_q: int) -> int:
    return next(L for L in range(32) if len(hermite_order(L)) == n_q)


def _chain_jp(name: str, la: int, lb: int, rec) -> np.ndarray:
    """`Jp` at `L + 2` from the interpreted `[p|q]` of `soj_pq_spec`'s
    class, one ket class at a time."""
    bras = _bras(rec)
    by_lq: dict[int, list] = {}
    for k in _kets(name):
        by_lq.setdefault(_lq(len(k.qs)), []).append((k.Q, k.eta, k.dq))
    jp = KernelJP(boys=boys)
    out = np.zeros((len(bras), n_p2(la, lb)))
    for lq, kets in sorted(by_lq.items()):
        assert split(soj_pq_spec(la, lb, lq, 0)) == (la + lb + 2, lq)
        out += jp((la + 2, lb), (lq, 0), bras, kets)
    return out


def launch_soj(basis: Basis, nuclei, la: int, lb: int, J: np.ndarray,
               jp: np.ndarray) -> np.ndarray:
    """One interpreted `soj_{la}{lb}` launch over every record of the
    class, `jp` its `Jp` rows in record order; returns the updated `J`."""
    rec = gh.records(basis, nuclei, la, lb)
    n = len(rec["s_ab"])
    grid, block = launch_shape(n, 3)
    return Interpreter(build_soj_kernel((la, lb)),
                       launch=Launch(grid, block, 1)).run(
        n_rec=n, n_ao=basis.n_ao, n_rows=n, Jp=jp, J=J,
        row=np.arange(n, dtype=np.int32), **_arrays(rec))["J"]


def interpreted_soj(name: str, *, chain: bool = False) -> np.ndarray:
    """`J[3, n, n]` from every class of the case's basis, interpreted;
    `chain` takes `Jp` from the interpreted `[p|q]` kernel."""
    basis, nuclei, _ = _case(name)
    J = np.zeros((3, basis.n_ao, basis.n_ao))
    for la, lb in _classes(basis):
        rec = gh.records(basis, nuclei, la, lb)
        jp = (_chain_jp if chain else _host_jp)(name, la, lb, rec)
        J = launch_soj(basis, nuclei, la, lb, J, jp)
    return J


def _host_class(name: str, la: int, lb: int) -> np.ndarray:
    """The host's `J_k` on the class's shell pairs and their mirrors,
    zero elsewhere, from `so_quartet` over every ordered ket quartet."""
    basis, _, D = _case(name)
    sh, off = basis.shells, basis.offsets
    out = np.zeros((3, basis.n_ao, basis.n_ao))
    for i, j in gh.class_pairs(basis, la, lb):
        blk = np.zeros((3, sh[i].n_cart, sh[j].n_cart))
        for c in range(len(sh)):
            for d in range(len(sh)):
                W = host_so.so_quartet(sh[i], sh[j], sh[c], sh[d], pq=pq)
                Dcd = D[off[c]:off[c] + sh[c].n_cart,
                        off[d]:off[d] + sh[d].n_cart]
                blk += np.einsum("xabcd,cd->xab", W, Dcd)
        ri = slice(off[i], off[i] + sh[i].n_cart)
        rj = slice(off[j], off[j] + sh[j].n_cart)
        out[:, ri, rj] = blk
        out[:, rj, ri] = -blk.transpose(0, 2, 1)
    return out


def _within(got: np.ndarray, want: np.ndarray, what: str) -> float:
    scale = float(np.abs(want).max())
    assert scale > 0.0, what
    err = float(np.abs(got - want).max())
    assert err <= F64_REL * scale, (
        f"{what}: max |got - want| = {err:.3e} > {F64_REL:.0e} x {scale:.3e}")
    return err / scale


# --- the kernel, held to the host ---------------------------------------------


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 2, id=f"{c[0]}{c[1]}")
                                 for c in CLASSES])
def test_one_launch_over_the_bra_class_is_the_host_j(cls) -> None:
    basis, nuclei, _ = _case("spd")
    assert gh.class_pairs(basis, *cls), cls
    rec = gh.records(basis, nuclei, *cls)
    J = launch_soj(basis, nuclei, *cls, np.zeros((3, basis.n_ao, basis.n_ao)),
                   _host_jp("spd", *cls, rec))
    want = _host_class("spd", *cls)
    rel = _within(J, want, f"class {cls}")
    print(f"\n{cls}: {rel:.2e} of max|want|")


def test_the_chain_is_the_host_so_j() -> None:
    basis, _, D = _case("pair_sp")
    J = interpreted_soj("pair_sp", chain=True)
    want = host_so.so_j(basis, D, pq=pq)
    _within(J, want, "J_k, chain")
    # the mirror is -w_k exactly off a diagonal shell pair; on one, (a, b)
    # and (b, a) are summed over the records in different orders
    assert np.abs(J + J.transpose(0, 2, 1)).max() <= (
        1e-13 * np.abs(J).max())


@pytest.mark.slow  # every class of the witness, d on O, through the interpreter
def test_the_witness_is_libcints_j() -> None:
    w = manifest.so_witness()
    J = interpreted_soj("witness")
    e1 = _within(J, w.j, "J_k against libcint")
    basis, _, D = _case("witness")
    e2 = _within(J, host_so.so_j(basis, D, pq=pq), "J_k against the host")
    print(f"\nwitness: {e1:.2e} (libcint), {e2:.2e} (host) of max|want|")


# --- the kernel's shape -------------------------------------------------------


def test_the_key_the_name_and_the_pq_class() -> None:
    assert soj_spec(2, 1).key() == "coulomb/d0/(2,1)/b1/soj/literal"
    assert soj_spec(2, 1).engine is Engine.MMD
    assert soj_name((2, 1)) == build_soj_kernel((2, 1)).name == "soj_21"
    pqs = soj_pq_spec(2, 1, 1, 0)
    assert pqs.target is Target.J and pqs.derivative_order == 0
    assert split(pqs) == (5, 1)
    assert n_p2(2, 1) == len(hermite_order(5))


def test_another_key_is_refused() -> None:
    with pytest.raises(ValueError, match="not a Target.SOJ key"):
        build_soj_kernel(Spec(Operator.COULOMB, 0, (1, 0), Target.JAB))


def test_the_other_engines_are_built() -> None:
    # HGP since #822 (test_kernel_hsoj.py), Rys since #825
    # (test_kernel_rsoj.py): the key exists on every engine
    for e in (Engine.HGP, Engine.RYS):
        assert Spec(Operator.COULOMB, 0, (1, 0), Target.SOJ,
                    engine=e).engine is e


def test_the_parameters_and_the_one_output() -> None:
    k = build_soj_kernel((1, 2))
    assert [p.name for p in k.params] == [
        "n_rec", "n_ao", "n_rows", "zeta_ab", "XPA", "XPB", "s", "ea_bra",
        "off_a", "off_b", "row", "Jp", "J"]
    assert [p.name for p in k.params if p.intent is Intent.OUT] == ["J"]
    shapes = {p.name: p.shape for p in k.params}
    assert shapes["Jp"][1].value == n_p2(1, 2)
    assert shapes["J"][0].value == 3
    adds = [s for s in walk(k.body) if isinstance(s, AtomicAdd)]
    assert len(adds) == 6 and all(a.dst.array == "J" for a in adds)


def test_a_diagonal_pair_writes_the_direct_term_alone() -> None:
    def guarded(k) -> list:
        return [s for s in walk(k.body) if isinstance(s, If)
                and getattr(s.cond, "name", None) == "offd"]

    same = guarded(build_soj_kernel((2, 2)))
    assert len(same) == 1
    assert len([s for s in walk(same[0].then)
                if isinstance(s, AtomicAdd)]) == 3
    assert not guarded(build_soj_kernel((2, 1)))
