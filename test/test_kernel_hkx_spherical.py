"""`kernel_hkx`'s SPHERICAL INPUT (#802 part 2), interpreted.

THE WITNESSES:

- THE CARTESIAN KERNEL over the Cartesian density `M = Cᵀ Ms C`, shell
  block by shell block (`C[mu, i] = aux_harmonics(l)[mu][i]`), the
  spherical form's own reduction: `sshkx_` against the rolled `hkx_` on
  synthetic records (the kernel is bilinear in its density and reads the
  geometry only through its records, so random records, one ket segment
  and a random symmetric `Ms` exercise every term). Every K class with
  each `l <= 2` (81; by `tiers.by_l` on the raised `L + 2`), and g classes
  with the g shell on each of the four centres, two at once, (sg|pf) and
  (gd|gd) (`slow`). Not (gg|gg): one bra and one ket record of it did
  not finish in over two hours interpreted on a 4-core container
  (2026-12-09), so it is held by its compile alone. At s and p the
  transform is the identity and the forms are the rolled Cartesian text's
  arithmetic: `==`.
- THE HOST: `hessian.host.exchange_hessian` over the Cartesian `Cᵀ Ds C`,
  against `sshkx_` over the spherical `Ds`, one bra shell pair `(l_a on A,
  l_c on B)` against one ket pair `(l_b on B, l_d on C)` of a three-atom
  basis with a single-primitive s, p, d, f and g shell on each atom (every
  term live, as test_kernel_hkx.py's TRI_SPDF): every K class with `la +
  lc + lb + ld <= 4` (70, g included; by `tiers.by_l` on `L + 2`).
- LIBCINT (`oracle`, `slow`): `oracle.generate.hkx_array` -- libcint's
  `int2e_ipip1` / `_ipvip1` / `_ip1ip2` `_cart` contracted with the closed
  form `Gam = D (x) D` in K's pairing -- on three atoms, a g shell on A
  and an s on B and on C, the spherical density's g-g block zero: the
  whole `d2 E_K` is then the nine classes with each `l` in {0, 4} and no
  bra or ket pair g-g, so the nine `sshkx_` launches summed are the whole
  Hessian. Held to `WITNESS_TOL = 1e-12` of `max|H|` (#802), and the sum
  to `H = Hᵀ` and `SUM_A H = 0` (translational invariance) within
  `CHECK_TOL = 1e-13` of the scale, the absolute twin's `max`.

ROUND-OFF. Against the Cartesian kernel: `|H_sph - H_cart| <= TOL scale`,
`scale` the Cartesian kernel's `max |H|` over `|C|ᵀ |Ms| |C|`, `TOL = 16
eps`. Against the host: test_kernel_hkx.py's `absolute=True` twin and its
`TOL`, the host run over the same Cartesian density.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.gradient import host as gh
from felizjueves.hessian import host
from felizjueves.hessian.kernel_hkx import (
    PARAMS,
    build_hkx_kernel,
    hkx_name,
    launch_shape,
)
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd import e_fragment as ef
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre

EPS = 2.0 ** -52
TOL = 16 * EPS
WITNESS_TOL = 1e-12
CHECK_TOL = 1e-13


# ---------------------------------------------------------------------------
# The transform
# ---------------------------------------------------------------------------


def _C(l: int) -> np.ndarray:  # noqa: E741
    return np.array(aux_harmonics(l))


def _layout(ls: list[int]) -> tuple[list[int], list[int], int, int]:
    """Cartesian and spherical first functions of each shell, and both
    widths."""
    oc, os_, nc, ns = [], [], 0, 0
    for l in ls:  # noqa: E741
        oc.append(nc)
        os_.append(ns)
        nc += len(ef.cartesians(l))
        ns += 2 * l + 1
    return oc, os_, nc, ns


def _to_cart(ls: list[int], Ms: np.ndarray, *, absolute: bool = False
             ) -> np.ndarray:
    """`Cᵀ Ms C` shell block by shell block (`|C|ᵀ |Ms| |C|` with
    `absolute`)."""
    oc, os_, nc, _ = _layout(ls)
    f = np.abs if absolute else (lambda x: x)
    out = np.zeros((nc, nc))
    for i, li in enumerate(ls):
        for j, lj in enumerate(ls):
            blk = f(Ms[os_[i]:os_[i] + 2 * li + 1, os_[j]:os_[j] + 2 * lj + 1])
            out[oc[i]:oc[i] + len(ef.cartesians(li)),
                oc[j]:oc[j] + len(ef.cartesians(lj))] = (
                f(_C(li)).T @ blk @ f(_C(lj)))
    return out


def _id(am) -> str:
    return "".join(map(str, am))


def _arrays(d: dict) -> dict:
    return {k: np.array(v, dtype=np.int32
                        if k.startswith(("off", "atom", "seg"))
                        else np.float64) for k, v in d.items()}


# ---------------------------------------------------------------------------
# sshkx_ on synthetic records, against the rolled Cartesian kernel
# ---------------------------------------------------------------------------

# Every momentum twice, so a class has two shell pairs of its momenta.
SHELLS = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0]
N_ATOM = 3


def _pick(l: int) -> list[int]:  # noqa: E741
    return [i for i, x in enumerate(SHELLS) if x == l]


@cache
def _records(am: tuple[int, int, int, int], n_pairs: int) -> tuple[dict, dict]:
    """`n_pairs` bra and ket shell pairs of class `am`, one record each,
    random geometry, every ket in one segment: the Cartesian arrays and the
    spherical ones (the offsets the only difference)."""
    la, lc, lb, ld = am
    rng = np.random.default_rng(1000 * la + 100 * lc + 10 * lb + ld)
    oc, os_, _, _ = _layout(SHELLS)
    bras = [(i, k) for i in _pick(la) for k in _pick(lc)][:n_pairs]
    kets = [(j, m) for j in _pick(lb) for m in _pick(ld)][:n_pairs]
    nb, nk = len(bras), len(kets)
    common = dict(
        n_bra=nb, n_ket=nk, n_seg=1, n_atom=N_ATOM,
        P=rng.uniform(-1, 1, (nb, 3)), zeta_ac=rng.uniform(0.6, 2.5, nb),
        XPA=rng.uniform(-0.6, 0.6, (nb, 3)),
        XPC=rng.uniform(-0.6, 0.6, (nb, 3)), s_ac=rng.uniform(0.3, 1.2, nb),
        ea_bra=rng.uniform(0.2, 1.4, nb), ec_bra=rng.uniform(0.2, 1.4, nb),
        atom_a=np.zeros(nb, np.int32), atom_c=np.ones(nb, np.int32),
        Q=rng.uniform(-1, 1, (nk, 3)), eta=rng.uniform(0.6, 2.5, nk),
        XQB=rng.uniform(-0.6, 0.6, (nk, 3)),
        XQD=rng.uniform(-0.6, 0.6, (nk, 3)), s_bd=rng.uniform(0.3, 1.2, nk),
        eb_ket=rng.uniform(0.2, 1.4, nk), ed_ket=rng.uniform(0.2, 1.4, nk),
        seg_start=np.array([0, nk], np.int32),
        seg_b=np.array([1], np.int32), seg_d=np.array([2], np.int32))

    def offs(o: list[int]) -> dict:
        return dict(
            off_a=np.array([o[i] for i, _ in bras], np.int32),
            off_c=np.array([o[k] for _, k in bras], np.int32),
            off_b=np.array([o[j] for j, _ in kets], np.int32),
            off_d=np.array([o[m] for _, m in kets], np.int32))

    return {**common, **offs(oc)}, {**common, **offs(os_)}


def _Ms(am) -> np.ndarray:
    _, _, _, ns = _layout(SHELLS)
    X = np.random.default_rng(7 + sum(am)).standard_normal((ns, ns))
    return X + X.T


def _run(kernel, arrays: dict, M: np.ndarray, lanes: int = 2) -> np.ndarray:
    grid, block = launch_shape(arrays["n_bra"], lanes)
    return Interpreter(kernel, launch=Launch(grid, block, lanes),
                       boys=boys).run(**arrays, n_ao=M.shape[0], M=M,
                                      H=np.zeros((N_ATOM, 3, N_ATOM, 3)))["H"]


def _differential(am, n_pairs: int) -> None:
    cart, sph = _records(am, n_pairs)
    Ms = _Ms(am)
    got = _run(build_hkx_kernel(am, spherical=True), sph, Ms)
    rolled = build_hkx_kernel(am, lowstack=True)
    want = _run(rolled, cart, _to_cart(SHELLS, Ms))
    if max(am) <= 1:
        assert got.tolist() == want.tolist()
        return
    scale = np.abs(_run(rolled, cart,
                        _to_cart(SHELLS, Ms, absolute=True))).max()
    assert scale > 0.0
    err = np.abs(got - want).max()
    assert err <= TOL * scale, f"{am}: {err / scale / EPS:.2f} eps"


SPD_CLASSES = [(a, c, b, d) for a in range(3) for c in range(3)
               for b in range(3) for d in range(3)]
# the g shell on each centre alone, on two at once, and the top classes
G_CLASSES = [(4, 0, 0, 0), (0, 4, 0, 0), (0, 0, 4, 0), (0, 0, 0, 4),
             (4, 4, 0, 0), (4, 0, 4, 0), (0, 4, 0, 4), (2, 4, 1, 3),
             (4, 2, 4, 2)]


@pytest.mark.parametrize("am", [by_l(c, sum(c) + 2, id=_id(c))
                                for c in SPD_CLASSES])
def test_the_spherical_input_is_the_rolled_kernel_over_ct_ms_c(am) -> None:
    _differential(am, 2)


@pytest.mark.slow
@pytest.mark.parametrize("am", G_CLASSES, ids=_id)
def test_a_g_class_is_the_rolled_kernel_over_ct_ms_c(am) -> None:
    """One bra and one ket record a class: (gd|gd) interprets for about an
    hour (module docstring: (gg|gg) is not run)."""
    _differential(am, 1)


def test_the_spherical_kernel_names_itself_and_keeps_the_contract() -> None:
    k = build_hkx_kernel((4, 2, 3, 1), spherical=True)
    assert k.name == "sshkx_42_31" == hkx_name((4, 2, 3, 1), spherical=True)
    assert tuple(p.name for p in k.params) == PARAMS
    assert {c.name for c in k.consts} == {
        f"sshkx_42_31_sc{l}_{p}" for l in (2, 3, 4)  # noqa: E741
        for p in ("off", "idx", "val")}
    # at s and p the transform is the identity: no table at all
    assert build_hkx_kernel((1, 0, 1, 1), spherical=True).consts == ()
    # the Cartesian kernels are untouched
    assert build_hkx_kernel((4, 2, 3, 1)).name == "hkx_42_31"
    assert build_hkx_kernel((4, 2, 3, 1)).consts == ()
    with pytest.raises(ValueError, match="rolled form only"):
        build_hkx_kernel((1, 1, 1, 1), spherical=True, lowstack=False)


# ---------------------------------------------------------------------------
# Against the host, over the Cartesian Cᵀ Ds C
# ---------------------------------------------------------------------------

_A, _B, _C3 = (0.0, 0.1, -0.2), (1.4, -0.3, 0.5), (-0.6, 1.1, 0.8)
_EXP = (1.1, 0.8, 0.65, 0.55, 0.5)
TRI_SPDFG = (Basis(tuple(Shell(l, X, (_EXP[l] * (1.0 + 0.15 * n),), (1.0,))
                         for n, X in enumerate((_A, _B, _C3))
                         for l in range(5))),  # noqa: E741
             ((2.0, _A), (1.0, _B), (3.0, _C3)))


def _shell(atom: int, l: int) -> int:  # noqa: E741
    return 5 * atom + l


@cache
def _host_density():
    basis, _ = TRI_SPDFG
    ls = [s.l for s in basis.shells]
    _, _, _, ns = _layout(ls)
    X = np.random.default_rng(11).standard_normal((ns, ns))
    Ds = X @ X.T / ns
    Dc = _to_cart(ls, Ds)
    return ls, Ds, (Dc + Dc.T) / 2  # symmetric to the bit the host demands


def _sph_launch(basis: Basis, nuclei, ls, Ds, am, bras=None, kets=None
                ) -> np.ndarray:
    """`sshkx_` over the records of K class `am` (of `bras x kets`), the
    spherical `Ds` at spherical offsets."""
    bra, ket, seg = host.exchange_hessian_records(
        basis, nuclei, am, bra_pairs=bras, ket_pairs=kets)
    _, os_, _, ns = _layout(ls)
    by_off = dict(zip(basis.offsets, os_, strict=True))
    arrays = _arrays({**bra, **ket, **seg})
    for k in ("off_a", "off_c", "off_b", "off_d"):
        arrays[k] = np.array([by_off[o] for o in arrays[k]], np.int32)
    n = len(nuclei)
    n_bra, n_ket = len(bra["s_ac"]), len(ket["s_bd"])
    if n_bra == 0 or n_ket == 0:
        return np.zeros((n, 3, n, 3))
    grid, block = launch_shape(n_bra, 4)
    return Interpreter(build_hkx_kernel(am, spherical=True),
                       launch=Launch(grid, block, 4), boys=boys).run(
        n_bra=n_bra, n_ket=n_ket, n_seg=len(seg["seg_b"]), n_ao=ns,
        n_atom=n, M=Ds, H=np.zeros((n, 3, n, 3)), **arrays)["H"]


def _host_check(am) -> None:
    basis, nuclei = TRI_SPDFG
    la, lc, lb, ld = am
    bras = [(_shell(0, la), _shell(1, lc))]
    kets = [(_shell(1, lb), _shell(2, ld))]
    ls, Ds, Dc = _host_density()
    H = _sph_launch(basis, nuclei, ls, Ds, am, bras, kets)
    n = len(nuclei)
    q = [bras[0] + kets[0]]
    want, twin = (np.array(host.exchange_hessian(
        basis, Dc, nuclei, one_centre=one_centre, quartets=q,
        absolute=a)).reshape(n, 3, n, 3) for a in (False, True))
    sc = float(twin.max())
    assert float(np.abs(want).max()) > 1e-4 * sc, am
    err = float(np.abs(H - want).max())
    assert err <= TOL * sc, f"{am}: {err / sc / EPS:.2f} eps of the twin"


HOST_CLASSES = [(a, c, b, d) for a in range(5) for c in range(5)
                for b in range(5) for d in range(5) if a + c + b + d <= 4]


@pytest.mark.parametrize("am", [by_l(c, sum(c) + 2, id=_id(c))
                                for c in HOST_CLASSES])
def test_the_spherical_kernel_is_the_host_hessian(am) -> None:
    _host_check(am)


# ---------------------------------------------------------------------------
# libcint's witness at g (`oracle`: PySCF at run time)
# ---------------------------------------------------------------------------

# each l in {0, 4}, neither the bra pair (a, b) nor the ket pair (c, d)
# g-g: D_ab D_cd vanishes on every other class of the molecule below
LIBCINT_CLASSES = [(a, c, b, d) for a in (0, 4) for c in (0, 4)
                   for b in (0, 4) for d in (0, 4)
                   if a + b < 8 and c + d < 8]


@cache
def _libcint_case():
    """Three atoms: a g shell on A, an s on B and on C (Cartesian, PySCF's
    normalisation through `oracle.basis.from_mole`); a random symmetric
    spherical density with its g-g block zero; libcint's whole skeleton
    exchange Hessian over its Cartesian image (`oracle.generate.hkx_array`,
    `E_K = 1/2 SUM (ij|kl) D_ik D_jl`, K's `(ac|bd) D_ab D_cd`)."""
    gto = pytest.importorskip("pyscf.gto")
    from oracle import basis as ob
    from oracle.generate import hkx_array
    mol = gto.M(atom=f"H1 {_A[0]} {_A[1]} {_A[2]}; H2 {_B[0]} {_B[1]} "
                     f"{_B[2]}; H3 {_C3[0]} {_C3[1]} {_C3[2]}", unit="bohr",
                basis={"H1": [[4, [0.55, 1.0]]], "H2": [[0, [0.9, 1.0]]],
                       "H3": [[0, [1.2, 1.0]]]},
                cart=True, spin=1, verbose=0)  # three H: an odd count
    basis = ob.from_mole(mol)
    nuclei = tuple((1.0, tuple(float(x) for x in mol.atom_coord(i)))
                   for i in range(mol.natm))
    ls = [s.l for s in basis.shells]
    assert ls == [4, 0, 0]
    _, _, _, ns = _layout(ls)
    X = np.random.default_rng(17).standard_normal((ns, ns))
    Ds = X + X.T
    Ds[:9, :9] = 0.0  # the g-g block
    D = _to_cart(ls, Ds)
    D = (D + D.T) / 2
    H = hkx_array(mol, D)
    quartets = [q for am in LIBCINT_CLASSES
                for q in gh.class_quartets(basis, am)]
    twin = float(np.abs(np.array(host.exchange_hessian(
        basis, D, nuclei, one_centre=one_centre, quartets=quartets,
        absolute=True))).max())
    return basis, nuclei, ls, Ds, H, twin


@pytest.mark.oracle
@pytest.mark.slow
def test_the_g_classes_sum_to_libcints_exchange_hessian() -> None:
    """THE LIBCINT WITNESS (#802): the nine `sshkx_` launches over the
    spherical `Ds` against libcint's whole `d2 E_K`, within `WITNESS_TOL`
    of its `max|H|`; the sum symmetric and translationally invariant."""
    basis, nuclei, ls, Ds, want, twin = _libcint_case()
    got = sum(_sph_launch(basis, nuclei, ls, Ds, am)
              for am in LIBCINT_CLASSES)
    top = float(np.abs(want).max())
    assert top > 0.0
    err = float(np.abs(got - want).max())
    assert err <= WITNESS_TOL * top, f"{err / top:.2e} of max|H|"
    n = len(nuclei)
    M = got.reshape(3 * n, 3 * n)
    assert np.abs(M - M.T).max() <= CHECK_TOL * twin
    assert np.abs(got.sum(axis=0)).max() <= CHECK_TOL * twin
