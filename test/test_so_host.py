"""`gradient.host_so`: the spin-orbit two-electron integrals (#817) on the
host, held to libcint and to their own identities.

- THE WITNESS (`oracle.manifest.so_witness`, H2O/STO-3G plus a d on O, its
  recorded RHF density): libcint's `int2e_p1vxp1_cart` as one ordered
  quartet per class through (dd|dd), and its `J_k` / `K_k`; and
  `int3c2e_pvxp1_cart` against an inline s..f aux basis. Each host function
  agrees with it at the oracle tier (`tolerance.F64_REL`, of the largest
  |want| the comparison carries). The witness's own checks need no host
  and are fast; a host comparison is `slow` by `tiers.by_l` on the highest
  SHIFTED class it integrates (`la + lb + 2 + lc + ld`, or `+ lP`).
- THE IDENTITIES, to rounding: `W_k(ab|cd) = -W_k(ba|cd)`, `W_k(ab|cd) =
  W_k(ab|dc)`, `W_k(ab|P) = -W_k(ba|P)` -- each side an independent
  evaluation, `so_eri` mirrors nothing -- and `K' = -K^T` for a symmetric
  density, `J_k` antisymmetric in (m, n).
- `oracle`: the witness is what PySCF computes today.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from oracle import basis as ob
from oracle import manifest
from oracle.tolerance import F64_REL
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.gradient import host_so
from felizjueves.reference.pq import pq

ROUNDING = 1e-13  # an identity's two sides, of the larger |value|


@cache
def _witness() -> manifest.SOWitness:
    return manifest.so_witness()


@cache
def _basis() -> Basis:
    return ob.from_fixture(_witness().parent)


@cache
def _aux() -> Basis:
    return Basis(tuple(Shell(s.l, s.centre, s.exponents, s.coefficients)
                       for s in _witness().aux.shells))


def _within(got: np.ndarray, want: np.ndarray, scale: float, what: str
            ) -> None:
    err = float(np.abs(got - want).max())
    assert err <= F64_REL * scale, (
        f"{what}: max |got - want| = {err:.3e} > {F64_REL:.0e} x {scale:.3e}")


def _ls(q) -> list[int]:
    return [_witness().parent.converted.shells[i].l for i in q]


# --- the witness alone ---------------------------------------------------------

def test_the_witness_loads_and_has_every_class_through_d() -> None:
    w = _witness()
    nao = w.parent.nao
    assert w.parent.name == manifest.SO_PARENT
    classes = {tuple(_ls(q)) for q in w.quartets}
    assert classes == {(a, b, c, d) for a in range(3) for b in range(a, 3)
                       for c in range(3) for d in range(c, 3)}
    assert w.j.shape == w.k.shape == (3, nao, nao)
    assert w.eri3.shape == (3, nao, nao, sum(
        (s.l + 1) * (s.l + 2) // 2 for s in w.aux.shells))
    assert {s.l for s in w.aux.shells} == {0, 1, 2, 3}
    assert np.abs(w.j).max() > 1e-2 and np.abs(w.k).max() > 1e-2


def test_the_witness_j_is_antisymmetric_and_its_eri3_too() -> None:
    w = _witness()
    assert np.abs(w.j + w.j.transpose(0, 2, 1)).max() <= (
        ROUNDING * np.abs(w.j).max())
    assert np.abs(w.eri3 + w.eri3.transpose(0, 2, 1, 3)).max() <= (
        ROUNDING * np.abs(w.eri3).max())


def test_the_witness_refuses_another_parents_density(tmp_path) -> None:
    import json
    import shutil
    w = _witness()
    for p in w.paths:
        shutil.copy(p, tmp_path / p.name)
    raw = json.loads(w.paths[0].read_text())
    raw["provenance"]["density_sha256"] = "0" * 64
    (tmp_path / w.paths[0].name).write_text(json.dumps(raw))
    with pytest.raises(manifest.FixtureError, match="density_sha256"):
        manifest.so_witness(where=tmp_path)


# --- the host against the witness ----------------------------------------------

QUARTETS = [by_l(q, sum(_ls(q)) + 2, id="".join(map(str, _ls(q))) + "-"
                 + "_".join(map(str, q)))
            for q in sorted(manifest.so_witness().quartets)]


@pytest.mark.parametrize("q", QUARTETS)
def test_a_quartet_is_libcints_int2e_p1vxp1(q) -> None:
    w = _witness()
    scale = max(float(np.abs(v).max()) for v in w.quartets.values())
    got = host_so.so_quartet(*(_basis().shells[i] for i in q), pq=pq)
    _within(got, w.quartets[q], scale, f"quartet {q}")


@cache
def _tensor() -> np.ndarray:
    return host_so.so_eri(_basis(), pq=pq)


@pytest.mark.slow
def test_j_and_k_are_libcints_contracted() -> None:
    w = _witness()
    D = w.parent.density
    W = _tensor()
    J = host_so.so_j(_basis(), D, pq=pq, W=W)
    K = host_so.so_k(_basis(), D, pq=pq, W=W)
    _within(J, w.j, float(np.abs(w.j).max()), "J_k")
    _within(K, w.k, float(np.abs(w.k).max()), "K_k")


@pytest.mark.slow
def test_the_tensor_meets_every_recorded_quartet() -> None:
    w, off = _witness(), _basis().offsets
    scale = max(float(np.abs(v).max()) for v in w.quartets.values())
    sh = _basis().shells
    for q, want in w.quartets.items():
        sl = tuple(slice(off[i], off[i] + sh[i].n_cart) for i in q)
        _within(_tensor()[(slice(None), *sl)], want, scale, f"tensor {q}")


def _eri3_l() -> int:
    return (2 * max(s.l for s in _basis().shells) + 2
            + max(s.l for s in _aux().shells))


@pytest.mark.parametrize("rng", [by_l(None, _eri3_l(), id="all"),
                                 by_l((1, 4), _eri3_l(), id="p-only")])
def test_eri3_is_libcints_int3c2e_pvxp1(rng) -> None:
    w = _witness()
    got = host_so.so_eri3(_basis(), _aux(), pq=pq, aux_range=rng)
    want = w.eri3 if rng is None else w.eri3[..., rng[0]:rng[1]]
    _within(got, want, float(np.abs(w.eri3).max()), f"W_k(mn|P) {rng}")


def test_an_aux_range_off_the_shell_boundaries_is_refused() -> None:
    with pytest.raises(ValueError, match="shell boundaries"):
        host_so.so_eri3(_basis(), _aux(), pq=pq, aux_range=(0, 2))


# --- the identities --------------------------------------------------------------

_A, _B, _C = (0.0, 0.1, -0.2), (1.4, -0.3, 0.5), (-0.6, 1.1, 0.8)


def _sh(l: int, c, ex=(1.1, 0.35), co=(0.6, 0.5)) -> Shell:  # noqa: E741
    return Shell(l, c, ex, co)


# ordered quartets on three centres, every l through d
IDENTITY_QUARTETS = [
    by_l(q, sum(s.l for s in q) + 2,
         id="".join(str(s.l) for s in q))
    for q in (
        (_sh(0, _A), _sh(0, _B), _sh(0, _C), _sh(0, _A, (0.7,), (1.0,))),
        (_sh(1, _A), _sh(0, _B), _sh(0, _C), _sh(0, _B)),
        (_sh(0, _B), _sh(1, _C), _sh(1, _A), _sh(0, _C)),
        (_sh(1, _A), _sh(1, _B), _sh(0, _C), _sh(1, _C, (0.9,), (1.0,))),
        (_sh(2, _A), _sh(1, _B), _sh(1, _C), _sh(0, _A)),
        (_sh(2, _B), _sh(2, _A), _sh(2, _C), _sh(1, _B)),
    )
]


def _close(x: np.ndarray, y: np.ndarray, what: str) -> None:
    scale = max(float(np.abs(x).max()), float(np.abs(y).max()))
    assert scale > 0, f"{what}: both sides are zero"
    err = float(np.abs(x - y).max())
    assert err <= ROUNDING * scale, f"{what}: {err:.2e} of {scale:.2e}"


@pytest.mark.parametrize("q", IDENTITY_QUARTETS)
def test_w_is_antisymmetric_in_the_bra_pair(q) -> None:
    a, b, c, d = q
    _close(host_so.so_quartet(a, b, c, d, pq=pq),
           -host_so.so_quartet(b, a, c, d, pq=pq).transpose(0, 2, 1, 3, 4),
           "W(ab|cd) = -W(ba|cd)")


@pytest.mark.parametrize("q", IDENTITY_QUARTETS)
def test_w_is_symmetric_in_the_ket_pair(q) -> None:
    a, b, c, d = q
    _close(host_so.so_quartet(a, b, c, d, pq=pq),
           host_so.so_quartet(a, b, d, c, pq=pq).transpose(0, 1, 2, 4, 3),
           "W(ab|cd) = W(ab|dc)")


@pytest.mark.parametrize("q", IDENTITY_QUARTETS)
def test_w3_is_antisymmetric_in_the_bra_pair(q) -> None:
    a, b, p, _ = q
    _close(host_so.so_eri3_block(a, b, p, pq=pq),
           -host_so.so_eri3_block(b, a, p, pq=pq).transpose(0, 2, 1, 3),
           "W(ab|P) = -W(ba|P)")


def test_a_same_shell_pair_is_antisymmetric_within_itself() -> None:
    a, c = _sh(1, _A), _sh(0, _B)
    W = host_so.so_quartet(a, a, c, c, pq=pq)
    _close(W, -W.transpose(0, 2, 1, 3, 4), "W(aa'|cc) = -W(a'a|cc)")


SMALL = [
    by_l(Basis((_sh(0, _A), _sh(0, _B, (0.8,), (1.2,)), _sh(0, _C))), 2,
         id="sss"),
    by_l(Basis((_sh(0, _A), _sh(1, _B), _sh(0, _C))), 4, id="sps"),
    by_l(Basis((_sh(1, _A), _sh(0, _B), _sh(2, _C))), 10, id="psd"),
]


def _density(basis: Basis) -> np.ndarray:
    X = np.random.default_rng(17).standard_normal((basis.n_ao, basis.n_ao))
    return (X + X.T) / 2


@pytest.mark.parametrize("basis", SMALL)
def test_k_prime_is_minus_k_transposed_and_j_antisymmetric(basis) -> None:
    D = _density(basis)
    W = host_so.so_eri(basis, pq=pq)
    K = host_so.so_k(basis, D, pq=pq, W=W)
    Kp = host_so.so_k_prime(basis, D, pq=pq, W=W)
    J = host_so.so_j(basis, D, pq=pq, W=W)
    _close(Kp, -K.transpose(0, 2, 1), "K' = -K^T")
    _close(J, -J.transpose(0, 2, 1), "J_k = -J_k^T")
    _close(W, -W.transpose(0, 2, 1, 3, 4), "the tensor's bra")
    _close(W, W.transpose(0, 1, 2, 4, 3), "the tensor's ket")


def test_an_asymmetric_density_is_refused() -> None:
    basis = Basis((_sh(0, _A), _sh(0, _B)))
    D = np.array([[1.0, 0.2], [0.3, 1.0]])
    with pytest.raises(ValueError, match="symmetric density"):
        host_so.so_k(basis, D, pq=pq)


# --- against PySCF today ---------------------------------------------------------

@pytest.mark.oracle
def test_the_witness_is_what_pyscf_computes_today() -> None:
    pytest.importorskip("pyscf")
    import json

    from oracle import generate
    fresh = generate.so_build(manifest.SO_PARENT)
    for obj, path in zip(fresh, _witness().paths, strict=True):
        tracked = json.loads(path.read_text())
        assert generate.comparable(obj) == generate.comparable(tracked)
