"""The spherical K Hessian emitted for both vendors (#802 part 2): the
`--hess-k-sph-l` ladder and a compile of each unit through (gg|gg) by nvcc
(sm_86) and hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --hess-k-sph-l [LMAX]` writes, for
every K class `(la, lc | lb, ld)`, each `l <= LMAX` (2 when the flag is
bare), `sshkx_{la}{lc}_{lb}{ld}` (`kernel_hkx`, THE SPHERICAL INPUT), less
`kernel_hkx.SPH_REFUSED`. It accepts 0..4, exits 2 above that, is NEVER in
the bare default and is not in KERNEL_GEN_CMD. No golden: the values are
held in the interpreter (test/test_kernel_hkx_spherical.py), the stack and
compile time in data/measured/hkx_g.json (`devtools/measure.sh
hkx-g-compile`).

THE COMPILE. Each unit compiled alone (`-c`) with the kernel tier's flags,
FAILING on any warning located in the generated unit (#92's filter):
every class of the ladder (the first of the kind in the compile sample,
the rest `slow` by `tiers.sample_compiles`). Needs a compiler, never a
card.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_emit_grad import compile_kernel
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.hessian.kernel_hkx import SPH_REFUSED, build_hkx_kernel
from felizjueves.ir import Raw, walk

R = range(5)
CLASSES = [(a, c, b, d) for a in R for c in R for b in R for d in R]


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


def _name(c) -> str:
    return f"sshkx_{c[0]}{c[1]}_{c[2]}{c[3]}"


def test_the_ladder_is_every_k_class_through_g() -> None:
    assert SPH_REFUSED == ()
    assert emit_cli.hess_k_sph_classes(4) == CLASSES
    assert emit_cli.DEFAULT_HESS_K_SPH_L == 2
    assert emit_cli.HESS_K_SPH_L_MAX == 4
    for bad in (-1, 5, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.4"):
            emit_cli.hess_k_sph_classes(bad)


def test_bare_writes_sshkx_beside_the_pairs(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--pair-l", "0", "--hess-k-sph-l") == 0
    want = {f"{_name(c)}.cu" for c in CLASSES if max(c) <= 2}
    assert _names(tmp_path) == want | {"dq_0_0.cu", "jab_00.cu"}


def test_beside_hess_k_l_the_names_do_not_collide(tmp_path) -> None:
    assert _run(tmp_path, "hip", "--pair-l", "0", "--hess-k-l", "0",
                "--hess-k-sph-l", "0") == 0
    assert _names(tmp_path) == {"dq_0_0.hip", "jab_00.hip", "hkx_00_00.hip",
                                "sshkx_00_00.hip"}


@pytest.mark.parametrize("argv", [
    ["--hess-k-sph-l", "5"],
    ["--hess-k-sph-l", "-1"],
    ["--hess-k-sph-l", "1", "--class", "0", "0", "0", "0"],
    ["--hess-k-sph-l", "1", "--fock-l", "0"],
    ["--hess-k-sph-l", "1", "--hgp-j-l", "0"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_kernel_gen_cmd_asks_for_no_spherical_k_hessian_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "felizjueves.emit" in line and "--hess-k-sph-l" not in line


def test_no_raw_escape_hatch() -> None:
    for c in [(0, 0, 0, 0), (1, 2, 3, 4), (4, 4, 4, 4)]:
        k = build_hkx_kernel(c, spherical=True)
        assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the compile (a compiler, no card) ----------------------------------------


def _units():
    return [by_l(c, sum(c), id=_name(c)) for c in CLASSES]


@pytest.mark.cuda
@pytest.mark.parametrize("cls", _units())
def test_nvcc_compiles_the_unit(cls, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", build_hkx_kernel(cls, spherical=True),
                   tmp_path, timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize("cls", _units())
def test_hipcc_compiles_the_unit(cls, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", build_hkx_kernel(cls, spherical=True),
                   tmp_path, timeout=300)
