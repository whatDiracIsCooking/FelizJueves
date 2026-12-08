"""The spherical J gradient emitted for both vendors (#795): the
`--grad-j-sph-l` ladder and a compile of each unit through (gg) by nvcc
(sm_86) and hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --grad-j-sph-l [LMAX]` writes, for
every `la <= lb <= LMAX` (2 when the flag is bare), `ssgjab_{la}{lb}`
(`kernel_gjab`, THE SPHERICAL INPUT) and `dq_{la}_{lb}_sph` (`kernel_dq`,
`density="sph"`); `--grad-j-max-dens N` makes the gradient units
`ssgjab_{la}{lb}_d{N}` (SEVERAL DENSITIES). It accepts 0..4, exits 2 above
that or on `--grad-j-max-dens` alone, is NEVER in the bare default and is
not in KERNEL_GEN_CMD. No golden: the values are held in the interpreter
(test/test_kernel_gjab_spherical.py), the stack and compile time in
data/measured/gjab_g.json (`devtools/measure.sh gjab-g-compile`).

THE COMPILE. Each unit compiled alone (`-c`) with the kernel tier's flags,
FAILING on any warning located in the generated unit (#92's filter):
every `ssgjab_` class at one density and at `MANY_DENS`, every
`dq_*_sph` class. Needs a compiler, never a card.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_emit_grad import compile_kernel
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.eri.j_coulomb.kernel_dq import build_dq_kernel
from felizjueves.gradient.kernel_gjab import build_gjab_kernel
from felizjueves.ir import Raw, walk

MANY_DENS = 8
CLASSES = [(a, b) for a in range(5) for b in range(a, 5)]


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


def test_the_ladder_is_every_pair_class_through_g() -> None:
    assert emit_cli.grad_j_sph_classes(4) == CLASSES
    assert emit_cli.DEFAULT_GRAD_J_SPH_L == 2
    assert emit_cli.GRAD_J_SPH_L_MAX == 4
    for bad in (-1, 5, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.4"):
            emit_cli.grad_j_sph_classes(bad)


def test_bare_writes_ssgjab_and_dq_sph_beside_the_pairs(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--pair-l", "0", "--grad-j-sph-l") == 0
    want = {f"ssgjab_{a}{b}.cu" for a, b in CLASSES if b <= 2}
    want |= {f"dq_{a}_{b}_sph.cu" for a, b in CLASSES if b <= 2}
    assert _names(tmp_path) == want | {"dq_0_0.cu", "jab_00.cu"}


def test_max_dens_names_the_gradient_units(tmp_path) -> None:
    assert _run(tmp_path, "hip", "--pair-l", "0", "--grad-j-sph-l", "1",
                "--grad-j-max-dens", "5") == 0
    assert _names(tmp_path) == {
        "dq_0_0.hip", "jab_00.hip", "ssgjab_00_d5.hip", "ssgjab_01_d5.hip",
        "ssgjab_11_d5.hip", "dq_0_0_sph.hip", "dq_0_1_sph.hip",
        "dq_1_1_sph.hip"}


@pytest.mark.parametrize("argv", [
    ["--grad-j-sph-l", "5"],
    ["--grad-j-sph-l", "-1"],
    ["--grad-j-max-dens", "2"],
    ["--grad-j-sph-l", "1", "--grad-j-max-dens", "0"],
    ["--grad-j-sph-l", "1", "--class", "0", "0", "0", "0"],
    ["--grad-j-sph-l", "1", "--fock-l", "0"],
    ["--grad-j-sph-l", "1", "--hgp-j-l", "0"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_kernel_gen_cmd_asks_for_no_spherical_gradient_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "felizjueves.emit" in line and "--grad-j-sph-l" not in line


def test_no_raw_escape_hatch() -> None:
    for c in CLASSES:
        for k in (build_gjab_kernel(c, spherical=True, max_dens=MANY_DENS),
                  build_dq_kernel(c, density="sph")):
            assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the compile (a compiler, no card) ----------------------------------------

# ("ssgjab" | "dq", (la, lb)): the registry reads the unit's family and L
UNITS = [("ssgjab", c) for c in CLASSES] + [("dq", c) for c in CLASSES]


def _kernel(unit, many: int = 1):
    family, cls = unit
    if family == "dq":
        return build_dq_kernel(cls, density="sph")
    return build_gjab_kernel(cls, spherical=True, max_dens=many)


def _id(unit) -> str:
    return _kernel(unit).name


def _units():
    return [by_l(u, sum(u[1]), id=_id(u)) for u in UNITS]


def _many():
    return [by_l(("ssgjab", c), sum(c), id=f"ssgjab_{c[0]}{c[1]}"
                 f"_d{MANY_DENS}") for c in CLASSES]


@pytest.mark.cuda
@pytest.mark.parametrize("unit", _units())
def test_nvcc_compiles_the_unit(unit, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", _kernel(unit), tmp_path, timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize("unit", _units())
def test_hipcc_compiles_the_unit(unit, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", _kernel(unit), tmp_path, timeout=300)


@pytest.mark.cuda
@pytest.mark.parametrize("unit", _many())
def test_nvcc_compiles_several_densities(unit, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", _kernel(unit, MANY_DENS), tmp_path,
                   timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize("unit", _many())
def test_hipcc_compiles_several_densities(unit, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", _kernel(unit, MANY_DENS), tmp_path,
                   timeout=300)
