"""The Rys three-center spin-orbit kernel (`rsoeri3_`, #824) emitted for
both vendors: golden texts for the bare ladder, the `--rys-so-eri3-l`
ladder, and a compile of every class through (dd|d) by nvcc (sm_86) and
hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --rys-so-eri3-l [LMAX]` writes
`rsoeri3_{la}{lb}{lP}` for every `la <= lb <= LMAX`, `lP <= LMAX` (1 bare:
6 units; 0..2, through (dd|d), where the kernel is interpreted against
`gradient.host_so` and `soeri3_`). It exits 2 above, is NEVER in the bare
default and is not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/rsoeri3_*.{cu,hip}`, the 6 units of
the bare ladder. Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_rsoeri3.py --write

THE COMPILE. Every class of `--rys-so-eri3-l 2` (18) is compiled alone
(`-c`) with the kernel tier's own flags and FAILS on any warning located in
the generated unit (#92's filter). Needs a compiler, never a card; the
compile sample (`tiers.sample_compiles`) keeps the first, (ss|s), fast.
"""

from __future__ import annotations

import re
import sys

import pytest
from test_emit_grad import BACKEND, GOLDEN, _names, _run, compile_kernel

from felizjueves.emit import __main__ as emit_cli
from felizjueves.gradient.kernel_rsoeri3 import (
    build_rsoeri3_kernel,
    rsoeri3_name,
)
from felizjueves.ir import Raw, walk

UNITS = emit_cli.rys_so_eri3_classes(1)  # the bare ladder
ALL = emit_cli.rys_so_eri3_classes(2)
PREFIX = "rsoeri3_"


def _text(cls, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(build_rsoeri3_kernel(cls), arch)


def write_goldens() -> None:
    """Rewrite every `rsoeri3_` golden (module docstring)."""
    for backend, (_, _, ext) in BACKEND.items():
        for c in UNITS:
            (GOLDEN / backend / f"{rsoeri3_name(c)}.{ext}").write_text(
                _text(c, backend))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_OUT", "KERNEL_TIER_ARCH"):
        monkeypatch.delenv(v, raising=False)


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_every_triple_through_lmax() -> None:
    assert len(UNITS) == 6 and len(ALL) == 18
    assert emit_cli.rys_so_eri3_classes(0) == [(0, 0, 0)]
    assert ALL == emit_cli.so_eri3_classes(2)  # the MMD twin's classes


def test_the_ladder_refuses_above_d() -> None:
    for bad in (-1, 3, 1.0, True):
        with pytest.raises(ValueError, match=r"--rys-so-eri3-l .* 0\.\.2"):
            emit_cli.rys_so_eri3_classes(bad)


def test_the_names_are_the_builders_and_no_raw_escape_hatch() -> None:
    for c in ALL:
        k = build_rsoeri3_kernel(c)
        assert k.name == rsoeri3_name(c) == PREFIX + "".join(map(str, c))
        assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("cls", UNITS, ids=rsoeri3_name)
def test_the_rsoeri3_golden_is_unchanged(cls, backend: str) -> None:
    path = GOLDEN / backend / f"{rsoeri3_name(cls)}.{BACKEND[backend][2]}"
    assert _text(cls, backend) == path.read_text()


def test_the_golden_set_is_exactly_the_bare_ladder() -> None:
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for p in (GOLDEN / backend).glob(f"{PREFIX}*.{ext}")}
        assert files == {rsoeri3_name(c) for c in UNITS}


def test_the_vendors_differ_only_in_the_prologue() -> None:
    c, h = _text((0, 1, 1), "cuda"), _text((0, 1, 1), "hip")
    assert c.split("\n")[2:] == h.split("\n")[3:]
    assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_the_stores_add_into_x_atomically_with_no_shared() -> None:
    for backend in BACKEND:
        text = _text((1, 1, 1), backend)
        assert "atomicAdd(&X[" in text and "__shared__" not in text
        assert "fj_rys<3>" in text
        assert not re.search(r"^\s*X\[[^;]*\]\s*=", text, re.MULTILINE)


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_rys_so_eri3_l_bare_writes_the_golden_units(backend,
                                                    tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--pair-l", "0", "--rys-so-eri3-l") == 0
    assert _names(tmp_path) == {f"dq_0_0.{ext}", f"jab_00.{ext}"} | {
        f"{rsoeri3_name(c)}.{ext}" for c in UNITS}
    for c in UNITS:
        p = f"{rsoeri3_name(c)}.{ext}"
        assert (tmp_path / p).read_text() == (GOLDEN / backend / p).read_text()


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_bare_default_writes_no_rsoeri3_unit(backend, tmp_path) -> None:
    assert _run(tmp_path, backend) == 0
    assert not any(n.startswith(PREFIX) for n in _names(tmp_path))


def test_kernel_gen_cmd_asks_for_no_rsoeri3_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "felizjueves.emit" in line and "--rys-so-eri3-l" not in line


@pytest.mark.parametrize("argv", [
    ["--rys-so-eri3-l", "3"],
    ["--rys-so-eri3-l", "-1"],
    ["--rys-so-eri3-l", "x"],
], ids=lambda a: "_".join(a))
def test_a_rys_so_eri3_l_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_rys_so_eri3_l_above_d_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--rys-so-eri3-l", "3") == 2
    err = capsys.readouterr().err
    assert "--rys-so-eri3-l 3 is outside 0..2" in err
    assert "validated through d only" in err


# --- the compile (a compiler, no card) ----------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("cls", ALL, ids=rsoeri3_name)
def test_nvcc_compiles_the_rsoeri3_unit(cls, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", build_rsoeri3_kernel(cls), tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("cls", ALL, ids=rsoeri3_name)
def test_hipcc_compiles_the_rsoeri3_unit(cls, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", build_rsoeri3_kernel(cls), tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_rsoeri3.py "
                 "--write")
    write_goldens()
