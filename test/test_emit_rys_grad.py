"""The Rys one-electron gradient kernels emitted for both vendors: golden
texts for `S`, `T` and `V` at d1, the `--rys-grad-l` ladder, and a compile
of each unit through (ff) by nvcc (sm_86) and hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --rys-grad-l [LMAX]` writes
`rgs_`, `rgt_` and `rgv_{la}{lb}` (`kernel_rys_grad.build_rys_grad_kernel`,
each target at derivative order 1 on `Engine.RYS`) for every
`la <= lb <= LMAX`, class-major -- 1 when the flag is bare, as
`--hgp-grad-l`'s. It accepts 0..3 ONLY (the kernels are built and checked
through (ff)), exits 2 above that, is NEVER in the bare default and is not
in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/{rgs,rgt,rgv}_{00,01,11}.{cu,hip}`
(the bare ladder), and nothing else under those prefixes; the classes above
it, (sd) through (ff), are pinned by byte count and sha256 in
`test/golden/rys_grad_digests.json`. Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_rys_grad.py --write

THE COMPILE is test_emit_rys_one_e.py's (`_compile`: the tier's flags, a
warning located in generated text fails, #92), each unit alone (`-c`).
Needs a compiler, never a card: the compile cases are `cuda` / `hip`, none
is `gpu`; `L` for the tier cut is `la + lb + 1`, test_kernel_rys_grad.py's.
"""

from __future__ import annotations

import json
import sys

import pytest
from test_emit_rys_one_e import BACKEND, GOLDEN, _digest, _names, _no_tier_env, _run
from test_emit_rys_one_e import _compile as _compile_unit
from tiers import split_by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.gradient import kernel_rys_grad as kr
from felizjueves.ir import Raw, walk

__all__ = ["_no_tier_env"]  # the autouse fixture, imported to apply here

DIGESTS = GOLDEN / "rys_grad_digests.json"
CLASSES = [(la, lb) for la in range(kr.L_MAX + 1)
           for lb in range(la, kr.L_MAX + 1)]
UNITS = [(t, la, lb) for la, lb in CLASSES for t in kr.TARGETS]
GOLDEN_UNITS = [u for u in UNITS if max(u[1:]) <= emit_cli.DEFAULT_RYS_GRAD_L]
PREFIXES = ("rgs_", "rgt_", "rgv_")


def _id(unit) -> str:
    return kr.rys_grad_name(unit)


def _l(unit) -> int:
    return unit[1] + unit[2] + 1


def _text(unit, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(kr.build_rys_grad_kernel(unit), arch)


def write_goldens() -> None:
    """Rewrite every Rys gradient golden and digest (module docstring)."""
    digests: dict[str, dict] = {}
    for backend, (_, _, ext) in BACKEND.items():
        digests[backend] = {}
        for unit in UNITS:
            text = _text(unit, backend)
            if unit in GOLDEN_UNITS:
                (GOLDEN / backend / f"{_id(unit)}.{ext}").write_text(text)
            else:
                digests[backend][_id(unit)] = _digest(text)
    DIGESTS.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_s_through_f() -> None:
    assert emit_cli.rys_grad_classes(3) == CLASSES
    assert emit_cli.rys_grad_classes(0) == [(0, 0)]
    assert emit_cli.DEFAULT_RYS_GRAD_L == 1
    assert emit_cli.RYS_GRAD_L_MAX == kr.L_MAX == 3
    assert [k.name for k in emit_cli.rys_grad_kernels(1)] == [
        _id(u) for u in GOLDEN_UNITS]
    for bad in (-1, 4, 8, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.3: .* through f"):
            emit_cli.rys_grad_classes(bad)


@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=_id))
def test_no_raw_escape_hatch(unit) -> None:
    k = kr.build_rys_grad_kernel(unit)
    assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=_id))
def test_the_golden_is_unchanged(unit, backend: str) -> None:
    text = _text(unit, backend)
    if unit in GOLDEN_UNITS:
        path = GOLDEN / backend / f"{_id(unit)}.{BACKEND[backend][2]}"
        assert text == path.read_text()
    else:
        pinned = json.loads(DIGESTS.read_text())[backend][_id(unit)]
        assert _digest(text) == pinned


def test_the_golden_set_is_exactly_the_ladder() -> None:
    pinned = json.loads(DIGESTS.read_text())
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for pre in PREFIXES
                 for p in (GOLDEN / backend).glob(f"{pre}*.{ext}")}
        assert files == {_id(u) for u in GOLDEN_UNITS}
        assert set(pinned[backend]) == {
            _id(u) for u in UNITS if u not in GOLDEN_UNITS}


@pytest.mark.parametrize("unit", GOLDEN_UNITS, ids=_id)
def test_the_vendors_differ_only_in_the_prologue(unit) -> None:
    c, h = _text(unit, "cuda"), _text(unit, "hip")
    assert c.split("\n")[2:] == h.split("\n")[3:]
    assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_atomic_adds_no_shared_no_boys_the_rule_in_v() -> None:
    for backend in BACKEND:
        for unit in GOLDEN_UNITS:
            text = _text(unit, backend)
            v = unit[0].value == "v"
            assert text.count("atomicAdd") == (9 if v else 6)
            assert "__shared__" not in text and "fj_boys" not in text
            assert ("fj_rys<" in text) == v


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_bare_writes_the_golden_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--pair-l", "0", "--rys-grad-l") == 0
    assert _names(tmp_path) == {f"dq_0_0.{ext}", f"jab_00.{ext}"} | {
        f"{_id(u)}.{ext}" for u in GOLDEN_UNITS}
    for u in GOLDEN_UNITS:
        p = f"{_id(u)}.{ext}"
        assert (tmp_path / p).read_text() == (GOLDEN / backend / p).read_text()


def test_it_adds_its_units_beside_the_ladder_flags(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--rys-grad-l", "0",
                "--hgp-grad-l", "0", "--rys-one-e-l", "0") == 0
    assert {"rgs_00.cu", "rgt_00.cu", "rgv_00.cu", "hgs_00.cu", "hgt_00.cu",
            "ghv_00.cu", "rs_00.cu"} <= _names(tmp_path)


def test_the_bare_default_writes_none(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0") == 0
    assert not any(n.startswith(PREFIXES) for n in _names(tmp_path))


@pytest.mark.parametrize("argv", [
    ["--rys-grad-l", "4"],
    ["--rys-grad-l", "-1"],
    ["--rys-grad-l", "x"],
    ["--rys-grad-l", "1", "--class", "0", "0", "0", "0"],
    ["--rys-grad-l", "1", "--shell-ls", "0"],
    ["--rys-grad-l", "1", "--fock-l", "0"],
    ["--rys-grad-l", "1", "--rys"],
    ["--rys-grad-l", "1", "--hgp-j-l", "0"],
    ["--rys-grad-l", "1", "--n-batches", "3"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_above_f_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--rys-grad-l", "4") == 2
    assert "through f only" in capsys.readouterr().err


# --- the compile (a compiler, no card) ----------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=_id))
def test_nvcc_compiles_the_unit(unit, nvcc, tmp_path) -> None:
    _compile_unit(nvcc, "cuda", unit, tmp_path,
                  build=kr.build_rys_grad_kernel)


@pytest.mark.hip
@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=_id))
def test_hipcc_compiles_the_unit(unit, hipcc, tmp_path) -> None:
    _compile_unit(hipcc, "hip", unit, tmp_path,
                  build=kr.build_rys_grad_kernel)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_rys_grad.py "
                 "--write")
    write_goldens()
