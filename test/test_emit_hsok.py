"""The HGP spin-orbit exchange kernel emitted for both vendors (#823):
golden texts for the classes with one p shell at most, the `--hsok-l`
ladder, and a compile of every K class through (dd|dd) but (dd|dd) itself
by nvcc (sm_86) and hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --hsok-l [LMAX]` writes, for every
K class `(la, lc | lb, ld)` (the Hermite pairing) with each `l <= LMAX` (1
when the flag is bare: 16 units), `hsok_{la}{lc}_{lb}{ld}`
(`gradient.kernel_hsok`). It accepts 0..2 (the kernel is validated through
(dd|dd), interpreted: test/test_kernel_hsok.py), exits 2 above that, is
NEVER in the bare default and is not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/hsok_{la}{lc}_{lb}{ld}.{cu,hip}`
for (ss|ss) and the four classes with one p, 10 files (a (pp|pp) unit is
~380 KB of text, (dd|dd) ~6.5 MB). Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_hsok.py --write

THE COMPILE is test_emit_grad.py's: each unit alone (`-c`), the kernel
tier's flags, FAILING on a warning located in the generated unit (#92),
each under `COMPILE_BUDGET_S`. `slow` above `FAST_L_MAX` by the raised
total `L + 2`; the compile sample keeps the first class of each backend
(`tiers.sample_compiles`). Needs a compiler, never a card. (dd|dd) is LEFT
OUT (`UNCOMPILED`), as `hsoj_`'s is (#822): its ~6.5 MB unit is larger
than the 5.7 MB `hsoj_` unit nvcc took 1,021 s on alone and was killed for
memory on beside other compiles on a 4-core cloud container; it is not a
case a slow-tier run should carry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from test_emit_grad import BACKEND, GOLDEN, _run, compile_kernel
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.gradient.kernel_hsok import build_hsok_kernel, hsok_name
from felizjueves.ir import Raw, walk

CLASSES = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0),
           (0, 0, 0, 1)]
ALL = emit_cli.hsok_classes(2)
PREFIX = "hsok_"
COMPILE_BUDGET_S = 1800.0


def _text(cls, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(build_hsok_kernel(cls), arch)


def write_goldens() -> None:
    """Rewrite every hsok golden (module docstring)."""
    for backend, (_, _, ext) in BACKEND.items():
        for c in CLASSES:
            (GOLDEN / backend / f"{hsok_name(c)}.{ext}").write_text(
                _text(c, backend))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_every_k_class_through_lmax() -> None:
    assert emit_cli.DEFAULT_HSOK_L == 1 and emit_cli.HSOK_L_MAX == 2
    assert emit_cli.hsok_classes(0) == [(0, 0, 0, 0)]
    one = emit_cli.hsok_classes(1)
    assert len(one) == 16 and set(CLASSES) <= set(one)
    assert len(ALL) == 81 == len(set(ALL))
    assert ALL == emit_cli.sok_classes(2)  # the MMD twin's ladder, class by class


def test_the_ladder_refuses_above_dd() -> None:
    for bad in (-1, 3, 8, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.2"):
            emit_cli.hsok_classes(bad)


def test_the_names_are_the_builders_and_no_raw_text() -> None:
    for c in emit_cli.hsok_classes(1):
        k = build_hsok_kernel(c)
        la, lc, lb, ld = c
        assert k.name == hsok_name(c) == f"{PREFIX}{la}{lc}_{lb}{ld}"
        assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("cls", CLASSES, ids=hsok_name)
def test_the_hsok_golden_is_unchanged(cls, backend: str) -> None:
    path = GOLDEN / backend / f"{hsok_name(cls)}.{BACKEND[backend][2]}"
    assert _text(cls, backend) == path.read_text()


def test_the_golden_set_is_exactly_the_listed_classes() -> None:
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for p in (GOLDEN / backend).glob(f"hsok_*.{ext}")}
        assert files == {hsok_name(c) for c in CLASSES}


def test_the_vendors_differ_only_in_the_prologue() -> None:
    c, h = _text((1, 0, 0, 1), "cuda"), _text((1, 0, 0, 1), "hip")
    assert c.split("\n")[2:] == h.split("\n")[3:]
    assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_hsok_adds_atomically_into_k_and_stages_the_bra() -> None:
    for backend in BACKEND:
        t = _text((0, 1, 0, 0), backend)
        assert "atomicAdd(&K[" in t and "__shared__" in t
        assert "tau" not in t and "perm" not in t


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_hsok_l_writes_the_golden_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--pair-l", "0", "--hsok-l", "1") == 0
    assert _names(tmp_path) == {f"dq_0_0.{ext}", f"jab_00.{ext}"} | {
        f"{hsok_name(c)}.{ext}" for c in emit_cli.hsok_classes(1)}
    for c in CLASSES:
        p = f"{hsok_name(c)}.{ext}"
        assert (tmp_path / p).read_text() == (GOLDEN / backend / p).read_text()


def test_hsok_l_bare_is_through_pp(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--hsok-l") == 0
    assert _names(tmp_path) - {"pq_L0_p0_q0.cu"} == {
        f"{hsok_name(c)}.cu" for c in emit_cli.hsok_classes(1)}


def test_hsok_l_adds_its_units_beside_the_mmd_twins(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--sok-l", "0",
                "--hsok-l", "0") == 0
    assert {"sok_00_00.cu", "hsok_00_00.cu"} <= _names(tmp_path)


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_bare_default_writes_no_hsok_unit(backend, tmp_path) -> None:
    assert _run(tmp_path, backend) == 0
    assert not any(n.startswith(PREFIX) for n in _names(tmp_path))


def test_kernel_gen_cmd_asks_for_no_hsok_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "felizjueves.emit" in line and "--hsok-l" not in line


@pytest.mark.parametrize("argv", [
    ["--hsok-l", "3"],
    ["--hsok-l", "-1"],
    ["--hsok-l", "x"],
    ["--hsok-l", "1", "--class", "0", "0", "0", "0"],
    ["--hsok-l", "1", "--shell-ls", "0"],
    ["--hsok-l", "1", "--fock-l", "0"],
    ["--hsok-l", "1", "--hgp-k-l", "1"],
], ids=lambda a: "_".join(a))
def test_a_hsok_l_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_hsok_l_above_dd_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--hsok-l", "3") == 2
    err = capsys.readouterr().err
    assert "--hsok-l 3 is outside 0..2" in err
    assert "validated through (dd|dd) only" in err


# --- the compile (a compiler, no card) ----------------------------------------


UNCOMPILED = ((2, 2, 2, 2),)  # the module docstring
COMPILED = [by_l(c, sum(c) + 2, id=hsok_name(c)) for c in ALL
            if c not in UNCOMPILED]


def _compile(tc, backend: str, cls, tmp_path: Path) -> None:
    compile_kernel(tc, backend, build_hsok_kernel(cls), tmp_path,
                   timeout=COMPILE_BUDGET_S)


@pytest.mark.cuda
@pytest.mark.parametrize("cls", COMPILED)
def test_nvcc_compiles_the_hsok_unit(cls, nvcc, tmp_path) -> None:
    _compile(nvcc, "cuda", cls, tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("cls", COMPILED)
def test_hipcc_compiles_the_hsok_unit(cls, hipcc, tmp_path) -> None:
    _compile(hipcc, "hip", cls, tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_hsok.py --write")
    write_goldens()
