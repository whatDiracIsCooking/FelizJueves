"""The spin-orbit Coulomb matrix kernel emitted for both vendors (#819):
golden texts for the s and p classes, the `--soj-l` ladder, and a compile
of every ordered class through (dd) by nvcc (sm_86) and hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --soj-l [LMAX]` writes, for every
ORDERED bra class `(la, lb)` with each `l <= LMAX` (1 when the flag is
bare), `soj_{la}{lb}` (`gradient.kernel_soj`). It accepts 0..2 (the kernel
is validated through (dd), interpreted: test/test_kernel_soj.py), exits 2
above that, is NEVER in the bare default and is not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/soj_{la}{lb}.{cu,hip}` for (ss),
(sp), (ps) and (pp), 8 files. Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_soj.py --write

THE COMPILE. Each unit is compiled alone (`-c`) with the kernel tier's own
flags and FAILS on any warning located in the generated unit (#92's
filter), through test_emit_grad.py's `compile_kernel`. Needs a compiler,
never a card; the compile sample keeps the first class of each backend
(`tiers.sample_compiles`), the rest are `slow`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from test_emit_grad import compile_kernel

from felizjueves.emit import __main__ as emit_cli
from felizjueves.emit import cuda, hip
from felizjueves.gradient.kernel_soj import build_soj_kernel, soj_name
from felizjueves.ir import Raw, walk
from felizjueves.performance.device import GFX1200, SM_86

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "test" / "golden"
BACKEND = {"cuda": (cuda.emit, SM_86, "cu"), "hip": (hip.emit, GFX1200, "hip")}
CLASSES = [(0, 0), (0, 1), (1, 0), (1, 1)]
ALL = [(la, lb) for la in range(3) for lb in range(3)]
PREFIX = "soj_"


def _id(c) -> str:
    return soj_name(c)


def _text(cls, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(build_soj_kernel(cls), arch)


def write_goldens() -> None:
    """Rewrite every soj golden (module docstring)."""
    for backend, (_, _, ext) in BACKEND.items():
        for c in CLASSES:
            (GOLDEN / backend / f"{soj_name(c)}.{ext}").write_text(
                _text(c, backend))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_every_ordered_class_through_lmax() -> None:
    assert emit_cli.soj_classes(1) == CLASSES
    assert emit_cli.DEFAULT_SOJ_L == 1 and emit_cli.SOJ_L_MAX == 2
    assert emit_cli.soj_classes(0) == [(0, 0)]
    assert emit_cli.soj_classes(2) == ALL


def test_the_ladder_refuses_above_dd() -> None:
    for bad in (-1, 3, 8, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.2"):
            emit_cli.soj_classes(bad)


def test_the_names_are_the_builders_and_no_raw_text() -> None:
    for c in ALL:
        k = build_soj_kernel(c)
        assert k.name == soj_name(c) == PREFIX + "".join(map(str, c))
        assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("cls", CLASSES, ids=_id)
def test_the_soj_golden_is_unchanged(cls, backend: str) -> None:
    path = GOLDEN / backend / f"{soj_name(cls)}.{BACKEND[backend][2]}"
    assert _text(cls, backend) == path.read_text()


def test_the_golden_set_is_exactly_the_s_and_p_classes() -> None:
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for p in (GOLDEN / backend).glob(f"soj_[0-9]*.{ext}")}
        assert files == {soj_name(c) for c in CLASSES}


def test_the_vendors_differ_only_in_the_prologue() -> None:
    c, h = _text((1, 1), "cuda"), _text((1, 1), "hip")
    assert c.split("\n")[2:] == h.split("\n")[3:]
    assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_soj_adds_atomically_into_j_and_reads_no_b_exponent() -> None:
    for backend in BACKEND:
        t = _text((0, 1), backend)
        assert "atomicAdd(&J[" in t and "__shared__" not in t
        assert "eb_ket" not in t and "atom_a" not in t


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_soj_l_writes_the_golden_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--pair-l", "0", "--soj-l", "1") == 0
    assert _names(tmp_path) == {f"dq_0_0.{ext}", f"jab_00.{ext}"} | {
        f"{soj_name(c)}.{ext}" for c in CLASSES}
    for c in CLASSES:
        p = f"{soj_name(c)}.{ext}"
        assert (tmp_path / p).read_text() == (GOLDEN / backend / p).read_text()


def test_soj_l_bare_is_through_pp(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--soj-l") == 0
    assert _names(tmp_path) - {"pq_L0_p0_q0.cu"} == {
        f"soj_{a}{b}.cu" for a in range(2) for b in range(2)}


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_bare_default_writes_no_soj_unit(backend, tmp_path) -> None:
    assert _run(tmp_path, backend) == 0
    assert not any(n.startswith(PREFIX) for n in _names(tmp_path))


def test_kernel_gen_cmd_asks_for_no_soj_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "felizjueves.emit" in line and "--soj-l" not in line


@pytest.mark.parametrize("argv", [
    ["--soj-l", "3"],
    ["--soj-l", "-1"],
    ["--soj-l", "x"],
    ["--soj-l", "1", "--class", "0", "0", "0", "0"],
    ["--soj-l", "1", "--shell-ls", "0"],
    ["--soj-l", "1", "--fock-l", "0"],
    ["--soj-l", "1", "--hgp-j-l", "1"],
], ids=lambda a: "_".join(a))
def test_a_soj_l_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_soj_l_above_dd_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--soj-l", "3") == 2
    err = capsys.readouterr().err
    assert "--soj-l 3 is outside 0..2" in err
    assert "validated through (dd) only" in err


# --- the compile (a compiler, no card) ----------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("cls", ALL, ids=_id)
def test_nvcc_compiles_the_soj_unit(cls, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", build_soj_kernel(cls), tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("cls", ALL, ids=_id)
def test_hipcc_compiles_the_soj_unit(cls, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", build_soj_kernel(cls), tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_soj.py --write")
    write_goldens()
