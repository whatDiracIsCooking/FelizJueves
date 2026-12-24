"""The spin-orbit exchange matrix kernel emitted for both vendors (#820):
golden texts for a handful of classes, digests of every other unit through
`(dd|dd)`, the `--sok-l` ladder, and a compile of each golden through nvcc
(sm_86) and hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --sok-l [LMAX]` writes
`sok_{la}{lc}_{lb}{ld}` (`gradient.kernel_sok`) for every K class, the
Hermite pairing, each `l <= LMAX` (1 when the flag is bare: 16 units). It
accepts 0..2 (validated through `(dd|dd)`), exits 2 above that, is NEVER
in the bare default and is not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/sok_{la}{lc}_{lb}{ld}.{cu,hip}`
for `GOLDEN_CLASSES`; every other unit through `(dd|dd)` is pinned by size
and sha256 in `test/golden/sok_digests.json` (`slow` above `L + 2 = 4`,
`tiers.by_l`). Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_sok.py --write

THE COMPILE is test_emit_grad.py's: each golden alone (`-c`), the kernel
tier's flags, FAILING on a warning located in the generated unit (#92),
under `COMPILE_BUDGET_S = 30` s a unit. `(dd|dd)` is compiled too
(`slow`). Needs a compiler, never a card.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from test_emit_grad import BACKEND, GOLDEN, _run, compile_kernel
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.gradient.kernel_sok import build_sok_kernel, sok_name, sok_spec
from felizjueves.ir import Raw, walk

GOLDEN_CLASSES = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 1),
                  (1, 1, 1, 1), (2, 0, 0, 0)]
GOLDEN_SPECS = [sok_spec(*c) for c in GOLDEN_CLASSES]
DIGESTS = GOLDEN / "sok_digests.json"
DIGESTED = [sok_spec(*c) for c in emit_cli.sok_classes(2)
            if c not in GOLDEN_CLASSES]
COMPILE_BUDGET_S = 30.0


def _name(spec) -> str:
    return sok_name(spec)


def _text(spec, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(build_sok_kernel(spec), arch)


def _digest(text: str) -> dict:
    b = text.encode()
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def write_goldens() -> None:
    """Rewrite every golden and digest (module docstring)."""
    digests: dict[str, dict] = {}
    for backend, (_, _, ext) in BACKEND.items():
        for s in GOLDEN_SPECS:
            (GOLDEN / backend / f"{_name(s)}.{ext}").write_text(
                _text(s, backend))
        digests[backend] = {_name(s): _digest(_text(s, backend))
                            for s in DIGESTED}
    DIGESTS.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_every_k_class_through_lmax() -> None:
    assert emit_cli.DEFAULT_SOK_L == 1 and emit_cli.SOK_L_MAX == 2
    assert emit_cli.sok_classes(0) == [(0, 0, 0, 0)]
    assert len(emit_cli.sok_classes(1)) == 16
    assert len(emit_cli.sok_classes(2)) == 81


def test_the_ladder_refuses_above_dd() -> None:
    for bad in (-1, 3, 8, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.2"):
            emit_cli.sok_classes(bad)


def test_no_raw_escape_hatch() -> None:
    for s in GOLDEN_SPECS:
        k = build_sok_kernel(s)
        assert not any(isinstance(x, Raw) for x in walk(k.body)), k.name


# --- the goldens and the digests ------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("spec", GOLDEN_SPECS, ids=_name)
def test_the_spin_orbit_exchange_golden_is_unchanged(spec, backend) -> None:
    path = GOLDEN / backend / f"{_name(spec)}.{BACKEND[backend][2]}"
    assert _text(spec, backend) == path.read_text()


def test_the_golden_set_is_exactly_the_golden_classes() -> None:
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for p in (GOLDEN / backend).glob(f"sok_*.{ext}")}
        assert files == {_name(s) for s in GOLDEN_SPECS}


def test_the_digests_are_every_other_unit() -> None:
    d = json.loads(DIGESTS.read_text())
    for backend in BACKEND:
        assert set(d[backend]) == {_name(s) for s in DIGESTED}


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("spec", [by_l(s, s.total_am + 2, id=_name(s))
                                  for s in DIGESTED])
def test_the_spin_orbit_exchange_digest_is_unchanged(spec, backend) -> None:
    want = json.loads(DIGESTS.read_text())[backend][_name(spec)]
    assert _digest(_text(spec, backend)) == want


def test_the_vendors_differ_only_in_the_prologue() -> None:
    for s in (sok_spec(1, 0, 1, 1), sok_spec(2, 0, 0, 0)):
        c, h = _text(s, "cuda"), _text(s, "hip")
        assert c.split("\n")[2:] == h.split("\n")[3:]
        assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_the_write_is_atomic_with_no_shared_array() -> None:
    for backend in BACKEND:
        for s in GOLDEN_SPECS:
            text = _text(s, backend)
            assert "atomicAdd(&X[" in text
            assert "__shared__" not in text


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_sok_l_bare_writes_every_s_p_class(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--pair-l", "0", "--sok-l") == 0
    mine = {f"{_name(sok_spec(*c))}.{ext}" for c in emit_cli.sok_classes(1)}
    assert len(mine) == 16
    assert _names(tmp_path) == {f"dq_0_0.{ext}", f"jab_00.{ext}"} | mine
    for s in GOLDEN_SPECS:
        p = f"{_name(s)}.{ext}"
        if p in mine:
            assert (tmp_path / p).read_text() == (
                GOLDEN / backend / p).read_text()


def test_sok_l_adds_its_units_beside_the_other_ladders(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--hess-kx-l", "0",
                "--sok-l", "0") == 0
    assert _names(tmp_path) == {"pq_L0_p0_q0.cu", "kx1_00_00.cu",
                                "kxc_00_00.cu", "sok_00_00.cu"}


def test_the_bare_default_writes_no_spin_orbit_unit(tmp_path) -> None:
    assert _run(tmp_path, "cuda") == 0
    assert not any(n.startswith("sok_") for n in _names(tmp_path))


def test_kernel_gen_cmd_asks_for_no_spin_orbit_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "felizjueves.emit" in line and "--sok-l" not in line


@pytest.mark.parametrize("argv", [
    ["--sok-l", "3"],
    ["--sok-l", "-1"],
    ["--sok-l", "x"],
    ["--sok-l", "1", "--class", "0", "0", "0", "0"],
    ["--sok-l", "1", "--shell-ls", "0"],
    ["--sok-l", "1", "--fock-l", "0"],
    ["--sok-l", "1", "--hgp-j-l", "1"],
], ids=lambda a: "_".join(a))
def test_a_sok_l_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_sok_l_above_dd_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--sok-l", "3") == 2
    err = capsys.readouterr().err
    assert "--sok-l 3 is outside 0..2" in err
    assert "validated through (dd|dd) only" in err


# --- the compile (a compiler, no card) ----------------------------------------

COMPILED = [*GOLDEN_SPECS, by_l(sok_spec(2, 2, 2, 2), 10, id="sok_22_22")]


def _compile(tc, backend: str, spec, tmp_path: Path) -> None:
    compile_kernel(tc, backend, build_sok_kernel(spec), tmp_path,
                   timeout=COMPILE_BUDGET_S)


@pytest.mark.cuda
@pytest.mark.parametrize("spec", COMPILED, ids=_name)
def test_nvcc_compiles_the_spin_orbit_exchange_unit(spec, nvcc,
                                                    tmp_path) -> None:
    _compile(nvcc, "cuda", spec, tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("spec", COMPILED, ids=_name)
def test_hipcc_compiles_the_spin_orbit_exchange_unit(spec, hipcc,
                                                     tmp_path) -> None:
    _compile(hipcc, "hip", spec, tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_sok.py --write")
    write_goldens()
