"""The Coulomb and exchange third-derivative kernels (#809) emitted for both
vendors: golden texts at (ss), (ss|ss), digests for every other unit of the
two ladders through (dd|dd), the `--d3-jab-l` / `--d3-k-l` ladders, and a
compile of each unit through nvcc (sm_86) and hipcc (gfx1200).

THE LADDERS. `python -m felizjueves.emit --d3-jab-l [LMAX]` writes
`d3jab_{la}{lb}` (`hessian.kernel_d3jab`) and `d2dq_{lc}{ld}`
(`hessian.kernel_d2dq`) for every ordered pair class through LMAX;
`--d3-k-l [LMAX]` writes `d3kx_{la}{lc}_{lb}{ld}` (`hessian.kernel_d3kx`)
for every K class through LMAX. Both accept 0..2 (1 when bare), exit 2
above, are NEVER in the bare default and are not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/{d3jab_00,d2dq_00,d3kx_00_00}.{cu,
hip}`; every other unit (8 + 8 + 80) is pinned by its byte count and
sha256 in `test/golden/d3jk_digests.json`. Regenerate (and review the diff)
with

    PYTHONPATH=src:test uv run python test/test_emit_d3jk.py --write

THE COMPILE is test_emit_grad.py's: each unit alone (`-c`), the kernel
tier's flags, FAILING on a warning located in the generated unit (#92).
Needs a compiler, never a card. A unit's registry L is its raised class:
`d3jab` and `d3kx` `L + 3`, `d2dq` `L + 2`, so `by_l` puts most of the
ladder in `slow`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from test_emit_grad import BACKEND, GOLDEN, _names, _run, compile_kernel
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.hessian.kernel_d2dq import build_d2dq_kernel, d2dq_name
from felizjueves.hessian.kernel_d3jab import build_d3jab_kernel, d3jab_name
from felizjueves.hessian.kernel_d3kx import build_d3kx_kernel, d3kx_name
from felizjueves.ir import Raw, walk

BUILD = {"d3jab": (build_d3jab_kernel, d3jab_name, 3),
         "d2dq": (build_d2dq_kernel, d2dq_name, 2),
         "d3kx": (build_d3kx_kernel, d3kx_name, 3)}
JAB = emit_cli.d3_jab_classes(emit_cli.D3_JAB_L_MAX)
K = emit_cli.d3_k_classes(emit_cli.D3_K_L_MAX)
CASES = ([("d3jab", c) for c in JAB] + [("d2dq", c) for c in JAB]
         + [("d3kx", c) for c in K])
FILES = [("d3jab", (0, 0)), ("d2dq", (0, 0)), ("d3kx", (0, 0, 0, 0))]
DIGESTS = GOLDEN / "d3jk_digests.json"


def _id(case) -> str:
    fam, c = case
    return BUILD[fam][1](c)


def _kernel(case):
    fam, c = case
    return BUILD[fam][0](c)


def _text(case, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(_kernel(case), arch)


def _digest(text: str) -> dict:
    data = text.encode()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write_goldens() -> None:
    """Rewrite the goldens and the digest file (module docstring)."""
    digests: dict[str, dict] = {}
    for backend, (_, _, ext) in BACKEND.items():
        digests[backend] = {}
        for case in CASES:
            text = _text(case, backend)
            if case in FILES:
                (GOLDEN / backend / f"{_id(case)}.{ext}").write_text(text)
            else:
                digests[backend][_id(case)] = _digest(text)
    DIGESTS.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")


def _pinned(case, backend: str, text: str) -> None:
    if case in FILES:
        path = GOLDEN / backend / f"{_id(case)}.{BACKEND[backend][2]}"
        assert text == path.read_text()
    else:
        assert _digest(text) == json.loads(DIGESTS.read_text())[backend][
            _id(case)]


def _param(case):
    fam, c = case
    return by_l(case, sum(c) + BUILD[fam][2], id=_id(case))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_OUT", "KERNEL_TIER_ARCH"):
        monkeypatch.delenv(v, raising=False)


# --- the ladders --------------------------------------------------------------


def test_the_ladders_are_every_class_through_lmax() -> None:
    assert len(JAB) == 9 and len(K) == 81
    assert emit_cli.DEFAULT_D3_JAB_L == emit_cli.DEFAULT_D3_K_L == 1
    assert emit_cli.D3_JAB_L_MAX == emit_cli.D3_K_L_MAX == 2
    assert emit_cli.d3_jab_classes(0) == [(0, 0)]
    assert emit_cli.d3_k_classes(0) == [(0, 0, 0, 0)]
    assert len(emit_cli.d3_k_classes(1)) == 16


def test_the_ladders_refuse_above_their_limits() -> None:
    for bad in (-1, 3, 1.0, True):
        with pytest.raises(ValueError, match=r"--d3-jab-l .* 0\.\.2"):
            emit_cli.d3_jab_classes(bad)
        with pytest.raises(ValueError, match=r"--d3-k-l .* 0\.\.2"):
            emit_cli.d3_k_classes(bad)


def test_no_raw_escape_hatch() -> None:
    for case in FILES + [("d3jab", (1, 1)), ("d2dq", (1, 0)),
                         ("d3kx", (1, 0, 0, 1))]:
        k = _kernel(case)
        assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_the_d3_golden_is_unchanged(case, backend: str) -> None:
    _pinned(case, backend, _text(case, backend))


def test_the_golden_set_is_exactly_the_ladders() -> None:
    pinned = json.loads(DIGESTS.read_text())
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for fam in BUILD
                 for p in (GOLDEN / backend).glob(f"{fam}_*.{ext}")}
        assert files == {_id(c) for c in FILES}
        assert set(pinned[backend]) == {_id(c) for c in CASES
                                        if c not in FILES}


def test_the_vendors_differ_only_in_the_prologue() -> None:
    for case in FILES:
        c, h = _text(case, "cuda"), _text(case, "hip")
        assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"
        assert c.split("\n")[2:] == h.replace(
            "0xffffffffull", "0xffffffffu").split("\n")[3:], _id(case)


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_flags_at_zero_write_the_pinned_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--L", "0", "--d3-jab-l", "0",
                "--d3-k-l", "0") == 0
    assert _names(tmp_path) == {f"pq_L0_p0_q0.{ext}"} | {
        f"{_id(c)}.{ext}" for c in FILES}
    for case in FILES:
        _pinned(case, backend, (tmp_path / f"{_id(case)}.{ext}").read_text())


def test_the_bare_flags_write_every_s_p_unit(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--d3-jab-l", "--d3-k-l") == 0
    names = _names(tmp_path)
    assert sum(n.startswith("d3jab_") for n in names) == 4
    assert sum(n.startswith("d2dq_") for n in names) == 4
    assert sum(n.startswith("d3kx_") for n in names) == 16


def test_the_bare_default_writes_no_d3_unit(tmp_path) -> None:
    assert _run(tmp_path, "cuda") == 0
    assert not any(n.startswith(("d3jab_", "d2dq_", "d3kx_"))
                   for n in _names(tmp_path))


def test_kernel_gen_cmd_asks_for_no_d3_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "--d3-jab-l" not in line and "--d3-k-l" not in line


@pytest.mark.parametrize("argv", [
    ["--d3-jab-l", "3"],
    ["--d3-k-l", "3"],
    ["--d3-jab-l", "-1"],
    ["--d3-k-l", "x"],
    ["--d3-jab-l", "1", "--class", "0", "0", "0", "0"],
    ["--d3-k-l", "1", "--fock-l", "0"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_above_d_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--d3-k-l", "3") == 2
    assert "--d3-k-l 3 is outside 0..2" in capsys.readouterr().err


# --- the compile (a compiler, no card) ----------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_nvcc_compiles_the_d3_unit(case, nvcc, tmp_path: Path) -> None:
    compile_kernel(nvcc, "cuda", _kernel(case), tmp_path, timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_hipcc_compiles_the_d3_unit(case, hipcc, tmp_path: Path) -> None:
    compile_kernel(hipcc, "hip", _kernel(case), tmp_path, timeout=300)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src:test python test/test_emit_d3jk.py "
                 "--write")
    write_goldens()
