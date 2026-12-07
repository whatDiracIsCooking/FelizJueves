"""The three-center DF third- and fourth-derivative kernels emitted for both
vendors: golden texts at (ss|s), digests for every other class of the two
ladders, d3 through (gg|8) and d4 through (ff|i), the `--d3-eri3-l` /
`--d4-eri3-l` ladders, and a compile of each through nvcc (sm_86) and
hipcc (gfx1200).

THE LADDERS. `python -m felizjueves.emit --d3-eri3-l [LMAX] [--d4-eri3-l
[LMAX]] [--dn-eri3-aux-l AUXMAX]` writes `d3eri3_{la}{lb}{lP}` /
`d4eri3_{la}{lb}{lP}` (`hessian.kernel_dneri3`, the low-stack form, its only
one) for every `la <= lb <= LMAX`, `lP <= AUXMAX` (1 and 2 when bare or
AUXMAX omitted: 9 units an order). It accepts LMAX 0..4 and AUXMAX 0..8 at
d3 (FJ#789), 0..3 and 0..6 at d4, exits 2 above either (the aux limit
checked against each order given) and for `--dn-eri3-aux-l` with neither
order, is NEVER in the bare default and is not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/d{3,4}eri3_000.{cu,hip}`; every
other class of the two ladders (135 at d3, 70 at d4) is pinned by its byte count
and sha256 in `test/golden/dneri3_digests.json`. Regenerate (and review the
diff) with

    PYTHONPATH=src uv run python test/test_emit_dneri3.py --write

THE COMPILE is test_emit_grad.py's: each unit alone (`-c`), the kernel
tier's flags, FAILING on a warning located in the generated unit (#92).
Needs a compiler, never a card. nvcc 13.0 (sm_86) compiled every ladder
unit of both orders on 2026-11-30 in a device-less container, and hipcc
(gfx1200) all 140 the same day; the d3 ladder's 65 classes past (ff|i)
(FJ#789) by both on 2026-12-07, each alone, the slowest in seconds.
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
from felizjueves.hessian.kernel_dneri3 import build_dneri3_kernel, dneri3_name
from felizjueves.ir import Raw, walk

ORDERS = (3, 4)
LADDERS = {n: emit_cli.dn_eri3_classes(*emit_cli.dn_eri3_limits(n), n)
           for n in ORDERS}
BARE = emit_cli.dn_eri3_classes(emit_cli.DEFAULT_DN_ERI3_L)
CASES = [(n, c) for n in ORDERS for c in LADDERS[n]]
FILES = [(n, (0, 0, 0)) for n in ORDERS]  # pinned as text, the rest digests
DIGESTS = GOLDEN / "dneri3_digests.json"


def _id(case) -> str:
    n, c = case
    return dneri3_name((n, *c))


def _text(case, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    n, c = case
    return emit(build_dneri3_kernel((n, *c)), arch)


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
    n, c = case
    return by_l(case, sum(c) + n, id=_id(case))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_OUT", "KERNEL_TIER_ARCH"):
        monkeypatch.delenv(v, raising=False)


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_every_class_through_lmax() -> None:
    assert len(LADDERS[3]) == 135 and len(LADDERS[4]) == 70
    assert len(BARE) == 9
    assert emit_cli.DEFAULT_DN_ERI3_L == 1 and emit_cli.DN_ERI3_L_MAX == 4
    assert (emit_cli.DEFAULT_DN_ERI3_AUX_L == 2
            and emit_cli.DN_ERI3_AUX_L_MAX == 8)
    assert emit_cli.dn_eri3_limits(4) == (3, 6)
    assert emit_cli.dn_eri3_classes(0, 0) == [(0, 0, 0)]
    # d4: the d2 ladder's classes
    assert LADDERS[4] == emit_cli.hess_eri3_classes(3, 6)


def test_the_ladder_refuses_above_its_limits() -> None:
    for bad in (-1, 4, 1.0, True):
        with pytest.raises(ValueError, match=r"--d4-eri3-l .* 0\.\.3"):
            emit_cli.dn_eri3_classes(bad, order=4)
    for bad in (-1, 5, 1.0, True):
        with pytest.raises(ValueError, match=r"--d3-eri3-l .* 0\.\.4"):
            emit_cli.dn_eri3_classes(bad)
    for bad in (-1, 7, 1.0, True):
        with pytest.raises(ValueError, match=r"--dn-eri3-aux-l .* 0\.\.6"):
            emit_cli.dn_eri3_classes(1, bad, order=4)
    for bad in (-1, 9, 1.0, True):
        with pytest.raises(ValueError, match=r"--dn-eri3-aux-l .* 0\.\.8"):
            emit_cli.dn_eri3_classes(1, bad)


def test_the_names_are_the_builders() -> None:
    for n, c in CASES:
        assert build_dneri3_kernel((n, *c)).name == dneri3_name((n, *c)) == (
            f"d{n}eri3_" + "".join(map(str, c)))


def test_no_raw_escape_hatch() -> None:
    for n in ORDERS:
        for c in BARE:
            k = build_dneri3_kernel((n, *c))
            assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_the_derivative_golden_is_unchanged(case, backend: str) -> None:
    _pinned(case, backend, _text(case, backend))


def test_the_golden_set_is_exactly_the_ladders() -> None:
    pinned = json.loads(DIGESTS.read_text())
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for n in ORDERS
                 for p in (GOLDEN / backend).glob(f"d{n}eri3_*.{ext}")}
        assert files == {_id(c) for c in FILES}
        assert set(pinned[backend]) == {_id(c) for c in CASES
                                        if c not in FILES}


def test_the_vendors_differ_only_in_the_prologue_and_the_lane_mask() -> None:
    c, h = _text((3, (0, 1, 1)), "cuda"), _text((3, (0, 1, 1)), "hip")
    assert c.split("\n")[2:] == h.replace(
        "0xffffffffull", "0xffffffffu").split("\n")[3:]
    assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_one_rolled_atomic_and_no_shared_array() -> None:
    for backend in BACKEND:
        for n in ORDERS:
            text = _text((n, (0, 1, 1)), backend)
            assert text.count("atomicAdd(&T[") == 1
            assert "__shared__" not in text
            assert "__constant__ int dn_comp[" + str(9 ** n) + "]" in text


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_bare_flags_write_the_pinned_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--L", "0", "--d3-eri3-l",
                "--d4-eri3-l") == 0
    assert _names(tmp_path) == {f"pq_L0_p0_q0.{ext}"} | {
        f"{_id((n, c))}.{ext}" for n in ORDERS for c in BARE}
    for n in ORDERS:
        for c in BARE:
            _pinned((n, c), backend,
                    (tmp_path / f"{_id((n, c))}.{ext}").read_text())


def test_one_order_alone_and_the_aux_flag(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--d4-eri3-l", "0",
                "--dn-eri3-aux-l", "1") == 0
    assert _names(tmp_path) == {"pq_L0_p0_q0.cu", "d4eri3_000.cu",
                                "d4eri3_001.cu"}


def test_the_bare_default_writes_no_derivative_unit(tmp_path) -> None:
    assert _run(tmp_path, "cuda") == 0
    assert not any(n.startswith(("d3eri3_", "d4eri3_"))
                   for n in _names(tmp_path))


def test_kernel_gen_cmd_asks_for_no_derivative_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "--d3-eri3-l" not in line and "--d4-eri3-l" not in line


@pytest.mark.parametrize("argv", [
    ["--d3-eri3-l", "5"],
    ["--d4-eri3-l", "4"],
    ["--d3-eri3-l", "1", "--dn-eri3-aux-l", "9"],
    ["--d4-eri3-l", "1", "--dn-eri3-aux-l", "7"],
    ["--d3-eri3-l", "4", "--d4-eri3-l", "1", "--dn-eri3-aux-l", "8"],
    ["--dn-eri3-aux-l", "1"],
    ["--d3-eri3-l", "-1"],
    ["--d4-eri3-l", "x"],
    ["--d3-eri3-l", "1", "--class", "0", "0", "0", "0"],
    ["--d4-eri3-l", "1", "--fock-l", "0"],
    ["--d3-eri3-l", "1", "--hgp-j-l", "1"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_above_f_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--d4-eri3-l", "4") == 2
    err = capsys.readouterr().err
    assert "--d4-eri3-l 4 is outside 0..3" in err


def test_the_aux_flag_alone_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "cuda", "--dn-eri3-aux-l", "1") == 2
    assert "needs --d3-eri3-l or --d4-eri3-l" in capsys.readouterr().err


# --- the compile (a compiler, no card) ----------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_nvcc_compiles_the_derivative_unit(case, nvcc, tmp_path: Path) -> None:
    n, c = case
    compile_kernel(nvcc, "cuda", build_dneri3_kernel((n, *c)), tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_hipcc_compiles_the_derivative_unit(case, hipcc,
                                            tmp_path: Path) -> None:
    n, c = case
    compile_kernel(hipcc, "hip", build_dneri3_kernel((n, *c)), tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_dneri3.py "
                 "--write")
    write_goldens()
