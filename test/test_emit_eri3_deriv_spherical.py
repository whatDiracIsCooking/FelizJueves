"""The fully spherical twins of the MMD `(mn|P)` derivative kernels emitted
for both vendors: `ssgeri3_`, `ssxeri3_`, `ssd2eri3_`, `ssd3eri3_`,
`ssd4eri3_` -- golden texts at (dd|d), digests for every other class
through (ff|i), the `--eri3-deriv-spherical` switch, and a compile of each
through nvcc (sm_86) and hipcc (gfx1200).

THE SWITCH. `--eri3-deriv-spherical` adds, beside every three-center unit
of `--grad-df-l` (`geri3_`, not `gmetric_`), `--grad-dfx-l` (`xeri3_`),
`--hess-eri3-l` (`d2eri3_`) and `--d3-eri3-l` / `--d4-eri3-l`
(`d3eri3_` / `d4eri3_`), its spherical twin of the same class; alone it is
a 2. Each builder picks its own form (`ssgeri3_` `geri3`'s; the others
are low-stack at every class).

THE GOLDENS are `test/golden/{cuda,hip}/ss{g,x,d2}eri3_022.{cu,hip}`;
every other class of the five ladders (70 a family; `ssd4eri3_022` too) is
pinned by its byte count and sha256 in
`test/golden/eri3_deriv_spherical_digests.json`. Regenerate (and review
the diff) with

    PYTHONPATH=src uv run python test/test_emit_eri3_deriv_spherical.py --write

THE COMPILE is test_emit_grad.py's: each unit alone (`-c`), the kernel
tier's flags, FAILING on a warning located in the generated unit (#92).
Needs a compiler, never a card. nvcc 13.0 (sm_86) and hipcc 7.2.4
(gfx1200) compiled all 350 units warning-free on 2026-11-30 in a
device-less cloud container.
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
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel
from felizjueves.gradient.kernel_xeri3 import build_xeri3_kernel
from felizjueves.hessian.kernel_d2eri3 import build_d2eri3_kernel
from felizjueves.hessian.kernel_dneri3 import build_dneri3_kernel
from felizjueves.ir import Raw, walk

# family -> (derivative order, builder of the spherical twin)
FAMILIES = {
    "g": (1, lambda c: build_geri3_kernel(c, spherical=True)),
    "x": (1, lambda c: build_xeri3_kernel(c, spherical=True)),
    "d2": (2, lambda c: build_d2eri3_kernel(c, spherical=True)),
    "d3": (3, lambda c: build_dneri3_kernel((3, *c), spherical=True)),
    "d4": (4, lambda c: build_dneri3_kernel((4, *c), spherical=True)),
}
LADDER = emit_cli.hess_eri3_classes(3, 6)  # every (la <= lb <= f | <= i)
CASES = [(f, c) for f in FAMILIES for c in LADDER]
FILES = [(f, (0, 2, 2)) for f in ("g", "x", "d2")]  # text; the rest digests
DIGESTS = GOLDEN / "eri3_deriv_spherical_digests.json"


def _build(case):
    f, c = case
    return FAMILIES[f][1](c)


def _id(case) -> str:
    f, c = case
    return f"ss{f}eri3_" + "".join(map(str, c))


def _text(case, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(_build(case), arch)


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
    f, c = case
    return by_l(case, sum(c) + FAMILIES[f][0], id=_id(case))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_OUT", "KERNEL_TIER_ARCH"):
        monkeypatch.delenv(v, raising=False)


# --- the kernels --------------------------------------------------------------


def test_the_names_are_the_builders() -> None:
    for case in CASES:
        if sum(case[1]) <= 3:
            assert _build(case).name == _id(case)


def test_no_raw_escape_hatch() -> None:
    for f in FAMILIES:
        for c in emit_cli.dn_eri3_classes(1):
            k = _build((f, c))
            assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_the_spherical_golden_is_unchanged(case, backend: str) -> None:
    _pinned(case, backend, _text(case, backend))


def test_the_golden_set_is_exactly_the_ladders() -> None:
    pinned = json.loads(DIGESTS.read_text())
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for p in (GOLDEN / backend).glob(f"ss*eri3_*.{ext}")
                 if not p.stem.startswith("ssperi3_")}
        assert files == {_id(c) for c in FILES}
        assert set(pinned[backend]) == {_id(c) for c in CASES
                                        if c not in FILES}


def test_the_tables_are_global_and_kernel_named() -> None:
    """A d or higher shell of a low-stack unit reads its harmonics from
    global-memory CSR tables named after the unit (the unrolled
    `ssgeri3_022` spells them as literals)."""
    for backend in BACKEND:
        for case in FILES[1:]:
            text = _text(case, backend)
            assert f"__device__ const int {_id(case)}_sc2_off[7]" in text


def test_no_unit_spends_the_constant_bank() -> None:
    """No spherical unit holds a `__constant__` table (#766): a separately
    compiled library's units share one 64 KiB constant bank, which three
    families' tables overflowed (FreeBreakfast#2151). Every family, every
    class through (dd|d), both vendors."""
    for backend in BACKEND:
        for case in CASES:
            if sum(case[1]) <= 6 and max(case[1]) <= 2:
                assert "__constant__" not in _text(case, backend), _id(case)


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_switch_adds_the_twins(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--L", "0", "--grad-df-l", "0",
                "--grad-df-aux-l", "0", "--grad-dfx-l", "0",
                "--grad-dfx-aux-l", "0", "--hess-eri3-l", "0",
                "--hess-eri3-aux-l", "0", "--d3-eri3-l", "0", "--d4-eri3-l",
                "0", "--dn-eri3-aux-l", "0", "--eri3-deriv-spherical") == 0
    cart = {"gmetric_00", "geri3_000", "xeri3_000", "d2eri3_000",
            "d3eri3_000", "d4eri3_000"}
    sph = {_id((f, (0, 0, 0))) for f in FAMILIES}
    assert _names(tmp_path) == {f"{n}.{ext}" for n in
                                {"pq_L0_p0_q0", *cart, *sph}}
    for f in FAMILIES:
        _pinned((f, (0, 0, 0)), backend,
                (tmp_path / f"{_id((f, (0, 0, 0)))}.{ext}").read_text())


def test_without_the_switch_no_twin(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--grad-df-l", "0",
                "--grad-dfx-l", "0", "--hess-eri3-l", "0",
                "--d3-eri3-l", "0", "--d4-eri3-l", "0") == 0
    assert not any(n.startswith("ss") for n in _names(tmp_path))


def test_one_ladder_twins_only_its_own(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--hess-eri3-l", "0",
                "--hess-eri3-aux-l", "2", "--eri3-deriv-spherical") == 0
    assert {n for n in _names(tmp_path) if n.startswith("ss")} == {
        f"ssd2eri3_00{p}.cu" for p in range(3)}


def test_the_switch_alone_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "cuda", "--eri3-deriv-spherical") == 2
    assert "needs --grad-df-l" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_kernel_gen_cmd_asks_for_no_twin() -> None:
    from felizjueves.performance import measured
    assert "--eri3-deriv-spherical" not in measured.config_value(
        "KERNEL_GEN_CMD")


# --- the compile (a compiler, no card) ----------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_nvcc_compiles_the_spherical_unit(case, nvcc, tmp_path: Path) -> None:
    compile_kernel(nvcc, "cuda", _build(case), tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_hipcc_compiles_the_spherical_unit(case, hipcc,
                                           tmp_path: Path) -> None:
    compile_kernel(hipcc, "hip", _build(case), tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python "
                 "test/test_emit_eri3_deriv_spherical.py --write")
    write_goldens()
