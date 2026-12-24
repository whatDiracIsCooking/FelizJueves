"""The J, K and fused F nuclear gradients on Rys quadrature emitted for both
vendors: golden texts for the `(ss|ss)` units, digests of every other unit
through `(dd|dd)`, and the `--grad-rys-l` ladder.

THE LADDER. `python -m felizjueves.emit --grad-rys-l [LMAX]` writes, from
`gradient.kernel_grys`, `grj_{la}{lb}{lc}{ld}` for every ORDERED J class,
`grk_{la}{lc}_{lb}{ld}` for every K class and `grf_{la}{lb}{lc}{ld}` for
every F class of milestone 12's ladder, each `l <= LMAX` (1 when the flag
is bare: 16 + 16 + 6 = 38 units). It accepts 0..2 (the Rys rule's five
nodes reach `L + 1 = 9`), exits 2 above that, is NEVER in the bare default
and is not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/{grj_0000,grk_00_00,grf_0000}.{cu,hip}`;
every other unit through `(dd|dd)` (180 per backend) is pinned by size and
sha256 in `test/golden/grys_digests.json` (`slow` above `L + 1 = 4`,
`tiers.by_l`). Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_grad_rys.py --write

THE COMPILE is test_emit_grad.py's: each unit of the bare ladder alone
(`-c`), the kernel tier's flags, FAILING on a warning located in the
generated unit (#92). Needs a compiler, never a card.
"""

from __future__ import annotations

import hashlib
import json
import sys

import pytest
from test_emit_grad import BACKEND, GOLDEN, _run, compile_kernel
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.gradient import kernel_grys as GR

BUILD = {"j": (GR.build_grj_kernel, GR.grj_name),
         "k": (GR.build_grk_kernel, GR.grk_name),
         "f": (GR.build_grf_kernel, GR.grf_name)}


def _units(lmax: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    return [(q, c) for q, cs in emit_cli.grad_rys_classes(lmax).items()
            for c in cs]


def _name(unit) -> str:
    q, c = unit
    return BUILD[q][1](c)


UNITS = _units(1)
GOLDEN_UNITS = [(q, (0, 0, 0, 0)) for q in "jkf"]
DIGESTS = GOLDEN / "grys_digests.json"
DIGESTED = [u for u in _units(2) if u not in GOLDEN_UNITS]
# the bare ladder, by unit name (the registry reads a unit name exactly)
COMPILED = {_name(u): u for u in UNITS}


def _text(unit, backend: str) -> str:
    q, c = unit
    emit, arch, _ = BACKEND[backend]
    return emit(BUILD[q][0](c), arch)


def _digest(text: str) -> dict:
    b = text.encode()
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def write_goldens() -> None:
    """Rewrite the Rys gradients' goldens and digests (module docstring)."""
    digests: dict[str, dict] = {}
    for backend, (_, _, ext) in BACKEND.items():
        for u in GOLDEN_UNITS:
            (GOLDEN / backend / f"{_name(u)}.{ext}").write_text(
                _text(u, backend))
        digests[backend] = {_name(u): _digest(_text(u, backend))
                            for u in DIGESTED}
    DIGESTS.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_every_j_and_k_class_and_the_fock_ladder() -> None:
    cls = emit_cli.grad_rys_classes(1)
    assert len(cls["j"]) == len(cls["k"]) == 16 and len(cls["f"]) == 6
    assert cls["k"] == emit_cli.grad_hk_classes(1)
    assert cls["f"] == emit_cli.grad_f_classes(1)
    assert emit_cli.DEFAULT_GRAD_RYS_L == 1 and emit_cli.GRAD_RYS_L_MAX == 2
    full = emit_cli.grad_rys_classes(2)
    assert (len(full["j"]), len(full["k"]), len(full["f"])) == (81, 81, 21)
    assert len({_name(u) for u in _units(2)}) == 183


def test_the_ladder_refuses_above_dd() -> None:
    for bad in (-1, 3, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.2"):
            emit_cli.grad_rys_classes(bad)


# --- the goldens and the digests ------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("unit", GOLDEN_UNITS, ids=_name)
def test_the_rys_gradient_golden_is_unchanged(unit, backend: str) -> None:
    path = GOLDEN / backend / f"{_name(unit)}.{BACKEND[backend][2]}"
    assert _text(unit, backend) == path.read_text()


def test_the_golden_set_is_exactly_the_three_ss_ss_units() -> None:
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for pre in ("grj_", "grk_", "grf_")
                 for p in (GOLDEN / backend).glob(f"{pre}*.{ext}")}
        assert files == {_name(u) for u in GOLDEN_UNITS}


def test_the_digests_are_every_other_unit_through_dd() -> None:
    d = json.loads(DIGESTS.read_text())
    for backend in BACKEND:
        assert set(d[backend]) == {_name(u) for u in DIGESTED}


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("unit", [by_l(u, sum(u[1]) + 1, id=_name(u))
                                  for u in DIGESTED])
def test_the_rys_gradient_digest_is_unchanged(unit, backend: str) -> None:
    want = json.loads(DIGESTS.read_text())[backend][_name(unit)]
    assert _digest(_text(unit, backend)) == want


@pytest.mark.parametrize("unit", GOLDEN_UNITS, ids=_name)
def test_the_vendors_differ_only_in_the_prologue(unit) -> None:
    c, h = _text(unit, "cuda"), _text(unit, "hip")
    assert c.split("\n")[2:] == h.split("\n")[3:]
    assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


# The HGP twin's write and staging: ghj_ stages its record and the bra
# exponents (two shared arrays), ghk_ and gf_ one record; six atomics a
# thread on the bra's two centres, twelve on gf_'s four.
SHAPE = [(("j", (0, 0, 0, 0)), 6, 2), (("k", (0, 0, 0, 0)), 6, 1),
         (("f", (0, 0, 0, 0)), 12, 1)]


@pytest.mark.parametrize("unit,adds,shared", SHAPE,
                         ids=[_name(u) for u, _, _ in SHAPE])
def test_each_unit_carries_the_rule_and_its_hgp_twins_write(
        unit, adds, shared) -> None:
    for backend in BACKEND:
        text = _text(unit, backend)
        assert "fj_rys<1>(" in text and "fj_boys" not in text
        assert text.count("atomicAdd(&G[") == adds
        assert text.count("__shared__") == shared


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_grad_rys_l_zero_writes_the_golden_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--pair-l", "0", "--grad-rys-l", "0") == 0
    names = {f"{_name(u)}.{ext}" for u in GOLDEN_UNITS}
    assert {p.name for p in tmp_path.iterdir()} == {
        f"dq_0_0.{ext}", f"jab_00.{ext}", *names}
    for n in names:
        assert (tmp_path / n).read_text() == (GOLDEN / backend / n).read_text()


def test_the_bare_default_writes_no_rys_gradient_unit(tmp_path) -> None:
    assert _run(tmp_path, "cuda") == 0
    assert not any(p.name.startswith(("grj_", "grk_", "grf_"))
                   for p in tmp_path.iterdir())


def test_kernel_gen_cmd_asks_for_no_rys_gradient_unit() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "felizjueves.emit" in line and "--grad-rys-l" not in line


@pytest.mark.parametrize("argv", [
    ["--grad-rys-l", "3"],
    ["--grad-rys-l", "-1"],
    ["--grad-rys-l", "x"],
    ["--grad-rys-l", "1", "--class", "0", "0", "0", "0"],
    ["--grad-rys-l", "1", "--shell-ls", "0"],
    ["--grad-rys-l", "1", "--fock-l", "0"],
    ["--grad-rys-l", "1", "--fock-class", "0", "0", "0", "0"],
    ["--grad-rys-l", "1", "--hgp-j-l", "1"],
], ids=lambda a: "_".join(a))
def test_a_grad_rys_l_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_grad_rys_l_above_dd_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--grad-rys-l", "3") == 2
    err = capsys.readouterr().err
    assert "--grad-rys-l 3 is outside 0..2" in err
    assert "five nodes" in err


# --- the compile (a compiler, no card) ----------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("name", COMPILED)
def test_nvcc_compiles_the_rys_gradient_unit(name, nvcc, tmp_path) -> None:
    q, c = COMPILED[name]
    compile_kernel(nvcc, "cuda", BUILD[q][0](c), tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("name", COMPILED)
def test_hipcc_compiles_the_rys_gradient_unit(name, hipcc, tmp_path) -> None:
    q, c = COMPILED[name]
    compile_kernel(hipcc, "hip", BUILD[q][0](c), tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_grad_rys.py "
                 "--write")
    write_goldens()
