"""The octopole emitted for both vendors on all three engines: golden texts
through (dd), the `--oct-l` ladder, and a compile of each unit through (ff)
by nvcc (sm_86) and hipcc (gfx1200).

THE LADDER. `python -m felizjueves.emit --oct-l [LMAX]` writes, for every
`la <= lb <= LMAX` (2 when the flag is bare), class-major, `oct_{la}{lb}`
(MMD, `kernel_mu.build_oct_kernel`), `hoct_{la}{lb}` (HGP,
`kernel_hgp.build_hgp_kernel`) and `roct_{la}{lb}` (Rys,
`kernel_rys.build_rys_kernel`, a drop-in for `hoct_`). It accepts 0..3 ONLY
(every engine is built and checked through (ff)), exits 2 above that, is
NEVER in the bare default and is not in KERNEL_GEN_CMD.

THE GOLDENS are `test/golden/{cuda,hip}/{oct,hoct,roct}_{la}{lb}.{cu,hip}`
for the ladder's classes through (dd) (the bare flag's), and nothing else
under those prefixes; the f classes are pinned by byte count and sha256 in
`test/golden/oct_digests.json` (building those above the fast cut is
`slow`). Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_oct.py --write

THE COMPILE is test_emit_rys_one_e.py's (the tier's flags, a warning in
generated text fails, #92). Needs a compiler, never a card: the compile
cases are `cuda` / `hip`, none is `gpu`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

import pytest
from test_emit_mu import _WARNING, FLAGS_VAR  # #92's filter, one spelling
from tiers import split_by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.emit import cuda, hip
from felizjueves.ir import Raw, walk
from felizjueves.one_electron import kernel_hgp as kh
from felizjueves.one_electron import kernel_rys as kr
from felizjueves.one_electron.kernel_mu import build_oct_kernel
from felizjueves.performance.device import GFX1200, SM_86
from felizjueves.spec import Target

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "test" / "golden"
DIGESTS = GOLDEN / "oct_digests.json"
BACKEND = {"cuda": (cuda.emit, SM_86, "cu"), "hip": (hip.emit, GFX1200, "hip")}
LMAX = 3
CLASSES = [(la, lb) for la in range(LMAX + 1) for lb in range(la, LMAX + 1)]
PREFIXES = ("oct", "hoct", "roct")
# a unit is its kernel's name: `oct_12`, `hoct_12`, `roct_12`
UNITS = [f"{p}_{la}{lb}" for la, lb in CLASSES for p in PREFIXES]
GOLDEN_UNITS = [u for u in UNITS if max(map(int, u[-2:])) <= 2]  # (dd)
_BUILD = {
    "oct": lambda la, lb: build_oct_kernel((la, lb)),
    "hoct": lambda la, lb: kh.build_hgp_kernel((Target.OCTOPOLE, la, lb)),
    "roct": lambda la, lb: kr.build_rys_kernel((Target.OCTOPOLE, la, lb)),
}


def _l(unit: str) -> int:
    return int(unit[-2]) + int(unit[-1])


def _build(unit: str):
    prefix, cls = unit.split("_")
    return _BUILD[prefix](int(cls[0]), int(cls[1]))


def _text(unit: str, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(_build(unit), arch)


def _digest(text: str) -> dict:
    data = text.encode()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write_goldens() -> None:
    """Rewrite every octopole golden and digest (module docstring)."""
    digests: dict[str, dict] = {}
    for backend, (_, _, ext) in BACKEND.items():
        digests[backend] = {}
        for unit in UNITS:
            text = _text(unit, backend)
            if unit in GOLDEN_UNITS:
                (GOLDEN / backend / f"{unit}.{ext}").write_text(text)
            else:
                digests[backend][unit] = _digest(text)
    DIGESTS.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_OUT", "KERNEL_TIER_ARCH"):
        monkeypatch.delenv(v, raising=False)


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


# --- the ladder ---------------------------------------------------------------


def test_the_ladder_is_s_through_f() -> None:
    assert emit_cli.oct_classes(3) == CLASSES
    assert emit_cli.oct_classes(0) == [(0, 0)]
    assert emit_cli.OCT_L_MAX == LMAX == kh.MOMENT_L_MAX == kr.L_MAX
    assert emit_cli.DEFAULT_OCT_L == 2
    assert [k.name for k in emit_cli.oct_kernels(1)] == [
        "oct_00", "hoct_00", "roct_00", "oct_01", "hoct_01", "roct_01",
        "oct_11", "hoct_11", "roct_11"]
    for bad in (-1, 4, 8, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.3: .* through f"):
            emit_cli.oct_classes(bad)


@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=str))
def test_no_raw_escape_hatch(unit) -> None:
    k = _build(unit)
    assert k.name == unit
    assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=str))
def test_the_golden_is_unchanged(unit, backend: str) -> None:
    text = _text(unit, backend)
    if unit in GOLDEN_UNITS:
        path = GOLDEN / backend / f"{unit}.{BACKEND[backend][2]}"
        assert text == path.read_text()
    else:
        assert _digest(text) == json.loads(DIGESTS.read_text())[backend][unit]


def test_the_golden_set_is_exactly_the_ladder() -> None:
    pinned = json.loads(DIGESTS.read_text())
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for prefix in PREFIXES
                 for p in (GOLDEN / backend).glob(f"{prefix}_*.{ext}")}
        assert files == set(GOLDEN_UNITS)
        assert set(pinned[backend]) == set(UNITS) - set(GOLDEN_UNITS)


@pytest.mark.parametrize("unit", GOLDEN_UNITS)
def test_the_vendors_differ_only_in_the_prologue(unit) -> None:
    c, h = _text(unit, "cuda"), _text(unit, "hip")
    assert c.split("\n")[2:] == h.split("\n")[3:]
    assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_ten_components_and_the_engines_scatter() -> None:
    for backend in BACKEND:
        for unit in GOLDEN_UNITS:
            text = _text(unit, backend)
            assert "fj_boys" not in text and "fj_rys" not in text
            if unit.startswith("oct_"):  # MMD: one thread per record
                assert "atomicAdd" in text
            else:  # HGP / Rys: one thread per pair, plain stores
                assert "atomicAdd" not in text
                assert "oc9_0_0" in text and "oc10_" not in text


@pytest.mark.parametrize("unit", [u for u in GOLDEN_UNITS
                                  if u.startswith("roct_")])
def test_the_rys_signature_is_hocts(unit) -> None:
    def sig(text: str) -> str:
        head = text[text.index("__global__"):text.index("{")]
        return head.split("(", 1)[1]

    for backend in BACKEND:
        assert sig(_text(unit, backend)) == sig(_text("h" + unit[1:], backend))


# --- the CLI path -------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_it_writes_the_golden_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--L", "0", "--oct-l") == 0
    assert _names(tmp_path) == {f"pq_L0_p0_q0.{ext}"} | {
        f"{u}.{ext}" for u in GOLDEN_UNITS}
    for u in GOLDEN_UNITS:
        p = f"{u}.{ext}"
        assert (tmp_path / p).read_text() == (GOLDEN / backend / p).read_text()


def test_it_adds_its_units_beside_the_ladder_flags(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0", "--oct-l", "0",
                "--quad-l", "0", "--rys-quad-l", "0", "--hgp-mu-l", "0") == 0
    assert _names(tmp_path) == {"pq_L0_p0_q0.cu", "oct_00.cu", "hoct_00.cu",
                                "roct_00.cu", "quad_00.cu", "rquad_00.cu",
                                "hmu_00.cu", "hquad_00.cu"}


def test_the_bare_default_writes_none(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--L", "0") == 0
    assert not any(n.startswith(tuple(f"{p}_" for p in PREFIXES))
                   for n in _names(tmp_path))


@pytest.mark.parametrize("argv", [
    ["--oct-l", "4"],
    ["--oct-l", "-1"],
    ["--oct-l", "x"],
    ["--oct-l", "1", "--class", "0", "0", "0", "0"],
    ["--oct-l", "1", "--shell-ls", "0"],
    ["--oct-l", "1", "--fock-l", "0"],
    ["--oct-l", "1", "--hgp-j-l", "0"],
    ["--oct-l", "1", "--n-batches", "3"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_above_f_says_why(tmp_path, capsys) -> None:
    assert _run(tmp_path / "out", "hip", "--oct-l", "4") == 2
    assert "through f only" in capsys.readouterr().err


# --- the compile (a compiler, no card) ----------------------------------------


def _compile(tc, backend: str, unit: str, tmp_path: Path) -> None:
    import devcache

    from felizjueves.performance import measured

    emit, arch, ext = BACKEND[backend]
    k = _build(unit)
    main = f"{k.name}.{ext}"
    target = (f"-arch=sm_{tc.arch}" if tc.name == "nvcc"
              else f"--offload-arch={tc.arch}")
    flags = [*shlex.split(measured.config_value(FLAGS_VAR[backend])), target]
    got = devcache.compile_unit(tc.path, flags, main, emit(k, arch), {},
                                tmp_path / f"{k.name}.o", mode="-c",
                                timeout=1800)
    diag = got.diagnostics
    assert got.returncode == 0, (
        f"{tc.name} failed in {got.workdir}:\n"
        + "\n".join(shlex.join(c) for c in got.commands) + f"\n{diag}")
    warned = re.findall(r"(?:^|[\s\"'/])" + re.escape(main) + _WARNING, diag,
                        re.MULTILINE)
    assert not warned, (f"{tc.name}: warning(s) in generated text (#92) -- "
                        f"fix the emitter, never a flag: {warned}")


@pytest.mark.cuda
@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=str))
def test_nvcc_compiles_the_unit(unit, nvcc, tmp_path) -> None:
    _compile(nvcc, "cuda", unit, tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("unit", split_by_l(UNITS, _l, ids=str))
def test_hipcc_compiles_the_unit(unit, hipcc, tmp_path) -> None:
    _compile(hipcc, "hip", unit, tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_oct.py --write")
    write_goldens()
