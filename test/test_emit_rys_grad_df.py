"""The Rys DF gradient kernels emitted for both vendors: golden texts for the
bare ladders (`rgmetric_` through `lP + lQ = 4`, `rgeri3_` through `la + lb
+ lP = 2`), the `--rys-grad-metric-l` / `--rys-grad-eri3-l` ladders, and a
compile of each through nvcc (sm_86) and hipcc (gfx1200), the golden units
and the ladders' tops.

THE LADDERS. `python -m felizjueves.emit --rys-grad-metric-l [LMAX]` writes
`rgmetric_{lP}{lQ}` (`kernel_rgmetric.build_rgmetric_kernel`) for every
`lP <= lQ`, `lP + lQ <= LMAX` (bare 4); `--rys-grad-eri3-l [LMAX]` writes
`rgeri3_{la}{lb}{lP}` (`kernel_rgeri3.build_rgeri3_kernel`) for every `la
<= lb`, `la + lb + lP <= LMAX` (bare 2). LMAX is accepted 0..8 only (the
raised class needs `N <= 5` Rys nodes); neither the bare default nor
KERNEL_GEN_CMD writes either.

THE GOLDENS are `test/golden/{cuda,hip}/{rgmetric,rgeri3}_*.{cu,hip}`.
Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_rys_grad_df.py --write

THE COMPILE is test_emit_hgp_grad_df.py's: each unit alone (`-c`), the
kernel tier's flags, FAILING on any warning located in the generated unit
(#92). Needs a compiler, never a card: the compile cases are `cuda` /
`hip`; `tiers.sample_compiles` keeps the first of each kind fast, and the
tops are `slow` by their L.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import test_emit_metric as tem
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.gradient.kernel_rgeri3 import (
    RYS_GRAD_ERI3_L_MAX,
    build_rgeri3_kernel,
)
from felizjueves.gradient.kernel_rgmetric import (
    RYS_GRAD_METRIC_L_MAX,
    build_rgmetric_kernel,
)
from felizjueves.ir import Raw, walk

GOLDEN, BACKEND = tem.GOLDEN, tem.BACKEND
BUILD = {"rgmetric": build_rgmetric_kernel, "rgeri3": build_rgeri3_kernel}
UNITS = ([("rgmetric", c) for c in emit_cli.rys_grad_metric_classes(4)]
         + [("rgeri3", c) for c in emit_cli.rys_grad_eri3_classes(2)])
# the ladders' tops (L = 8, N = 5): compiled, not golden
TOPS = [("rgmetric", (4, 4)), ("rgmetric", (2, 6)), ("rgeri3", (2, 3, 3)),
        ("rgeri3", (0, 4, 4))]


def _name(unit) -> str:
    return f"{unit[0]}_{''.join(map(str, unit[1]))}"


def _text(unit, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(BUILD[unit[0]](unit[1]), arch)


def write_goldens() -> None:
    """Rewrite every Rys DF gradient golden (module docstring)."""
    for backend, (_, _, ext) in BACKEND.items():
        for unit in UNITS:
            (GOLDEN / backend / f"{_name(unit)}.{ext}").write_text(
                _text(unit, backend))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


# --- the ladders ---------------------------------------------------------------


def test_the_ladders_are_the_d0_rys_ladders_cut_one_lower() -> None:
    assert RYS_GRAD_METRIC_L_MAX == RYS_GRAD_ERI3_L_MAX == 8
    assert emit_cli.rys_grad_metric_classes(8) == \
        emit_cli.rys_metric_classes(8)
    assert emit_cli.rys_grad_eri3_classes(8) == emit_cli.rys_eri3_classes(8)
    assert emit_cli.rys_grad_metric_classes(0) == [(0, 0)]
    assert emit_cli.rys_grad_eri3_classes(0) == [(0, 0, 0)]
    assert len(UNITS) == 9 + 7
    for bad in (-1, 9, 1.0, True):
        for f in (emit_cli.rys_grad_metric_classes,
                  emit_cli.rys_grad_eri3_classes):
            with pytest.raises(ValueError, match="N <= 5 Rys nodes"):
                f(bad)


def test_no_raw_escape_hatch() -> None:
    for unit in UNITS + TOPS:
        k = BUILD[unit[0]](unit[1])
        assert k.name == _name(unit)
        assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


# --- the goldens ---------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("unit", UNITS, ids=_name)
def test_the_rys_grad_df_golden_is_unchanged(unit, backend: str) -> None:
    path = GOLDEN / backend / f"{_name(unit)}.{BACKEND[backend][2]}"
    assert _text(unit, backend) == path.read_text()


def test_the_golden_set_is_exactly_the_bare_ladders() -> None:
    for backend, (_, _, ext) in BACKEND.items():
        files = {p.stem for kind in BUILD
                 for p in (GOLDEN / backend).glob(f"{kind}_*.{ext}")}
        assert files == {_name(u) for u in UNITS}


def test_the_vendors_differ_only_in_the_prologue() -> None:
    for unit in (("rgmetric", (1, 2)), ("rgeri3", (0, 1, 1))):
        c, h = _text(unit, "cuda"), _text(unit, "hip")
        assert c.split("\n")[2:] == h.split("\n")[3:]
        assert h.split("\n")[2] == "#include <hip/hip_runtime.h>"


def test_the_writes_are_atomic_adds_into_g_and_the_rule_is_carried() -> None:
    for backend in BACKEND:
        for unit, adds in ((("rgmetric", (1, 2)), 6), (("rgeri3", (1, 1, 0)),
                                                       9)):
            text = _text(unit, backend)
            assert text.count("atomicAdd(") == adds
            assert "__shared__" not in text and "fj_rys" in text
            assert "fj_boys" not in text


# --- the CLI path --------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_flags_bare_write_the_golden_units(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--L", "0", "--rys-grad-metric-l",
                "--rys-grad-eri3-l") == 0
    assert _names(tmp_path) == {f"pq_L0_p0_q0.{ext}"} | {
        f"{_name(u)}.{ext}" for u in UNITS}
    for u in UNITS:
        p = f"{_name(u)}.{ext}"
        assert (tmp_path / p).read_text() == (GOLDEN / backend / p).read_text()


def test_they_add_their_units_beside_the_d0_rys_ladders(tmp_path) -> None:
    assert _run(tmp_path, "hip", "--L", "0", "--rys-metric-l", "0",
                "--rys-eri3-l", "0", "--rys-grad-metric-l", "0",
                "--rys-grad-eri3-l", "0") == 0
    # the d0 ladders write each class's F12 twins too (#814)
    assert _names(tmp_path) == {"pq_L0_p0_q0.hip", "rmetric_00.hip",
                                "rymetric_00.hip", "rsmetric_00.hip",
                                "reri3_000.hip", "ryeri3_000.hip",
                                "rseri3_000.hip", "rgmetric_00.hip",
                                "rgeri3_000.hip"}


@pytest.mark.parametrize("argv", [
    ["--rys-grad-metric-l", "9"],
    ["--rys-grad-eri3-l", "9"],
    ["--rys-grad-eri3-l", "-1"],
    ["--rys-grad-metric-l", "x"],
    ["--rys-grad-eri3-l", "1", "--class", "0", "0", "0", "0"],
    ["--rys-grad-metric-l", "1", "--fock-l", "0"],
    ["--rys-grad-eri3-l", "1", "--hgp-j-l", "0"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


# --- the compile (a compiler, no card) -----------------------------------------


def _compile(tc, backend: str, unit, tmp_path: Path) -> None:
    import re
    import shlex

    import devcache

    from felizjueves.performance import measured

    emit, arch, ext = BACKEND[backend]
    k = BUILD[unit[0]](unit[1])
    main = f"{k.name}.{ext}"
    target = (f"-arch=sm_{tc.arch}" if tc.name == "nvcc"
              else f"--offload-arch={tc.arch}")
    flags = [*shlex.split(measured.config_value(tem.FLAGS_VAR[backend])),
             target]
    got = devcache.compile_unit(tc.path, flags, main, emit(k, arch), {},
                                tmp_path / f"{k.name}.o", mode="-c",
                                timeout=1800)
    diag = got.diagnostics
    assert got.returncode == 0, (
        f"{tc.name} failed in {got.workdir}:\n"
        + "\n".join(shlex.join(c) for c in got.commands) + f"\n{diag}")
    warned = re.findall(r"(?:^|[\s\"'/])" + re.escape(main) + tem._WARNING,
                        diag, re.MULTILINE)
    assert not warned, (f"{tc.name}: warning(s) in generated text (#92) -- "
                        f"fix the emitter, never a flag: {warned}")


def _compile_cases():
    """The golden units (`tiers.sample_compiles` cuts the sample) and the
    tops, `slow` by their L (the raised class's)."""
    return ([pytest.param(u, id=_name(u)) for u in UNITS]
            + [by_l(u, sum(u[1]) + 1, id=_name(u)) for u in TOPS])


@pytest.mark.cuda
@pytest.mark.parametrize("unit", _compile_cases())
def test_nvcc_compiles_the_rys_gradient_unit(unit, nvcc, tmp_path) -> None:
    _compile(nvcc, "cuda", unit, tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("unit", _compile_cases())
def test_hipcc_compiles_the_rys_gradient_unit(unit, hipcc, tmp_path) -> None:
    _compile(hipcc, "hip", unit, tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_rys_grad_df.py "
                 "--write")
    write_goldens()
