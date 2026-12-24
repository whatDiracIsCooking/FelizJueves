"""The Rys F12 DF twins emitted for both vendors (#814): goldens, the
`--f12` ladders, and a compile of every unit through nvcc (sm_86) and
hipcc (gfx1200).

THE LADDER. `--rys-metric-l [LMAX]` writes every class for all three
operators, as #816's HGP DF ladders do: the Coulomb `rmetric_{lP}{lQ}`, the
Yukawa `rymetric_` and the Slater `rsmetric_`; `--rys-eri3-l` the same
(`reri3_`, `ryeri3_`, `rseri3_`). At the ladders' tops (9) the F12 twins
are 30 + 30 + 125 + 125 = 310 units. Neither the bare default nor
KERNEL_GEN_CMD writes one.

THE GOLDENS are `test/golden/{cuda,hip}/{rymetric,rsmetric}_{00,12}` and
`{ryeri3,rseri3}_{000,112}`: one s and one mixed class of each kind. Each
carries `fj_rys<N>` and `fj_rys_f12` (`rys.roots.device_text` and
`device_text_f12`). Regenerate (and review the diff) with

    PYTHONPATH=src uv run python test/test_emit_rys_f12.py --write

THE COMPILE. Every unit of both ladders at their tops, alone (`-c`), with
the kernel tier's own flags, FAILING on any warning located in the
generated unit (#92's filter). `tiers.sample_compiles` keeps the first unit
of each kind (`rymetric_`, `rsmetric_`, `ryeri3_`, `rseri3_`) in the compile
tier and marks the rest `slow`: `pytest -m "cuda or hip" test/
test_emit_rys_f12.py` runs all 620. Needs a compiler, never a card.
"""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path

import pytest
import test_emit_eri3 as tee

from felizjueves.emit import __main__ as emit_cli
from felizjueves.eri.density_fit.kernel_hgp import build_hmetric_kernel, hmetric_spec
from felizjueves.eri.density_fit.kernel_reri3 import (
    RYS_ERI3_L_MAX,
    build_reri3_kernel,
    reri3_spec,
)
from felizjueves.eri.density_fit.kernel_rmetric import (
    RYS_METRIC_L_MAX,
    build_rmetric_kernel,
    rmetric_spec,
)
from felizjueves.ir import Raw, walk
from felizjueves.spec import Operator

GOLDEN, BACKEND = tee.GOLDEN, tee.BACKEND
Y, S = Operator.YUKAWA, Operator.SLATER


def _units():
    """(name, kernel builder) of every unit of both ladders at their tops."""
    out = []
    for op in (Y, S):
        out += [(c, op, "metric") for c in emit_cli.rys_metric_classes(
            RYS_METRIC_L_MAX)]
    for op in (Y, S):
        out += [(c, op, "eri3") for c in emit_cli.rys_eri3_classes(
            RYS_ERI3_L_MAX)]
    return out


def _kernel(cls, op, kind):
    if kind == "metric":
        return build_rmetric_kernel(rmetric_spec(*cls, op))
    return build_reri3_kernel(reri3_spec(*cls, op))


def _name(cls, op, kind) -> str:
    return f"r{'y' if op is Y else 's'}{kind}_{''.join(map(str, cls))}"


UNITS = _units()
GOLDEN_UNITS = [(c, op, k) for op in (Y, S)
                for k, cs in (("metric", ((0, 0), (1, 2))),
                              ("eri3", ((0, 0, 0), (1, 1, 2))))
                for c in cs]


def _text(unit, backend: str) -> str:
    emit, arch, _ = BACKEND[backend]
    return emit(_kernel(*unit), arch)


def write_goldens() -> None:
    for backend, (_, _, ext) in BACKEND.items():
        for u in GOLDEN_UNITS:
            (GOLDEN / backend / f"{_name(*u)}.{ext}").write_text(
                _text(u, backend))


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


# --- the ladder ----------------------------------------------------------------


def test_the_ladders_are_310_named_units_with_no_raw_text() -> None:
    assert len(UNITS) == 310
    names = [_name(*u) for u in UNITS]
    assert len(set(names)) == 310
    for u in UNITS[::7]:
        k = _kernel(*u)
        assert k.name == _name(*u)
        assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


@pytest.mark.parametrize("backend", sorted(BACKEND))
def test_the_rys_df_ladders_write_every_operator(backend, tmp_path) -> None:
    _, _, ext = BACKEND[backend]
    assert _run(tmp_path, backend, "--pair-l", "0", "--rys-metric-l", "3",
                "--rys-eri3-l", "2") == 0
    want = {f"dq_0_0.{ext}", f"jab_00.{ext}"}
    for c in emit_cli.rys_metric_classes(3):
        want |= {f"rmetric_{c[0]}{c[1]}.{ext}"}
    for c in emit_cli.rys_eri3_classes(2):
        want |= {f"reri3_{''.join(map(str, c))}.{ext}"}
    for op in (Y, S):
        want |= {f"{_name(c, op, 'metric')}.{ext}"
                 for c in emit_cli.rys_metric_classes(3)}
        want |= {f"{_name(c, op, 'eri3')}.{ext}"
                 for c in emit_cli.rys_eri3_classes(2)}
    assert _names(tmp_path) == want
    for u in GOLDEN_UNITS:
        if sum(u[0]) <= (3 if u[2] == "metric" else 2):
            p = f"{_name(*u)}.{ext}"
            assert (tmp_path / p).read_text() == (GOLDEN / backend / p
                                                  ).read_text()


# --- the goldens ---------------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(BACKEND))
@pytest.mark.parametrize("unit", GOLDEN_UNITS, ids=lambda u: _name(*u))
def test_the_f12_golden_is_unchanged(unit, backend: str) -> None:
    path = GOLDEN / backend / f"{_name(*unit)}.{BACKEND[backend][2]}"
    assert _text(unit, backend) == path.read_text()


def test_the_unit_carries_both_rules_and_the_hgp_twins_signature() -> None:
    for backend in BACKEND:
        text = _text(((1, 2), Y, "metric"), backend)
        assert "fj_rys_yukawa<2>(T, U, rys_x, rys_w);" in text
        assert "fj_boys<" not in text and "atomicAdd" not in text
        h = BACKEND[backend][0](
            build_hmetric_kernel(hmetric_spec(1, 2, Y)), BACKEND[backend][1])
        sig = h[h.index("hymetric_12(") + len("hymetric_12("):]
        f12 = text[text.index("rymetric_12(") + len("rymetric_12("):]
        assert f12[:f12.index(")")] == sig[:sig.index(")")]
        assert "double g" in sig[:sig.index(")")]


# --- the compile (a compiler, no card) -----------------------------------------


def _compile(tc, backend: str, unit, tmp_path: Path) -> None:
    import devcache

    from felizjueves.performance import measured

    emit, arch, ext = BACKEND[backend]
    k = _kernel(*unit)
    main = f"{k.name}.{ext}"
    target = (f"-arch=sm_{tc.arch}" if tc.name == "nvcc"
              else f"--offload-arch={tc.arch}")
    flags = [*shlex.split(measured.config_value(tee.FLAGS_VAR[backend])),
             target]
    got = devcache.compile_unit(tc.path, flags, main, emit(k, arch), {},
                                tmp_path / f"{k.name}.o", mode="-c",
                                timeout=1800)
    diag = got.diagnostics
    assert got.returncode == 0, (
        f"{tc.name} failed in {got.workdir}:\n"
        + "\n".join(shlex.join(c) for c in got.commands) + f"\n{diag}")
    warned = re.findall(r"(?:^|[\s\"'/])" + re.escape(main) + tee._WARNING,
                        diag, re.MULTILINE)
    assert not warned, (f"{tc.name}: warning(s) in generated text (#92) -- "
                        f"fix the emitter, never a flag: {warned}")


@pytest.mark.cuda
@pytest.mark.parametrize("unit", UNITS, ids=lambda u: _name(*u))
def test_nvcc_compiles_the_f12_unit(unit, nvcc, tmp_path) -> None:
    _compile(nvcc, "cuda", unit, tmp_path)


@pytest.mark.hip
@pytest.mark.parametrize("unit", UNITS, ids=lambda u: _name(*u))
def test_hipcc_compiles_the_f12_unit(unit, hipcc, tmp_path) -> None:
    _compile(hipcc, "hip", unit, tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: PYTHONPATH=src python test/test_emit_rys_f12.py --write")
    write_goldens()
