"""The MMD F12 units' text and their compile (#815): the `ir.Yukawa`
fundamental (#816's statement and `fj_yukawa<M>` routine) in the metric and
`(mn|P)` builders, the `--f12` ladder, and every ladder unit through nvcc
(sm_86) and hipcc (gfx1200) with no warning in generated text.

THE REACH. The metric through (i|i) (`lP <= lQ <= 6`) and `(mn|P)` through
(ff|i) (`la <= lb <= 3`, `lP <= 6`) in every d0 mode, for both operators:
`METRIC_UNITS` and `ERI3_UNITS`. Each is a compile-only case; the compile
sample (`tiers.sample_compiles`) keeps the first of each kind in the PR
gate and makes the rest `slow`, so the whole set runs under the compile
tier's `slow` selection, never on a card (no card has run an F12 unit).

COULOMB IS UNTOUCHED: no Coulomb unit holds a `Yukawa`, and its text,
golden and IR are the ones before #815 (the goldens' own tests hold the
text; `test_a_coulomb_unit_carries_no_f12_routine` holds the absence).
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from felizjueves.emit import __main__ as emit_cli
from felizjueves.emit import cuda, hip
from felizjueves.emit._c import has_yukawa
from felizjueves.eri.density_fit.kernel_eri3 import build_eri3_kernel, eri3_spec
from felizjueves.eri.density_fit.kernel_metric import (
    build_metric_kernel,
    metric_spec,
)
from felizjueves.ir import Kernel
from felizjueves.performance.device import GFX1200, SM_86
from felizjueves.spec import Operator

BACKEND = {"cuda": (cuda.emit, SM_86, "cu"), "hip": (hip.emit, GFX1200, "hip")}
OPERATORS = ("yukawa", "slater")
MODES = {"square": {}, "packed": {"packed": True},
         "speri3": {"packed": True, "spherical_aux": True},
         "ssperi3": {"packed": True, "spherical_aux": True,
                     "spherical_bra": True}}
METRIC_UNITS = [(op, (p, q)) for op in OPERATORS for p in range(7)
                for q in range(p, 7)]
ERI3_UNITS = [(op, mode, (a, b, p)) for op in OPERATORS for mode in MODES
              for a in range(4) for b in range(a, 4) for p in range(7)]


def _metric(op, cls) -> Kernel:
    return build_metric_kernel(metric_spec(*cls, Operator(op)))


def _eri3(op, mode, cls) -> Kernel:
    return build_eri3_kernel(eri3_spec(*cls, Operator(op)), **MODES[mode])


# --- the text --------------------------------------------------------------------


@pytest.mark.parametrize("backend", list(BACKEND))
@pytest.mark.parametrize("op", OPERATORS)
def test_the_unit_carries_the_routine_and_calls_it(backend, op):
    emit, arch, _ = BACKEND[backend]
    for k in (_metric(op, (1, 2)), _eri3(op, "square", (1, 1, 1)),
              _eri3(op, "ssperi3", (1, 1, 1))):
        text = emit(k, arch)
        fn = "fj_yukawa_slater" if op == "slater" else "fj_yukawa"
        assert re.search(rf"\b{fn}<3>\(T, Ug, gm\);", text), k.name
        assert ("fj_yukawa_slater<" in text) == (op == "slater")
        assert re.search(r"\bdouble g\b", text)
        assert k.name.endswith("_" + op)


@pytest.mark.parametrize("backend", list(BACKEND))
def test_a_coulomb_unit_carries_no_f12_routine(backend):
    emit, arch, _ = BACKEND[backend]
    for k in (build_metric_kernel((1, 2)), build_eri3_kernel((1, 1, 1)),
              build_eri3_kernel((1, 1, 1), packed=True, spherical_aux=True)):
        assert not has_yukawa(k)
        text = emit(k, arch)
        assert "fj_yukawa" not in text
        assert not re.search(r"\bdouble g\b", text)


# --- the ladder ------------------------------------------------------------------


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def test_f12_bare_adds_both_operators_every_mode(tmp_path):
    assert _run(tmp_path, "cuda", "--L", "0", "--metric-l", "1",
                "--eri3-l", "1", "--f12") == 0
    names = {p.name for p in tmp_path.iterdir()}
    for op in OPERATORS:
        assert {f"metric_00_{op}.cu", f"metric_01_{op}.cu"} <= names
        for head in ("eri3_", "peri3_", "speri3_", "ssperi3_"):
            assert {f"{head}000_{op}.cu", f"{head}001_{op}.cu",
                    f"{head}010_{op}.cu"} <= names
    assert {"metric_00.cu", "eri3_000.cu"} <= names  # Coulomb's unchanged


def test_f12_names_one_operator(tmp_path):
    assert _run(tmp_path, "hip", "--L", "0", "--metric-l", "0",
                "--f12", "slater") == 0
    names = {p.name for p in tmp_path.iterdir()}
    assert "metric_00_slater.hip" in names
    assert not any("yukawa" in n for n in names)


def test_f12_without_a_df_ladder_is_a_2(tmp_path):
    assert _run(tmp_path, "cuda", "--L", "0", "--f12") == 2


def test_the_bare_default_writes_no_f12_unit(tmp_path):
    assert _run(tmp_path, "cuda", "--L", "0") == 0
    assert not any(("yukawa" in p.name or "slater" in p.name)
                   for p in tmp_path.iterdir())


# --- the compile (a compiler, no card) ---------------------------------------------

_WARNING = r"(?:\((\d+)\): warning|:(\d+)(?::\d+)?: warning:?)\s*(.*)"
FLAGS_VAR = {"cuda": "NVCC_FLAGS", "hip": "HIPCC_FLAGS"}


def _compile(tc, backend: str, k: Kernel, tmp_path: Path) -> None:
    import devcache

    from felizjueves.performance import measured

    emit, arch, ext = BACKEND[backend]
    main = f"{k.name}.{ext}"
    target = (f"-arch=sm_{tc.arch}" if tc.name == "nvcc"
              else f"--offload-arch={tc.arch}")
    flags = [*shlex.split(measured.config_value(FLAGS_VAR[backend])), target]
    got = devcache.compile_unit(tc.path, flags, main, emit(k, arch), {},
                                tmp_path / f"{k.name}.o", mode="-c",
                                timeout=3600)
    diag = got.diagnostics
    assert got.returncode == 0, (
        f"{tc.name} failed in {got.workdir}:\n"
        + "\n".join(shlex.join(c) for c in got.commands) + f"\n{diag}")
    warned = re.findall(r"(?:^|[\s\"'/])" + re.escape(main) + _WARNING, diag,
                        re.MULTILINE)
    assert not warned, (f"{tc.name}: warning(s) in generated text (#92) -- "
                        f"fix the emitter, never a flag: {warned}")


def _mid(u):
    op, (p, q) = u
    return f"metric_{op}-{p}{q}"


def _eid(u):
    op, mode, c = u
    return f"{mode}_{op}-{''.join(map(str, c))}"


# Each unit is its class tuple beside its operator (and mode): the registry
# reads the class from the `cls` parameter (test/registry, `Classes`).
_M = pytest.mark.parametrize("op,cls", METRIC_UNITS,
                             ids=[_mid(u) for u in METRIC_UNITS])
_E = pytest.mark.parametrize("op,mode,cls", ERI3_UNITS,
                             ids=[_eid(u) for u in ERI3_UNITS])


@pytest.mark.cuda
@_M
def test_nvcc_compiles_the_f12_metric(op, cls, nvcc, tmp_path):
    _compile(nvcc, "cuda", _metric(op, cls), tmp_path)


@pytest.mark.hip
@_M
def test_hipcc_compiles_the_f12_metric(op, cls, hipcc, tmp_path):
    _compile(hipcc, "hip", _metric(op, cls), tmp_path)


@pytest.mark.cuda
@_E
def test_nvcc_compiles_the_f12_eri3(op, mode, cls, nvcc, tmp_path):
    _compile(nvcc, "cuda", _eri3(op, mode, cls), tmp_path)


@pytest.mark.hip
@_E
def test_hipcc_compiles_the_f12_eri3(op, mode, cls, hipcc, tmp_path):
    _compile(hipcc, "hip", _eri3(op, mode, cls), tmp_path)
