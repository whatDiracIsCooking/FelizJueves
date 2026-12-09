"""The J gradient at g past #795 emitted for both vendors (#796): the
`--grad-j-b-l` ladder (option (b), `gjb_`) and the `--pq-split` ladder
(the split `[p|q]` of `kernel_gjab.PQ_SPLIT`), and a compile of each unit
by nvcc (sm_86) and hipcc (gfx1200).

No golden: the values are held in the interpreter
(test/test_kernel_ggather.py, test/test_kernel_pq_split.py), the stack and
compile time in data/measured/j_g.json (`devtools/measure.sh
j-g-compile`). Each unit compiled alone (`-c`) with the kernel tier's
flags, FAILING on any warning located in the generated unit (#92's
filter): the first of each kind in the compile sample, the rest `slow`
(`tiers.sample_compiles`). Needs a compiler, never a card.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_emit_grad import compile_kernel
from tiers import by_l

from felizjueves.emit import __main__ as emit_cli
from felizjueves.gradient.kernel_ggather import J_REFUSED, build_gather_kernel
from felizjueves.gradient.kernel_gjab import PQ_REFUSED, PQ_SPLIT

R = range(5)
CLASSES = [(a, b, c, d) for a in R for b in R for c in R for d in R
           if a <= b and c <= d]


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    for v in ("KERNEL_TIER_BACKEND", "KERNEL_TIER_ARCH", "KERNEL_TIER_OUT"):
        monkeypatch.delenv(v, raising=False)


def _run(out: Path, backend: str, *argv: str) -> int:
    return emit_cli.main(["--backend", backend, "--out", str(out), *argv])


def _names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


def test_the_b_ladder_is_every_class_through_g() -> None:
    assert J_REFUSED == ()
    assert emit_cli.grad_j_b_classes(4) == CLASSES
    for bad in (-1, 5, 1.0, True):
        with pytest.raises(ValueError, match=r"outside 0\.\.4"):
            emit_cli.grad_j_b_classes(bad)


def test_bare_b_writes_gjb_beside_the_pairs(tmp_path) -> None:
    assert _run(tmp_path, "cuda", "--pair-l", "0", "--grad-j-b-l") == 0
    want = {"gjb_" + "".join(map(str, c)) + ".cu" for c in CLASSES
            if max(c) <= 2}
    assert _names(tmp_path) == want | {"dq_0_0.cu", "jab_00.cu"}


def test_pq_split_writes_every_split_unit(tmp_path) -> None:
    assert set(PQ_SPLIT) <= set(PQ_REFUSED)
    assert _run(tmp_path, "hip", "--pair-l", "0", "--pq-split") == 0
    want = {f"{k.name}.hip" for k in emit_cli.pq_split_kernels()}
    assert len(want) == sum(nb * nc for nb, nc in PQ_SPLIT.values())
    assert _names(tmp_path) == want | {"dq_0_0.hip", "jab_00.hip"}


@pytest.mark.parametrize("argv", [
    ["--grad-j-b-l", "5"],
    ["--grad-j-b-l", "1", "--class", "0", "0", "0", "0"],
    ["--pq-split", "--fock-l", "0"],
    ["--pq-split", "--hgp-j-l", "0"],
], ids=lambda a: "_".join(a))
def test_a_flag_it_cannot_honour_is_a_2(argv, tmp_path) -> None:
    assert _run(tmp_path / "out", "cuda", *argv) == 2
    assert not (tmp_path / "out").exists()


def test_kernel_gen_cmd_asks_for_neither() -> None:
    from felizjueves.performance import measured
    line = measured.config_value("KERNEL_GEN_CMD")
    assert "--grad-j-b-l" not in line and "--pq-split" not in line


# --- the compile (a compiler, no card) ----------------------------------------


def _b_units():
    return [by_l(c, sum(c), id="gjb_" + "".join(map(str, c)))
            for c in CLASSES]


def _split_units():
    """(spec, chunk) of every split unit: `spec` the class with its batch
    count, the registry's key (`("mmd", "j", 0)`, L)."""
    from felizjueves.mmd.kernel import build_pq_split
    from felizjueves.spec import Operator, Spec, Target
    out = []
    for (lp, lq), (nb, nc) in sorted(PQ_SPLIT.items()):
        spec = Spec(Operator.COULOMB, 0, (lp, 0, lq, 0), Target.J, (), nb)
        for i, k in enumerate(build_pq_split(spec, nc)):
            marks = by_l(None, lp + lq).marks
            out.append(pytest.param(spec, f"{i}of{nc}", marks=marks,
                                    id=k.name))
    return out


def _split_kernel(spec, chunk: str):
    from felizjueves.mmd.kernel import build_pq_split
    i, nc = map(int, chunk.split("of"))
    return build_pq_split(spec, nc)[i]


@pytest.mark.cuda
@pytest.mark.parametrize("cls", _b_units())
def test_nvcc_compiles_the_b_unit(cls, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", build_gather_kernel(cls, density=True),
                   tmp_path, timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize("cls", _b_units())
def test_hipcc_compiles_the_b_unit(cls, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", build_gather_kernel(cls, density=True),
                   tmp_path, timeout=300)


@pytest.mark.cuda
@pytest.mark.parametrize(("spec", "chunk"), _split_units())
def test_nvcc_compiles_the_split_unit(spec, chunk, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", _split_kernel(spec, chunk), tmp_path,
                   timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize(("spec", "chunk"), _split_units())
def test_hipcc_compiles_the_split_unit(spec, chunk, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", _split_kernel(spec, chunk), tmp_path,
                   timeout=300)
