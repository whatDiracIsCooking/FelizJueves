"""The scatter kernel at first derivative (#811) emitted for both vendors: a
compile of each `xsxeri_` unit through (ff|ff) by nvcc (sm_86) and hipcc
(gfx1200).

No ladder flag: FreeBreakfast#3203's second PR emits its units from the
builder (`gradient.kernel_xsxeri.build_xsxeri_kernel`), so nothing here is
in the bare default nor in KERNEL_GEN_CMD. No golden: the values are held
in the interpreter (test/test_kernel_xsxeri.py).

THE COMPILE. Each unit compiled alone (`-c`) with the kernel tier's flags,
FAILING on any warning located in the generated unit (#92's filter):
every staged class `la <= lb`, `lc <= ld` through f (the first of the kind
in the compile sample, the rest `slow` by `tiers.sample_compiles`), in both
forms: the four-centre one and the row-pair one (`row_pair=True`,
FreeBreakfast#3206's Layout B). Needs a compiler, never a card.
"""

from __future__ import annotations

import pytest
from test_emit_grad import compile_kernel
from tiers import by_l

from felizjueves.gradient.kernel_xsxeri import L_MAX, build_xsxeri_kernel
from felizjueves.ir import Raw, walk

R = range(L_MAX + 1)
CLASSES = [(a, b, c, d) for a in R for b in R for c in R for d in R
           if a <= b and c <= d]


def _name(c) -> str:
    return "xsxeri_" + "".join(map(str, c))


def test_the_classes_are_every_staged_class_through_f() -> None:
    assert len(CLASSES) == 100 and L_MAX == 3


def test_no_raw_escape_hatch() -> None:
    for c in [(0, 0, 0, 0), (1, 2, 2, 3), (3, 3, 3, 3)]:
        for row_pair in (False, True):
            k = build_xsxeri_kernel(c, row_pair=row_pair)
            assert not any(isinstance(s, Raw) for s in walk(k.body)), k.name


def _units():
    return [by_l(c, sum(c), id=_name(c)) for c in CLASSES]


@pytest.mark.cuda
@pytest.mark.parametrize("cls", _units())
def test_nvcc_compiles_the_unit(cls, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", build_xsxeri_kernel(cls), tmp_path,
                   timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize("cls", _units())
def test_hipcc_compiles_the_unit(cls, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", build_xsxeri_kernel(cls), tmp_path,
                   timeout=300)


@pytest.mark.cuda
@pytest.mark.parametrize("cls", _units())
def test_nvcc_compiles_the_row_pair_unit(cls, nvcc, tmp_path) -> None:
    compile_kernel(nvcc, "cuda", build_xsxeri_kernel(cls, row_pair=True),
                   tmp_path, timeout=300)


@pytest.mark.hip
@pytest.mark.parametrize("cls", _units())
def test_hipcc_compiles_the_row_pair_unit(cls, hipcc, tmp_path) -> None:
    compile_kernel(hipcc, "hip", build_xsxeri_kernel(cls, row_pair=True),
                   tmp_path, timeout=300)
