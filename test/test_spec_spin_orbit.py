"""The three spin-orbit targets (#817): declared, one per shape, and refused
on EVERY engine with a message naming the kernel issue that lifts it.

When a kernel issue lands it deletes its `(target, engine)` entry from
`spec.SPIN_ORBIT_ISSUES`; `test_every_refusal_names_its_kernel_issue`
follows the dict, so only the shape and coverage pins here move then.
"""

from __future__ import annotations

import pytest

from felizjueves import levers
from felizjueves.spec import (
    AM_LENGTH,
    OPERATOR_OF,
    SPIN_ORBIT_ISSUES,
    SPIN_ORBIT_TARGETS,
    Engine,
    Operator,
    Spec,
    Target,
)

SHAPES = {Target.SOJ: (1, 2), Target.SOK: (1, 2, 0, 1),
          Target.SOERI3: (1, 2, 3)}


def test_the_three_targets_one_per_shape() -> None:
    assert SPIN_ORBIT_TARGETS == {Target.SOJ, Target.SOK, Target.SOERI3}
    assert [Target.SOJ.value, Target.SOK.value, Target.SOERI3.value] == [
        "soj", "sok", "soeri3"]
    assert {t: AM_LENGTH[t] for t in SPIN_ORBIT_TARGETS} == {
        Target.SOJ: 2, Target.SOK: 4, Target.SOERI3: 3}
    assert all(OPERATOR_OF[t] is Operator.COULOMB for t in SPIN_ORBIT_TARGETS)
    assert {"soj", "sok", "soeri3"} <= set(levers.TARGET_SLOTS)


# The (target, engine) pairs whose kernel has landed and lifted its refusal.
BUILT = {
    (Target.SOERI3, Engine.MMD): 818,
    (Target.SOJ, Engine.MMD): 819,
    (Target.SOERI3, Engine.HGP): 821,
    (Target.SOERI3, Engine.RYS): 824,
    (Target.SOK, Engine.RYS): 826,
    (Target.SOK, Engine.MMD): 820,
    (Target.SOJ, Engine.HGP): 822,
    (Target.SOJ, Engine.RYS): 825,
    (Target.SOK, Engine.HGP): 823,
}


def test_every_target_and_engine_has_its_kernel_issue() -> None:
    # nine kernels, #818..#826: MMD, then HGP, then Rys, each eri3, j, k;
    # a landed one's entry is gone (BUILT)
    assert set(SPIN_ORBIT_ISSUES) == {(t, e) for t in SPIN_ORBIT_TARGETS
                                      for e in Engine} - set(BUILT)
    assert sorted([*(n for n, _ in SPIN_ORBIT_ISSUES.values()),
                   *BUILT.values()]) == list(range(818, 827))
    pre = {Engine.MMD: "", Engine.HGP: "h", Engine.RYS: "r"}
    for (t, e), (_, prefix) in SPIN_ORBIT_ISSUES.items():
        assert prefix == f"{pre[e]}{t.value}_"


@pytest.mark.parametrize("te", sorted(SPIN_ORBIT_ISSUES),
                         ids=lambda te: f"{te[0]}.{te[1]}")
def test_every_refusal_names_its_kernel_issue(te) -> None:
    t, e = te
    n, prefix = SPIN_ORBIT_ISSUES[te]
    with pytest.raises(ValueError) as err:
        Spec(Operator.COULOMB, 0, SHAPES[t], t, engine=e)
    msg = str(err.value)
    assert msg.startswith(f"engine {e} on target {t}: ")
    assert f"#{n}" in msg and prefix in msg and "declared, not built" in msg
    assert "gradient.host_so" in msg


@pytest.mark.parametrize("t", sorted(t for t in SPIN_ORBIT_TARGETS
                                     if (t, Engine.MMD) not in BUILT))
def test_the_native_engine_is_refused_too(t) -> None:
    # engine=None resolves to MMD, and MMD is refused like the others
    with pytest.raises(ValueError, match=r"declared, not built: .* #8[12]\d"):
        Spec(Operator.COULOMB, 0, SHAPES[t], t)


@pytest.mark.parametrize("te", sorted(BUILT),
                         ids=lambda te: f"{te[0]}.{te[1]}")
def test_a_built_kernel_is_keyed_at_order_0_only(te) -> None:
    t, e = te
    assert Spec(Operator.COULOMB, 0, SHAPES[t], t, engine=e).engine is e
    with pytest.raises(ValueError, match="first derivative"):
        Spec(Operator.COULOMB, 1, SHAPES[t], t, engine=e)


@pytest.mark.parametrize("t", sorted(SPIN_ORBIT_TARGETS))
def test_the_operator_is_still_checked_first(t) -> None:
    with pytest.raises(ValueError, match="built from operator coulomb"):
        Spec(Operator.OVERLAP, 0, SHAPES[t], t)
