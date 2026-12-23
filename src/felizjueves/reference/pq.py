"""The McMurchie-Davidson Hermite integrals [r]^(m) and [p|q], run directly.

    [r + 1d]^(m) = PQ_d [r]^(m+1) + r_d [r - 1d]^(m+1)   ([JEngine, v2, eqs. 10-12])
    [p|q]        = (-1)^|q| [p + q]^(0)                  ([JEngine, v2, eqs. 7-9])

`one_centre` is a memoised recursion over (r, m) and nothing else: no MILD, no
DAG, no sieve, no schedule. Each node is reduced along its first nonzero
component, x before y before z -- a fixed rule, deliberately not the one the
plan layer chooses -- and the fundamentals come from `reference.boys`, which is
quadrature rather than the downward recurrence a kernel uses. The IR path
chooses directions by MILD, prunes with the sieve and runs a schedule; this
path does none of it, so the two agreeing means something.

THE THETA CONVENTION LIVES IN `fundamental`, AND NOWHERE ELSE IN THIS PACKAGE.
`theta` is the argument every function here takes; `theta_of` is how it is
formed from the pair exponents. Both are pinned there, with the citation.

THE F12 OPERATORS (#816, `operator_pq`). The Yukawa `exp(-g r)/r` and the
Slater `exp(-g r)` keep the recurrence and swap the fundamental's `F_m(T)`
for `G_m(T, U)`, `U = g^2 / (4 theta^2)`, or for `(g / (2 theta^2))
(G_(m-1) - G_m)`: the recurrence needs only `d/dT G_m = -G_(m+1)`, which
holds. Those come from `rys.yukawa_exact` at 17 digits -- the 40-digit route,
sharing nothing with the fp64 one a kernel runs (`rys.yukawa`) -- and the
Slater difference is formed THERE, in decimal, so the host carries no
cancellation the kernel does. Memoised per `(T, U)`.

float64 throughout. Read by tests and by the interpreter's pins; nothing that
emits kernel text may import this module.
"""

from __future__ import annotations

import math
import struct
from functools import cache

from felizjueves.reference.boys import boys
from felizjueves.rys.yukawa_exact import yukawa_exact

R = tuple[int, int, int]
Vec = tuple[float, float, float]

# THE CONVENTION, stated once. Pinned in docs/implementation/j_engine.md,
# "Two defects in the source" (issue #8), by our derivation against McMurchie &
# Davidson (doi:10.1016/0021-9991(78)90092-X, eqs. 3.30-3.32, 4.2-4.8);
# [JEngine, v2, eq. 13] never defines theta and prints the m-dependence wrong:
#
#     theta^2  = zeta eta / (zeta + eta),   zeta = alpha + beta,
#                                           eta  = gamma + delta
#     [0]^(m)  = (2 / sqrt(pi)) theta (-2 theta^2)^m F_m(theta^2 |PQ|^2)
#
# (-2 theta^2)^m, NOT the printed (-2 theta)^m: only the former makes
# d/dPQ_x [0]^(m) = PQ_x [0]^(m+1), which is what the recurrence assumes.
# The pair factors (pi/zeta)^(3/2) and (pi/eta)^(3/2) are NOT here; they belong
# to the bra and ket pair data with the E coefficients.
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


def theta_of(zeta: float, eta: float) -> float:
    """theta = sqrt(zeta eta / (zeta + eta)); the convention is pinned above."""
    return math.sqrt(zeta * eta / (zeta + eta))


def fundamental(m: int, pq: Vec, theta: float) -> float:
    """[0]^(m) = (2/sqrt(pi)) theta (-2 theta^2)^m F_m(theta^2 |PQ|^2)."""
    t2 = theta * theta
    T = t2 * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2])
    return _TWO_OVER_SQRT_PI * theta * (-2.0 * t2) ** m * boys(m, T)


# The highest `m` the F12 fundamental is formed to at once: every order a
# call asks below it is one decimal evaluation per (T, U).
_F12_TOP = 20


@cache
def _f12_moments(operator: str, T: float, U: float, g: float
                 ) -> tuple[float, ...]:
    """`X_m(T, U)`, m = 0.._F12_TOP: `G_m` (Yukawa) or `(g / (2 theta^2))
    (G_(m-1) - G_m)` (Slater; `g / (2 theta^2) = 2 U / g`), in decimal."""
    if U == 0.0:
        if operator == "yukawa":
            return tuple(boys(m, T) for m in range(_F12_TOP + 1))
        raise ValueError("the Slater host at g = 0 is the overlap product; "
                         "it is not formed here")
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        G = yukawa_exact(_F12_TOP, T, U, digits=20)
        if operator == "yukawa":
            return tuple(float(x) for x in G[1:])
        w = 2 * decimal.Decimal(U) / decimal.Decimal(g)
        return tuple(float(w * (G[m] - G[m + 1]))
                     for m in range(_F12_TOP + 1))


def operator_fundamental(m: int, pq: Vec, theta: float, *, operator: str,
                         g: float) -> float:
    """[0]^(m) of an F12 operator: `fundamental`'s weight times `X_m`."""
    if not 0 <= m <= _F12_TOP:
        raise ValueError(f"m = {m} above the F12 host's top {_F12_TOP}")
    t2 = theta * theta
    T = t2 * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2])
    U = 0.25 * g * g / t2
    x = _f12_moments(operator, T, U, g)[m]
    return _TWO_OVER_SQRT_PI * theta * (-2.0 * t2) ** m * x


def operator_pq(operator: str, g: float):
    """`pq(p, q, PQ, theta)` of the Yukawa or Slater operator at exponent
    `g` (module docstring): the evaluator the DF hosts take as `pq=`. The
    operator is named by its key spelling, `"yukawa"` or `"slater"`
    (`spec.Operator`'s values; this module does not import `spec`)."""
    if operator not in ("yukawa", "slater"):
        raise ValueError(f"operator_pq takes 'yukawa' or 'slater', not "
                         f"{operator!r}")
    g = float(g)
    if not g >= 0.0:
        raise ValueError(f"g = {g!r} must be >= 0")

    def fund(m: int, pqv: Vec, theta: float) -> float:
        return operator_fundamental(m, pqv, theta, operator=operator, g=g)

    def evaluate(p: R, q: R, pqv: Vec, theta: float) -> float:
        _check_r(p)
        _check_r(q)
        r = (p[0] + q[0], p[1] + q[1], p[2] + q[2])
        sign = -1.0 if sum(q) % 2 else 1.0
        pqv = (float(pqv[0]), float(pqv[1]), float(pqv[2]))
        return sign * _nodes(pqv, theta, fund, (operator, g))(r, 0)

    return evaluate


def _check_r(r: R) -> None:
    if len(r) != 3 or not (type(r[0]) is int and r[0] >= 0
                           and type(r[1]) is int and r[1] >= 0
                           and type(r[2]) is int and r[2] >= 0):
        raise ValueError(f"r = {r!r} is not a Cartesian index of three ints >= 0")


def one_centre(r: R, m: int, pq: Vec, theta: float) -> float:
    """[r](m) by the raising recurrence of [JEngine, v2, eqs. 10-12], directly.

    A memoised recursion over (r, m) and nothing else: no MILD, no DAG, no
    sieve, no schedule. That is the whole point -- the IR path chooses
    directions by MILD, prunes with the sieve and runs a schedule, and this
    path does none of it, so the two agreeing means something.
    """
    _check_r(r)
    if type(m) is not int or m < 0:
        raise ValueError(f"m = {m!r} is not an int >= 0")
    pq = (float(pq[0]), float(pq[1]), float(pq[2]))
    return _nodes(pq, theta)(tuple(r), m)


def _nodes(pq: Vec, theta: float, fund=None, tag=None):
    """The memoised `node(r, m)` of one `(PQ, theta)`, kept across calls.

    A caller walks every `(p, q)` of a block at one `(PQ, theta)`, and each
    walk shares its whole tree with the others; a memo made afresh per call
    recomputed it, Boys quadratures included, for every element (most of a
    fast-tier reference's time). The recursion and its arithmetic are the
    ones a fresh memo runs, so a value is the same float either way. Keyed
    by the four float64s' bytes, which tell -0.0 from 0.0 where `==` would
    not; a theta that is not a float gets a memo of its own, uncached.
    """
    fund = fundamental if fund is None else fund
    if type(theta) is not float:
        return _node_fn(pq, theta, fund)
    key = _KEY(pq[0], pq[1], pq[2], theta)
    if tag is not None:
        key = (key, tag)
    node = _MEMOS.get(key)
    if node is None:
        if len(_MEMOS) >= _MEMOS_MAX:
            del _MEMOS[next(iter(_MEMOS))]  # the oldest
        node = _MEMOS[key] = _node_fn(pq, theta, fund)
    return node


_KEY = struct.Struct("<4d").pack
_MEMOS: dict[object, object] = {}
_MEMOS_MAX = 64


def _node_fn(pq: Vec, theta: float, fund=fundamental):
    @cache
    def node(r: R, m: int) -> float:
        for d in range(3):
            if r[d]:
                # [r]^(m) = PQ_d [r - 1d]^(m+1) + (r_d - 1) [r - 2d]^(m+1)
                down = r[:d] + (r[d] - 1,) + r[d + 1 :]
                value = pq[d] * node(down, m + 1)
                if r[d] >= 2:
                    down2 = r[:d] + (r[d] - 2,) + r[d + 1 :]
                    value += (r[d] - 1) * node(down2, m + 1)
                return value
        return fund(m, pq, theta)

    return node


def pq(p: R, q: R, pq: Vec, theta: float) -> float:
    """[p|q] = (-1)^|q| [p+q](0), with component-wise vector addition."""
    _check_r(p)
    _check_r(q)
    r = (p[0] + q[0], p[1] + q[1], p[2] + q[2])
    sign = -1.0 if sum(q) % 2 else 1.0
    return sign * one_centre(r, 0, pq, theta)
