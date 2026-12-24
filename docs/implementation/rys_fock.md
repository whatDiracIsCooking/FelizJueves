# Rys quadrature: the fused `F` (`Target.F`), the split `J` and `K` (`Target.J`, `Target.K`) the DF metric (`Target.METRIC`) and the three-center `(mn|P)` (`Target.ERI3`), and their nuclear gradients, on `Engine.RYS`

**Status: implemented and interpreted; emitted for both vendors; NOT
compiled by nvcc or hipcc and NOT run on either card.** The session that
built it had no card and neither device compiler: every unit passed clang
18's CUDA front end (device side, `-fsyntax-only -Wall -Wextra`, a runtime
stub) with no diagnostic, which is a proxy and nothing more. The kernel
tier is where a number on a card is made, and none has been. **Nothing is
measured or scored.** Energy order, one density, Cartesian, every shell
`l <= 2` (the fused `F` ladder, through `(dd|dd)`).

This is the derived note for engine #3, the Rys spike of #468
(`experimental/rys/`) brought into `src/` as a GPU kernel emitter. It is a
sibling of `hgp_fock.md` and leans on it: the fused scheme, the digestion's
derived weights, the pair stream and the six-block screen are that note's.
The second Rys kernel, **the split Coulomb `J`** (`rj_` units, `kernel_hj`'s
nest with the same Rys VRR), has its own section, "The split `J` on Rys",
with the same status: interpreted and emitted, not compiled by a vendor
compiler, not run on a card, nothing measured. So has the third, **the
split exchange `K`** (`rk_` units, `kernel_hk`'s nest with the same Rys
VRR), "The split `K` on Rys", with the same status. The fourth, **the DF
metric `(P|Q)`** (`rmetric_` units, `kernel_hgp`'s metric skeleton with the
same rule and VRR), "The DF metric on Rys", is further along: it is
**compiled by nvcc and hipcc** (warning-free, every class through (g|h)),
though not run on a card either. The fifth, **the three-center `(mn|P)`** (`reri3_` units,
`kernel_hgp`'s `(mn|P)` skeleton with the same rule and VRR and a
single-centre ket), "The three-center `(mn|P)` on Rys", is compiled by
nvcc and hipcc too, and not run on a card. **The two DF gradients**
(`rgmetric_`, `rgeri3_`: the HGP gradient twins' seams with the same rule
and VRR), "The DF gradients on Rys", are interpreted through `L = 8`,
compiled by nvcc and hipcc, and not run on a card. The metric and `(mn|P)`
also have **F12 twins** (#814: the Yukawa and Slater operators,
`rymetric_` / `rsmetric_` / `ryeri3_` / `rseri3_`), "The F12 twins":
interpreted and compiled, no card. **The J, K and fused F
gradients** (`grj_`, `grk_`, `grf_`: the HGP gradient kernels `ghj_`,
`ghk_`, `gf_` with the same rule and VRR), "The nuclear gradients on Rys",
are interpreted through `(dd|dd)`, compiled by nvcc and hipcc (nvcc short
of `grf_2222`, out of memory on the box that built them), and not run on a
card.

## What it is

`eri/fock/kernel_frys.py`'s `build_frys_kernel(cls)` builds `fr_{la}{lb}{lc}{ld}`:
`kernel_f`'s fused Fock kernel of `[Fock]` §3.2 (one block per bra shell
pair, one thread per contracted quartet, the `K_CD x K_AB` contraction
inside, the six-block screen that skips, the derived 8-fold weights, six
thread-private buffers, `F <- F + F^T` on the host) with **one thing
replaced: the vertical recurrence**. Where `f_` runs `[Fock]` eqs 25–26 off
one Boys evaluation per primitive quartet, `fr_` runs the `N = L // 2 + 1`
point Rys rule and, per node, the per-axis 2D recurrence. Their products
are the same contracted boundary `[e0|f0]^(0)` the HGP HRR (eq 28) reads,
so the HRR, tap, digestion, staging, screen, parameters and launch are
`kernel_f`'s own, through its seams (`eri/fock/levers/seams.py`, #368).
The hooks moved are `ket_prim`, `quartet_scalars`, `vrr` and `accumulate`;
every other hook is the default.

So an `fr_` unit is a **drop-in** for the `f_` unit of the same class: the
same signature, grid and output, the same `launch_f` plan, `pack`ed
records, `density_blocks` and `close`. `test_kernel_frys.py` holds the two
kernels' IR equal outside the `K_CD` loop.

| Piece | Where |
|---|---|
| the key | `Spec(..., Target.F, engine=Engine.RYS)`, `coulomb/d0/(la,lb\|lc,ld)/b1/f.rys/literal`; RYS on any target but `F`, `J`, `K`, `S`, `T` and `V` is refused (`spec._NO_RYS`); the `f.rys` lever slot admits nothing |
| the rule | `rys/roots.py`: `roots_weights(n, T)` (host fp64) and `device_text()` (`fj_rys<N>`), one algorithm, one set of constants |
| its ground truth | `rys/exact.py`: moments in `decimal`, Gautschi's Chebyshev algorithm, Newton (#468's exact route) |
| the 2D VRR | `rys/recurrence.py`: `root_loop`, the per-root tables and the boundary `+=` |
| the IR statement | `ir.Rys(nodes, weights, n, t)`, fp64 only, two LOCAL F64 arrays of extent `n`; injected into the interpreter as `rys=`; spelled `fj_rys<n>(T, x, w);` by `emit/cuda.py` and `emit/hip.py`, which carry the routine; `emit/gpu.py` refuses it |
| the kernel | `eri/fock/kernel_frys.py` |
| the generator | `python -m felizjueves.emit --fock-l LMAX --rys` (or `--fock-class ... --rys`); never in the bare default nor in `KERNEL_GEN_CMD` |

## Sources

Citations are by `docs/references.md` key. **`[DRK]` (entry 49) and `[LRL]`
(entry 50) are closed access and were not read for this note**, so no
equation number is cited against either. Each equation below names the
openly readable source it was checked against, or says it is derived here
in the lines that follow it. The checked sources are four:

- `[FV]` (entry 9), Fermann and Valeev's openly readable review, arXiv
  v1's numbering. It is the one **printed** source here: eq. 6.4 defines
  `F_m`, eq. 6.5 is the `(ss|ss)` prefactor, eqs. 7.3 and 7.9–7.12 are
  the Rys measure, the rule and the `I_x I_y I_z` product, and eqs. 7.14
  and 7.23 are the Obara–Saika VRR that the per-root 2D recurrence is read
  off ("The recurrence"). It prints no Rys 2D recurrence of its own; for
  those it cites `[DRK]`.
- `[GPU4PySCF]` (entry 26), arXiv v1's numbering: eq. 1, the ERI as
  `SUM_n w_n I_x(t_n) I_y(t_n) I_z(t_n)`, and eq. 3, `N = floor((a+b+c+d)/2)
  + 1`. It cites `[DRK]` and Rys–Dupuis–King 1983 (entry 42) for the
  recurrences, and prints none of them.
- `[Libcint]` (entry 51), its **source** at commit `4909749`: `src/g2e.c`'s
  `CINTg0_2e` forms the coefficients, and `CINTg0_2e_2d` runs the
  recurrences; `src/rys_roots.c`'s `CINTrys_roots` holds the large-`T`
  rule. This is the oracle that the spike (#468) and the interpreted
  checks below are held to, through PySCF. Code has no equation numbers,
  so the functions are named instead. The libcint paper (arXiv:1412.0649)
  prints none of the recurrences and cites `[DRK]` for them.
- `[JEngine, v2, eqs. 13, 18]` for the Boys function, as `j_engine.md`
  cites it.

So every coefficient and both recurrences have two checks: a printed
equation (`[FV]` eq. 7.23 and its mirror, through a substitution derived
in "The recurrence") and a second, independent implementation
(`[Libcint]`'s source). `[DRK]` remains the origin of the recurrences, and
`[LRL]` is their re-derivation with a reduced operation count. Both were
looked for in an open copy on 2026-10-31 and none was found (Semantic
Scholar lists both as closed). Their own equation numbers, and their own
names for the coefficients (`C00`, `C00'` is the customary spelling, not
quoted from either paper here), are the one part still open.

## The rule

The Boys function is `F_m(T) = ∫₀¹ t^{2m} exp(-T t²) dt` (`[JEngine, v2,
eqs. 13, 18]`; `[FV, eq. 6.4]` prints the same, in `u`). `[FV, eq. 7.3]`
writes every ERI as `∫₀¹ P_L(t) exp(-T t²) dt` with `P_L` even of degree
`2L`, and `[FV, eqs. 7.9–7.10]` make `exp(-T t²) dt` on `[0, 1]` the Rys
measure and `n > L/2` points enough. The change of variable `x = t²`
(derived here: `dt = dx / (2 sqrt(x))`) gives `F_m(T) = ∫₀¹ x^m (1/2)
x^(-1/2) exp(-T x) dx`, so the measure is `(1/2) x^(-1/2) exp(-T x) dx` on
`[0, 1]` and the `N`-point rule has `SUM w x^m = F_m(T)` for `m <= 2N -
1`. The node `x` is `t²`, the square of the Rys root `t`. libcint carries
`u = t²/(1 - t²)` instead (`CINTg0_2e`'s comment `u(irys) = t2/(1-t2)`),
so `x = u/(1 + u)`; that is the square of `[FV, eq. 7.12]`'s `u ~ t/(1 -
t²)^(1/2)`. `N = L // 2 + 1` is `[GPU4PySCF, eq. 3]`, the least integer
above `L/2` of `[FV, eq. 7.10]`, and `N_MAX = 5` reaches `(dd|dd)` (L = 8).

- `T >= T_SWITCH = 80`: generalised Gauss–Laguerre with `alpha = -1/2`
  on constants, `x = s / T`, `w = v / (2 sqrt(T))`. No printed source was
  found for it, so it is derived here: extend the upper limit from `1` to
  `infinity` and substitute `s = T x`, which gives `F_m(T) ~ T^(-m - 1/2)
  ∫₀^∞ s^m (1/2) s^(-1/2) e^(-s) ds`. That is the `alpha = -1/2` Laguerre
  weight, with the rule's `x = s/T` and its weights scaled by `1/(2
  sqrt(T))`. It is checked against `[Libcint]`'s source: `CINTrys_roots`'s
  large-`x` branch sets `u = rt/(T - rt)` (so `x = rt/T`) and `w = ww
  sqrt(pi/(4T))` from `roots_for_x0.dat`'s `POLY_LARGEX_RT` /
  `POLY_LARGEX_WW`. Those tables are this rule with the weights normalised
  to sum 1 (`v = sqrt(pi) ww`): against `rys.roots.laguerre(n)`, `N` 1..5,
  the nodes agree bit for bit and the weights to 2.0e-16 relative, and the
  whole branch against `roots_weights` at `T` = 80, 100, 1e3, 1e6 to
  2.6e-16 (2026-10-31, by hand, not a test). libcint switches earlier, at
  `T >= 35 + 5N` (60 at `N = 5`). The dropped tail is
  `O(e^-T T^(2N - 3/2))`: at `N = 5` it is 5.6e-11 in the weights at
  `T = 50` (#468's switch, which held for `N <= 3` only) and below rounding
  at 80.
- `T < 80`: the measure in `t = sqrt(x)` on the positive half of an
  88-point Gauss–Legendre rule (constants computed once in `decimal`); the
  Stieltjes procedure for the monic three-term coefficients, re-running
  each `p_k(y_j)` from the coefficients so far so that `mu[44]` is the one
  array; the nodes by Sturm bisection on `[0, 1]` (64 halvings of the LDL^T
  pivot count); the weights as Christoffel numbers. No eigensolver, no
  library, every loop a fixed count. 72 points miss by 1e-12 at `N = 5`
  just under the switch and 80 is the edge, so 88 keeps margin. A Newton
  polish after the bisection was tried and bought nothing.

| Check (`test/test_rys_roots.py`) | Worst | Gate |
|---|---|---|
| nodes and weights against the 40-digit route, `N` 1..5, 30 values of `T` from 0 through `1e-300` to `1e6`, across the switch | 3.4e-15 relative | 1e-14 |
| moments `SUM w x^m` against `F_m(T)` in `decimal` | — | 1e-14 relative |
| `device_text()` compiled as host C++ (g++, `-ffp-contract=off`) on the same grid, against `roots_weights` | **bitwise** | `==` |

The last row is the routine's arithmetic on a CPU, not a card's: the
host's `exp` and `sqrt` are the CPU's. On a card those two are the vendor's,
so `fj_rys` is expected to differ from the host rule by rounding, which is
the kernel tier's to measure.

## The recurrence

The 2D VRR is #468's settled form. The spike flipped every sign in it
alone, and each flip was caught:

    B00 = x inv2pq,  B10 = inv2p (1 - x q/(p+q)),  B01 = inv2q (1 - x p/(p+q))
    c00_d = PA_d + x WP_d,   d00_d = QC_d + x WQ_d
    I(i+1, 0) = c00 I(i, 0) + i B10 I(i-1, 0)
    I(i, k+1) = d00 I(i, k) + k B01 I(i, k-1) + i B00 I(i-1, k)

The forms originate in `[DRK]`, unread here (see "Sources"). They are
checked twice: read off a printed equation, `[FV]`'s, and against a second
implementation, `[Libcint]`'s source.

**From `[FV, eq. 7.23]`.** That is Head-Gordon and Pople's VRR, the
Obara–Saika relation `[FV, eq. 7.14]` with `b = d = 0`:

    [a+1_i,0|c0]^(m) = PA_i [a0|c0]^(m) + WP_i [a0|c0]^(m+1)
                     + (a_i/2ζ) ([a-1_i,0|c0]^(m) - η/(ζ+η) [a-1_i,0|c0]^(m+1))
                     + c_i/(2(ζ+η)) [a0|c-1_i,0]^(m+1)

with `[FV]`'s `ζ`, `η` our `p`, `q` (`[FV, eqs. 7.17–7.18]`), `a_i`, `c_i`
our `i`, `k`, and `PA_i`, `WP_i` ours. The step to one Rys node is derived
here. Write every auxiliary as `[a0|c0]^(m) = S ∫ x^m I_{a,c}(x) dμ(x)`,
with `dμ` the measure of "The rule", `I` the product of the three axes'
polynomials in `x`, and `I_{0,0} = 1`, which is `[00|00]^(m) = S F_m(T)`
(`[FV, eq. 7.22]`). Raising `m` by one is then multiplying the integrand by
`x`, so eq. 7.23 holds under the integral when, at every `x`, each axis
obeys it with `^(m+1)` read as `x ·`. On the axis `d`, that is

    I(i+1, k) = (PA_d + x WP_d) I(i, k) + (i/(2p)) (1 - x q/(p+q)) I(i-1, k)
              + k (x/(2(p+q))) I(i, k-1)

which is `c00`, `B10` and `B00` above, and with `k = 0` the bra step. The
ket step is the same relation built on `C`, the case of `[FV, eq. 7.14]`'s
footnote ("the other three being the relations increasing angular momentum
on centers B, C, and D"): `QC_d + x WQ_d`, `(k/(2q)) (1 - x p/(p+q))` and
`i x/(2(p+q))`, which is `d00`, `B01` and `B00`. Only `m = 0` is ever
taken, and `I` has degree at most `L` in `x` (`[FV, eq. 7.3]`'s `P_L` is of
degree `2L` in `t`), which the `N`-point rule integrates exactly because
`2N - 1 >= L`. So the quadrature replaces the integral at no loss.
`[FV]` does not define `W`; `WP = W - P = -(q/(p+q)) PQ` is `[Fock]`
eq 25's `W`, derived in `hgp_fock.md`.

**Against `[Libcint]`'s source**, with `p`, `q` the exponent sums
(libcint's `aij`, `akl`) and `PQ = P - Q` (its `xij_kl`):

| Here (`rys/recurrence.py`) | libcint (`g2e.c`) | libcint's form, `u = x/(1 - x)`, `u2 = rho u` | Reduces to ours |
|---|---|---|---|
| `B00` | `b00` | `tmp5 = u2 tmp4`, `tmp4 = 1/(2 (u2 (p+q) + p q))` | `x/(2(p+q))` |
| `B10` | `b10` | `tmp5 + tmp4 akl` | `(1 - x q/(p+q))/(2p)` |
| `B01` | `b01` | `tmp5 + tmp4 aij` | `(1 - x p/(p+q))/(2q)` |
| `c00_d` | `c00x/y/z` | `rijrx - 2 tmp5 akl xij_kl` | `PA_d - x (q/(p+q)) PQ_d` |
| `d00_d` | `c0px/y/z` | `rklrx + 2 tmp5 aij xij_kl` | `QC_d + x (p/(p+q)) PQ_d` |
| bra step `I(i+1, 0)` | `gx(irys,0,n+1)` | `c00 gx(0,n) + n b10 gx(0,n-1)` | the same |
| ket step `I(i, k+1)`, `i <= 1` | `gx(irys,m+1,n)`, `n <= 1` | `c0p gx(m,n) + m b01 gx(m-1,n) + n b00 gx(m,n-1)` | the same |
| ket step `I(i, k+1)`, `i >= 2` | (not formed this way) | libcint steps the bra instead: `gx(m,n+1) = c00 gx(m,n) + n b10 gx(m,n-1) + m b00 gx(m-1,n)` | the mirror relation |

libcint's `gx(irys, m, n)` is ket index `m` and bra index `n`. The reduction
is algebra (`u2 (p+q) + pq = pq/(1 - x)`, so `tmp4 = (1 - x)/(2pq)` and
`tmp5 = x/(2(p+q))`). It was also evaluated at 20,000 random `(p, q, x, PA,
QC, PQ)`, and the two agree to 8.1e-16 relative. For `i >= 2`, libcint uses
the bra-side mirror of our ket step, the same three-term relation with the
roles exchanged. So our ket step there is held to libcint by the
interpreted checks below, not by this table.

There are three differences in arrangement and none in value. First,
libcint's ket name `c0p` is our `d00`; `rys/recurrence.py`'s docstring
spells it `D00`. Second, libcint builds on the higher-`l` centre of each
pair (`g2e.c`: `ibase = li_ceil > lj_ceil`, likewise `kbase`), whereas
here the build is always on `A` and `C`. That choice is the open item
under "What is not done" (#468's `P` near `B` rounding). Third, the order
of the table fill differs, as the last row shows.

**One misprint is recorded, in `[FV]`**: eq. 7.23 prints the `a_i` term's
denominator as `2ξ`, where eq. 7.14, the relation it specialises, has `2ζ`,
and `ξ` is defined nowhere in the text. It is read as `ζ`, which is what
`B10`'s `1/(2p)` and libcint's `b10` both say. Eqs. 7.14 and 7.23 carry no
other discrepancy against the forms above. `[DRK]`'s and `[LRL]`'s printed
forms were not read, so no misprint of theirs is recorded. The one sign
these recurrences share with `[Fock]` is the `W - P` / `W - Q`
displacement: `hgp_fock.md` derives it and records `[Fock]` eq 26's printed
`W - Q` as wrong. Here it is held by `[FV, eq. 7.14]`'s `WP_i`, by the
libcint rows above and by #468's flip test.

`WP`, `WQ` are `kernel_f`'s derived signs (`W - P = -(q/(p+q)) PQ`). #468's
two transfer steps are **not** run per node: the HGP boundary `(e0|f0)`,
`la <= |e| <= la + lb`, `lc <= |f| <= lc + ld`, is exactly `I_x I_y I_z` of
the VRR, and the transfers run once per contracted quartet as eq 28. The
weight `S w_n` (`S = U_P U_Q (2/sqrt(pi)) theta`, the HGP fundamental's
scale) seeds the z axis, so each boundary value is two multiplies per root,
added straight into `kernel_f`'s accumulators: the root sum and the
contraction are one sum.

**The prefactor, reconciled.** `S = U_P U_Q (2/sqrt(pi)) theta` is the HGP
seed's scale, with `[00|00]^(m) = S F_m(T)`, `U_P = (pi/p)^(3/2) K_ab` and
`theta = sqrt(rho)`. `hgp/recurrence.py` derives it, and it equals `[Fock]`
§3.1's `R0_m` prefactor `2 pi^(5/2) K_ab K_cd / (p q sqrt(p+q))`, which is
the printed `(ss|ss)` of `[FV, eq. 6.5]`, `2 pi^(5/2) K1 K2 / (γp γq (γp +
γq)^(1/2)) F_0(T)`, with `[FV]`'s `γp`, `γq`, `K1`, `K2` our `p`, `q`,
`K_ab`, `K_cd`. (Algebra: `(pi/p)^(3/2) (pi/q)^(3/2) (2/sqrt(pi)) sqrt(pq/(p
+ q)) = 2 pi^(5/2) / (pq sqrt(p+q))`.) Because
`SUM_n w_n = F_0(T)` (the rule at `m = 0`, above), the `(ss|ss)` case is
`S SUM w_n = S F_0(T)`, which is HGP's own fundamental, so the two engines
share one scale by construction. libcint uses the same scale. `CINTg0_2e`
multiplies each weight by `fac1 = sqrt(a0 / a1^3) fac[0]`, with `a1 = pq`,
`a0 = rho`, and `fac[0] = common_factor K_ab K_cd` (`cint2e.c`'s `expijkl`
times contraction coefficients), where `common_factor = 2 pi^3 / sqrt(pi)`
times libcint's s/p normalisation. That makes `fac1 = (pi/p)^(3/2) (pi/q)^(3/2)
(2/sqrt(pi)) sqrt(rho) K_ab K_cd = S`, up to the contraction coefficients
and the normalisation, which this note's records carry separately. The
same 20,000-point evaluation agrees to rounding. libcint folds the weight
into the z seed too: its `CINTg0_2e_2d` seeds `gx = gy = 1` and leaves
`gz` holding the scaled weight. `[GPU4PySCF, eq. 1]` writes the same
product, `SUM_n w_n I_x I_y I_z`, with no prefactor shown.

## How it is checked (interpreted)

`test/test_kernel_frys.py`, the rule injected as `rys=roots_weights`:

| Check | Worst | Gate |
|---|---|---|
| the ERI tap, all 21 classes, one contracted quartet of 2-primitive shells on four centres, against `eri/eri.py` (MMD) | 6.3e-15 of the MMD absolute scale | `1e-13` (`test_kernel_f.TOL`) |
| the same against the HGP host path (#279's pinned VRR/HRR kernels) | 7.6e-15 | `1e-13` |
| the same with the ket 20 bohr away, every `T` past the switch (recorded) | — | `1e-13` |
| one orbit's closed deposit against `eri.fock.fock`'s ordered sweep, all 21 classes; a diagonal `(pp\|pp)` launch with every degeneracy | — | `1e-13` of `scale_G` |
| whole `G` of H₂/STO-3G and H₂O/STO-3G (`slow`) from `launch_f`'s plan, against the sweep | 3.1e-16, 5.7e-16 of scale | `1e-13` |
| the same against libcint's `vj - vk/2` | 2.2e-15, 1.5e-15 of scale | `1e-12` |
| the IR outside the `K_CD` loop `==` `kernel_f`'s, all 21 classes | `==` | — |

Emission: 21 goldens per backend (`test/golden/{cuda,hip}/fr_*`), the two
over 512 KiB, `(pd|dd)` and `(dd|dd)`, pinned in
`test/golden/frys_digests.json`. `fr_2222` is 1.61 MB of text against
`f_2222`'s 1.99 MB. The nvcc / hipcc compile cases
(`test_emit_frys.py`, `cuda` / `hip`) reuse `test_emit_fock.py`'s, and have
**not run**.

## What is not done

- **Nothing on a card, and no vendor compile.** The next step is the
  kernel tier: `test_emit_frys.py`'s compile cases on both compilers, then a
  device test on `test/fock_driver.py`'s harness (the signature is
  `f_`'s, so the driver should take the `fr_` unit unchanged), which would
  also be the first measurement of `fj_rys` against the host rule on a
  card.
- **No `gpu` backend spelling**: `emit/gpu.py` refuses an `ir.Rys`; the
  routine would need a header of its own, as `eval_boys.h` is.
- **Nothing measured or scored**, so nothing says Rys is faster or slower
  than HGP here. The Rys rule costs 44 `exp`s, a Stieltjes sweep and
  `64 N^2` Sturm steps per primitive quartet, against HGP's one Boys
  evaluation; it is written for correctness first.
- **Above `(dd|dd)`**: `rys.roots` stops at `N = 5`; `N` up to 9 for
  `(gg|gg)` needs `T_SWITCH` and `M_LEGENDRE` re-measured.
- **No lever** (`f.rys` admits none), no gradient. The split `J` and `K`
  on Rys are built since (below).
- The bra-transfer rounding #468 measured (`P` near `B`) is now eq 28's,
  shared with `f_`; choosing the VRR centre by `l` is still open (libcint
  does choose it: "The recurrence").
- **`[DRK]` and `[LRL]` unread** (closed access, no open copy found on
  2026-10-31): their own equation numbers and names for the coefficients
  and the two recurrences, and any misprint in them, are not recorded
  ("Sources"). Every equation used is cited instead to a printed source
  that was read (`[FV]`, `[GPU4PySCF]`, `[JEngine]`, `[Fock]`), or to
  libcint's source, or derived in place, and the large-`T` rule's libcint
  check (2026-10-31) was by hand and is not a test.

## The split `J` on Rys: `Target.J` on `Engine.RYS`

**Status: implemented and interpreted; emitted for both vendors; NOT
compiled by nvcc or hipcc and NOT run on either card.** As for `fr_`: the
session that built it had no card and neither device compiler, and every
unit through `(dd|dd)` passed clang 18's CUDA front end (device side,
`-fsyntax-only -Wall -Wextra`, a runtime stub) with no diagnostic, a proxy.
**Nothing is measured or scored.**

`eri/hjk/kernel_rj.py`'s `build_rj_kernel(spec)` is the HGP split `J` of
milestone 14 (`kernel_hj`, `hgp_fock.md`, "The split cell": every ordered
shell quartet once, `J[a][b] += D[c][d] (ab|cd)` by atomic add, one block
per bra shell pair, one thread per contracted quartet, the `K_AB x K_CD`
contraction inside, a one-block screen that skips) with the primitive
nest's engine part replaced by this note's rule and 2D VRR. It is to
`kernel_hj` what `kernel_frys` is to `kernel_f`, through a seam
`kernel_hj` now exposes:

| Piece | Where |
|---|---|
| the seam | `kernel_hj.Nest(need, body, note)` and `split_j_kernel(spec, nest_of, ...)`: the `K_CD` loop's body after the ket record's reads, the record scalars it reads (`PA_*`, `QC_*`) and the opening `Note`; `build_hj_kernel` is `split_j_kernel(spec, hgp_nest, ...)`, every `hj_` golden byte-identical |
| the key | `Spec(..., Target.J, engine=Engine.RYS)`, `coulomb/d0/(la,lb\|lc,ld)/b1/j.rys/{literal,ordered}`; `spec._NO_RYS` refuses every target but `F`, `J`, `K`, `S`, `T` and `V` (`F` and `J` alone when this landed) |
| the class modes | HGP J's own: canonical (`rj_{rep}`, one unit per 8-fold orbit, a runtime `perm`) and the `ordered` lever (`rj_o_{class}`), which is legal on the new slot `j.rys` and nowhere else new; the structure (built class, orientations, parameters) is read off the HGP twin (`kernel_rj.hgp_twin`) |
| the nest | bra outer, ket inner, as `kernel_hj`; per ket primitive pair `rys.recurrence.quartet_rule` (the quartet scalars, `T`, `S`, the rule; shared with `kernel_frys`, whose text is unchanged) and `root_loop` into the accumulators |
| the walk | `walk_hjk(..., build=)`: `launch_hjk`'s plan with each launch's kernel built by the caller from its HGP key, so one plan and one walker serve both engines |
| the generator | `python -m felizjueves.emit --hgp-j-l LMAX --rys` (LMAX 0..2) or `--hgp-class L0 L1 L2 L3 --rys` (`L <= 8`), `--ordered` for the ordered mode (the class path writes the `rk_` unit too since the split `K` on Rys, below); never in the bare default nor in `KERNEL_GEN_CMD` |
| the store | a `j.rys` row is refused, as `j.hgp`'s (`measured_store.HGP_JK_REFUSED`: any non-native engine) |

So an `rj_` unit is a **drop-in** for the `hj_` unit of the same class and
mode: the same parameters (signature text equal, `test_emit_rj.py`), grid
and output. `test_kernel_rj.py` holds the two kernels' IR equal outside
the `K_CD` loop, in both modes, for every class through `(dd|dd)`.

### How it is checked (interpreted)

`test/test_kernel_rj.py`, the rule injected as `rys=roots_weights`, on
test_kernel_hj.py's bases (two shells per repeated `l`, so `a = b` pairs
are met, two primitives each, distinct centres), records and witnesses.
Every ordered class through `L = 4` (all 70, shells up to `l = 4`) is fast;
the 31 classes with `5 <= L <= 8` and every shell `l <= 2` are `slow`.
`TOL = 1e-12` is test_hgp_eri.py's per-ERI cross-engine bound, none new.

| Check | Worst | Gate |
|---|---|---|
| the ERI tap against `eri/eri.py` (MMD), element by element, every class through `(dd\|dd)`, both modes | 5.6e-16 of `s_hgp + s_mmd` (`(pp\|pp)`) | `TOL (s_hgp + s_mmd)` |
| the same against `eri/hgp_drive.py`, per block (see below) | — | `TOL max_block(s_hgp + s_mmd)` |
| the ket 20 bohr away, every `T` past the switch, `(ss\|pp)` and `(pp\|dd)` | — | the same two |
| `J` against `eri/j_coulomb/j.py`'s sweep restricted to the class (MMD), both modes, every class through `(dd\|dd)`; every element off the class's blocks exactly 0 | 4.7e-16 of `s_hgp + s_mmd` | `TOL (s_hgp + s_mmd)` |
| canonical against ordered, every class through `L = 4` | — | `TOL (s_c + s_o)` |
| whole `J` of H₂/STO-3G (and H₂O/STO-3G, `slow`), `launch_hjk`'s plan walked with the Rys kernels, both modes, against the MMD sweep / libcint's `vj` | 5.6e-16 / 2.6e-15 of `S` (H₂O) | `1e-12 S` / `1e-12 S` (test_hjk_build.py's) |

The ERI tap is held to HGP per block, not per element, for a reason found
here: where the four centres coincide (`(pp|pp)` on one shell)
`hgp_drive` forms `W - P` as a difference, so its structural zeros come out
as rounding (4.6e-34, about half its own absolute-value twin); MMD and Rys
leave them exactly 0. No element-wise bound on either twin covers that, so
the element-wise check is against MMD.

Emission (`test_emit_rj.py`): 63 goldens per backend (13 canonical, 50
ordered, every class `L <= 4` with each shell `l <= 2`, `test/golden/
{cuda,hip}/rj_*`, the largest 60 KB) and the 8 canonical units above `L = 4`
through `(dd|dd)` pinned by digest in `test/golden/rj_digests.json`
(`slow`); `rj_2222` is 974752 B of text. The nvcc / hipcc compile cases
(`cuda` / `hip`) reuse `test_emit_hjk.py`'s and have **not run**.

### What is not done

- **Nothing on a card, and no vendor compile.** Next: `test_emit_rj.py`'s
  compile cases on both compilers, then a device test on
  `test/hjk_driver.py`'s harness (the signature is `hj_`'s, so it should
  take the `rj_` unit unchanged).
- **The split `K` on Rys** is built since: "The split `K` on Rys", below.
  No `gpu` backend spelling (`ir.Rys` is refused there).
- **Nothing measured**: no word on Rys against HGP here.
- **Above `(dd|dd)`**: the rule stops at `N = 5`, so `L <= 8`; `--hgp-j-l`
  with `--rys` refuses LMAX above 2.

## The split `K` on Rys: `Target.K` on `Engine.RYS`

**Status: implemented and interpreted; emitted for both vendors; NOT
compiled by nvcc or hipcc and NOT run on either card.** As for `rj_`: the
session that built it had no card and neither device compiler. All 102 cuda
units through `(dd|dd)` (21 canonical, 81 ordered) passed clang 18's CUDA
front end (device side, `-fsyntax-only -Wall -Wextra`, a runtime stub) with
no diagnostic, a proxy; the hip units differ from them in the prologue
alone and were not put through a HIP front end. **Nothing is measured or
scored.**

`eri/hjk/kernel_rk.py`'s `build_rk_kernel(spec)` is the HGP split `K` of
milestone 14 (`kernel_hk`: every ordered shell quartet once, `K[a][b] +=
D[c][d] (ac|bd)` by atomic add, `am` K's Hermite pairing `(la, lc | lb,
ld)`) with the primitive nest's engine part replaced by this note's rule
and 2D VRR. It is to `kernel_hk` what `kernel_rj` is to `kernel_hj`:

| Piece | Where |
|---|---|
| the seam | `kernel_hk.split_k_kernel(spec, nest_of, ...)`, taking `kernel_hj`'s `Nest`; `build_hk_kernel` is `split_k_kernel(spec, kernel_hk.hgp_nest, ...)`, `hgp_nest` being `kernel_hj.hgp_nest` under K's opening note, so every `hk_` golden is byte-identical |
| the nest | `kernel_rj.rys_nest` under K's opening note, statement for statement: the recurrence of a built class `(x0 x1 \| x2 x3)` does not know whether the deposit is `J`'s or `K`'s (`test_kernel_rk.py` holds the `rk_o_` nest `==` the `rj_o_` nest of the same built class) |
| the key | `Spec(..., Target.K, engine=Engine.RYS)`, `coulomb/d0/(la,lc\|lb,ld)/b1/k.rys/{literal,ordered}`; `spec._NO_RYS` now refuses every target but `F`, `J`, `K`, `S`, `T`, `V` |
| the class modes | HGP K's own: canonical (`rk_{rep}`, a runtime `perm`) and the `ordered` lever (`rk_o_{class}`), legal on the new slot `k.rys`; the structure read off the HGP twin (`kernel_rk.hgp_twin`) |
| the walk | `walk_hjk(..., build=)` with `launch_hjk`'s `"k"` plan, unchanged |
| the generator | `--rys` now takes `--hgp-k-l LMAX` (0..2) too, and `--hgp-class ... --rys` writes both the `rj_` and the `rk_` unit; a request past `(dd\|dd)` is a 2; never in the bare default nor in `KERNEL_GEN_CMD` |
| the store | a `k.rys` row is refused (`measured_store.HGP_JK_REFUSED`, any non-native engine) |

So an `rk_` unit is a **drop-in** for the `hk_` unit of the same class and
mode: the same parameters (signature text equal, `test_emit_rk.py`), grid
and output; `test_kernel_rk.py` holds the IR equal outside the `K_CD` loop,
both modes, every class through `(dd|dd)`.

### How it is checked (interpreted)

`test/test_kernel_rk.py`, the rule injected as `rys=roots_weights`, on
test_kernel_hk.py's launches, records and witnesses (its `launch` takes the
drop-in as `kernel=` / `rys=`, as test_kernel_hj.py's does). Every ordered
K class through `L = 4` (all 70) is fast; the 31 with `5 <= L <= 8` and
every shell `l <= 2` are `slow`. `TOL = 1e-12` is test_hgp_eri.py's, as
for `rj_`.

| Check | Worst | Gate |
|---|---|---|
| the ERI tap against `eri/eri.py` (MMD), element by element, every class through `(dd\|dd)`, both modes | 5.6e-16 of `s_hgp + s_mmd` (`(pp\|pp)`) | `TOL (s_hgp + s_mmd)` |
| the same against `eri/hgp_drive.py`, per block (`rj_`'s reason) | — | `TOL max_block(s_hgp + s_mmd)` |
| the built ket 20 bohr away, every `T` past the switch, `(ss\|pp)` and `(pp\|dd)` | — | the same two |
| `K` against `eri/k_exchange/k.py`'s `k_quartet` over the class's ordered quadruples (MMD), both modes, every class through `(dd\|dd)`; every element off the class's blocks exactly 0 | 3.2e-16 of `s_hgp + s_mmd` | `TOL (s_hgp + s_mmd)` |
| canonical against ordered, every class through `L = 4` | — | `TOL (s_c + s_o)` |
| a wrong density block (`(2, 3)`, `(0, 1)`) and the AO-order trap, both modes | fail, as `hk_`'s | excess `> 1e3` |
| whole `K` of H₂/STO-3G (and H₂O/STO-3G, `slow`), `launch_hjk`'s `"k"` plan walked with the Rys kernels, both modes, against the MMD sweep / libcint's `vk` | 3.8e-16 / 1.7e-15 of `S` | `1e-12 S` / `1e-12 S` |

Emission (`test_emit_rk.py`): 63 goldens per backend (13 canonical, 50
ordered, `test/golden/{cuda,hip}/rk_*`, the largest 91 KB) and the 8
canonical units above `L = 4` pinned by digest in
`test/golden/rk_digests.json` (`slow`; `rk_2222` is 974,664 B). The nvcc /
hipcc compile cases reuse `test_emit_hjk.py`'s and have **not run**.

### What is not done

- **Nothing on a card, and no vendor compile**: `test_emit_rk.py`'s compile
  cases, then a device test on `test/hjk_driver.py`'s harness (the
  signature is `hk_`'s).
- **Nothing measured**, no `gpu` backend spelling, nothing above
  `(dd|dd)`.

## The DF metric on Rys: `Target.METRIC` on `Engine.RYS`

**Status: implemented and interpreted; emitted for both vendors and
COMPILED by nvcc (sm_86, CUDA 13.0) and hipcc (gfx1200, ROCm 7.2.4) with
no warning in generated text, every class through (g|h); NOT run on either
card.** The session that built it had both compilers and no card. **Nothing
is measured or scored.**

`eri/density_fit/kernel_rmetric.py`'s `build_rmetric_kernel((lP, lQ))`
builds `rmetric_{lP}{lQ}`: the DF Coulomb metric of `metric.md` and its HGP
twin of `hgp_df.md` with the vertical recurrence replaced by this note's
rule and 2D VRR. An aux Gaussian is a pair with an exponent-0 partner
(`hgp_df.md`, "A DF class is an HGP quartet"), so the class is `(lP 0 | lQ
0)`, `N = (lP + lQ) // 2 + 1` nodes per record pair, no HRR, and the root
sum over the record pairs is the contracted `(P|Q)` itself.

| Piece | Where |
|---|---|
| the seam | `kernel_hgp.metric_kernel(lP, lQ, bra, ket, name=, title=)`: the HGP metric's skeleton (thread per aux shell pair, accumulators, the two record loops, the plain mirrored scatter, `kernel_metric`'s parameters) taking the bra record's statements and the per-ket-record body; `build_hmetric_kernel` is that skeleton with the HGP VRR, every `hmetric_` golden byte-identical |
| the key | `Spec(..., Target.METRIC, engine=Engine.RYS)`, `coulomb/d0/(lP,lQ)/b1/metric.rys/literal`; `spec._RYS_TARGETS` admits `METRIC`, and `levers.ENGINE_SLOTS` gained `metric.rys`, refusing every lever |
| the nest | per bra record `p`, `Pb`, `Ub`; per ket record `q`, `Qk`, `Uq`, then `rys.recurrence.quartet_rule` (unchanged) and `root_loop(..., single_centre=True)`: both sides single-centre, so `C00 = x (W - P)` and `D00 = x (W - Q)`, the zero `P - A` / `Q - C` terms not spelled (the option defaults off; every other Rys golden byte-identical) |
| the reach | `N <= 5`, so `lP + lQ <= 9` (`RYS_METRIC_L_MAX`, (g|h)); (h\|h) is refused |
| the adapter | `metric_drive.metric_matrix_kernel(..., engine=Engine.RYS, rys=roots_weights)`: the Rys rule injected as the interpreter's `rys=` |
| the generator | `python -m felizjueves.emit --rys-metric-l [LMAX]`, LMAX the class's total L as `--metric-l`'s, 0..9 (bare: 4, nine units); it adds units beside the J ladders, never in the bare default nor in `KERNEL_GEN_CMD` |

So an `rmetric_` unit is a **drop-in** for the `metric_` / `hmetric_` unit of
the same class: the same parameters (signature text equal,
`test_emit_rmetric.py`), staging, launch and output.

### How it is checked

`test/test_kernel_rmetric.py`, interpreted, on `test_kernel_metric.SYNTHETIC`
plus one h shell (every class through (g|h); swapped, diagonal and
off-diagonal pairs), the MMD tests' `TIGHT` pair, and the tracked
`cc-pvtz-jkfit` set. `L <= 4` is fast; above it, and the whole set, `slow`.

| Check | Worst | Gate |
|---|---|---|
| every class through (g\|h) against the host (`eri.density_fit.metric`, MMD) | 3.69 eps of the tower-twin scale ((s\|p)) | 16 eps |
| the same against the MMD kernel, and through p the HGP twin | 4.26 eps ((s\|d)) | 32 eps |
| `TIGHT` (`T` = 2000, the rule's Laguerre end) | 0.90 eps | 16 eps |
| the jkfit set's s and p shells / the whole set (O to g, (g\|g)) against libcint's `int2c2e_cart` | 6.3e-15 / 2.6e-14 of `max \|M\|` | `1e-12 max \|M\|` |

Emission (`test_emit_rmetric.py`): nine goldens per backend (`L <= 4`,
`test/golden/{cuda,hip}/rmetric_*`), the 21 classes above emitted for both
vendors (`slow`), and the compile of all 30 through nvcc and hipcc with the
kernel tier's flags and #92's warning filter: 60 passed, 47 s on 8 workers.

### What is not done

- **Nothing on a card.** Next: a device test on `test/metric_driver.py`'s
  harness, which should take the `rmetric_` unit unchanged.
- **Nothing measured**: no word on Rys against MMD or HGP here, and no
  `metric.rys` row in `data/measured/`.
- Anything past (g|h): the rule stops at `N = 5`. (`(mn|P)` on Rys is
  the next section.)

## The three-center `(mn|P)` on Rys: `Target.ERI3` on `Engine.RYS`

**Status: implemented, interpreted, emitted for both vendors and compiled
by nvcc 13.0 (`sm_86`) and hipcc (ROCm 7.2.4, `gfx1200`) with #92's warning
filter; NOT run on either card.** The session that built it had both
device compilers and no card, so every `gpu` case skipped. **Nothing is
measured or scored.** Cartesian; `la + lb + lP <= 9` (`N <= 5`).

`eri/density_fit/kernel_reri3.py`'s `build_reri3_kernel((la, lb, lP))`
builds `reri3_{la}{lb}{lP}`, keyed `Spec(..., Target.ERI3,
engine=Engine.RYS)` (slot `eri3.rys`, no lever: `levers.DEFAULT_REFUSALS`).
It is the HGP twin `heri3_` (`hgp_df.md`) with one thing replaced, the
per-aux-record vertical recurrence. It goes through a seam that
`kernel_hgp` now exposes, `three_center_kernel(spec, ket, ...)`: the built
class `(max, min | lP 0)`, the bra record's scalars (`U_P = s_ab K_AB`),
the serial record loops, the contracted accumulators (`acc_name`), the bra
HRR and the plain mirrored scatter are all `kernel_hgp`'s, and the `ket`
callback spells one aux record's statements. Every `heri3_` golden is
byte-identical through the seam. So a `reri3_` unit is a drop-in for the
`eri3_` and `heri3_` units of its class: same signature, launch and output.
`eri3_drive` and `test/eri3_driver.py` serve all three (`engine=`).

**The aux side is single-centre.** An aux Gaussian is the pair `(P, 1)`
with an exponent-0 s partner on its own centre, so `q = alpha`, `Q = C =
A_k`, `U_Q = s_aux`, and `QC = 0`. `rys.recurrence.root_loop` and
`scalar_needs` take `ket_centred=True` for it: `D00 = x (W - Q)`, the zero
term not spelled and `QC_*` never formed (`kernel_hgp._without`'s rule, in
the 2D VRR). It is the ket half of the metric's `single_centre=True`
(above), which drops `PA` too; the `(mn|P)` bra is a real pair, so `PA`
stays. The default is unchanged, so every `fr_` / `rj_` / `rk_` / `rs_` /
`rt_` / `rv_` / `rmetric_` golden is byte-identical. Per (bra record, aux
record): `quartet_rule`'s scalars, `T = rho |PQ|^2`, `S = U_P U_Q
(2/sqrt(pi)) theta`, the `N = L // 2 + 1` point rule (`fj_rys<N>`), then
the root loop into the accumulators.

### How it is checked

- **Interpreted** (`test_kernel_reri3.py`, `rys=roots_weights` injected):
  - every class `la + lb + lP <= 4` against the MMD host within 16 eps of
    the tower-twin scale (worst 6.62 eps, (dd|s)), with the MMD tests'
    fast/slow split;
  - the s/p classes against the MMD and HGP kernels within 32 eps;
  - the tight sets past `T = 709`;
  - H2O/STO-3G x cc-pVTZ-jkfit against libcint's `int3c2e_cart`: aux s and
    p 2.05e-14 of max (fast), and the **whole** tensor, 15 classes through
    (pp|g) at `L = 6`, 3.31e-14 of max (`slow`). The MMD kernel's own
    tests stop at `L = 4` on that fixture.
  - Structure: one `Rys` and no `Boys`, no `QC_*`, the stored ERIs are the
    HRR's nodes, the parameters are `eri3_`'s and `heri3_`'s, and `L = 10`
    is refused.
- **Emitted** (`test_emit_reri3.py`): `python -m felizjueves.emit
  --rys-eri3-l [LMAX]` (bare 4; `0..RYS_ERI3_L_MAX = 9`, above is a 2),
  never in the bare default nor in `KERNEL_GEN_CMD`. 22 goldens per backend
  (`test/golden/{cuda,hip}/reri3_*`, 968 KB in all, no digests file).
- **Compiled:** each of the 22 units alone, by nvcc and by hipcc, with the
  kernel tier's flags and no warning located in generated text. The
  device test's three runner programs (the synthetic pair, the fixture at
  `L <= 4`, the whole fixture) also compile under both (`fj_rys<N>`,
  `N <= 3` here, carried in each unit).
- **On a card** (`test_reri3_device.py`, `gpu`): the synthetic pair at
  `L <= 4` against the host, and the fixture at `L <= 4` against the host
  and libcint. The whole fixture against libcint is `slow`. The bounds are
  the interpreter's, stated before any run. **Not run**: no card in the
  session.

### What is not done

- **The card runs**, on the RTX 3080 and the RX 9060 XT
  (`devtools/kernel-tier.sh --backend cuda|hip`, and `--full` for the
  whole fixture).
- **Nothing measured**, no `gpu` backend spelling, no screen, nothing above
  `L = 9`, Cartesian only.

## The DF gradients on Rys: `Target.METRIC` and `Target.ERI3` at d1 on `Engine.RYS`

**Status: implemented, interpreted through `L = 8`, emitted for both
vendors and compiled by nvcc 13.0 (`sm_86`) and hipcc (ROCm 7.2.4,
`gfx1200`) with #92's warning filter, on the bare ladders and at `L = 8`;
NOT run on either card.** The session that built them had both device
compilers and no card. **Nothing is measured or scored.** Cartesian;
`lP + lQ <= 8` and `la + lb + lP <= 8` (the raised class reaches `L + 1`,
and the rule stops at `N = 5`).

The analytic nuclear gradients of the two DF integrals,

    G[A, k] += SUM_PQ W_PQ d(P|Q)/dR_{A,k}          (rgmetric_{lP}{lQ})
    G[A, k] += SUM_mnP Gam_mnP d(mn|P)/dR_{A,k}     (rgeri3_{la}{lb}{lP})

keyed ``coulomb/d1/(lP,lQ)/b1/metric.rys/literal`` and
``coulomb/d1/(la,lb|lP)/b1/eri3.rys/literal`` (`spec.GRADIENT_OFF_NATIVE`
gains `(METRIC, RYS)` and `(ERI3, RYS)`). They are the HGP gradient twins
`hgmetric_` / `hgeri3_` (`hgp_df.md`, `gradient.md`) with ONE thing
replaced, how a record pair's raised and lowered boundary values are
formed, through a seam each HGP builder now exposes:
`kernel_hgmetric.metric_gradient_kernel(lP, lQ, values, ...)` and
`kernel_hgeri3.three_center_gradient_kernel(cls, values, ...)`. Every
`hgmetric_` / `hgeri3_` golden is byte-identical through the seams. So the
Cartesian rule on every centre (`2 alpha [a + 1_k] - a_k [a - 1_k]`, the
primitive `2 alpha` applied inside the record loops), the derivative HRRs
of `(mn|P)` on primitive-weighted contracted sums, the weights from `W` /
`Gam`, the parameters, the launch (one thread per aux shell pair / per
cell) and the `G` contract (`AtomicAdd`, zeroed by the caller; `SUM_A G =
0` a check, every centre differentiated) are the HGP twins', and an
`rgmetric_` / `rgeri3_` unit is a drop-in for the `gmetric_` / `hgmetric_`
(`geri3_` / `hgeri3_`) unit of its class. `test/df_grad_launch.py`'s
`run_metric` / `run_eri3` take `engine=Engine.RYS`.

**The values.** Per record pair: zeroed locals, one per target of the HGP
twin's VRR (its `vrr_name`), then `quartet_rule`'s scalars and the rule,
then `root_loop` over the rectangle `(E 0 | F 0)` that spans every target
(`E`, `F` the highest `|e|`, `|f|`), adding each target's product. The
metric's sides are both single-centre (`single_centre=True`), the `(mn|P)`
aux side alone (`ket_centred=True`), as for `rmetric_` / `reri3_`.
Three changes to `rys/recurrence.py`, every existing Rys golden
byte-identical:

- `quartet_rule(..., bra=, ket=)` names the records' locals (the HGP twins
  read `pe`, `A`/`P`, `up` and `aq`); `n_roots=` sizes the rule by the
  integrand, `N = (L + 1) // 2 + 1`, not by the rectangle, whose corner
  `E + F` can exceed `L + 1` (`uX`'s `|e|` and `uC`'s `|f|` are not
  reached together); `need=` takes what the built loop reads
  (`loop_reads`), so a scalar no product steps through (`inv2pq` for
  (ss|s)) is not declared.
- `root_loop` prunes the 2D entries and coefficients nothing kept reads (a
  backward pass from the boundary's sums): the rectangle has corners no
  target reaches, and an unread local is #92's warning. A boundary that
  fills its rectangle -- every d0 Rys kernel -- loses nothing.

### How it is checked

- **Interpreted** (`test_kernel_rgmetric.py`, `test_kernel_rgeri3.py`,
  `rys=roots_weights` injected), on the MMD tests' systems:
  - against `gradient.host_df` (held to central differences of the
    libcint-held `(P|Q)` / `(mn|P)`), every class to `L = 8`: within 16 eps
    of the split-centre scale at `L <= 4` (worst 5.41 eps (d|d), 9.74 eps
    (pd|p)), and within 128 / 64 eps above it (worst 62.9 eps at (f|g), 22.0
    at (gg|s)). The high-`L` loss is the 2D recurrence's round-off where
    `2 alpha [a + 1]` and `a [a - 1]` cancel, not the rule's: (f|g) with
    40-digit nodes injected is still 28 eps.
  - against the MMD and HGP kernels, every class `L <= 4`, within 32 eps.
  - against libcint, the aux-i DF gradient witness
    (`oracle.manifest.df_gradient`): the metric through (g|g), (f|h), (d|i),
    worst 1.68e-14 of max; the `(mn|P)` at the HGP twin's eight s/p/d
    classes and the top, (df|f), (pp|i), (sf|h), worst 6.01e-15 of max.
  - Structure: one `Rys` of `N(L + 1)` nodes and no `Boys`, the twins'
    parameters, 6 / 9 `AtomicAdd`s into `G`, a class past the rule refused.
- **Emitted** (`test_emit_rys_grad_df.py`): `--rys-grad-metric-l [LMAX]`
  (bare 4) and `--rys-grad-eri3-l [LMAX]` (bare 2), `0..8`, above is a 2,
  never in the bare default nor in `KERNEL_GEN_CMD`. 16 goldens per
  backend (`test/golden/{cuda,hip}/{rgmetric,rgeri3}_*`).
- **Compiled:** each of the 16 golden units and the four `L = 8` tops
  (`rgmetric_44`, `rgmetric_26`, `rgeri3_233`, `rgeri3_044`), alone, by
  nvcc and hipcc, with the kernel tier's flags and no warning located in
  generated text (`rgeri3_233` the slowest, ~80 s each).

### What is not done

- **The card runs**: no device test is written; `test/grad_df_driver.py`'s
  staging serves the MMD kernels, and an `engine=` on it is the next step.
- **Nothing measured**; no low-stack, shared or spherical form; one
  density; no Rys twin of the d2 kernels (`hgd2metric_` / `hgd2eri3_`).
## The F12 twins: the Yukawa and Slater `(P|Q)` and `(mn|P)` on Rys (#814)

**Status: implemented, interpreted against the host for both operators,
emitted for both vendors and compiled by nvcc 13.0 (`sm_86`) and hipcc
(ROCm 7.2.4, `gfx1200`) with #92's warning filter; NOT run on either
card.** Derivative order 0 only; Cartesian; the Rys reach (`L <= 9`).
**Nothing is measured or scored.** There is no libcint oracle for F12.

### The operators

#816 landed the operators on HGP (`hgp_df.md`): `Spec`'s `Operator.YUKAWA`
(`exp(-g r12) / r12`) and `Operator.SLATER` (`exp(-g r12)`) on
`Target.METRIC` and `Target.ERI3` at `d = 0`, the host and its decimal
`G_m`. This adds `Engine.RYS` to `spec.F12_ENGINES`, which with MMD's
twins (#815) is now every engine. Both are Gaussian transforms with a positive weight, so the
Coulomb derivation goes through with one more factor (Ten-no, references
61 to 63): with `T = rho |PQ|^2`, `U = g^2 / (4 rho)` and the Coulomb
prefactor `S`,

    Yukawa  [0]^(m) = S G_m(T, U)
    Slater  [0]^(m) = S (g / 2 rho) (G_(m-1) - G_m)
    G_m(T, U) = INT_0^1 t^(2m) exp(-T t^2 - U (1 - t^2) / t^2) dt

`U = 0` is the Boys function, `Slater = -d/dg Yukawa`, and `dG_m/dT =
-G_(m+1)`, so everything past the fundamental -- the Hermite recurrence on
the host, the Rys 2D VRR in the kernel -- is unchanged: the Rys rule for
weight `exp(-U (1 - t^2)/t^2)` (Yukawa) or `(1/x - 1)` times it (Slater),
`x = t^2`, carries the whole operator.

### The pieces

| Piece | Where |
|---|---|
| the ground truth | `rys/exact.py`: `g_exact(mmin, mmax, T, U)`, tanh-sinh in `decimal` on panels between the peak of `psi(x) = -T x - U / x` and where it falls by each of `_LEVELS` -- a second 40-digit route beside #816's `rys/yukawa_exact.py` (closed forms and recurrence), which it meets to 35 digits; `roots_weights_exact_f12(op, n, T, U)` (Chebyshev, Newton, on `g_exact`'s moments at `digits + 40`) |
| the host | #816's: `reference.pq.operator_pq(op, g)`, the MMD route with the fundamental swapped, injected into `eri.density_fit.metric` / `eri3` |
| the fp64 rule | `rys/roots.py`: `roots_weights_f12(op, n, T, U)`, `device_text_f12()` (`fj_rys_yukawa<N>`, `fj_rys_slater<N>`) |
| the IR statement | `ir.RysF12(nodes, weights, n, t, u, op)`, a sibling of `ir.Rys` (so every Coulomb IR is unchanged); injected into the interpreter as `rys_f12=`; spelled `fj_rys_{op}<n>(T, U, x, w);` by `emit/cuda.py` and `emit/hip.py`; `emit/gpu.py` refuses it |
| the kernels | `kernel_rmetric` (`rymetric_` / `rsmetric_`) and `kernel_reri3` (`ryeri3_` / `rseri3_`) on an F12 key: `rys.recurrence.quartet_rule(..., op=)` forms `U = 0.25 g g / rho` (and the Slater `0.5 g / rho` in `S`) and the `RysF12` rule; the HGP twins' parameters (the Coulomb ones plus `double g` after the counts) |
| the drivers | `metric_drive` / `eri3_drive`: #816's `operator=` and `g=`, plus `rys_f12=` for the Rys rule |
| the generator | `--rys-metric-l` / `--rys-eri3-l` write every class for all three operators, as #816's HGP ladders do (310 F12 units at the ladders' tops) |

The MMD twins landed separately (#815), so `metric_drive` / `eri3_drive`
build the F12 key on all three engines.

### The fp64 rule

The support of the weight is `[x_lo, x_hi]` where `psi >= psi_max - 80`,
taken in `t = tau softplus(v)`, `tau = 1/sqrt(T)` (1 when `T <= 1`), on 12
panels of 16-point Gauss-Legendre in `v` (192 points), the exponent formed
without cancellation (`-((sqrt(T) x - sqrt(U)) / t)^2` for an interior
peak, `(1 - x)(T - U / x)` for a peak at `x = 1`); Stieltjes on the
interval mapped to `[0, 1]`, Sturm bisection for the nodes, Christoffel
numbers, the weights scaled by `exp(U - psi_max)` last. Measured against
`roots_weights_exact_f12` (`test_rys_f12.py`, `T` in `[0, 1e6]` crossed with
`U` in `[1e-6, 300]`, every `N` in 1..5, both operators): nodes within
3.4e-15 relative, weights within `1.1e-14 kappa`, `kappa = 1 + U +
psi_max`, the integral's own fp64 condition number; `SUM w x^m` reproduces
the moments for `m <= 2N - 1` to the same. It degrades below `U = 1e-6`
(1e-12 at `U = 1e-10`). At `U = 0` Yukawa calls the Coulomb rule (bitwise)
and Slater is NaN (its domain is `g > 0`). The device text, compiled as host
C++ with `-ffp-contract=off`, is the Python rule bitwise.

### How it is checked

- **The ground truth and the host** (`test_rys_f12.py`,
  `test_kernel_rys_f12.py`): `g_exact` is `boys_exact` at `U = 0`, the
  `erfc` closed forms of `G_0` and `G_(-1)`, converged in its own step,
  `-dG/dU = G_(m-1) - G_m` at 50 digits, and #816's `yukawa_exact` to 35
  digits (`m` to 16, `U >= 1e-8`); for #816's host, Yukawa at `g = 0` is the Coulomb host and libcint's `int2c2e_cart` on the
  jkfit s/p set (1e-12); Slater is a central difference in `g` of Yukawa
  (7e-9, the difference's `h^2`); the s-shell metric is the `erfc` closed
  form.
- **The kernels, interpreted** (`test_kernel_rys_f12.py`): every metric
  class `lP + lQ <= 4` and every `(mn|P)` class `la + lb + lP <= 4`, both
  operators, `g = 1.1` and `2.2`, against the host within `16 x 4` eps of a
  tower-twin scale over the operator's fundamental (worst 19.50, Yukawa
  (s|f) at `g = 2.2`); Yukawa at `g = 0` is the Coulomb Rys kernel
  bitwise. The Coulomb Rys DF and fused-F IR and CUDA/HIP text, 74 kernels,
  are pinned by sha256, measured identical on `main` before this change
  (678f43d) and still so on #816's.
- **Emitted and compiled** (`test_emit_rys_f12.py`): 8 goldens per backend;
  all 310 units of both ladders at their tops compiled alone by nvcc and
  hipcc, no warning in generated text (the compile sample keeps one of
  each kind; the rest are `slow`).

### What is not done

- **The card runs**, and a device test with a runner.
- **`d > 0`**, the four-centre targets, STG-nG,
  timing.

## The nuclear gradients on Rys: `J`, `K` and `F` at `derivative_order = 1`

**Status: implemented and interpreted through `(dd|dd)`; emitted for both
vendors and compiled by nvcc 13.0 (`sm_86`) and hipcc (ROCm 7.2.4,
`gfx1200`) with #92's warning filter, every unit of the ladder through
`(dd|dd)` but one; NOT run on either card.** The session that built it
(2026-12-23) had both device compilers and no card. Of the 183 units per
backend (81 `grj_`, 81 `grk_`, 21 `grf_`), hipcc compiled all 183 and nvcc
182, warning-free: nvcc on `grf_2222` (`(dd|dd)`, a 10 MB unit) was killed
for memory after about nine minutes on a 15 GB, 4-core cloud container, a
host limit and not a diagnostic, so whether nvcc compiles it on a bigger
box is open (the HGP twin `gf_` is compiled only through `(pp|pp)`).
**Nothing is measured or scored.**

`gradient/kernel_grys.py` builds three keys, each the HGP gradient key with
the engine swapped (`kernel_grys.hgp_twin`), legal through
`spec.GRADIENT_OFF_NATIVE`:

| Key | Unit | The HGP kernel it is a drop-in for |
|---|---|---|
| `coulomb/d1/(la,lb\|lc,ld)/b1/j.rys/literal` | `grj_{la}{lb}{lc}{ld}`, one per ORDERED class | `ghj_` (`gradient.md`, "The Coulomb gradient on the HGP recurrence"): `dE_J/dR`, the bra derivative over every ordered quartet |
| `coulomb/d1/(la,lc\|lb,ld)/b1/k.rys/literal` | `grk_{la}{lc}_{lb}{ld}`, K's Hermite pairing | `ghk_` ("The exchange gradient on HGP"): `dE_K/dR`, `D` symmetric |
| `coulomb/d1/(la,lb\|lc,ld)/b1/f.rys/literal` | `grf_{la}{lb}{lc}{ld}`, AO order | `gf_` ("The fused Fock gradient on HGP"): `dE_J - 1/2 dE_K`, all four centres, `kernel_f`'s canonical half and derived weights |

**One thing replaced.** Each HGP gradient kernel takes the derivative by
the Cartesian rule on contracted values: per primitive quartet one VRR to
Boys order `L + 1` over the union of the raised and lowered classes'
boundaries, the values summed into weighted families (`2 alpha`, `2 beta`,
... ride on the primitive, eq 28 being linear in its boundary), one HRR per
derivative class after the nest, then the deposit. Only the VRR is the
engine's, so the Rys kernel replaces it alone, through a seam each HGP
builder now exposes, and every HGP unit's IR is unchanged (198 `ghj_` /
`ghk_` / `gf_` classes through `L = 5` compared by hash before and after;
every `ghk_` / `gf_` golden and digest still matches):

| Seam | Contract | The Rys part |
|---|---|---|
| `kernel_ghj.build_ghj_kernel(..., values_of=)`, `kernel_gf.build_gf_kernel(..., values_of=)` | `(am, boundary) -> (need, body)`: `body` leaves every boundary value of the primitive quartet in the local the HGP VRR would declare (`vrr_name((e, f, 0))`); `need` the record scalars it reads | `kernel_grys.rys_values`: each value declared zero, the quartet scalars and the rule, the root loop adding `I_x I_y I_z` into it; the HGP kernel's own weighted accumulate reads it unchanged |
| `kernel_ghk.build_ghk_kernel(..., nest_of=)` | `kernel_hj`'s `Nest`: every boundary value added into the ket-inner sums `acc_name(e, f)` | `kernel_rj.rys_nest` of `ghk`'s VRR class, statement for statement |

**The size of the rule.** A boundary value with `|e| + |f| = M` is, per
axis, a polynomial of degree `floor(M / 2)` in the node, so `N = M // 2 +
1` nodes are exact; a gradient's highest value is one order above the
class, so `N = n_roots(L + 1)` (`kernel_grys.n_roots_of`) and the reach is
`L <= 8`, `(dd|dd)`, five nodes -- the d0 Rys kernels' own. `grf_`'s union
of boundaries spans one order above the class on BOTH sides (its
bra-raised and ket-raised classes), so its tables would carry a corner
`I(la + lb + 1, lc + ld + 1)` no value reads; `rys.recurrence.root_loop`
prunes the locals nothing kept reads (#827's pass, written for the DF
gradients' raised and lowered classes) and `quartet_rule(...,
need=loop_reads(loop))` declares only the scalars the pruned loop reads,
while `quartet_rule`'s `n_roots=` sizes the rule by the highest value
rather than the span. `rys.recurrence` itself is unchanged by this work.

**Interpreted runners.** `gradient.interpreted`'s `ghj_class_gradient` /
`ghj_gradient`, the new `ghk_class_gradient` / `ghk_gradient` (over
`host.hgp_exchange_launches`) and `gf_run` / `gf_gradient` take
`engine="hgp" | "rys"`: the same records and launches, the Rys unit built
and the rule injected (`rys=rys.roots.roots_weights`). `interpreted_runners`
takes `coulomb="rys"` and `exchange="rys"` (and `exchange="hgp"`, which
`ghk_` lacked) for `gradient.rhf`'s assembly.

### How it is checked (interpreted)

`test/test_kernel_grys.py`, on the HGP gradient tests' own bases, records
and witnesses (it imports their helpers), every class through `(dd|dd)`,
`slow` above `L + 1 = 4`. Measured 2026-12-23, interpreted, no card:

| Check | Worst | Gate |
|---|---|---|
| the IR outside the innermost primitive loop `==` the HGP twin's (opening `Note` aside), one `Rys` of `n_roots(L + 1)` nodes, no `Boys`; nine classes over the three families | equal | equal |
| `grj_`, every ordered class with each `l <= 2` summed per unordered group (36 groups), against `host.coulomb_gradient` restricted to it | 3.6e-15 of the per-shell scale | `1e-12` (test_kernel_ghj.py's) |
| `grk_`, every K class of the s, p pair and the d classes of the `spd` basis, against `host.exchange_gradient`; three classes on a mixed-degree basis | 4.4 eps of the `absolute=True` twin | 16 eps (test_kernel_ghk.py's) |
| `grf_`, all 21 ladder classes as launched and transposed, one quartet on four atoms, against `eri.eri`'s derivative integrals contracted with the derived weights | 1.0e-15 of the absolute twin | `1e-13` (test_kernel_gf.py's) |
| each family against its HGP twin on the same launches, per class | 1.4e-14 of the twin's `max\|G\|` (`grk_`; `grj_` 5.8e-15, `grf_` 1.2e-14) | `1e-13` |
| `grf_` whole synthetic bases (s, p, d on the second atom; `a = b`, `c = d`, `P = Q` all met) against `coulomb - 1/2 exchange` | 2.1e-15 of `max\|G\|`, net force 9.4e-16 | `1e-13` / `1e-12` |
| H₂O/STO-3G and H₂O/STO-3G plus a d primitive: the Coulomb and exchange terms through `interpreted_runners(coulomb="rys", exchange="rys")` against PySCF's `grad:j` / `grad:k`; `grf_` against `grad:j + grad:k` | J 8.4e-15, K 4.2e-15, F 2.0e-14 absolute | `1e-10` absolute (#565's) |
| a wrong `grf_` weight (`kernel_f`'s in-order count) | fails | excess `> 1e-3` |
| a Rys unit run without `rys=` | `InterpError` | raises |

Emission (`test/test_emit_grad_rys.py`): `python -m felizjueves.emit
--grad-rys-l [LMAX]` (1 bare: 16 `grj_` + 16 `grk_` + 6 `grf_` = 38 units;
0..2; above it a 2; never in the bare default nor in `KERNEL_GEN_CMD`), the
three `(ss|ss)` units as text goldens per backend
(`test/golden/{cuda,hip}/{grj_0000,grk_00_00,grf_0000}`) and the other 180
per backend pinned by digest in `test/golden/grys_digests.json` (`slow`
above `L + 1 = 4`). The tracked compile cases (`test_nvcc_compiles_the_rys_gradient_unit`,
`test_hipcc_...`) cover the bare ladder, 38 units per backend, all passing;
the rest of the ladder was compiled once by hand (above).

### What is not done

- **Nothing on a card**: no device test is written yet (the HGP
  gradients' own have not run on a card either: `ghj_` is not emitted at
  all, `ghk_` and `gf_` are compiled only).
- **Nothing measured**: no stack, register or clock reading; no low-stack
  form (the HGP twins have none); no screen (theirs' reason); nothing
  above `(dd|dd)` (`rys.roots.N_MAX = 5`).
- No Rys `F` gradient in `gradient.rhf`'s runners (the fused term is not
  one of `Runners`' terms, as for `gf_`), and no Rys Hessian.
