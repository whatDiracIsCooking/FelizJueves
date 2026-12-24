# Rys quadrature `F`, `J` and `K`, and the device Boys

Moved verbatim from `.claude/CLAUDE.md`, "The state of the tree" (indexed by `../SKILL.md`).

**The fused `F` on Rys quadrature too, interpreted and emitted, NOT
compiled by nvcc / hipcc and NOT run on a card** (`docs/implementation/rys_fock.md`
is the one place with the detail; #468's spike, `experimental/rys/`, brought
into `src/`): `Target.F` on `Engine.RYS` (`spec.Engine.RYS`, key slot
`f.rys`, refused on every target but `F`, `J` and `K` (below) and the
one-electron `S`, `T`, `V`, dipole and quadrupole (`one-electron-extra.md`), no lever), `eri/fock/kernel_frys.py`'s
`build_frys_kernel` (`fr_{la}{lb}{lc}{ld}`, the 21 classes through
`(dd|dd)`): `kernel_f`'s skeleton and seams with `ket_prim`,
`quartet_scalars`, `vrr` and `accumulate` replaced -- the `N = L // 2 + 1`
point Rys rule (`ir.Rys`, a new statement like `Boys`: fp64, injected into
the interpreter as `rys=`, spelled `fj_rys<N>` by `emit/cuda.py` /
`emit/hip.py`, refused by `emit/gpu.py`) and per node the 2D VRR
(`rys/recurrence.py`) into the HGP boundary, so the HRR, digestion,
staging, screen, parameters and launch are `f_`'s and an `fr_` unit is a
drop-in (its IR outside the `K_CD` loop `==` `kernel_f`'s, tested). The rule
(`rys/roots.py`: Laguerre constants from `T = 80`, below it Stieltjes on an
88-point Legendre half, Sturm bisection, Christoffel weights) is within
3.4e-15 of a 40-digit route (`rys/exact.py`) for `N <= 5`, `T` in
`[0, 1e6]`, and its device text run as host C++ is bitwise the host rule
(`test_rys_roots.py`). Interpreted (`test_kernel_frys.py`): the ERI tap
within 6.3e-15 of MMD's scale in all 21 classes, the deposit against
`eri.fock.fock`'s sweep, whole H₂ / H₂O STO-3G `G` within 2.2e-15 of scale
of libcint. `python -m felizjueves.emit --fock-l LMAX --rys`, never in the
bare default nor in `KERNEL_GEN_CMD`; 21 goldens per backend
(`test_emit_frys.py`, two in `frys_digests.json`). All 21 units passed clang
18's CUDA front end (a proxy). Nothing measured or scored. Sources
(#489): the VRR's coefficients and recurrences are read off Fermann and
Valeev's printed Obara–Saika VRR (`[FV]`, entry 9, eqs. 7.14 / 7.23, one
misprint recorded: 7.23's `2ξ` for `2ζ`), the measure and rule off its
eqs. 7.3, 7.9–7.12 and the prefactor off its eq. 6.5, and each is also
checked against libcint's source (`docs/references.md` entry 51,
`[Libcint]`; the large-`T` Laguerre rule against `CINTrys_roots`'s
tables, by hand), and `N` and the product form against `[GPU4PySCF]`
(entry 26). `[DRK]` and `[LRL]` (entries 49 and 50) are cited but closed
access and unread, so none of their own equation numbers is recorded.
**The split `J` on Rys quadrature too, interpreted and emitted, NOT
compiled by nvcc / hipcc and NOT run on a card** (`rys_fock.md`, "The split
`J` on Rys"): `Target.J` on `Engine.RYS` (slot `j.rys`, whose only legal
lever is HGP J's `ordered`), `eri/hjk/kernel_rj.py`'s `build_rj_kernel`
(`rj_{rep}` canonical / `rj_o_{class}` ordered, `L <= 8`): `kernel_hj`'s
split `J` through a seam it now exposes (`kernel_hj.Nest`,
`split_j_kernel`, `hgp_nest`; every `hj_` golden byte-identical) with the
Rys rule and 2D VRR as the nest (`rys.recurrence.quartet_rule`, shared with
`kernel_frys`, its text unchanged), so an `rj_` unit is a drop-in for the
`hj_` unit of the same class and mode (IR outside the `K_CD` loop `==`,
signature equal). `walk_hjk(..., build=)` walks `launch_hjk`'s plan with
the caller's kernels. Interpreted (`test_kernel_rj.py`): the ERI tap against
MMD element by element and HGP per block within `1e-12 (s_hgp + s_mmd)`,
the deposit against `eri/j_coulomb/j.py`'s restricted sweep, both modes, every class
through `(dd|dd)` (`L > 4` `slow`), whole H₂ (and H₂O, `slow`) STO-3G `J`
against the MMD sweep and libcint's `vj`. `python -m felizjueves.emit
--hgp-j-l LMAX --rys` (0..2) or `--hgp-class ... --rys`, never in
the bare default nor in `KERNEL_GEN_CMD`; 63 goldens per backend plus 8
digests (`test_emit_rj.py`, `rj_digests.json`). All 71 cuda units passed
clang 18's CUDA front end (a proxy). Nothing measured; a `j.rys` row is
refused by the store.
**The split `K` on Rys quadrature too, interpreted and emitted, NOT
compiled by nvcc / hipcc and NOT run on a card** (`rys_fock.md`, "The split
`K` on Rys"): `Target.K` on `Engine.RYS` (slot `k.rys`, `am` K's Hermite
pairing, only `ordered` legal), `eri/hjk/kernel_rk.py`'s `build_rk_kernel`
(`rk_{rep}` / `rk_o_{class}`, `L <= 8`): `kernel_hk`'s split `K` through a
seam it now exposes (`kernel_hk.split_k_kernel`, `hgp_nest`; every `hk_`
golden byte-identical) with `kernel_rj.rys_nest` as the nest, so an `rk_`
unit is a drop-in for the `hk_` unit (IR outside the `K_CD` loop `==`,
signature equal). Interpreted (`test_kernel_rk.py`, `L > 4` `slow`): the
tap against MMD and HGP within `1e-12 (s_hgp + s_mmd)`, the deposit against
`k_quartet` per class (worst 3.2e-16), both modes, every class through
`(dd|dd)`, the density mutation and AO-order trap failing, whole H₂ (and
H₂O, `slow`) STO-3G `K` against the MMD sweep and libcint's `vk` (worst
1.7e-15 of `S`). `--rys` takes `--hgp-k-l LMAX` (0..2), and `--hgp-class
... --rys` writes both `rj_` and `rk_`; 63 goldens per backend plus 8
digests (`test_emit_rk.py`, `rk_digests.json`). All 102 cuda units passed
clang 18's CUDA front end (a proxy). Nothing measured; a `k.rys` row is
refused by the store.
**The DF metric `(P|Q)` on Rys too, through (g|h), interpreted and
COMPILED by nvcc and hipcc, NOT run on a card** (`rmetric_`,
`eri/density_fit/kernel_rmetric.py`, slot `metric.rys`; `rys_fock.md`,
"The DF metric on Rys"): the first Rys unit through a vendor compiler. Its
entry is in `schwarz-overlap-df.md`.
**The three-center `(mn|P)` on Rys too, compiled by nvcc and hipcc, NOT
run on a card** (`rys_fock.md`, "The three-center `(mn|P)` on Rys";
`schwarz-overlap-df.md` has the family's entry): `reri3_` units through
`la + lb + lP <= 9`, `kernel_hgp`'s `(mn|P)` skeleton with
`rys.recurrence`'s rule and root loop (a new `ket_centred=` option, every
other Rys golden byte-identical). Its 22 units and runner programs are
compiled by nvcc and hipcc, each carrying `fj_rys<N>`.
**The DF gradients on Rys too, `rgmetric_` / `rgeri3_`, interpreted
through L = 8 and compiled by nvcc and hipcc, NOT run on a card**
(`rys_fock.md`, "The DF gradients on Rys"; `gradients.md` has the
family's entry): the HGP gradient twins' seams with `rys.recurrence`'s
rule and root loop, which now prunes the 2D entries no boundary value
reads (every other Rys golden byte-identical).
**The nuclear gradients of `E_J`, `E_K` and the fused `E_2e` on Rys,
interpreted through (dd|dd), compiled by nvcc and hipcc, NOT run on a
card** (`rys_fock.md`, "The nuclear gradients on Rys"; 2026-12-23):
`Target.J`, `K` and `F` at d1 on `Engine.RYS` (`spec.GRADIENT_OFF_NATIVE`,
slots `j.rys` / `k.rys` / `f.rys` at d1, no lever, d2 refused),
`gradient/kernel_grys.py`'s `grj_{la}{lb}{lc}{ld}` (every ordered class),
`grk_{la}{lc}_{lb}{ld}` (K's Hermite pairing), `grf_{la}{lb}{lc}{ld}` (AO
order): the HGP gradient kernels `ghj_` / `ghk_` / `gf_` with the primitive
quartet's VRR replaced by the Rys rule and 2D VRR, through seams those
builders now expose (`values_of=` on `build_ghj_kernel` /
`build_gf_kernel`, `nest_of=` on `build_ghk_kernel`, its Rys part
`kernel_rj.rys_nest`); every HGP unit's IR unchanged (198 classes hashed
before and after, every `ghk_` / `gf_` golden and digest). The rule is
`n_roots(L + 1)` (`quartet_rule`'s new `n_roots=`), reach `(dd|dd)`;
`rys.recurrence`'s own pruning (#827's) and `quartet_rule(...,
need=loop_reads(loop))` keep `grf_`'s unread corner out of the unit. Interpreted (`test_kernel_grys.py`, `L + 1 > 4` `slow`), every
class through `(dd|dd)`: the IR outside the innermost primitive loop `==`
the HGP twin's; `grj_` per group against `host.coulomb_gradient` 3.6e-15
of the per-shell scale (gate 1e-12), `grk_` against
`host.exchange_gradient` 4.4 eps of the absolute twin (gate 16 eps),
`grf_` against `eri.eri`'s derivative integrals 1.0e-15 (gate 1e-13); each
against its HGP twin within 1.4e-14 of `max|G|` (gate 1e-13); whole
synthetic `grf_` bases 2.1e-15; H₂O/STO-3G (and plus a d, `slow`) against
PySCF's `grad:j`, `grad:k` and their sum, worst 2.0e-14 absolute (gate
1e-10). `gradient.interpreted`'s J / K / F runners take `engine="rys"`,
`interpreted_runners` `coulomb="rys"`, `exchange="hgp" | "rys"`. Ladder
`python -m felizjueves.emit --grad-rys-l [LMAX]` (1 bare: 38 units, 0..2),
never in the bare default nor in `KERNEL_GEN_CMD`; 3 goldens per backend
plus 180 digests (`test_emit_grad_rys.py`, `grys_digests.json`). Compiled by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`), #92's
warning filter: hipcc all 183 units through (dd|dd), nvcc 182 --
`grf_2222` (a 10 MB unit) killed for memory after about nine minutes
on a 15 GB cloud container, a host limit, not a diagnostic; the tracked
compile cases are the bare ladder's 38 per backend. Registry `rys`/`j|k|f`/d1, L 0..8 interpreted, compile
at L 0..4 (cost modelled). Nothing measured.
**The F12 rules: Yukawa and Slater, interpreted and compiled, no card**
(#814; `rys_fock.md`, "The F12 twins"; the kernels' entry is in
`schwarz-overlap-df.md`): `rys.roots.roots_weights_f12(op, n, T, U)` and
its device text `fj_rys_yukawa<N>` / `fj_rys_slater<N>` (bitwise the host
under g++), held to `rys.exact.roots_weights_exact_f12` (40 digits) every
`N` in 1..5 over `T` in `[0, 1e6]`, `U` in `[1e-6, 300]`: nodes 3.4e-15,
weights `1.1e-14 kappa`. Yukawa at `U = 0` is `fj_rys<N>`; Slater there is
NaN. Spelled by a new statement `ir.RysF12`, so `ir.Rys` and every Coulomb
golden are unchanged.
**The device Boys is one template, `fj_boys<M>`** (#301; `emit/_c.py`'s
`BOYS_DEVICE`, every unit with a fundamental): every order `F_0..F_M` of one
`T` from one `exp(−T)`, the Kummer series at `M` and the downward recurrence
below `T = M + 8`, `erf` and the upward recurrence from it. It is witnessed on
the RTX 3080 over `reference.boys`' whole domain, `T ∈ [0, 1e6]`, `M ≤ 16`
(worst 2.1e-15; `test_kernel_device.py`), and compiled only on `gfx1200`
(no open issue tracks it; #431 closed on the card's detection fix, not the run). Its text moved every J, K and F unit, so `kernels.json`'s
`source_sha256` pins are **stale** until those rows are re-measured:
`devtools/measure.sh check` fails until then.
