# Schwarz, the cross-basis overlap and density fitting

Moved verbatim from `.claude/CLAUDE.md`, "The state of the tree" (indexed by `../SKILL.md`).

**The Schwarz matrix `Q[m][n] = sqrt((mn|mn))` is generated, as standalone
output** (nothing screens on it yet): `Target.SCHWARZ` (`spec.py`; `am` a
pair `(la, lb)`, unbatched by decision) whose kernel (`eri/kernel_schwarz.py`)
runs the `Target.J` quartet `(la lb|la lb)`'s plan at `L = 2 (la + lb)`, its
dead targets dropped, one thread per contracted shell pair over both record
loops, the `E` block inlined twice, a clamp before the root and a plain
mirrored store (no atomics, bit-reproducible). Host side, `eri/schwarz.py` is
the reference (the diagonal of `eri.eri`) and the staging (`schwarz_classes`,
every pair `la <= lb`). The ladder is `python -m felizjueves.emit
--schwarz-l [LMAX]` (`schwarz_{la}{lb}`, 0..4, (gg) at L = 16), never in the
bare default and not in `KERNEL_GEN_CMD`. **Correctness is tested through
L <= 4 only** ((ss), (sp), (pp), (sd)), by the user's decision: the host
against libcint's `int2e_diag` (`test_ao_schwarz.py`, which also checks
`|(ab|cd)| <= Q_ab Q_cd` on every tracked libcint block at L <= 4), the
kernel interpreted (`test_kernel_schwarz.py`), and on both cards
(`test_schwarz_device.py`, generator `test/schwarz_driver.py`;
on the shared runner since #658, which ran on both cards on 2026-10-30). Nothing about
it is measured.
**The cross-basis overlap `S_{B1,B2}[m][n] = <m|n>` is generated too**
(`one_electron.md`, "The cross-basis overlap"; nothing consumes it yet, no
projection is built): `Target.SX` (`spec.py`; `am` an **ordered** pair
`(la, lb)`, `la` the row basis's shell, operator `OVERLAP`, unbatched for
`S`'s structural reason) whose kernel (`one_electron/kernel_sx.py`) reuses
`kernel_s.record_values` unchanged (`S`'s text byte-identical) with a
rectangular scatter, one `AtomicAdd` per element, no mirror, no diagonal
rule. Host side, `one_electron.overlap.cross_overlap_matrix` over
`one_electron.one_electron.rectangular` (every ordered shell pair), the screen
`ao.pairs.cross_pair_list`, and the launch `launch.cross_overlap_launch` →
`XLaunch` of `XClass` over `XRec` with `walk_cross_overlap` (a sibling of
`OneELaunch`). The ladder is `python -m felizjueves.emit --sx-l [LMAX]`
(`sx_{la}{lb}`, every ordered class, 0..8), never in the bare default and
not in `KERNEL_GEN_CMD`. Witnessed against libcint's `gto.intor_cross`
through three tracked fixtures (`h2o_sto3g_x_631g`, `_x_ccpvdz`,
`_x_631g_moved`; each array `int1e_ovlp_cross:<rows>` names its row
fixture, `oracle.manifest.cross_overlap`), both orientations
(`test_ao_cross_overlap.py`); the kernel interpreted bitwise
(`test_kernel_sx.py`, (ss) through (ff)); and on both cards
(`test_sx_device.py`, generator `test/sx_driver.py`;
on the shared runner since #658, which ran on both cards on 2026-10-30). Nothing about it is
measured.
**The DF Coulomb metric `(P|Q)` of a Cartesian auxiliary basis is generated
too, and ran on both cards** (the RTX 3080 first, both since #606; milestone 15, #410–#416;
`docs/implementation/metric.md` is the one place with the detail; nothing
consumes it yet, DF-J and DF-K are out of scope): `Target.METRIC` (`spec.py`;
`am` a pair `(lP, lQ)`, operator `COULOMB`, unbatched by decision, no lever)
whose kernel (`eri/density_fit/kernel_metric.py`) runs the `Target.J` quartet `(lP 0|lQ 0)`'s
plan at `L = lP + lQ` (the Schwarz pattern), its parity-dead targets dropped,
one thread per aux shell pair over both record ranges,
`e_fragment.center_fragment` (the single-center `E`, `X_PA` absent, seed 1)
inlined twice, one ket sign per class, and a plain mirrored store (no
atomics, bit-reproducible). The aux record weight is `s = c·(π/α)^{3/2}`,
with **no** extra `N` (`c` already carries libcint's normalisation); `(2/√π)θ`
is the prelude's `W0`. Host side, `eri/density_fit/metric.py` is the reference and the
staging (`metric_classes`, every aux pair `P <= Q`, a swap flagged), and
`eri/density_fit/metric_drive.py` the interpreted adapter. The ladder is `python -m
felizjueves.emit --metric-l [LMAX]` (`metric_{lP}{lQ}` for `lP <= lQ`,
`lP + lQ <= LMAX`, 4 bare, any `LMAX >= 0`), never in the bare default and not
in `KERNEL_GEN_CMD`. The oracle is libcint's `int2c2e_cart` on
`df.make_auxmol(mol, 'cc-pvtz-jkfit')` (45 shells, 166 functions, O to g, H
to f), tracked as four schema-3 row pieces (#411). **Correctness is tested at
`lP + lQ <= 4` only** (the nine classes (s|s) through (d|d); the builder and
emitter accept any L, and L = 5 is only built and emitted, `slow`), against
the host within 16 eps of the **tower's** absolute-value twin
(`test_kernel_metric.pq_tower`; a per-target scale was tried and found
unsound) and against libcint within `1e-12·max|M|`: the host
(`test_ao_metric.py`), the kernel interpreted (`test_kernel_metric.py`), the
nine goldens per backend (`test_emit_metric.py`), and on the RTX 3080
(`test_metric_device.py`, generator `test/metric_driver.py` -- on the
shared runner since #654, run on both cards 2026-10-30 -- PR #430: worst
2.61e-14 of `max|M|` against libcint, 7.17 eps of the tower-twin scale
against the host). **It has not run on the RX 9060 XT**: the card was not
enumerated in the container, so on `gfx1200` it is compiled only; that run,
and a fix to `kernel-tier.sh`'s HIP device check (it tests `/dev/kfd` only
and printed `device: present` with no card), were follow-up #431: the
check was fixed when #431 closed (2026-10-17), and the card run came with
#606 (PR #615, Parts 1 and 2 below).
Nothing about it is measured or scored (no published board; a
`StructuralLimit`, #417); `(mn|P)` was its named follow-up, built next.
**The three-center DF integral `(mn|P)` is generated too, and ran on
both cards** (the RTX 3080 first, both since #606; milestone 16, #441–#446; `docs/implementation/three_center.md`
is the one place with the detail; nothing consumes it yet, DF-J and DF-K are
out of scope): `Target.ERI3` (`spec.py`; `am` the **triple** `(la, lb, lP)`,
the first three-shell class, operator `COULOMB`, unbatched by decision, no
lever) whose kernel (`eri/density_fit/kernel_eri3.py`) runs the `Target.J` quartet
`(la lb|lP 0)`'s plan at `L = la + lb + lP`, its dead targets dropped by the
parity rule, one thread per cell (an AO shell pair crossed with an aux
shell), `e_fragment.block_fragment` (the bra) and `center_fragment` (the
ket) both inlined, one ket sign per class, and a plain
store mirrored in `(m, n)` into `[m][n][P]`, aux fastest (no atomics,
bit-reproducible). The bra is `ao.pairs`' dressed record (`K_AB` in `E`'s
seed, not in `dress`), the ket the metric's aux record unchanged. Host side,
`eri/density_fit/eri3.py` is the reference and the staging (`eri3_classes`, every AO pair
`i <= j` × every aux shell, `la <= lb`, a swap flagged), and
`eri/density_fit/eri3_drive.py` the interpreted adapter; `eri.eri`'s exponent-0 internal
twin is not built, because `ao.shell.Shell` refuses exponent 0 (a test pins
the refusal). The ladder is `python -m felizjueves.emit --eri3-l [LMAX]`
(`eri3_{la}{lb}{lP}` for `la <= lb`, `la + lb + lP <= LMAX`, 4 bare, any
`LMAX >= 0`; `kernel_eri3.eri3_name` `_`-separates the `l`s once any is
above 9, so names are unique at any L), never in the bare default and not in
`KERNEL_GEN_CMD`. The oracle is libcint's `int3c2e_cart` (`aosym="s1"`) on
`h2o_sto3g_j`'s molecule (7 AOs) against `df.make_auxmol(mol,
'cc-pvtz-jkfit')` (166 functions), one schema-4 piece (#442), whose
`(m, n)` symmetry is asserted to `1e-14·max`, not bitwise (libcint's `s1`
tensor differs from its transpose in 1,998 of 8,134 entries, worst 4.4e-16).
**Correctness is tested at `la + lb + lP <= 4` only** (the 22 classes
(ss|s) through (dd|s)), against the host within 16 eps of the tower twin
(no class is bitwise: the association differs) and against libcint within
`1e-12·max|(mn|P)|`: the host (`test_ao_eri3.py`, worst 3.3e-14), the
kernel interpreted (`test_kernel_eri3.py`, worst 1.80 eps), the 22 goldens
per backend (`test_emit_eri3.py`, no digests file), and on the RTX 3080
(`test_eri3_device.py`, generator `test/eri3_driver.py` -- on the shared
runner since #657, which has not run on a card -- PR #457: worst
3.30e-14 of `max|(mn|P)|` against libcint, 4.77 eps of the tower-twin scale
against the host on the fixture and 4.66 on the synthetic bases; the
fixture's (sp|g), (pp|f) and (pp|g) are not launched). **It has not run on
the RX 9060 XT**: kfd did not enumerate the card (`gfx_target_version` 0),
so on `gfx1200` it was compiled only, and by the user's decision that run
was attached to #431; it came with #606 (PR #615, Parts 1 and 2 below). Nothing about it is measured or scored (no published
board; a `StructuralLimit`, #447); no screen (`(mn|P)` has no Schwarz bound
yet), nothing above L = 4 against libcint, Cartesian only.
**Both DF kernels have a low-stack form, for the aux ladder through i**
(#606; `three_center.md` / `metric.md`, "The low-stack form"):
`build_eri3_kernel(cls)` / `build_metric_kernel(cls)` pick it when
`eri3_lowstack` / `metric_lowstack`: `L >= 10`, or unrolled `E` blocks
over `E_DOUBLES_MAX`. eri3's bound is (pf|g)'s 1,575 doubles, set from
the measurement, and the metric keeps its own 1,785. On `la <= lb <= 3`,
`lP <= 6` that is 25 eri3 classes: every (df|.), (ff|.) and aux-i row,
and (dd|g). On `lP <= lQ <= 6` it is 8 metric classes: every i row and
(h|h). None is at `L <= 4`, so every golden is unchanged. `lowstack=`
forces either form, and the name, parameters, launch and output are the
same. The form has per-axis `E` tables for both sides
(`e_fragment.center_tables_fragment`), the tower's `[r]^(0)` stored into
a local `R` (`recurrence.store_targets`), and the contraction as loops
through `U[t]` of one aux row. The elements accumulate in place in the
thread's own output slots: zeroed first, mirrored last, no atomics.
**Measured** in `data/measured/df_lowstack.json` (`measure/
measure_df_lowstack.py`; `devtools/measure.sh df-lowstack-compile` /
`df-lowstack`, the rule `declared` before any row). The compile is 115
units per arch, each alone under a 300 s budget, beyond which a unit is
killed and recorded `over_budget`.
- Every low-stack unit is at most 8,256 B of `sm_86` stack (8,512 B of
  `gfx1200` scratch) and compiles in at most 5.1 s.
- Before / after, `sm_86`: (df|g) unrolled 33,992 B in 52 s against
  4,608 B in 2.0 s. (ff|g) unrolled is **over the 300 s budget** against
  6,320 B in 2.6 s; on `gfx1200` it compiles in 242 s with 34,660 B of
  scratch.
- **Decided:** the unrolled (dd|g) (15,992 B on `sm_86`) is over the
  rule's 14,000 B, so it moved under the gate. (pf|g), 13,928 B, is the
  largest class kept unrolled.
- **The clock** (behind the gate): the low-stack form is **slower**
  wherever both compile, 1.46x to 4.58x on both cards. (dd|g) costs 3.67x
  on the RTX 3080 and 3.36x on the RX 9060 XT. So the clock moves nothing
  else under the gate; `measure_df_lowstack.test_the_gate_is_what_the_
  measured_rows_rule` holds the gate to the rows.
- **Against libcint through (ff|i) / (i|i)** (Cartesian `int3c2e_cart` /
  `int2c2e_cart`, not spherical): the tracked aux-i sets
  `prim_spd_f_auxi_3c` (5 schema-4 pieces) and `prim_spd_f_auxi_metric`
  (4 schema-3 pieces), on the AO parent `prim_spd_f`. That is He s, p, d
  and a contracted Ne f, against l = 0..6 aux shells on both atoms, 168
  functions, and reaches every ladder class.
  - The host is within 1.16e-14 / 2.76e-14 of max, and the gated classes
    interpreted within 4.6e-15 (`test_kernel_df_lowstack.py`, `slow`).
  - **On both cards** (`test_eri3_device.py` / `test_metric_device.py`
    Part 3, `slow` + `high_l`): all 70 + 28 classes in their default
    forms. Worst 2.75 / 2.46 eps (eri3) and 3.71 eps (metric) of the
    tower twin against the host, and 1.19e-14 / 2.76e-14 of max against
    libcint, on the RTX 3080 / RX 9060 XT.
  - Those sessions also ran Parts 1 and 2, the first RX 9060 XT run of
    either DF kernel: 10 passed per card.
**`(mn|P)` has a packed-output form** (FreeBreakfast#1680;
`three_center.md`, "The packed output"): `build_eri3_kernel(cls,
packed=True)`, `peri3_{la}{lb}{lP}`, the same records, cells and
arithmetic in either form, each cell's whole staged block stored at a
destination offset `dst` read from the cell table (element `(a, b, q)` at
`dst + n_aux (a nB + b) + q`, aux fastest), a diagonal pair (`diag`) its
full square block. Held **bitwise** to the square kernel: interpreted at
L <= 4 in both forms (`test_kernel_eri3_packed.py`), and on CUDA only, an
RTX A6000, every class at L <= 4 in both forms and all 70 classes through
(ff|i) on the aux-i set in the default form plus the low-stack form of
every class unrolled by default (`test_eri3_packed_device.py`). HIP: not
compiled, no card. The square `eri3_*` kernels are unchanged.
**The packed output has a spherical-aux mode** (#743; `three_center.md`,
"The spherical-aux packed output"): `build_eri3_kernel(cls, packed=True,
spherical_aux=True)`, `speri3_{la}{lb}{lP}`, low-stack only, at any class.
The aux index is in real solid harmonics by Hobson's theorem, `2 lP + 1`
columns per aux shell (`aux_harmonics`, FreeBreakfast's
`spherical_transform_matrix` convention), and Cartesian P is never formed.
Held to the host's Cartesian block contracted by the table, within
`(2 TOL_ULPS + nq + lP) eps` of the contracted scale, at (ll|l), l = 0..3
only, by decision. Interpreted (`test_kernel_eri3_spherical.py`, worst
1.74 eps), and on **both cards**, the RTX 3080 and the RX 9060 XT
(`test_eri3_spherical_device.py`, worst 3.0 eps). The table is checked
through l = 6 with no kernel. No la ≠ lb class and no lP > 3 runs through
a kernel here: FreeBreakfast#1736's full-ladder regeneration covers those.
Every Cartesian kernel's text is unchanged.
**And a fully spherical mode** (#745; `three_center.md`, "The fully
spherical packed output"): `build_eri3_kernel(cls, packed=True,
spherical_aux=True, spherical_bra=True)`, `ssperi3_{la}{lb}{lP}`, both bra
indices in solid harmonics too (`aux_harmonics`), each aux column's
Cartesian bra block formed in a local `Vab[nA nB]` per primitive triple and
transformed (through `Tmu[nB]`) before the global add; s and p bras are
`speri3_`'s body unchanged. Held to the host's Cartesian block contracted on
all three indices, within `(2 TOL_ULPS + nq + lP + 2 (nA + nB) + 1) eps` of
the contracted scale, at (aa|p), a = 0..3, p = 0..6 only, by decision.
Interpreted (`test_kernel_eri3_fully_spherical.py`, worst 2.78 eps) and on
**CUDA only**, an NVIDIA GH200 running the `sm_86` build by PTX JIT
(`test_eri3_fully_spherical_device.py`); HIP not compiled, no card. No
la != lb class runs through a kernel here. `sm_86` frame at (ff|f) 6,336 B
against `speri3_`'s 5,264 B, at (ff|i) 7,872 B against 7,072 B. Every
existing kernel's text is unchanged.
**Timed against two passes** (#747; `three_center.md`, "Fused against two
passes"): `devtools/measure.sh spherical-bra`, `ssperi3_` against `speri3_`
then `sbra3_` (`build_bra_transform_kernel`, a bra transform reading and
writing each element once; interpreted against numpy in
`test_kernel_bra_transform.py`), into `data/measured/spherical_bra.json`.
Partial by decision: 29 of 70 classes on a GH200 (`sm_90` native), all
"faster", 0.69 to 0.86. `sm_90` is a compile target (`device.SM_90`), not
one of `ARCHS`.
**Rolled forms** (#748; `three_center.md`, "The rolled spherical kernels"):
`rolled=True` gives `rsperi3_` / `rssperi3_`, the aux columns and bra
harmonics as loops over `ir.Const` tables (`__constant__`, the IR's new
read-only table). Interpreted bitwise the unrolled forms
(`test_kernel_eri3_rolled.py`); on CUDA (a GH200) not bitwise, both within
the host bound (`test_eri3_rolled_device.py`). `rssperi3_336` is 126 KB and
compiles in 1.4 s against 331 KB and 5.3 s. Off by default, untimed; every
existing unit's text unchanged. HIP not run.
**A warp per cell** (#749; `three_center.md`, "A warp per cell"):
`build_warp_eri3_kernel` gives `wsperi3_` / `wssperi3_`, one 32-lane block
per cell, the towers (a phase of aux records, a lane each), bra tables, `U`
and `Vab` in SHARED memory between barriers, each lane's slots in registers
and stored once. Interpreted bitwise the thread-per-cell kernels
(`test_kernel_eri3_warp.py`); on CUDA (a GH200) held to the host at (dd|f)
and (ff|i) (`test_eri3_warp_device.py`). `wssperi3_336`: 208 B of stack
against 7,872 B. Timed by script: 0.83-0.93x at heavy classes on #606's
~8.7k-cell bases, but at molecule scale (112,896 cells, #754) SLOWER
everywhere, 1.36x to 14x -- the small-base wins were one thread's latency,
not throughput. Opt-in, a default nowhere; HIP not run.
**A mixed-precision form** (`three_center.md`, "The mixed-precision
form"): `mixed=True` on either spherical mode, unrolled (`mssperi3_`) or
rolled (`mrssperi3_`), #346's FP32 tower inside an FP64 boundary: `R`,
`U` and the `E . U` contraction FP32, the Boys values, the bra transform
and every accumulation FP64. Held to the host at the declared FP32 tier
(`F32_REL`), interpreted (`test_kernel_eri3_mixed.py`) and on CUDA, a
GH200 (`test_eri3_mixed_device.py`); error 5e-8 to 2.3e-6 of a class's max
|B|. Timed by script on the GH200 at molecule scale (112,896 cells, #754):
0.81x (dd|d), 0.83x (ff|f), 0.88x (ff|i), 0.95x (dd|i) of the unrolled FP64
form; the RTX 3080, where it should matter most, not run. Opt-in; HIP not
run.
**Dynamic precision with screening** (#754; `three_center.md`, "Dynamic
precision with screening"): host-side, per cell, `eri3_drive.cell_bounds`
(Cauchy-Schwarz times the harmonic row-sum norms, rigorous) and
`precision_split` -- screened below `tau_screen` (slots 0.0), the mixed
kernel below `tau32`, the FP64 one above; no kernel change.
`test_kernel_eri3_dynamic.py` (bound, bitwise FP64 cells, FP32 tier,
screened zeros) and `test_eri3_dynamic_device.py` (CUDA, a GH200). At
112,896 cells on a chain, 0.25-0.38x of the full FP64 time, max deviation
5e-15; at 4,352 cells 1.9x slower (one wave: latency-bound).
**Both DF targets also take the F12 operators on MMD, interpreted and
compiled, no card** (#815; `docs/implementation/f12.md`): Yukawa and Slater
twins `metric_{lP}{lQ}_{op}` and, in every d0 mode, `eri3_` / `peri3_` /
`speri3_` / `ssperi3_{la}{lb}{lP}_{op}`, keyed on `metric` / `eri3` at d0,
one `double g` after the Coulomb parameters. Only the fundamental changes
(`mmd.recurrence.f12_prelude`, on #816's `ir.Yukawa` and `operator_pq`
host); every Coulomb metric / `(mn|P)` kernel is byte-identical (141
kernels, IR and both texts). Interpreted against the host at g = 0.9 and 1.8,
every class at L <= 4 (`test_kernel_f12.py`). Worst 15.02 eps of the F12
tower twin for Yukawa against a bar of 16, and 125.62 for Slater against
128, both at (sf|p). The low-stack forms, Yukawa(0) against the Coulomb
kernels, and the packed and spherical modes against the square contracted
on the host are also checked. The reach, 616 units (metric through (i|i),
`(mn|P)` through (ff|i), four modes, both operators), is nvcc- and
hipcc-compiled with no warning (`test_emit_f12.py`). **No card ran them.**
**Both DF targets also have an HGP twin, for s and p shells, interpreted
only** (`docs/implementation/hgp_df.md` is the one place with the detail):
`eri/density_fit/kernel_hgp.py`'s `build_hmetric_kernel` (`hmetric_{lP}{lQ}`)
and `build_heri3_kernel` (`heri3_{la}{lb}{lP}`), keyed `Target.METRIC` /
`Target.ERI3` with `engine=Engine.HGP` (slots `metric.hgp` / `eri3.hgp`;
`spec.py` admits HGP there beside `J` and `K`). Each is a drop-in sibling of
its MMD kernel (same parameters, staging, thread mapping and plain mirrored
stores; the adapters and harnesses take `engine=`): an aux Gaussian is an
HGP pair with an exponent-0 partner, so `(P|Q)` is the VRR of `(lP 0|lQ 0)`
alone and `(mn|P)` the VRR of `(max, min|lP 0)` then the bra HRR, the zero
`PA` / `QC` terms not spelled. Ladders `--hgp-metric-l` / `--hgp-eri3-l`
(LMAX per shell, 0..1 only), never in the bare default nor in
`KERNEL_GEN_CMD`. Interpreted against the hosts (worst 3.20 eps of the tower
twin), the MMD kernels and libcint (`test_kernel_hgp_df.py`), nine goldens
per backend (`test_emit_hgp_df.py`); **compiled and run on the RTX 3080
only** (`test_hgp_df_device.py`, 8 passed: worst 6.06 eps of the tower twin
against the host, 2.1e-14 of max against libcint, runs bit-identical); the
RX 9060 XT is not run (no open issue tracks it; #431 closed on the card's detection fix, not the run). Nothing measured.
**Both HGP twins also take the F12 operators** (#816; `hgp_df.md`, "The F12
operators"): `Operator.YUKAWA` (`exp(-g r)/r`, `hymetric_` / `hyeri3_`) and
`Operator.SLATER` (`exp(-g r)`, `hsmetric_` / `hseri3_`), keyed on
`metric.hgp` / `eri3.hgp` at d0 only, `g` a runtime `double` after the
integer counts; `spec.py` refuses them on every other target, order and
engine, each with its reason (the MMD twins landed with #815 and the Rys twins with #814, below). Only
the fundamental changes (`hgp.recurrence.f12_prelude`): `G_m(T, U)` from
`rys/yukawa.py`'s fp64 route (`ir.Yukawa`, `fj_yukawa<M>` /
`fj_yukawa_slater<M>` in the unit), held to a 40-digit decimal truth
(`rys/yukawa_exact.py`) at 2e-13 relative over T in [0, 1e6], U in
[1e-6, 300] (`test_yukawa.py`, worst 1.1e-13). The host is the MMD route
on `reference.pq` with the fundamental swapped (`operator_pq`), held to the
Coulomb host at g = 0, to -d/dg of the Yukawa host (Slater) and to the
s-shell closed forms; the kernels are interpreted against it at g = 0.9 and
1.8 (`test_kernel_hgp_f12.py`: worst 7.75 eps of the F12 tower twin Yukawa,
54.3 Slater, bars 16 / 128), every Coulomb HGP DF IR hash unchanged. 18
goldens per backend, each nvcc- and hipcc-compiled with no warning
(`test_emit_hgp_df.py`); **no card ran them**. No libcint oracle.
`(mn|P)`'s HGP twin has a d1 sibling, `hgeri3_` (`gradient/kernel_hgeri3.py`;
`gradients.md`), interpreted and compiled only, and both twins have d2
siblings, `hgd2metric_` / `hgd2eri3_` (`hessian/kernel_hgd2metric.py`,
`hessian/kernel_hgd2eri3.py`; `hessians.md`), interpreted and compiled
only. `(mn|P)`'s raw first
derivatives, uncontracted over an aux block, are `xeri3_`
(`gradient/kernel_xeri3.py`, #692; `gradients.md`), interpreted and
compiled only.
**The DF metric also has a Rys twin, through (g|h), interpreted and
compiled, NOT run on a card** (`docs/implementation/rys_fock.md`, "The DF
metric on Rys", is the one place with the detail):
`eri/density_fit/kernel_rmetric.py`'s `build_rmetric_kernel`
(`rmetric_{lP}{lQ}`), keyed `Target.METRIC` with `engine=Engine.RYS` (slot
`metric.rys`, no lever), a drop-in sibling of `metric_` / `hmetric_` that
fills `kernel_hgp.metric_kernel`'s skeleton (extracted from
`build_hmetric_kernel`, every `hmetric_` golden byte-identical) with the
`N = (lP + lQ)//2 + 1` point Rys rule (`ir.Rys`, `fj_rys<N>`) and
`rys.recurrence.root_loop(..., single_centre=True)` per record pair, `P - A
= Q - C = 0` not spelled (every other Rys golden byte-identical). Reach
`lP + lQ <= 9` (`N <= 5`). `metric_drive` takes `engine=Engine.RYS` with the
rule injected (`rys=`). Ladder `--rys-metric-l [LMAX]` (total L, 0..9, bare
4), never in the bare default nor `KERNEL_GEN_CMD`. Interpreted
(`test_kernel_rmetric.py`, `L > 4` `slow`): every class through (g|h)
within 3.69 eps of the tower twin against the host and 4.26 against the
MMD kernel (and the HGP twin through p), the whole `cc-pvtz-jkfit` set
within 2.6e-14 of `max|M|` against libcint. Nine goldens per backend
(`test_emit_rmetric.py`); **all 30 units compiled warning-free by nvcc
(sm_86) and hipcc (gfx1200)** on a device-less cloud box, 2026-10-30
(60 passed). **Not run on either card**; nothing measured.
**`(mn|P)` also has a Rys twin, compiled by both vendors and run on no
card** (`docs/implementation/rys_fock.md`, "The three-center `(mn|P)` on
Rys", is the one place with the detail): `eri/density_fit/kernel_reri3.py`'s
`build_reri3_kernel` (`reri3_{la}{lb}{lP}`), keyed `Target.ERI3` with
`engine=Engine.RYS` (slot `eri3.rys`, no lever). It is `kernel_hgp`'s
`(mn|P)` skeleton through a seam that module now exposes
(`three_center_kernel`; every `heri3_` golden byte-identical), with the
`N = L // 2 + 1` point Rys rule (`fj_rys<N>`) and its 2D VRR as the
per-aux-record body. The ket is single-centre (`rys.recurrence`'s
`ket_centred`: `QC = 0` not spelled; every other Rys golden
byte-identical). The reach is `la + lb + lP <= 9`. Ladder `--rys-eri3-l`
(total L, bare 4, `0..9`), never in the bare default nor in
`KERNEL_GEN_CMD`. Interpreted (`test_kernel_reri3.py`): every class
through L = 4 against the host (worst 6.62 eps of the tower twin), the s/p
classes against the MMD and HGP kernels, and the whole
`h2o_sto3g_jkfit_3c` tensor through (pp|g) against libcint (3.31e-14 of
max, `slow`). 22 goldens per backend (`test_emit_reri3.py`). **Compiled**
by nvcc 13.0 (`sm_86`) and hipcc (ROCm 7.2.4, `gfx1200`), all 22 units and
the device test's three runner programs, under #92's filter, on a
device-less box. **Not run on either card** (`test_reri3_device.py`
skipped). Nothing measured.
**Both Rys DF twins have F12 twins (#814), interpreted and compiled, no
card** (`docs/implementation/rys_fock.md`, "The F12 twins", is the one
place with the detail): #816's `Operator.YUKAWA` and `Operator.SLATER`
on `Target.METRIC` / `Target.ERI3` at `d = 0`, now on `Engine.RYS` too
(`spec.F12_ENGINES`), `rymetric_` / `rsmetric_` (`kernel_rmetric`) and
`ryeri3_` / `rseri3_` (`kernel_reri3`), the HGP twins' parameters. The
fundamental is Ten-no's `G_m(T, U)`; the Rys rule for its weight is a new
fp64 routine (`rys.roots.roots_weights_f12`, `fj_rys_yukawa<N>` /
`fj_rys_slater<N>`; nodes 3.4e-15, weights `1.1e-14 kappa` against a
40-digit route, `U >= 1e-6`) and a new IR statement, `ir.RysF12`, so every
Coulomb IR and text is byte-identical (a sha256 pin over 74 Rys kernels).
The host is #816's `reference.pq.operator_pq(op, g)`; besides #816's checks
it is held here by Yukawa at `g = 0` to the Coulomb host and libcint, Slater
to a central difference in `g` of Yukawa, and the s-shell `erfc` closed
form. The rule's 40-digit route, `rys.exact.g_exact` (quadrature), meets
#816's `rys.yukawa_exact` (closed forms) to 35 digits.
Interpreted (`test_kernel_rys_f12.py`): every class through L = 4 of both,
both operators, at `g = 1.1` and `2.2`, within 19.50 eps of the tower twin
(bound 64); Yukawa at `g = 0` is the Coulomb kernel bitwise. Ladders
`--rys-metric-l` / `--rys-eri3-l`, every class for all three operators; 8
goldens per backend (`test_emit_rys_f12.py`); **all 310 units compiled**
by nvcc 13.0 (`sm_86`) and hipcc (ROCm 7.2.4, `gfx1200`) under #92's
filter on a device-less box. **No card**, nothing measured. The MMD F12
builders landed beside them (#815), so every engine takes the F12 key.
