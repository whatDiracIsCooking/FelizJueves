# Nuclear Hessians (`derivative_order = 2`)

Moved verbatim from `.claude/CLAUDE.md`, "The state of the tree" (indexed by `../SKILL.md`).

**The first `derivative_order = 2` key: the Coulomb energy's analytic
nuclear Hessian by MMD, run on both cards through (ff), the whole chain
on the card (#690)** (`docs/implementation/hessian.md`
is the one place with the detail; after `experimental/mmd/hessian`):
`spec.DERIVATIVE_ORDERS` is `(0, 1, 2)`, order 2 legal on
`spec.HESSIAN_TARGETS` (`JAB`, then `S`, `T`, `V`, the exchange Hessian
`K` and the DF `METRIC` and `ERI3`, MMD only; `_HESSIAN_REFUSAL` elsewhere) and
order 1 gaining `DQ`, every d0 and d1 key byte-identical. The skeleton
`H[A, k, B, l] = d2 E_J/dR dR` for a fixed `D` (no CPHF response), split
as bra-bra plus bra-ket (the half of `E_J` cancelling both twos):
`hessian/kernel_hjab.py` (`hjab_{la}{lb}`, one thread per bra record, the
twice-applied rule on `kernel_g1e`'s per-axis tables two indices up)
reads `Jp2`, the d0 `[p|q]` of `hjab_pq2_spec` = `(la + 2, lb | lc, ld)`,
and `Jp1[n_atom, 3, ...]`, the d0 `[p|q]` of `hjab_pq1_spec` = `(la + 1,
lb | lc + 1, ld)` run per atom and axis over the derivative kets that
`hessian/kernel_hdq.py` (`hdq_{lc}{ld}`, `D1[6, n_ket, n_q1]`) writes and
the host gathers. Host reference `hessian/host.py` (`coulomb_hessian`,
`absolute=True` its round-off scale), held to finite differences of
`gradient.host.coulomb_gradient` (~6e-9 of `max|H|`), `H = H^T` and
translational invariance (`test_hessian_host.py`); interpreted, `hdq` is
bitwise the host and `hjab` within 16 eps of the absolute twin for every
class through (ff) (worst 0.53 eps, `hjab_33`; f classes on a two-atom
s, p, d, f basis, `SPDF`), every class through `la + lb = 4` in its
other form too, and the whole chain through the interpreted `[p|q]`
within 64 eps (`test_kernel_hessian.py`; L > 4 `slow`). **From `la + lb
= 3` `hjab`, and from `lc + ld = 5` `hdq`, default to a ROLLED form**
(#690; `kernel_hjab.hjab_lowstack` / `kernel_hdq.hdq_lowstack`,
`LOWSTACK_MIN_LSUM` 3 / 5; `lowstack=` forces either; `hessian.md`, "The
rolled `hjab` and `hdq`"): per block row the operated per-axis factors
(`kernel_h1e.operated_value`) and the six first-derivative densities into
a local `HD[6, n_q1]` as rolled loops -- the rolled `hdq` is bitwise the
unrolled one and the host --, `hjab`'s 21 bra-bra sums against `Jp2` per
row, its atom loop with `l`, `k` at run time; same name, parameters,
launch and output, the text below the floors byte-identical. Ladder
`python -m felizjueves.emit --hess-l [LMAX]` (1 bare, 0..3 since #690),
never in the bare default nor in `KERNEL_GEN_CMD`; 12 goldens, every
other ladder unit and the unrolled `hjab_12` / `hjab_22` (`.unrolled`)
pinned in `test/golden/hjab_digests.json` (`test_emit_hess.py`).
**Measured** (`data/measured/hjab.json`, `devtools/measure.sh
hjab-compile`, rule declared before any row: 120 s a unit, frames
RECORDED, NOT GATED; `measure.sh check` holds both floors to the rows):
every class in its default form, the other forms where buildable, and
the 62 `[p|q]` classes the ladder reads (to L = 14), each alone, nvcc
13.0 and hipcc 7.2.4: default `hjab` <= 15.3 s nvcc / 2.0 s hipcc, `hdq`
<= 4.5 / 5.9 s, `[p|q]` <= 28 s (`pq_L14_p7_q7`) / 54 s
(`pq_L14_p8_q6`); worst frames `hjab_33` 20,528 B (`sm_86`) / 16,624 B
(`gfx1200`), `pq_L14_p7_q7` 28,224 B; the unrolled `hjab_12` 22,056 B and
`hdq_23` 20,096 B set the floors, the unrolled `hjab_22` / `hdq_33` killed
at 120 s on `sm_86`. **On both cards per class** (`test_hess_j_device.py`,
generator `test/hess_driver.py` with its OUT `D1` for `hdq`, 2026-10-31):
`hdq` and `hjab` for every ordered class (ss)–(ff) in the default form,
`hdq` in the other form but (ff), `hjab` in the other form through `la +
lb = 3`, and the whole H₂O/STO-3G `H` (`slow`), against the host with the
host's `J`s, 58 passed per card; `hdq` worst 7.28e-16 of `max|D1|`
(`hdq_32`, rolled, both cards), `hjab` 1.16e-16 of the absolute twin
(`hjab_33`, rolled, both cards), the unrolled ones 7.16e-17, the whole
H₂O/STO-3G 9.28e-17. **The whole chain on the
card** (#690, `test_hjab_chain_ondevice.py`; `hess_driver.hdq_on_card`,
`gather_dkets`, `hjab_tail` on `plan_driver.driver`'s `tail=` slot, the
plan raised by two with `grad_driver.raised_plan(plan, 2)`): `DQ` and
`hdq` on the card, `D_q` / `Dmax` and `D1` read back (the J chain's sort
and the design's gather are the host's), then one runner process -- the
`Jp2` `[p|q]` launches, the `Jp1` `[p|q]` launches into each `(C, l)` slab
of `jp1_<L>` (a `Ref`), the `hjab`s reading both where they lie -- against
LIBCINT on H₂O over data/basis/'s STO-3G and cc-pVDZ (the numeric goldens
`hjab_h2o_*_bse`, `oracle.numeric`'s `jab.d2`: `int2e_ipip1` / `_ipvip1`
/ `_ip1ip2` `_cart` in J's pairing, with their absolute twins
`hjab_h2o_*_bse_abs` as the scale) and against the host on H₂ and on `SF`
(two atoms, an s of two primitives and an f each: `hjab_33`, `[p|q]` to L
= 14), at `1e-14` of the reference's twin, stated before any run (a d2
E_J cancels to 1/650-1/1800 of libcint's twin; libcint's own
translational residual is 1.1e-12 of `max|H|`): 4 passed per card
(2026-10-31); worst H₂O/cc-pVDZ 2.9e-15 / 3.1e-15 of the twin (1.9e-12 /
2.0e-12 of `max|H|`, RTX 3080 / RX 9060 XT), H₂O/STO-3G 7.9e-16 /
7.4e-16, `SF` 5.2e-17 / 5.1e-17; the driver compile of `SF` 99 s (nvcc) /
183 s (hipcc), every unit in it alone under 120 s. The host meets the
STO-3G golden at 6.7e-16 of its twin (`slow`). H₂O/cc-pVDZ and `SF` are
`high_l` (`[p|q]` above L = 8): off both kernel-tier selections, run by
hand. No response term (the exchange Hessian: below), no whole RHF
Hessian, no clock.
**Beside it, the one-electron Hessians of `S`, `T` and `V` at d2,
run on both cards through (dd)** (`hessian.md`, "The one-electron Hessians"; the spike's
one-electron half): `HESSIAN_TARGETS` also holds `S`, `T`, `V` (MMD only).
A d2 kernel writes `H[A, k, B, l] += SUM_mn M_mn d2X_mn/dR_{A,k} dR_{B,l}`,
the rule applied twice on ONE pair (`dA dA f_i = 4a^2 f_{i+2} - 2a(2i+1) f_i
+ i(i-1) f_{i-2}`, `dA dB` the rule on each index) on `axis_tables_fragment`
two indices above the class (`T`'s ket four): `hessian/kernel_h1e.py`
(`d2s_`, `d2t_`, `d2v_{la}{lb}` -- not `hs_`, the HGP one-electron
ladder's names -- `kernel_g1e`'s record head, weights and parameter block
reused, the one OUT `H[n_atom, 3, n_atom, 3]`, 21 components per record as
an operator per axis (`axis_ops`), 36 `AtomicAdd`s; `d2v` with the Hermite
densities once per record and, per nucleus, `[t]^(0)` from
`kernel_v.v_plan((la, lb + 2))`, the centre-nucleus and nucleus-nucleus
terms as 45 more atomics). Host reference `hessian/host_1e.py`
(`overlap_hessian`, `kinetic_hessian`, `potential_hessian`, on
`gradient.host`'s sweep, `E_nuc`'s being `hessian.host`'s), by another
route (each 3-D Cartesian differentiated as a list of moved Cartesians,
the spike's), with an `absolute=True` twin: held to central finite
differences of `gradient.host` (~3e-9 to 8e-9 of `max|H|`, gate 1e-7;
`test_hessian_host_1e.py`, cc-pVDZ `slow`), translational invariance
(1e-10; `T`'s O 1s blocks cancel to 4.5e-12) and symmetry; interpreted,
`kernel_h1e` within 16 eps (measured <= 0.35) of the absolute twin for
every ordered class through (ff) on HF/cc-pVTZ (`test_kernel_h1e.py`,
L + 2 > 4 `slow`). Ladder `python -m felizjueves.emit --hess-one-e-l
[LMAX]` (2 bare, 0..3), never in the bare default nor in
`KERNEL_GEN_CMD`; 18 goldens per backend plus `d2v_33`
(`test_emit_hess_1e.py`). **From `la + lb = 4` `d2v` defaults to a
low-stack form** (`build_h1e_kernel(cls)` picks it when
`kernel_h1e.h1e_lowstack(cls)`: `V`'s Hermite order `la + lb + 2 >=
kernel_v.LOWSTACK_MIN_LSUM`; `lowstack=` forces either form). Name, parameters, launch and `H` contract are the same.
It forms no Hermite density: per nucleus `[t]^(0)` goes into a local `R`,
and per block row each axis's operated factors `F{op}[d, t]` (bitwise
the unrolled pooled locals) and the 28 contractions are loops, so the
text is 115 KB at (dd) and 161 KB at (ff), against 1.08 MB and 4.9 MB.
Every default unit through (ff) is under the 512 KiB cap (asserted). By
clang 18's PTX depot the frame is 7.4 / 12.9 KB, mostly the shared
`(la + 2, lb + 2)` axis tables; the unrolled form holds 14 / 30 KB of
densities live across the nucleus loop. Interpreted, within 0.27 eps of
the absolute twin for every ordered class through (ff), and every class
is held in both forms. Below the rule the text is byte-identical; the
unrolled `d2v_22` is pinned by its old digest (`d2v_22.unrolled`) in
`test/golden/hessian_digests.json`. Neither form is measured.
**`d2s` / `d2t` have an opt-in low-stack form** (#1263, `lowstack=True`;
the default stays the unrolled text, byte for byte): `t = 0` tables only
(`e_fragment.axis_overlap_tables_fragment`), the weights into `W`, and per
block row the operated `S` (and `K`) factors and the 21 components as
loops, every term and sum in the unrolled order, so **bitwise** the
unrolled form for every ordered class through (ff), interpreted
(`test_kernel_h1e.py`). nvcc- and hipcc-compiled at (dd) and (ff)
(`test_emit_hess_1e.py`); off the goldens. `sm_86` stack read off a
FreeBreakfast build: `d2t_33` 23,192 -> 1,952 B, `d2t_23` 16,400 -> 1,440
B, `d2s_33` 9,544 -> 1,664 B (the unrolled forms' stack is spill of the
pooled factors, not the tables). FreeBreakfast selects it past 8 KiB
(FreeBreakfast#1263); not run on a card here, not timed.
**On both cards, in the unrolled form** (before the low-stack `d2v`) (`test_hess_device.py`, generator `test/hess_driver.py`, on the shared runner since #659, which ran on both cards on 2026-10-30):
H₂O/STO-3G and cc-pVDZ (`slow`), against the host, 6 passed per card;
worst 1.57e-16 (RTX 3080) and 2.30e-16 (RX 9060 XT) of the absolute twin,
`d2v` on cc-pVDZ. Nothing above (dd) on a card, nothing measured; the low-stack `d2v` has not run on a card (clang 18's CUDA front end passed `d2v_22` / `d2v_33`, a proxy).
The low-stack `d2v` has **opt-in COMPACT tables** (#1265, `compact=True`):
`t <= i + j` stored, **bitwise** the dense low-stack form for every ordered
class through (ff), interpreted; nvcc- and hipcc-compiled at (dd) and (ff);
stand-alone `sm_86` `d2v_33` 17,216 -> 13,024 B; timed on the RX 9060 XT
only, 0.98-1.08x the dense form (slower at (dd), (ff)).
**The dipole and quadrupole Hessians are generated, interpreted and
compiled by nvcc and hipcc, on no card** (`hessian.md`, "The dipole and
quadrupole Hessians"): `Target.DIPOLE` and `QUADRUPOLE` join
`spec.HESSIAN_TARGETS` (MMD; the HGP twins below).
`hessian/kernel_d2mu.py` (`d2mu_`, `d2quad_{la}{lb}`): `H[c, A, k, B, l]
+= SUM_mn M_mn d2MU^c_mn/dR_{A,k} dR_{B,l}` per component (3, or the six
raw second moments in `kernel_mu`'s order) about a FIXED origin `C` (no
operator term; centre-centre blocks only, as `d2s`), `kernel_gmu`'s
moment factor `F^n_ij` under `kernel_h1e.operated`'s rule on tables two
indices up, `36 n_comp` atomics, `C` and `q` runtime scalars, `H[n_comp,
n_atom, 3, n_atom, 3]` zeroed by the caller. Host
`hessian.host_1e.multipole_hessian` (moved Cartesians), held to central
differences of `gradient.host.multipole_gradient` (itself held to
libcint's `int1e_irp` / `int1e_irrp`) and to the origin shift through the
d1 hosts on H₂O/STO-3G (`test_kernel_d2mu.py`). Interpreted, every
ordered class (ss)-(ff) on HF/cc-pVTZ and the whole H₂O/STO-3G Hessian
within 16 eps (measured <= 0.27) of the absolute twin. Ladder `python -m
felizjueves.emit --hess-mu-l [LMAX]` (2 bare, 0..3), never in the bare
default nor `KERNEL_GEN_CMD`; 12 goldens per backend (ss)-(dd)
(`test_emit_hess_mu.py`). Every unit through (ff)
compiled warning-free by nvcc (sm_86) and hipcc (gfx1200) (the 40 `cuda` /
`hip` cases, 2026-11-08, a device-less cloud container). No device
harness, no card, nothing measured; no libcint d2 witness directly.
**Their HGP twins are generated, interpreted and compiled by nvcc and
hipcc, on no card** (`hessian.md`, "The dipole and quadrupole Hessians on
HGP"): `(DIPOLE, HGP)` and `(QUADRUPOLE, HGP)` are
`spec.HESSIAN_OFF_NATIVE`, the first d2 key off its native engine
(`dipole/d2/(la,lb)/b1/dipole.hgp/literal`). `hessian/kernel_hd2mu.py`
(`hd2mu_`, `hd2quad_{la}{lb}`): the same contraction on `hgquad_`'s route
-- the operator moved onto the ket as overlaps with `BC = B - C`, the
derivative rule applied twice to the Gaussian first, six contracted tables
(1, 2 alpha, 2 beta, 4 alpha^2, 4 beta^2, 4 alpha beta) each with its own
HRR, one overlap VRR to `la + lb + e + 2` per primitive pair, one thread
per shell pair, `36 n_comp` atomics per shell pair. Interpreted, every
ordered class (ss)-(ff) on HF/cc-pVTZ against the host and against
`d2mu_` / `d2quad_` within 16 eps of the absolute twin (measured <= 6.0,
`hd2quad_32`), the whole H₂O/STO-3G and CO/cc-pVTZ (`slow`) Hessians,
their symmetry and the origin shift (`test_kernel_hd2mu.py`). Ladder
`--hgp-hess-mu-l [LMAX]` (2 bare, 0..3), never in the bare default nor
`KERNEL_GEN_CMD`; 6 goldens per backend (ss) (sp) (pp)
(`test_emit_hd2mu.py`). Every unit through (ff) compiled warning-free by nvcc (sm_86) and hipcc (gfx1200) (the 40 `cuda` / `hip` cases, 2026-11-09, a device-less cloud container). Unrolled only: `hd2quad_33` is ~4.3 MB
of CUDA source. No device harness, no card, nothing measured.
**`S`, `T` and `V` at d2 on HGP too: generated, interpreted through (ff)
and nvcc- and hipcc-compiled through (ff), on no card** (`hessian.md`, "The
one-electron Hessians on HGP"): `spec.HESSIAN_OFF_NATIVE` makes `(S, HGP)`,
`(T, HGP)`, `(V, HGP)` legal at d2 (keys `overlap/d2/(la,lb)/b1/s.hgp/literal`
and the `t.hgp`, `v.hgp` twins, beside the moments' `hd2mu_`; every other
non-native d2 still refused).
`hessian/kernel_hgd2.py` (`hgd2s_`, `hgd2t_`, `hgd2v_{la}{lb}`; not `hs_`,
the d0 HGP ladder's, nor MMD's `d2s_`) writes `kernel_h1e`'s `H[A, k, B, l]
+= SUM_mn M_mn d2X_mn/dR dR` on the d1 HGP kernels' route (`hgs_`, `hgt_`,
`ghv_`): the rule applied twice, symbolically (`_second`), one contracted
table per weight `(2 alpha)^p (2 beta)^q beta^n` some term reads, each its
own HRR on contracted values over ONE VRR per record; one thread per
contracted shell pair, `gradient.host.pair_records`' staging, `kernel_g1e`'s
weights. `S` and `T` by translational invariance (the six `dA dA`, added
`+` to `AA`/`BB` and `-` to `AB`/`BA`, 36 atomics a pair; `T` is
`hgt_`'s kinetic combination of the `beta^n` tables); `V` per nucleus
(the record loop inside it, `ghv_`'s reason): the 21 centre-centre sums,
the nucleus blocks by `dC = -(dA + dB)` per nucleus (45 atomics a
nucleus), the centre blocks accumulated and added once (36). Interpreted
(`test_kernel_hgd2.py`, L + 2 > 4 `slow`): every ordered class (ss)–(ff)
on HF/cc-pVTZ against `host_1e` and against `d2s_`/`d2t_`/`d2v_`, worst
2.02 eps of the absolute twin (`hgd2t_30`; `S` <= 0.57, `V` <= 0.22), gate
16; the whole H₂O/STO-3G and CO/cc-pVTZ (`slow`) within 0.18 / 0.08 eps,
`H = H^T` and invariance. Ladder `--hgp-hess-l [LMAX]` (1 bare, 0..3),
never in the bare default nor `KERNEL_GEN_CMD`; 9 goldens per backend
(ss)–(pp) (`test_emit_hgp_hess.py`). All 30 units through (ff) compiled
warning-free by nvcc 13.0 (sm_86) and hipcc 7.2.4 (gfx1200) (60 `cuda` /
`hip` cases, 2026-11-09, a device-less cloud container). Unrolled at every
class, no low-stack form: one ptxas reading (not a stored row) gives
`hgd2t_33` 21,656 B and `hgd2v_33` 19,200 B of `sm_86` stack, 13 / 12 s of
nvcc, ~1 MB of CUDA each. No device harness, no card, nothing measured.
**The exchange
energy's Hessian too, through (ff|ff), on both cards (#691)** (`hessian.md`, "The
exchange Hessian"): `Target.K` joins `spec.HESSIAN_TARGETS`, a d2 K key in
K's pairing (`coulomb/d2/(la,lc|lb,ld)/b1/k/literal`).
`hessian/kernel_hkx.py` (`hkx_{la}{lc}_{lb}{ld}`) is ONE kernel per K
class writing both terms (`D_ab D_cd` straddles bra and ket, so no
derivative density exists to precompute): `kernel_gk`'s mapping, one warp
per bra record, no screen, the plan of the d0 K class with the bra raised
by two (`hkx_pq_spec`); the ket's atom varies across lanes, so the host
groups each class's kets by atom pair
(`hessian.host.exchange_hessian_records`: `seg_start`, `seg_b`, `seg_d`;
`bra_pairs=` / `ket_pairs=` keep part of a class, #691) and the kernel
walks the segments serially, 36 warp reductions and atomics each. Two
forms: the UNROLLED one (the bra derivatives as shifted rows composed by
the rule, `_derivative_terms`, folded once each and digested) for the 11
s, p classes below `LOWSTACK_MIN_L = 3`, and from it and for every d or f
class the ROLLED one (#691, `hkx_lowstack`; `lowstack=` forces either,
the unrolled only with every `l <= 1`): `kernel_gk`'s #618 shape two
orders up -- compact per-axis tables `(la + 2, lc + 2)` / `(lb + 1, ld +
1)`, `[r]^(0)` into a local `R`, `I` then each `J{Y}{l}` into one local --
with the derivative AXES as run-time loops too (unit vectors as I32
locals, accumulators `BB[27]` / `BK[36]`), so a unit is the recurrence
plus 25 rolled sums (147 KB at `(pp|ps)`, 361 KB at `(ff|ff)`); a first
draft with the components unrolled in Python took 75-90 s of nvcc a unit
and was discarded. The floor is measured: the unrolled `(pp|ps)` is 17 KB
of `sm_86` stack, `(pp|pp)` 34 KB and 69 s. Host reference
`hessian.host.exchange_hessian`, held to finite differences of
`gradient.host.exchange_gradient` (5.7e-9 of `max|H|`), `H = H^T` and
invariance (`test_hessian_host.py`), and on H₂O/STO-3G to LIBCINT through
the numeric golden `hkx_h2o_sto3g_bse` (4.5e-13 of `max|H|`, `slow`;
`oracle.numeric`'s `k.d2`: `int2e_ipip1` / `_ipvip1` / `_ip1ip2` `_cart`
contracted with `D (x) D`, STO-3G and cc-pVDZ entries). Interpreted
(`test_kernel_hkx.py`, L + 2 > 4 `slow`): every s, p class in both
forms (~1 eps of the absolute twin unrolled), every class with a d shell
and none above (65) and the f witnesses `(ff|ff)`, `(fs|fs)`, `(fd|pd)`
rolled on a three-atom basis, one bra and one ket pair (<= ~0.4 eps).
Ladder `--hess-k-l [LMAX]` (1 bare, 0..3), never in the bare default nor
in `KERNEL_GEN_CMD`; 12 goldens a backend (the 11 unrolled s, p, one
rolled `hkx_11_10`) and 249 digests a backend (every other default unit,
and the five pre-#691 unrolled s, p texts as `<name>.unrolled`)
(`test_emit_hess_k.py`, `test/golden/hkx_digests.json`). **Compiled**:
all 256 default units and the 16 s, p in their other form, nvcc 13.0
(`sm_86`) and hipcc 7.2.4 (`gfx1200`), each alone, no warning in
generated text; `data/measured/hkx.json` (`devtools/measure.sh
hkx-compile`, rule declared before any row: 120 s a unit; frames
RECORDED, NOT GATED): every default unit <= 4.9 s of nvcc and <= 7.5 s of
hipcc, worst frame `hkx_33_33` 19,984 B (`sm_86`) / 16,864 B
(`gfx1200`), 19 / 3 default units over 14 KB, all `l = 3`. **On both
cards** (`test_hkx_device.py`, `hess_driver.hkx_launches`, 2026-10-31):
all 256 classes on a three-atom s, p, d, f basis (one bra pair, two ket
segments) against the host, worst 1.03e-16 of the absolute twin on each
card; the five s, p classes from the floor rolled against unrolled
(<= 6.5e-17); and H₂O/STO-3G and cc-pVDZ whole against the libcint
goldens at 1e-12 of `max|H|`: 1.8e-13 / 8.4e-13 (RTX 3080), 3.3e-13 /
9.3e-13 (RX 9060 XT) -- a thin margin, the runs of one card differing by
up to 3.9e-13 (the O s exponents' `(2 alpha)^2`, cancelling); 263 passed
per card. With six xdist workers on the RTX 3080 `hkx_33_32` /
`hkx_33_33` (~20 KB of stack, ~2 GB reserved a launch) failed to launch
(out of memory) and passed alone: run the `high_l` cases with at most two
workers. No response term, no whole RHF Hessian, no clock measured, no
screen.
**Its spherical twin `sshkx_` compiled through (gg|gg), interpreted
through (gd|gd), on no card** (#802 part 2; `hessian.md`, "The spherical input
(`sshkx_`, #802 part 2)"): `build_hkx_kernel(cls, spherical=True)`, the
rolled form over a density in real solid harmonics
(`kernel_eri3.aux_harmonics`), each ket record's straddling blocks `Dab`,
`Dcd` carried to Cartesians by `kernel_gk._sph_blocks`, the rest the
rolled body; the Cartesian `hkx_` text unchanged. Option (a) only
(bra-bra + bra-ket over ordered quartets); option (b) and the d2 choice
are #807. Interpreted (`test_kernel_hkx_spherical.py`): against the rolled
`hkx_` over `Cᵀ Ms C` (each `l <= 2`, and nine g classes to (gd|gd),
`slow`; (gg|gg) did not finish interpreted in two hours, so it is not
run), against `host.exchange_hessian` at every class with L <= 4 on
a three-atom s-g basis, and the nine g classes of a g/s/s molecule summed
against libcint's `int2e_ipip1` / `_ipvip1` / `_ip1ip2` (`oracle`,
`slow`): 1.0e-14 of `max|H|`, gate 1e-12; `H = Hᵀ` and `SUM_A H = 0` to
2.8e-19 / 6.7e-18 of the twin. Ladder `--hess-k-sph-l` (0..4, bare 2),
never in the bare default nor `KERNEL_GEN_CMD`. **Measured**
(`data/measured/hkx_g.json`, `devtools/measure.sh hkx-g-compile`, rule
declared before any row: 300 s a unit, 41,120 B on both arches): all 625
units admissible on nvcc 13.0 `sm_86` and hipcc 7.2.4 `gfx1200`
(`SPH_REFUSED` empty); worst `sshkx_44_44` 40,752 B (368 B under the bar)
/ 33,904 B, every unit under 13 s. No card, no clock (#807).
**The exchange derivative matrix `K^X` at d1, interpreted through (dd|dd)
and at f, compiled through (ff|ff), every class through (ff|ff) and the
three H₂O witnesses run on the RX 9060 XT; not run on the RTX 3080**
(#689; `hessian.md`, "The
exchange derivative matrix"): the exchange part of the CPHF right-hand
side's `F^x`, `K^X_ab = SUM_cd D_cd d(ac|bd)/dR_X` as an AO matrix. Two
d1-only targets (`spec.D1_ONLY_TARGETS`), `Target.KX1` (ip1, the
derivative on the matrix index, every atom in one launch) and
`Target.KXC` (the contracted index, one launch per atom with the bra
records whose `c` sits on it), keys `coulomb/d1/(la,lc|lb,ld)/b1/kx1/literal`
and `.../kxc/...`; one builder, `hessian/kernel_kx.py`
(`kx1_` / `kxc_{la}{lc}_{lb}{ld}`), `gk`'s mapping and plan in its rolled
form only, scattering `X[3, n_ao, n_ao]` by `AtomicAdd` per `b` row, no
warp reduction; the caller assembles `K^X = P_X K1 + (P_X K1)^T + KC_X +
KC_X^T`. Host reference `hessian/host_kx.py`, held to PySCF
(`test_hessian_host_kx.py`, `slow`): `K1` to the gradient fixtures'
`vk1` (8.3e-14 at H₂O/cc-pVDZ) and whole `K^X` per atom to
`test/oracle/k_deriv/*_kx.json`, `make_h1`'s exchange part (1.5e-13 at
cc-pVDZ; H₂O/STO-3G and its d case too), to finite differences of
`exchange_matrix`, and `SUM_X K^X = 0`. Interpreted, both forms within 16
eps of the host's absolute twin per class, every class through (dd|dd)
and (ff|ff), (fs|fs), (fd|pd) (`test_kernel_kx.py`, L + 1 > 4 `slow`).
Ladder `--hess-kx-l [LMAX]` (1 bare, 0..3), never in the bare default nor
in `KERNEL_GEN_CMD`; 14 goldens plus 498 digests a backend
(`test_emit_hess_kx.py`, `test/golden/kx_digests.json`), the goldens and
(ff|ff) compiled by nvcc and hipcc. The frame of all 512 units on both
arches is in `data/measured/kx.json` (`devtools/measure.sh kx-compile`,
compiler only): all admissible under the declared 14,000 B / 30 s, worst
`kx1_33_33` at 9,824 B (`sm_86`) and 10,192 B (`gfx1200`), slowest
compile 5.6 s. On a card (`test_kx_device.py`, driver
`hess_driver.kx_launches`, one OUT `X[3, n_ao, n_ao]`): every class
through (ff|ff) in both forms (512 programs) on test_hkx_device.py's
three-atom `TRI_SPDF`, one bra pair against two ket pairs, held to the
host within `DEV_TOL = 1e-14` of the absolute twin (`slow` above L + 1 =
4, `high_l` from L = 8); and H₂O over STO-3G, its d case and cc-pVDZ,
every class of the basis: `K1` to the fixture's `vk1`, `K^X` per atom
(`kxc_` launched once per atom) to `make_h1`'s exchange part, both within
`1e-12` of `max|PySCF|`, and `SUM_X K^X = 0`. Ran on the **RX 9060 XT
only** (2026-10-31: 512/512 classes, witnesses at most 2.0e-16 of the twin,
runs bit-identical; `K1` within 7.5e-15 and `K^X` within 5.9e-14 of
`max|PySCF|` at cc-pVDZ, `SUM_X K^X` 7.3e-15 of `max|K1|`); the RTX 3080 was lost to this container
(NVML "Unknown Error"), so its launch of every class is still owed:
`pytest -m "cuda and gpu" test/test_kx_device.py -n 2`. `J^X` (#688)
and `h^x` (#687) are host- and compile-side only (their own entries).
**The DF metric's Hessian too, through (i|i), interpreted, nvcc- and
hipcc-compiled, and run on both cards against the host (#694)**
(`hessian.md`, "The DF metric Hessian"): `Target.METRIC` joins
`spec.HESSIAN_TARGETS` (MMD only; `metric.hgp` refuses d2), a
d2 key `coulomb/d2/(lP,lQ)/b1/metric/literal`, every d0 and d1 key
byte-identical. `hessian/kernel_d2metric.py` (`d2metric_{lP}{lQ}`, not
`hmetric_`, the HGP metric's) writes `H[A, k, B, l] += SUM_PQ W_PQ
d2(P|Q)/dR dR` for any `W` (DF-J's metric term passes `-1/2 d d^T`,
skeleton only) by the Hermite shift twice: `h_kl = SUM E^P E^Q (-1)^|tau|
[t + tau + 1_k + 1_l]^(0)` (six, `h` symmetric), `+h` on the two
same-centre blocks and `-h` on the mixed ones, 36 `AtomicAdd`s per pair;
`kernel_gmetric`'s mapping, parameters (`H[n_atom, 3, n_atom, 3]` for
`G`), weighted bra density and tower, the latter the plan of `(lP + 2, 0 |
lQ, 0)` cut to the live targets. Host reference `hessian/host_df.py`
(`metric_hessian`, `absolute=True` its twin) by another route,
`host_1e`'s moved Cartesians on the single-center `E`, held to central
finite differences of `gradient.host_df.metric_gradient` (~2.5e-9 of
`max|H|`), `H = H^T` and invariance (`test_hessian_host_df.py`; s/p fast,
d and f/g `slow`); interpreted, every class `lP + lQ <= 4` within 0.17 eps
of the absolute twin, gate 16 (`test_kernel_d2metric.py`, `lP + lQ + 2 >
4` `slow`; launches `test/df_grad_launch.run_d2metric`). **#694 raised
it to the d1 DF ladder's reach**: ladder `--hess-metric-l [AUXMAX]`, now
the aux `l` per shell (2 bare, 6 units; 0..6), never in the bare default
nor in `KERNEL_GEN_CMD`; the 9 goldens per backend unchanged, the other 19
classes through (i|i) pinned by digest (`test_emit_d2metric.py`,
`test/golden/d2metric_digests.json`). A LOW-STACK form (`kernel_gmetric`'s
one order up) is the default from `lP + lQ >= LOWSTACK_MIN_L = 9`, the
floor measured (`devtools/measure.sh d2-df-lowstack-compile`,
`data/measured/d2_df_lowstack.json`, rule declared before any row; the
unrolled (d|i) is 19,216 B of `sm_86` stack). Interpreted, every class
`lP <= lQ <= 6` in its default form, every class below the floor forced
low-stack and (d|i), (g|h) forced unrolled, within 0.34 eps of the twin
(`test_kernel_d2_df_ladder.py`, 52 cases). **nvcc 13.0 (`sm_86`) compiles
all 28 units** (#92's filter, 2026-10-30, a device-less container); every
low-stack frame is <= 9,200 B and <= 1.9 s of nvcc; **hipcc 7.2.4
(`gfx1200`) compiles all 28 too**, frames <= 9,744 B. A device test and driver are written
(`test_hess_df_device.py`, `hess_driver.d2metric_launches`: H₂O/cc-pVDZ
against cc-pVDZ-JKFIT with DF-J's `W`, and the d1 ladder's aux-i system per
aux `l`), and **ran on both cards** (RTX 3080 and RX 9060 XT,
2026-10-31): H₂O's 10 classes through (f|f) and all 28 classes through
(i|i) on the aux-i system, default forms, within 9.0e-18 of the twin
(bound 1e-14); the ladder's runs bit-identical. No `d` response, no
assembled DF-J Hessian, no clock measured.
**The three-center DF integral's Hessian too, through (ff|i), interpreted,
nvcc- and hipcc-compiled, and run on both cards against the host (#694)** (`hessian.md`, "The three-center DF Hessian"): `Target.ERI3` joins
`spec.HESSIAN_TARGETS` (MMD only), a d2 key
`coulomb/d2/(la,lb|lP)/b1/eri3/literal`. `hessian/kernel_d2eri3.py`
(`d2eri3_{la}{lb}{lP}`, not `heri3_`: the HGP `(mn|P)`'s) writes
`H[X, k, Y, l] += SUM_mnP Gam_mnP d2(mn|P)/dR dR` over the three centres:
`A` and `B` by the Cartesian rule twice on per-axis `E` two indices up
(`kernel_h1e.axis_ops` / `operated`), the aux `C` by the Hermite shift
twice (`[r + 1_k + 1_l]^(0)`, the tower of the J quartet `(la + 2, lb |
lP, 0)`); `kernel_geri3`'s mapping, parameters (`H` for `G`) and weights
(`cell_weights`, made public, its text byte-identical), 45 accumulators
and 81 atomics per cell. Host reference `hessian/host_eri3.py`
(`eri3_hessian`, `absolute=True` its round-off twin) by another route on
every centre (`host_1e`'s moved 3-D Cartesians, the aux one included),
held to finite differences of `gradient.host_df.eri3_gradient` (4.8e-9
of `max|H|`), invariance and symmetry (`test_hessian_host_eri3.py`, H₂O
against JKFIT s, p `slow`); interpreted, every class `la + lb + lP <= 4`
within 16 eps of the twin (measured <= 0.40) and the whole H₂O/STO-3G
(`test_kernel_d2eri3.py`, L + 2 > 4 `slow`). **#694 raised it to the d1
DF ladder's reach**: ladder `--hess-eri3-l [LMAX] [--hess-eri3-aux-l
AUXMAX]`, split as `--grad-df-l` (orbital 1 and aux 2 bare, 9 units;
0..3 and 0..6), never in the bare default nor in `KERNEL_GEN_CMD`; 7
goldens per backend unchanged, every other class of the old and new
ladders (71 in all) pinned by digest in its default form, the 15 old L = 3
and 4 unrolled digests kept as `<name>.unrolled` (`test_emit_d2eri3.py`).
A LOW-STACK form (`kernel_geri3`'s, with the low-stack `d2v`'s operated
factors and rolled contractions, `kernel_h1e.operated_value` / `rolled`,
made public with the `d2v` text unchanged) is the default from `la + lb +
lP >= LOWSTACK_MIN_L = 3`, the floor measured (same sweep; the unrolled
(sp|d) is 14,768 B, (pp|p) 20,280 B). Its frames are RECORDED, NOT GATED
(declared before any row): the bra tables two indices up are 9.5 KB alone
at (ff|.), and 19 units exceed #606's 14 KB, worst (ff|i) at 24,544 B
with 8 KB of spill. Every unit compiles in <= 29 s. Interpreted, every
class of the ladder in its default form, every class below the floor
forced low-stack and (sp|d), (pp|p) forced unrolled, within 16 eps of
the host's twin (`test_kernel_d2_df_ladder.py`, 79 cases; worst printed
0.49 eps, `d2eri3_010`). **nvcc 13.0 (`sm_86`) compiles all
71 pinned units** (#92's filter, 2026-10-30), **and so does hipcc 7.2.4
(`gfx1200`)**, worst low-stack scratch 20,640 B (9 units over 14 KB). A device test and driver are written (`test_hess_df_device.py`,
`hess_driver.d2eri3_launches`), and **ran on both cards** (RTX 3080 and
RX 9060 XT, 2026-10-31): H₂O's 24 classes through (dd|f) and all 70
classes through (ff|i) on the aux-i system, default forms (the over-14-KB
low-stack frames included), within 1.2e-17 of the twin (bound 1e-14). No
assembled DF-J Hessian (with `d2metric_` and `d`'s response), no clock
measured. **COMPACT bra tables, opt-in** (#1263, `compact=True`, the
low-stack form only): `t <= i + j` stored (`kernel_gk.tables_fragment` /
`compact_index`, 216 doubles a side at (ff|.) against 396), **bitwise** the
dense low-stack form for every class of the ladder, interpreted
(`test_kernel_d2_df_ladder.py`); nvcc- and hipcc-compiled at (dd|f) and
(ff|i) (`test_emit_d2eri3.py`); off the goldens and digests. `sm_86` stack
read off a FreeBreakfast build: (ff|i) 22,560 -> 18,912 B, (df|i) 18,128
-> 15,280 B; the rest at (ff|i) is mostly the per-lane tower `R` (680
doubles) and `U`. FreeBreakfast selects it past 8 KiB
(FreeBreakfast#1263); not run on a card here, not timed.
**A WARP-SHARED TOWER, opt-in** (#1265, `shared=True`, the low-stack form
only): bra tables and `R` in shared memory, formed once per bra record /
record pair (phases of `shared_slots` aux records), the lanes on the same
items in the same order as #632's mapping, so **bitwise** the per-item form
for every ladder class and contracted cells, interpreted; nvcc- and
hipcc-compiled at (dd|f) and (ff|i); stand-alone `sm_86` (ff|i) 18,880 ->
9,896 B. **Timed on the RX 9060 XT only** (FreeBreakfast#1265): faster or
level from lP = 3 up and at cc-pVDZ/JKFIT's (dd|.), 1.4-2.1x slower at
lP <= 2 of (pf), (dd), (df) with contracted aux; RTX 3080 not timed.
**SPANNING WINDOWS, opt-in** (#1346, `span=True`, over compact tables):
the warp-shared tower with its phases in item space -- windows of 32
consecutive items spanning pairs and up to 2 bra records, the bra tables
formed an axis a lane, the towers a pair a lane, into shared slots -- so
**bitwise** the per-item form for every ladder class and contracted cells
with straddling and cut windows, interpreted; nvcc- and hipcc-compiled at
(dd|f) and (ff|i). **Timed on the RX 9060 XT only** (FreeBreakfast#1346):
0.75-0.99x the per-item form at (sf|h,i), (ff|*) and most of
lP >= 3, 1.09-1.65x at lP <= 2 of (pf), (dd), (df) with contracted aux;
FreeBreakfast takes it at 15 classes; RTX 3080 not timed.
**A RECORD PAIR A LANE, by class** (FreeBreakfast#2541,
`d2eri3_pair_lane`: `la >= 1` or `lb = 0`, the per-item form only;
`pair_lane=` forces either): a cell of at least `blockDim.y` (bra record,
aux record) pairs gives each lane whole pairs, the bra tables and tower
formed once and `q`, `a` looped in the lane; a cell of fewer takes the
per-item items; both in one kernel. The per-item form **to rounding**
(not bitwise: another order), interpreted at (pp|s), (pp|p), (pd|p) on
cells on both sides of the threshold
(`test_kernel_eri3_deriv_spherical.py`); the d2eri3 and ssd2eri3 digests
of those classes moved, the goldens did not. **Timed on the RTX 3080
only** (FreeBreakfast#2541, `ssd2eri3_`, the split pass): ZnH2 25.7 ->
18.1 s, Zn(gly)2 152.7 -> 103.1 s, gly5 17.7 -> 17.1 s; `la = 0 < lb`
lost 1.20-1.25x on gly5 paired, so it keeps the per-item form. Stack
1.3-1.7x the per-item form's. nvcc 13.0 (`sm_86`) and hipcc
(`gfx1200`) compiled `ssd2eri3_` (ss|s), (pp|s), (pp|d), (pd|d), (pd|g),
(dd|d), (df|i), (ff|i) warning-free (2026-12-04), the rest of the ladder
not recompiled here; not run on a card from this tree.
**Its third and fourth nuclear derivatives too, `d3eri3_` / `d4eri3_`,
low-stack only, any class: interpreted at low L, nvcc- and
hipcc-compiled through (ff|i), on no card** (`hessian.md`, "The three-center DF
third and fourth derivatives"): `spec.DERIVATIVE_ORDERS` is `(0, 1, 2, 3,
4)`, orders 3 and 4 legal on `spec.HIGHER_ORDER_TARGETS` (`ERI3`; `JAB` and
`K` at 3 only since #809) on MMD only (``coulomb/d3/(0,1|2)/b1/eri3/literal``). `hessian/kernel_dneri3.py`
writes `T[X1, k1, ..., Xn, kn] += SUM_mnP Gam_mnP d^n(mn|P)/dR...dR`, the
full `[n_atom, 3] * n` tensor: `d2eri3_`'s per-item low-stack form with
the order raised, compact bra tables `n` up, the tower of `(la + n, lb |
lP, 0)`, the per-axis words `dA^p dB^q` applied by a run-time coefficient
recurrence, the 165 / 495 components contracted in ONE loop over constant
tables, one rolled `WarpReduce` and one rolled `AtomicAdd` over the `9^n`
ordered slot tuples. Host `hessian/host_dneri3.py` (`eri3_derivative`, any
order, `host_eri3`'s moved Cartesians `n` times): orders 1 and 2 equal the
d1 and d2 hosts to 1e-14, order 3 the central difference of the
independent `host_eri3` (8.5e-9), order 4 of its own order 3 (6.8e-9,
`slow`), invariance and exact symmetry (`test_hessian_host_dneri3.py`).
Interpreted against it within 16 eps of the twin, every class `la + lb +
lP <= 3` at d3 (13) and `<= 2` at d4 (7) (`test_kernel_dneri3.py`, L =
`la + lb + lP + n` above 4 `slow`). Ladders `--d3-eri3-l`, `--d4-eri3-l`
(`--dn-eri3-aux-l`; 0..3 and 0..6, 9 units an order bare), never in the
bare default nor in `KERNEL_GEN_CMD`; goldens at (ss|s), 138 digests per
backend (`test_emit_dneri3.py`). **nvcc 13.0 (`sm_86`) and hipcc (`gfx1200`)
compiled all 140 units** (2026-11-30, a device-less container): frames RECORDED, NOT
GATED, d3 4,288 B at (ss|s) to 31,344 B at (ff|i), d4 9,928 B to 50,608
B (the `L + n` tower's spill above (ss|s)). No device test, no card, no clock.
**The d3 ladder reaches (gg|8) (FJ#789, 2026-12-07)**: `--d3-eri3-l` 0..4,
`--dn-eri3-aux-l` 0..8 at d3 (d4 stays 0..3 / 0..6), 135 d3 classes, every
one compiled alone by nvcc 13.0 (`sm_86`) and clang 23 `-x hip`
(`gfx1200`) as its `ssd3eri3_` twin, all under 300 s. The per-item form
passed FreeBreakfast's 41,120 B stack bar at (fg|8) and (gg|1..8), so
those and (gg|s) take `kernel_d2eri3`'s spanning windows by default
(`dneri3_span`; bitwise the per-item form, interpreted): (gg|8) 52,128 ->
19,424 B, 36,928 B of static shared. `d3eri3_040` interpreted against the
host. THE TWO-CENTRE FORM (`two_centre=True`, opt-in: 56 components
contracted, the 109 with an aux slot formed in the scatter by translational
invariance) interpreted against the host at four classes; on no card,
untimed here.
**The Coulomb and exchange energies' THIRD derivatives (#809), `d3jab_` /
`d2dq_` and `d3kx_`: interpreted against the host, nvcc- and
hipcc-compiled through (dd|dd), on no card** (`hessian.md`, "The Coulomb
and exchange third derivatives"). `JAB` and `K` are legal at order 3 on
MMD (`spec.THIRD_ORDER_ONLY`, order 4 refused), `DQ` at order 2. `T[X, k,
Y, l, Z, m] += d3 E / dR dR dR` for `E_J` / `E_K` at a fixed symmetric
`D`, split `BBB + BBK + BKB + BKK`. Coulomb is the J chain three up:
`d2dq_{lc}{ld}` (the ket's 21 second-derivative densities, `hdq_`'s rolled
form one up), the d0 `[p|q]` at `(la + 3 | q)`, `(la + 2 | lc + 1)` over
`hdq_` and `(la + 1 | lc + 2)` over `d2dq_` (gathered per ordered atom-axis
pair), then `d3jab_{la}{lb}`; exchange is `hkx_`'s rolled form one up,
`d3kx_{la}{lc}_{lb}{ld}`, every ordered axis tuple accumulated so the
scatter is rolled (`arrangements`; the canonical unrolled scatter was 531
KiB at (dd|dd), over the file cap). Hosts `hessian/host_d3.py`
(`coulomb_cubic`, `exchange_cubic`, `absolute=True` twins) held to the
central difference of `coulomb_hessian` / `exchange_hessian` (1e-7 of
`max|T|`; measured ~1e-8) on the s, p pair, and H2O/STO-3G and its d-shell
variant (`slow`), symmetric in every slot pair and invariant to 1e-13
(`test_hessian_host_d3.py`). Interpreted: `d2dq_` bitwise every class
through (dd); `d3jab_` every class through (dd) within 16 eps of the twin
(<= 0.08 eps) and the whole chain through the interpreted `[p|q]` on the
s, p pair (`test_kernel_d3jab.py`); `d3kx_` every class through (pp|pp)
(<= 0.25 eps) and one three-centre quartet at (dd|dd) and (dp|pd)
(`test_kernel_d3kx.py`; L + 3 above 4 `slow`). Ladders `--d3-jab-l`,
`--d3-k-l` (0..2, 1 bare), never in the bare default nor in
`KERNEL_GEN_CMD`; goldens at (ss) / (ss|ss), 96 digests per backend
(`test_emit_d3jk.py`). **nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`)
compiled all 99 units** (2026-12-09, a device-less container, each alone,
each under 300 s (the slowest `d3jab_21` 95 s of nvcc, two workers sharing four cores with an interpreter run)): frames RECORDED, NOT GATED, `sm_86` stack at (dd) / (dd|dd), the largest classes: `d3jab_22` 19,056 B, `d2dq_22` 7,648 B, `d3kx_22_22` 20,384 B (no spill reported); `gfx1200` scratch 15,008 B, 6,480 B and 16,384 B. `d3kx_22_22` is 445 KiB of CUDA, the largest unit. No translational-invariance
(two-centre) form, no f, no device test, no card, no clock; H2O/cc-pVDZ on
a card is OWED.
**The d2, d3 and d4 `(mn|P)` kernels have a FULLY SPHERICAL-GAMMA twin,
`ssd2eri3_` / `ssd3eri3_` / `ssd4eri3_`, interpreted against the Cartesian
kernels and compiled by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`) through (ff|i), every ladder class warning-free (device-less cloud container, 2026-11-30), on no card** (`hessian.md`, "The spherical-Gamma
input"): `spherical=True` on `build_d2eri3_kernel` (low-stack only, every
class, with any of `compact` / `shared` / `span`) and `build_dneri3_kernel`
reads `Gam` in real solid harmonics on all three indices at spherical
offsets and extents, carried in-kernel to the Cartesian weights by
`kernel_geri3.SphericalGamma` (`ssgeri3_`'s low-stack machinery, CSR
tables named after the kernel, in global memory since #766, as are the
spherical `ssd3eri3_` / `ssd4eri3_`'s `dn_*` tables); the rest is the Cartesian
text. Interpreted (`test_kernel_eri3_deriv_spherical.py`) against the
Cartesian kernel over `U Ms Uᵀ` within 16 eps of the host's absolute twin
over `|U| |Ms| |U|ᵀ`: d2 every class at `la + lb + lP <= 3` (worst 0.03
eps) plus the three variants at (sd|p) (`slow`), d3 / d4 at
`test_kernel_dneri3.py`'s scope (worst 0.01 eps). Emitted beside the
Cartesian units by `--eri3-deriv-spherical` with `--hess-eri3-l` /
`--d3-eri3-l` / `--d4-eri3-l`; 70 classes each through (ff|i) by digest,
golden `ssd2eri3_022` (`test_emit_eri3_deriv_spherical.py`).
`ssd2eri3_` up the ladder (#761, `test_kernel_ssd2eri3.py`): (ff|i),
(sf|f), (dd|f) interpreted against `d2eri3_` over the host-carried `Gam`,
and (pd|f) on the RTX 3080 against the interpreter, within 1e-12 of the
absolute twin; the HIP device test is written, not run. d3 / d4: no
device test. No clock.
**`ssd2eri3_` over several densities (#792, FreeBreakfast#2840),
interpreted only, on no card**: `build_d2eri3_kernel(..., spherical=True,
max_dens=N)` names `ssd2eri3_{la}{lb}{lP}_dN` and takes `n_dens`, 1 to N,
`M[n_dens, ...]` into `H[n_dens, ...]`, each element's contractions formed
once and scaled by each density's weight; every low-stack variant takes it,
the Cartesian input refuses it, `max_dens = 1` is the one-density kernel
byte for byte. Not bitwise: each density against the one-density kernel
within the module's 16 eps of the twin scale, at (ss|s), (pp|s), (sd|p),
(pp|p) and one to three densities, and at two in each variant
(`test_kernel_eri3_deriv_spherical.py`). Compiled and run on a card by
FreeBreakfast's emit of `ssd2eri3_d6`.
**Both DF Hessians have HGP twins, interpreted through L = 4 and
compiled by nvcc and hipcc for s and p, on no card** (`hessian.md`, "The
DF Hessians on HGP"): `spec.HESSIAN_OFF_NATIVE` = `{metric.hgp, eri3.hgp}`
admits d2 there (Rys still refuses), keys
``coulomb/d2/(lP,lQ)/b1/metric.hgp/literal`` and
``coulomb/d2/(la,lb|lP)/b1/eri3.hgp/literal``.
`hessian/kernel_hgd2metric.py` (`hgd2metric_{lP}{lQ}`) and
`hessian/kernel_hgd2eri3.py` (`hgd2eri3_{la}{lb}{lP}`) have `d2metric_`'s
and `d2eri3_`'s parameters and `H` contract (36 / 81 atomics), the
Cartesian rule applied twice by the HGP VRR -- the metric's bra two up,
level and two down in one VRR; the `(mn|P)`'s on all three centres, one
VRR over the boundary of every `(class, primitive weight)` table and a bra
HRR per table (`hessian_tables`), `kernel_hgeri3`'s staging and weights --
and one thread per pair / cell (not `d2eri3_`'s warp per cell). One form
each, no low-stack. Interpreted (`test_kernel_hgd2metric.py`,
`test_kernel_hgd2eri3.py`, L + 2 > 4 `slow`): every class through L = 4
against `host_df` / `host_eri3` within 16 eps of the absolute twin (worst
0.32 eps, (p|d) metric; 0.33 eps through L = 3 `(mn|P)`) and against the
MMD kernels within 32, `SUM_A H = 0` and `H = H^T`; the whole s, p aux
metric and H₂O/STO-3G against JKFIT s, p. Ladders `--hgp-hess-metric-l` /
`--hgp-hess-eri3-l [LMAX]` (0..1, bare 1: 3 and 6 units), never in the bare
default nor in `KERNEL_GEN_CMD`; eight goldens per backend and
`hgd2eri3_111` (539 KB, over the 512 KiB hook) by digest in
`test/golden/hgd2_digests.json`; all nine units compiled warning-free by
nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`) in a device-less cloud
container, 2026-11-09 (`test_emit_hgp_hess_df.py`). **No card, no device
harness**, not measured.
**The one-electron derivative MATRICES, `S^x`, `T^x`, `V^x` (#687),
interpreted through (ff), held to libcint, compiled by nvcc and hipcc
through (dd), not on a card** (`hessian.md`, "The one-electron
derivative matrices"; the one-electron half of the CPHF right-hand side's
`F^x`, `J^x` #688 and `K^x` #689 its siblings): the matrix form is a
kernel-body lever, as #693's metric one is -- `uncontracted` (#693's,
widened to `s`, `t`, `v`: the ip1 form) and `rinv` (`v` only: the
operator term), each d1 and MMD only (`levers.order_refusal`, the
`.hgp` / `.rys` slots refuse), keys ``overlap/d1/(2,1)/b1/s/uncontracted``
and ``nuclear/d1/(2,1)/b1/v/rinv``. `hessian/kernel_ip1e.py` (`ips_`, `ipt_`, `ipv_`,
`iprv_{la}{lb}`) writes `X1[k, m, n] += dX_mn/dA_k`, `A` the centre of
`m` (libcint's `int1e_ip*` negated), all atoms in one launch per class, a
record its `(m, n)` block by `dA` and, off the diagonal, `(n, m)` by `dB`
(`kernel_g1e`'s head, rules and tables reused; `ipv` per record folds the
nuclei into `U_t = -SUM_C Z_C [t]^(0)` and rolls the rows against it);
`iprv_` is `V`'s operator term at the one nucleus `nuc` (a kernel
argument, one launch per nucleus), `-Z_C (iprinv + iprinv^T)`. Out
`[3, n_ao, n_ao]` Cartesian. Host reference `gradient.host`'s
`overlap_ip1`, `kinetic_ip1`, `potential_ip1`, `potential_rinv`, held to
libcint element by element on #550's H₂O/STO-3G and cc-pVDZ gradient
fixtures (2.8e-15 of max, gate 1e-12) and to `X1 + X1^T + SUM_C XC(C) =
0` (3.2e-16); interpreted, every ordered class (ss)–(ff) on HF/cc-pVTZ
within 16 eps of the host (`ips`, `ipt` bitwise) and the whole H₂O
matrices against libcint (`test_kernel_ip1e.py`, L + 1 > 4 `slow`).
Ladder `--ip-one-e-l [LMAX]` (2 bare, 0..3), never in the bare default nor in
`KERNEL_GEN_CMD`; 24 goldens per backend (`test_emit_ip1e.py`), every
unit through (ff) under the cap. Device test `test_ip1e_device.py`
(generator `test/ip1e_driver.py`, the shared runner) written, its runners
compiled by both vendors, **not run on a card**. Nothing measured.
**The Coulomb derivative matrix `J^X` too, the two-electron Coulomb part
of the CPHF right-hand side's `F^x`, its bra kernel interpreted and
compiled through (ff), not on a card** (#688; `hessian.md`, "The Coulomb
derivative matrix"): `J^X_mn = SUM_ls D_ls d(mn|ls)/dR_{X,k}` as an AO
matrix per atom and axis, split into a bra half and a ket half. A new
target, `Target.JX` (in `spec.D1_ONLY_TARGETS` beside `KX1` / `KXC`: d0
and d2 refused with the reason), key `coulomb/d1/(la,lb)/b1/jx/literal`.
`hessian/kernel_jx.py` (`jx_{la}{lb}`, the prefix colliding with no other
ladder's) writes the ip1 bra half `J1[k, m, n] = SUM_ls (dA_k m n|ls) D_ls`
for all atoms in one launch per ordered bra class: `gjab`'s chain (`DQ`,
the raised `[p|q]` at `gjab_pq_spec`) up to its last step, then per block
row `s SUM_t (dA_k E^{ab})_t J_t` scattered into `(m, n)` and the `dB`
term into `(n, m)` (no mirror; a diagonal shell pair writes the `A` term
alone), ONE ROLLED form (`kernel_g1e.lowstack_derivative` with the record
scalar for weight; an unrolled form is unmeasured and not built), no `M`,
no atoms, `J1[3, n_ao, n_ao]` the OUT. The caller takes atom `X`'s rows
plus their transpose. The ket half has no kernel: `hdq`'s `D1` slabs
gathered per (atom, axis), the d0 `[p|q]` of `(la, lb | lc + ld + 1, 0)`
and the d0 `jab`. Host reference `hessian/host_jx.py` (`coulomb_ip1`, with
an `absolute=True` twin, and `coulomb_derivative_matrix`, `parts=` either
half), held to PySCF through four numeric goldens (`oracle.numeric`,
`jx1_*` = `grad.rhf.get_jk`'s `vj`, `jx_*` = `hessian.rhf`'s `h1ao`
Coulomb part by its own `_get_jk` scripts, each cross-checked against the
full `int2e_ip1_cart` tensor before it is written; H₂O over STO-3G and
cc-pVDZ): on STO-3G `J1` 1.37e-15 and `J^X` 4.32e-15 of max, on cc-pVDZ
`J1` alone (`slow`; the whole `J^X` there is hours of pure-Python ket
half, not held by any test), `SUM_X J^X = 0` on both goldens and the
host; interpreted, `jx` against the host for every ordered class through
(ff), worst 0.73 eps of the absolute twin (gate 16), and the whole chain
(`[p|q]` -> `jx`, `hdq` -> gather -> `[p|q]` -> `jab`) against the host on
an s, p pair (`J^X` 1.8 eps of max) and against PySCF on H₂O/STO-3G
(`slow`; 4.32e-15) (`test_kernel_jx.py`, L + 1 > 4 `slow`). Ladder `--jx-l [LMAX]` (2 bare, 0..3), never in the bare default
nor in `KERNEL_GEN_CMD`; 4 goldens per backend (`test_emit_jx.py`), and
**all 32 units through (ff) compiled by nvcc 13.0 (sm_86) and hipcc
(gfx1200) with no warning in generated text** (a cloud container, no
card, 2026-10-30). Device test `test_jx_device.py` (per class through (dd)
against the host; whole `J1` of H₂O STO-3G / cc-pVDZ against PySCF and
STO-3G's `J^X` with the host ket half, on `hess_driver`)
written, **not run on either card**. With `K^X` (`kx1`/`kxc`, above) both
two-electron parts of `F^x` exist; no one-electron half (#687), so no
assembled `F^x`, no CPHF solve, nothing measured.
**The two-electron Hessians on HGP are generated, interpreted and
compiled by nvcc and hipcc, on no card** (`hessian.md`, "The two-electron
Hessians on HGP"): `Target.F` joins `spec.HESSIAN_TARGETS` on its native
HGP engine and `(J, HGP)`, `(K, HGP)` form `spec.HESSIAN_OFF_NATIVE`
(keys `coulomb/d2/(la,lb|lc,ld)/b1/f/literal`, `.../j.hgp/...`, and K's
pairing `coulomb/d2/(la,lc|lb,ld)/b1/k.hgp/literal`, each the ERI's AO
order); MMD `J` at d2 stays refused. One builder,
`hessian/kernel_hgp2.py` (`d2f_`, `d2hj_`, `d2hk_{..}`): `kernel_gf`'s
mapping, record, nest and canonical half with the rule applied twice on
all four centres -- one VRR to `L + 2` per primitive quartet over up to
fifteen weight families (1, `2x`, `2x 2y`), one HRR per (family, shifted
class), the weights derived from `kernel_gf`'s orbit count (F `(4, -1)`,
J `(4, 0)`, K `(0, 2)`), 78 component sums and 144 `AtomicAdd`s into a
caller-zeroed `H[n_atom, 3, n_atom, 3]`, no screen, no lever, no
translational invariance assumed. Interpreted (`hessian/interpreted.py`'s
`hgp2_hessian` over `gf_launches`' stream; `test_kernel_hgp2.py`) on
three-atom synthetic bases against `hessian.host.coulomb_hessian`,
`exchange_hessian` and `J - K/2`: s (fast), p and d (`slow`, the d basis
reaching every ladder class through (dd|dd)), worst 1.7e-14 of `max|H|`
(gate 1e-13), `H = H^T` and zero net force to 1e-12; H₂O/STO-3G against
libcint's numeric goldens `hjab_h2o_sto3g_bse` / `hkx_h2o_sto3g_bse`, J
8.0e-13 and K 2.4e-13 of `max|H|` (the store's 1e-12 tier; `slow`).
Ladder `--hess-hgp-l [LMAX]` (1 bare: 18 units, 0..2), never in the bare
default nor `KERNEL_GEN_CMD`; 3 goldens per backend at (ss|ss) and 15
digests through (pp|pp) (`test_emit_hess_hgp.py`,
`test/golden/hgp2_digests.json`). **All 18 units through (pp|pp)
compiled warning-free** by nvcc 13.0 (sm_86) and hipcc 7.2.4 (gfx1200)
(a device-less cloud container, 2026-11-09; worst `d2f_1111` 125 s / 79
s, not a stored row). The text is unrolled (3.7 MB at (pp|pp), 66 MB at
(dd|dd)): nothing above (pp|pp) compiled, no rolled form. No device
harness, no card, nothing measured; registry `hgp/{f,j,k}/d2` (compile
through L = 4, interpreted through L = 8, modelled cost).
