# Analytic nuclear Hessians by McMurchie–Davidson: `E_J`, `E_K`, `S`, `T`, `V`, the dipole and quadrupole, and the DF `(P|Q)` and `(mn|P)`; and `E_J`, `E_K` and the fused `F` by HGP

The Coulomb energy's Hessian is this note's first part. Twelve later
sections each have their own status line: the one-electron Hessians of
`S`, `T` and `V` ("The one-electron Hessians", and on HGP "The
one-electron Hessians on HGP"), the dipole's and
quadrupole's ("The dipole and quadrupole Hessians", and on HGP "The dipole
and quadrupole Hessians on HGP"), the DF metric's ("The DF
metric Hessian"), the three-center DF integral's ("The three-center DF
Hessian") and its third and fourth nuclear derivatives ("The
three-center DF third and fourth derivatives"), the Coulomb and exchange
energies' third derivatives ("The Coulomb and exchange third
derivatives", #809: interpreted and compiled, no card), the HGP twins of the
metric's and `(mn|P)`'s Hessians ("The DF Hessians on HGP"), the fully
spherical twins of the MMD `(mn|P)` d2, d3 and d4 kernels (`ssd2eri3_`,
`ssd3eri3_`, `ssd4eri3_`: `Gam` in solid harmonics, "The spherical-Gamma
input", interpreted against their Cartesian twins, no card), the
CPHF right-hand side's exchange and Coulomb derivative matrices ("The
exchange derivative matrix", "The Coulomb derivative matrix"), and the
two-electron Hessians on the HGP recurrence ("The two-electron Hessians
on HGP").

**Status: implemented host-side and as generated kernels through (ff),
compiled by nvcc and hipcc and run on both cards** (the RTX 3080 and the
RX 9060 XT): `hdq` and `hjab` per class through (ff), in both forms where
each compiles, against the host with the host's `J`s, and since #690 the
WHOLE CHAIN on the card -- `DQ` and `hdq`, the host's gather, the `[p|q]`
kernels at both raised classes to L = 14, `hjab` -- against libcint on
H₂O/STO-3G and cc-pVDZ and against the host on a two-atom s, f basis.
From `la + lb = 3` `hjab`, and from `lc + ld = 5` `hdq`, is a ROLLED form
("The rolled `hjab` and `hdq`", below). This is
the derived note for the first `derivative_order = 2` key: the skeleton
Coulomb part of an SCF Hessian, `d2 E_J / dR dR` for a fixed density. Its
exchange twin `d2 E_K / dR dR` runs on both cards through (ff|ff) (#691)
and has its own status line ("The exchange Hessian"); its twin over a
spherical density, `sshkx_` (#802 part 2), is compiled through (gg|gg)
and interpreted through (gd|gd), on no card ("The spherical input (`sshkx_`, #802 part
2)"). It
says what is generated, what it is checked against, and what is not done.
The session that built it had no device compiler and no card (the kernel
texts passed clang 18's CUDA front end, `-Wall -Wextra`, through (dd), a
proxy); a later session (2026-10-27) wrote the device test and ran it.

**Nothing here is scored.** No published table covers it; the rule is
McMurchie & Davidson's (`docs/references.md` entry 46) applied twice, as
`experimental/mmd/hessian` (s and p, numpy, checked against libcint's
`int2e_ipip1` / `_ipvip1` / `_ip1ip2` and `pyscf.hessian.rhf`) applies it,
and the kernels are this repo's own design. No `claims.json` record, cell
or floor was added. The spike is not imported anywhere.

## The keys

`spec.DERIVATIVE_ORDERS` is `(0, 1, 2)`. Order 2 is legal on
`spec.HESSIAN_TARGETS` only — `JAB`, and since the one-electron Hessians
`S`, `T` and `V`, the exchange Hessian `K`, the DF `METRIC` and `ERI3`,
and the moments `DIPOLE` and `QUADRUPOLE`, on MMD, and the two moments on
HGP too (`spec.HESSIAN_OFF_NATIVE`, "The dipole and quadrupole Hessians on
HGP" below); and `F` on its native HGP, with `J` and `K` on HGP too
(`HESSIAN_OFF_NATIVE`, "The two-electron Hessians on HGP" below) — and
refused elsewhere with `_HESSIAN_REFUSAL`. Order 1 gained `DQ`
(`GRADIENT_TARGETS`), the ket
pre-contraction differentiated on each ket centre, which only the Hessian
reads. Every d0 and d1 key is byte-identical:

- `coulomb/d2/(la,lb)/b1/jab/literal` — `hjab_{la}{lb}`
  (`hessian/kernel_hjab.py`);
- `coulomb/d1/(lc,ld)/b1/dq/literal` — `hdq_{lc}{ld}`
  (`hessian/kernel_hdq.py`);
- `coulomb/d2/(la,lc|lb,ld)/b1/k/literal` — `hkx_{la}{lc}_{lb}{ld}`
  (`hessian/kernel_hkx.py`, "The exchange Hessian" below), K's Hermite
  pairing, bra first.

Unbatched, for each target's d0 reason.

## What is computed

    H[A, k, B, l] = d2 E_J / dR_{A,k} dR_{B,l},   E_J = 1/2 SUM D_ab D_cd (ab|cd)

for a symmetric `D` held fixed: no density response. The CPHF terms of an
SCF Hessian (`SUM D^y F^x`, the `J[D^y]` they need being the ordinary `J`
build on a response density) are the caller's.

With every ordered quartet summed, the ket–ket term equals the bra–bra
term and the ket–bra term equals the bra–ket term (rename `(ab) <-> (cd)`),
so the half of `E_J` cancels both twos:

    d2 E_J / dx dy = SUM D_ab D_cd [d_bra^x d_bra^y + d_bra^x d_ket^y] (ab|cd)

- **Bra–bra.** `SUM_ab D_ab SUM_t (dx dy E^{ab})_t J2_t`, `J2` the J
  chain's `J_p` of the bra record **two** Hermite orders up,
  `|t| <= la + lb + 2`. It is the d0 `[p|q]` kernel of
  `hjab_pq2_spec(la, lb, lc, ld) = (la + 2, lb | lc, ld)` over the J
  chain's own kets, so nothing in `[p|q]` or its plan is new. (`gjab` reads
  the same kernel one order up.)
- **Bra–ket.** `SUM_ab D_ab SUM_t (dx E^{ab})_t J1^{(C,l)}_t`, with
  `J1^{(C,l)}_t = SUM_q [t|q] D^{(C,l)}_q` over the **derivative kets** of
  atom `C`, axis `l`: a ket record whose first shell sits on `C` carries
  `D^C_{l,q} = s SUM_cd w_cd (dC_l E^{cd})_q`, and one whose second shell
  does carries the `dD_l` twin (`w_cd` the ket's weights, the factor 2 of an
  off-diagonal pair in them). It is the d0 `[p|q]` kernel of
  `hjab_pq1_spec(la, lb, lc, ld) = (la + 1, lb | lc + 1, ld)`, run once per
  atom and axis over the kets touching that atom. Each term is symmetric
  in `x <-> y` summed over every quartet; one bra class's share of the
  bra–ket term is not, so it is never mirrored.

The per-axis rule, twice:

    dA E^{ij}    = 2 alpha E^{i+1,j}    - i E^{i-1,j}
    dA dA E^{ij} = 2 alpha dA E^{i+1,j} - i dA E^{i-1,j}
    dA dB E^{ij} = 2 beta  dA E^{i,j+1} - j dA E^{i,j-1}
    dB dB E^{ij} = 2 beta  dB E^{i,j+1} - j dB E^{i,j-1}

on a twice-differentiated axis; on two different axes a product of two
first derivatives. No translational invariance is used: `H = H^T` and
`SUM_A H[A k, B l] = 0` are checks.

## The chain, as launches

1. `DQ` (d0) per ket class — the J chain's kets, unchanged.
2. `hdq_{lc}{ld}` per ket class: `D1[6, n_ket, n_q1]`, slab `l` the
   first shell's `dC_l` density and slab `3 + l` the second's `dD_l`,
   every element stored (no zeroing).
3. Host: gather, per atom `C` and axis `l`, the kets touching `C` with
   their slab of `C` (the J chain's sort is likewise the host's; a ket
   with both shells on `C` appears twice).
4. `[p|q]` (d0) at `hjab_pq2_spec` over step 1's kets → `Jp2[n_rows,
   n_p2]`, and at `hjab_pq1_spec` once per `(C, l)` over step 3's kets →
   `Jp1[n_atom, 3, n_rows, n_p1]` (zero where no ket touches `C`).
5. `hjab_{la}{lb}` per bra class, one thread per bra record: 36
   `AtomicAdd`s for the bra–bra term, then an atom loop (`gv`'s nucleus
   mapping) with 18 per atom for the bra–ket term, into `H[n_atom, 3,
   n_atom, 3]`, zeroed by the caller.

`hdq`'s parameters are the bra kernels' record head
(`zeta_ab XPA XPB s ea_bra eb_ket off_a off_b`, `M`, then `D1`); `hjab`'s
are `gjab`'s with `Jp2`, `Jp1` and `H` (`kernel_hjab`'s docstring). Both
reuse `gradient.kernel_g1e`'s record head, per-axis table readers, weights
and first-derivative Hermite densities; `hjab` adds `second_reader`, the
twice-applied rule as pooled locals, and the second-derivative densities
over `hermite_targets(L + 2)` (`AA`, `BB` for `k <= l`, `AB` for all nine).

## The host reference (`hessian/host.py`)

`coulomb_hessian(basis, D, nuclei, one_centre=, pairs=, atoms=, kets=,
dkets=, parts=, absolute=)` (`parts` "bb" / "bk" for one term;
`absolute=True` the same sums with every factor in `|.|`),
`coulomb_dkets` (the derivative kets per `(C, l)`),
`ket_derivative_records` (`hdq`'s output for one class) and
`nuclear_repulsion_hessian`. It reuses `gradient.host`'s pair weights,
kets, `J_p` (`coulomb_jp`, which reads any ket by duck type) and
`shell_atoms`.

## The generator

`python -m felizjueves.emit --hess-l [LMAX]` (1 bare, accepted 0..3 since
#690, exit 2 above) adds `hdq_{la}{lb}` and `hjab_{la}{lb}` for every `la
<= lb <= LMAX`, each in its default form, beside the J ladders; never in
the bare default nor in `KERNEL_GEN_CMD`. The two `[p|q]` classes are
written by the class selector, not by this flag. Goldens:
`test/golden/{cuda,hip}/{hdq,hjab}_` for (ss), (sp), (pp), 12 files, below
both floors and unchanged by #690; every other ladder unit through (ff),
and the unrolled `hjab_12` / `hjab_22` that ran on both cards before #690
(`<name>.unrolled`), are pinned by size and sha256 in
`test/golden/hjab_digests.json` (`test_emit_hess.py`). The unrolled `hjab`
grows fast (cuda): 29 KB at (ss), 188 KB at (pp), 1.08 MB at (dd), 4.8 MB
at (ff); `hdq` is about a fifth of that.

## The rolled `hjab` and `hdq` (#690)

The unrolled densities are straight-line text, every Hermite index times
every row: over #613's 14,000 B of `sm_86` stack from `hjab_12` (22,056 B;
`hjab_22` 50,368 B and 186 s of nvcc alone) and from `hdq_23` (20,096 B;
`hdq_33` 49,040 B and ~114 s). So each builder takes `lowstack=` and
defaults to a ROLLED form from its floor, `kernel_hjab.LOWSTACK_MIN_LSUM =
3` and `kernel_hdq.LOWSTACK_MIN_LSUM = 5`, the smallest `la + lb` with an
unrolled class over the budget in `data/measured/hjab.json` (the store's
check holds both to its rows). Same name, parameters, launch and output
contract; below the floor the text is byte-identical.

- `hdq`, rolled: a local `HD[6 n_q1]`, zeroed; per block row
  (`kernel_g1e.lowstack_rows`, the row's weight from `M`), the operated
  per-axis factors `F{op}[d, t]` for `op` in `""`, `A`, `B`
  (`kernel_h1e.operated_value`, bitwise the unrolled pooled locals), and
  the six first-derivative densities `HD[3 side + k, t] += wt ((F0 F1)
  F2)` as rolled loops over the reachable `t`; then `D1 = s HD`, every
  element stored. Rows in `block_rows` order, the product associated as
  the unrolled one: the SAME sums in the same order, so the rolled `hdq`
  is bitwise the unrolled one and the host.
- `hjab`, rolled: the same `HD` (the bra-ket densities, bitwise), 21
  accumulators for the bra-bra components, each `+= SUM_t wt PROD_d
  F{o_d}[d, t_d] Jp2[row, t]` rolled per row over the six operated factors
  (`"" A B AA AB BB`, the tables `(la + 2, lb + 2)`), `Jp2` read where it
  lies; the 36 bra-bra atomics; then the atom loop with `l` and `k` at run
  time, `H[X, k, C, l] += s SUM_n HD[k, n] Jp1[C, l, row, n]`, two atomics
  per iteration. The bra-bra sums are regrouped by row, so the forms agree
  to rounding.

Compiled (`data/measured/hjab.json`, `devtools/measure.sh hjab-compile`,
the rule declared before any row: within 120 s a unit on both arches;
the stack RECORDED, NOT GATED, as #691's `hkx`): every `hjab` / `hdq`
class through (ff) in its default form, its other form where buildable
(every `hdq`; `hjab` through `la + lb = 4`), and every `[p|q]` class the
ladder reads (62, to L = 14), each alone, nvcc 13.0 `sm_86` and hipcc
7.2.4 `gfx1200`. Default units: `hjab` at most 15.3 s of nvcc
(`hjab_32`) and 2.0 s of hipcc, `hdq` at most 4.5 s / 5.9 s; frames worst
`hjab_33` 20,528 B (`sm_86`) / 16,624 B (`gfx1200`), `hdq_33` 12,992 /
11,776 B; three `hjab` units over 14,000 B on `sm_86` (`hjab_23`, `_32`,
`_33`), one on `gfx1200`. The `[p|q]` towers: at most 28 s of nvcc
(`pq_L14_p7_q7`, 28,224 B) and 54 s of hipcc (`pq_L14_p8_q6`). Killed at
120 s, other form only: the unrolled `hjab_22` and `hdq_33` on `sm_86`.

## Witnesses, and what ran where

| What | Against | Where | Worst |
|---|---|---|---|
| host `H` (`test_hessian_host.py`) | central differences, `h = 1e-4`, of `gradient.host.coulomb_gradient` (itself held to FD of the libcint-witnessed `coulomb_matrix`) | the two-atom s, p basis; H₂O/STO-3G `slow` | 5.9e-9 of `max\|H\|` on the s, p basis (the `O(h²)` floor), gate 1e-7 |
| host symmetry, invariance, parts | `H = H^T`, `SUM_A H = 0`, `bb + bk = H`, each part symmetric alone | same | ~2e-15 of `max\|H\|`, gate 1e-13 |
| derivative kets | `SUM` of their `q = 0` entries is the overlap gradient at `M = D` | s, p basis | gate 1e-14 |
| `E_nuc` | FD of `nuclear_repulsion_gradient` | three nuclei | gate 1e-7 |
| `hdq` interpreted (`test_kernel_hessian.py`) | `host.ket_derivative_records` | every ordered class (ss)–(dd) on a three-atom s, p, d basis, and with an f shell on a two-atom s, p, d, f basis (`SPDF`, #690); both forms | **bitwise**, both forms |
| `hjab` interpreted | `host.coulomb_hessian(pairs=)`, host `J`s, the absolute twin as scale | the same classes and bases (L + 2 > 4 `slow`), the default form, and the other form through `la + lb = 4` | worst 0.53 eps of the scale (`hjab_33`, rolled), 0.27 through (dd); gate 16 eps |
| the chain: `hdq` → gather → `[p|q]` at both specs (interpreted) → `hjab` | `host.coulomb_hessian` | the s, p basis; H₂O/STO-3G `slow` | 0.14 eps of the scale on the s, p basis, gate 64 eps; symmetry and invariance 1e-13 |
| compile, `-Wall -Wextra` | clang 18 CUDA front end, device side, runtime stub | `hdq` and `hjab` for every class through (dd), (10), (21) | no diagnostic (a proxy) |
| compile, nvcc / hipcc (`test_emit_hess.py`, `data/measured/hjab.json`) | #92's filter; the store's declared 120 s | every ladder unit through (ff), both arches, each alone; the store also the other forms and the 62 `[p\|q]` classes read | no warning in generated text; default units ≤ 15.3 s nvcc, ≤ 5.9 s hipcc; `[p\|q]` ≤ 28 s / 54 s |
| on a card (`test_hess_j_device.py`, generator `test/hess_driver.py`, on the shared runner since #659, which ran on both cards on 2026-10-30) | `hdq`: `host.ket_derivative_records`, `1e-13` of `max\|D1\|`; `hjab`: `host.coulomb_hessian`, host `J`s, `1e-14` of the absolute twin | RTX 3080 and RX 9060 XT: `hdq` and `hjab` for every ordered class (ss)–(dd) on the three-atom s, p, d basis; the whole H₂O/STO-3G `H` (`slow`); 19 cases per card | `hdq` 4.98e-16 (`hdq_02`); `hjab` 7.16e-17 of the scale per class, 9.28e-17 whole H₂O; the same on both cards, per-class runs bit-identical |
| on a card through (ff) (#690, the same test, 2026-10-31) | the same | both cards: every ordered class (ss)–(ff) in its default form (f classes on `SPDF`), `hdq` in its other form but (ff), `hjab` in its other form through `la + lb = 3`, whole H₂O/STO-3G; 58 cases per card, at most two xdist workers | `hdq` 7.28e-16 (`hdq_32`, rolled); `hjab` 1.16e-16 of the twin (`hjab_33`, rolled); the same on both cards |
| THE CHAIN ON THE CARD (#690, `test_hjab_chain_ondevice.py`): `DQ` and `hdq` on the card, the host's gather, one process of the `Jp2` and `Jp1` `[p\|q]` launches and `hjab` | libcint (numeric goldens `hjab_h2o_*_bse`, `jab.d2`, scale their absolute twins `*_abs`) on H₂O/STO-3G and cc-pVDZ (BSE files); the host on H₂/STO-3G and `SF` (two atoms, s and f, `[p\|q]` to L = 14); `1e-14` of the twin | both cards (cc-pVDZ and `SF` `high_l`, run by hand); 4 cells per card | cc-pVDZ 2.9e-15 / 3.1e-15 of the twin (1.9e-12 / 2.0e-12 of `max\|H\|`), STO-3G 7.9e-16 / 7.4e-16, `SF` 5.2e-17 / 5.1e-17 (RTX 3080 / RX 9060 XT) |
| the host against libcint (`test_hjab_chain_ondevice.py`, host-only, `slow`) | `hjab_h2o_sto3g_bse`, its twin | H₂O/STO-3G (BSE) | 6.7e-16 of the twin (1.2e-12 of `max\|H\|`) |

## The exchange Hessian (`hkx`)

**Through (ff|ff) (#691): interpreted through (dd|dd) and at f, compiled
by nvcc and hipcc, every class run on both cards against the host, and
H₂O/STO-3G and cc-pVDZ against libcint.** The unrolled form below is the
s, p one; from `L = 3` and for every d or f class the kernel is a ROLLED
form ("The rolled form", below). The same skeleton for the exchange
energy,

    H[A, k, B, l] = d2 E_K / dR_{A,k} dR_{B,l},   E_K = 1/2 SUM D_ab D_cd (ac|bd)

K's pairing (bra `(a, c)` on `A`, `C`; ket `(b, d)` on `B`, `D`), `D`
symmetric and fixed. The RHF exchange term is `-1/2 E_K`; the factor is
the caller's, as `gk`'s is. The renaming that halves `E_J` halves `E_K`
too, so over every ordered quartet

    d2 E_K / dx dy = SUM D_ab D_cd [d_bra^x d_bra^y + d_bra^x d_ket^y] (ac|bd)

**Why one kernel, not a chain.** `D_ab D_cd` straddles the bra and the
ket, so there is no ket derivative *density* to precompute as `hdq` does
for `J`: the bra–ket term needs the bra's and the ket's derivative inside
one (bra, ket) pair. `hkx_{la}{lc}_{lb}{ld}` (`Target.K` at d2) is
`kernel_gk`'s mapping — one warp per bra record, kets over the lanes, no
shared memory, no screen — running the plan of the d0 K class with the
bra raised by **two** (`hkx_pq_spec = k_class_spec(la + 2, lc, lb, ld)`;
every `[r]^(0)` either term reads has `|r| <= L + 2`, which is exactly
that plan's target set). Per (bra, ket) pair and `(b,d)` row:

- the ket's per-axis tables at `(lb + 1, ld + 1)` give `s_bd E^{bd}_q`
  and the six `s_bd (dY_l E^{bd})_q` (`Y = B, D`), from which
  `I[p] = SUM_q (-1)^|q| [p+q] s_bd E^{bd}_q` (`|p| <= lp + 2`) and
  `J{Y}{l}[p]` the same on the derivative (`|p| <= lp + 1`);
- the bra is `gk`'s raised-row scheme, composed: the rule `T_k(a) =
  2 alpha [a + 1_k] - a_k [a - 1_k]` applied twice is a short sum of
  SHIFTED rows (`dA_k dA_k` is `(2 alpha)^2 [a + 2_k] - (2 alpha)(2 a_k
  + 1) [a] + a_k (a_k - 1) [a - 2_k]`), generated by composition
  (`_derivative_terms`, pinned in the test). Each shifted row `(a', c')`
  is folded once, `V = SUM_p E^{a'c'}_p I[p]` (or `J{Y}{l}`), and
  digested into one accumulator per component and power of `2 alpha`,
  `2 gamma`, the powers multiplied in after the ket loop.

**The ket's atom varies across lanes**, so the bra–ket term cannot be
reduced once per bra record. The host groups each class's kets by their
atom pair (`hessian.host.exchange_hessian_records`: `seg_start`, `seg_b`,
`seg_d`, a stable regrouping of `gradient.host.exchange_records`' kets,
with the ket exponents added) and the kernel walks the segments serially
— a loop uniform across the warp — strip-mining each segment's kets, then
36 `WarpReduce`s and lane 0's 36 `AtomicAdd`s into `H[atom_X, k, seg_Y,
l]`. The bra–bra term is reduced once after every segment: 21
`WarpReduce`s and 36 `AtomicAdd`s (the `AC` block mirrored onto `[C l][A
k]`). The bra–ket term is never mirrored. One launch per class over every
ordered bra and ket record; the 16 s, p classes sum to the whole
`d2 E_K`. `H` is zeroed by the caller.

Host reference: `exchange_hessian(basis, D, nuclei, one_centre=,
quartets=, atoms=, parts=, absolute=)`, every ordered quartet or
`quartets=` (`gradient.host.class_quartets`), differentiating `E^{ac}`
and `E^{bd}` *before* the fold (`_Axes`), `reference.pq`'s `[r]`.

**The rolled form (#691).** The unrolled text is large -- cuda 58 KB at
`(ss|ss)`, 221 KB at `(ss|pp)`, 1.63 MB at `(pp|pp)` -- and over #613's
14,000 B of `sm_86` stack from `L = 3` (`(pp|ps)` 16,936 B, `(pp|pp)`
33,952 B and 69 s of nvcc). So `kernel_hkx.hkx_lowstack` makes the
default rolled from `LOWSTACK_MIN_L = 3` and for every class with a d or
f shell (the unrolled form is built only with every `l <= 1`;
`lowstack=` forces either). It is `kernel_gk`'s #618 shape two orders
up: the bra's per-axis tables at `(la + 2, lc + 2)` and the ket's at
`(lb + 1, ld + 1)`, compact, the ket sign folded into the odd-`t`
entries; `[r]^(0)` stored into a local `R` as it forms; per `(b, d)` row
`I[p]` into a local, then each `J{Y}{l}` into the same local in turn; and
per `(a, c)` row the derivative terms as rolled sums over the bra tables.
The derivative AXES are loops too (`k`, `l` at run time, their unit
vectors I32 locals the shifted rows add, the accumulators local arrays
`BB[27]`, `BK[36]`): a bra-bra component is the rule applied twice, four
shifted rows with each lowered row guarded by the component it lowers;
a bra-ket one is the first-derivative rule against `J`. So the text is
the recurrence plus 25 rolled sums, whatever the class: 147 KB at
`(pp|ps)`, 361 KB at `(ff|ff)`. A first draft unrolled the components in
Python (~160 rolled sums, ~420 KB a unit) and took 75-90 s of nvcc a
unit alone; with the axes rolled every unit compiles in seconds. The
powers of `2 alpha`, `2 gamma` are multiplied in per term, so the forms
agree to round-off, not bitwise; the reductions, atomics, parameters,
launch and `H` contract are the unrolled form's.

Generator: `python -m felizjueves.emit --hess-k-l [LMAX]` (1 bare,
accepted 0..3, exit 2 above) adds the units beside the J ladders, each in
its default form; never in the bare default nor in `KERNEL_GEN_CMD`. The
11 unrolled s, p units below the floor and one rolled unit (`hkx_11_10`)
are goldens; every other default unit through (ff|ff) (244 a backend)
and the unrolled text of the five s, p classes from the floor
(`<name>.unrolled`, the pre-#691 default, its digests unchanged) are
pinned by size and sha256 in `test/golden/hkx_digests.json`
(`test_emit_hess_k.py`).

**Compiled, every unit** (`data/measured/hkx.json`, `devtools/measure.sh
hkx-compile`, the rule declared before any row: within 120 s a unit on
both arches; the stack RECORDED, NOT GATED, as #694's d2eri3, its gate
the card's): all 256 default units and the 16 s, p ones in their other
form, each its own compile, nvcc 13.0 `sm_86` and hipcc 7.2.4 `gfx1200`.
Every default unit at most 4.9 s of nvcc and 7.5 s of hipcc (medians 3.4
s, 4.4 s). Frames: worst `hkx_33_33`, 19,984 B of `sm_86` stack and
16,864 B of `gfx1200` scratch; 19 default units over 14,000 B on
`sm_86`, 3 on `gfx1200`, all `l = 3` classes. The floor is the rows':
the smallest `L` with an unrolled s, p unit over 14,000 B on `sm_86` is
3 (`hkx_11_01`, 17,088 B).

| What | Against | Where | Worst |
|---|---|---|---|
| host `H` (`test_hessian_host.py`) | central differences, `h = 1e-4`, of `gradient.host.exchange_gradient` (itself held to FD of the libcint-witnessed `exchange_matrix`) | the two-atom s, p basis; H₂O/STO-3G `slow` | 5.7e-9 of `max\|H\|` on the s, p basis, gate 1e-7 |
| host symmetry, invariance, parts | `H = H^T`, `SUM_A H = 0`, `bb + bk = H` (each ~10x `max\|H\|`, cancelling), each part symmetric; class quartets sum to the whole; `atoms=` folds back | same | ~4e-15 of `max\|H\|`, gate 1e-13 |
| host, once, by hand (not a test) | `experimental/mmd/hessian`'s `two_electron2` (checked there against libcint's `int2e_ipip1` / `_ipvip1` / `_ip1ip2`) contracted with `D D / 2` | the two-atom s, p basis | 1.2e-14 of `max\|H\|` |
| host against libcint (`test_hkx_device.py`, host-only, `slow`) | the numeric golden `hkx_h2o_sto3g_bse` (`oracle.numeric`, #691: libcint's `int2e_ipip1` / `_ipvip1` / `_ip1ip2` `_cart`, placed by the 8-fold symmetry and contracted with `D (x) D`) | H₂O over data/basis/'s STO-3G, the fixture's density | 4.5e-13 of `max\|H\|`, gate 1e-12 |
| `hkx` interpreted, unrolled (`test_kernel_hkx.py`) | `host.exchange_hessian(quartets=)`, the absolute twin as scale | every s, p class forced unrolled on the two-atom basis (L + 2 > 4 `slow`) and on a three-atom basis with two primitives a shell (all but `(ss\|ss)` `slow`) | ~1 eps of the scale at `(pp\|pp)`, gate 16 eps |
| `hkx` interpreted, rolled | the same | every s, p class forced rolled on the two-atom basis; every class with a d shell and none above (65) and `(ff\|ff)`, `(fs\|fs)`, `(fd\|pd)` on `TRI_SPDF` (three atoms, one bra pair against one off-centre ket pair; `slow`, ~2 min at `(dd\|dd)`) | ≤ ~0.4 eps of the scale, gate 16 eps |
| the whole `d2 E_K` from the 16 launches | the host sweep; symmetry, invariance | the two-atom basis (`slow`) | gate 16 eps; 1e-13 |
| compile, nvcc / hipcc (`test_emit_hess_k.py`, `data/measured/hkx.json`) | #92's filter; the store's declared 120 s | every default unit through (ff\|ff), both arches, each alone | no warning in generated text; ≤ 4.9 s nvcc, ≤ 7.5 s hipcc; frames ≤ 19,984 B (`sm_86`) / 16,864 B (`gfx1200`) |
| on a card, per class (`test_hkx_device.py`, `hess_driver.hkx_launches`) | the host over the launched quartets, `1e-14` of the absolute twin | RTX 3080 and RX 9060 XT: all 256 classes through (ff\|ff) on `TRI_SPDF` (one bra pair, two ket segments, three centres), each its own program in its default form | 1.03e-16 of the twin, both cards (2026-10-31) |
| on a card, rolled against unrolled | each other, `1e-14` of the twin | both cards: the five s, p classes from the floor | ≤ 6.5e-17 |
| on a card, whole molecule | the numeric goldens `hkx_h2o_{sto3g,ccpvdz}_bse` (libcint), the fp64 tier (1e-12 of `max\|H\|`) | both cards: H₂O over STO-3G and cc-pVDZ (every K class of the basis in one program) | STO-3G 1.8e-13 / 3.3e-13, cc-pVDZ 8.4e-13 / 9.3e-13 of `max\|H\|` (RTX 3080 / RX 9060 XT); run to run up to 3.9e-13 |

The whole-molecule margin is thin, and why: the two runs of one card
differ by up to 3.9e-13 of `max|H|` (STO-3G, the RX 9060 XT), so the
rounding scale of an assembled `d2 E_K` is not `max|H|`. The O s
exponents enter the bra-bra rule as `(2 alpha)^2` and the same-atom
blocks cancel (the twin is ~3e3 `max|H|` at f), and the host itself
meets libcint at 4.5e-13. The gate is the store's fp64 tier, stated
before the run and not widened; experimental/mmd/hessian's check uses
1e-11 for the same reason. The per-class witness is the tight one.

**On the card the frame is the launch's.** A launch reserves its stack
for every resident thread, ~2 GB of the RTX 3080's 10 GB at `(ff|ff)`:
under xdist every worker shares the card, and with six `hkx_33_32` and
`hkx_33_33` failed to launch ("cuda: launch: out of memory") where they
pass alone. The `high_l` cases are run with at most two workers.

Not done for `hkx`: a screen; any clock (no wall-clock row: the cost of
the segment loop, one serial pass per ket atom pair with 36 reductions
each, and of the run-time axis loops against the unrolled digests is
unexamined); the response term and an assembled RHF Hessian.

### The spherical input (`sshkx_`, #802 part 2)

`build_hkx_kernel(cls, spherical=True)` emits `sshkx_{la}{lc}_{lb}{ld}`,
the K Hessian over a density in **real solid harmonics**, computed in
Cartesians. It is the d2 twin of `ssgk_` (#797, gradient.md "The
spherical input (`ssgk_`, #797)"): the rolled form only (`lowstack=False`
with `spherical` is refused), every K class through (gg|gg), and the
Cartesian `hkx_` text unchanged.

- **The convention** is `kernel_eri3.aux_harmonics` (FreeBreakfast's
  `spherical_transform_matrix`): `M` is the spherical `[n_sph, n_sph]`
  density, the records' `off_*` are spherical offsets, `n_ao` is the
  spherical width, and the kernel reads `Cᵀ M C` per shell block through
  the CSR tables `{kernel}_sc{l}_off/idx/val` (`ToSpherical`, in global
  memory since #766; s and p the identity, so no table).
- **Where the transform sits.** Per ket record (after `ob`, `od` are
  known) `kernel_gk._sph_blocks` forms the two straddling Cartesian blocks
  `Dab[na, nb]` and `Dcd[nc, nd]` into locals, and the rolled body then
  reads `W = Dab[a, b] Dcd[c, d]` where the Cartesian one reads `M[a, b]
  M[c, d]`. The tower (`[r]^(0)` to `L + 2 = 18` at (gg|gg)), the
  compact tables two indices up on the bra and one on the ket, the
  rolled bra-bra and bra-ket sums, the segment loop, the reductions and
  the atomics are the rolled `hkx`'s. No derivative integral is written
  to global memory.
- **The ket's derivative at d2: option (a), and only (a).** `sshkx_` is
  bra-bra plus bra-ket over every ORDERED quartet, the ket's
  derivatives taken inside the (bra, ket) pair (the rolled `hkx`'s
  scheme, which needs `D` symmetric). Option (b), canonical quartets on
  three centres plus translational invariance, is not built, so the
  store holds (a)'s rows only and **no d2 choice is recorded**: that
  measurement is #807.
- **Interpreted** (`test/test_kernel_hkx_spherical.py`):
  - against the rolled Cartesian `hkx_` over `Cᵀ Ms C` on synthetic
    records (one ket segment): every K class with each `l <= 2` (81; by
    `tiers.by_l` on `L + 2`), and nine g classes with the g shell on each
    centre, on two at once, (sg|pf) and (gd|gd) (`slow`); `==` at s and
    p, 16 eps of the `|C|ᵀ |Ms| |C|` scale above. **(gg|gg) is not
    interpreted**: one bra and one ket record of it ran for over two
    hours on the 4-core container without finishing (twice, 2026-12-09),
    so it is held by its compile and the store's rows alone;
  - against `host.exchange_hessian` (16 eps of its `absolute=True` twin)
    over `Cᵀ Ds C`: every K class with `la + lc + lb + ld <= 4` (70, g
    included) on a three-atom basis with an s, p, d, f and g shell on each
    atom, one bra pair `(l_a on A, l_c on B)` against one ket pair `(l_b
    on B, l_d on C)` (every term live);
  - witnessed against libcint (`oracle`, `slow`):
    `oracle.generate.hkx_array` (`int2e_ipip1` / `_ipvip1` / `_ip1ip2`
    `_cart`, contracted with the closed form `Gam = D (x) D` in K's
    pairing) on three atoms with a g shell on A and an s on B and on C,
    the spherical density's g-g block zero, so the nine `sshkx_` classes
    with each `l` in {0, 4} and no g-g pair are the whole `d2 E_K`: gate
    1e-12 of `max|H|`, and their sum held to `H = Hᵀ` and `SUM_A H = 0`
    within 1e-13 of the absolute twin. Measured: 1.0e-14 of `max|H|`;
    asymmetry 2.8e-19 and the translational residual 6.7e-18 of the
    twin (libcint's own residual is 2.2e-15 of `max|H|`).
- **Ladder** `--hess-k-sph-l [LMAX]` (0..4, bare 2): every K class with
  each `l <= LMAX`, less `kernel_hkx.SPH_REFUSED`. Not in the bare
  default or `KERNEL_GEN_CMD`. `test/test_emit_hess_k_sph.py` compiles
  every unit by nvcc and hipcc (the first in the compile sample, the rest
  `slow`).
- **Measured** (`data/measured/hkx_g.json`, `measure/measure_hkx_g.py`,
  `devtools/measure.sh hkx-g-compile`, a compiler and no card, nvcc 13.0
  `sm_86` and hipcc 7.2.4 `gfx1200`, device-less 4-core cloud container,
  2026-12-09). The rule was declared before any row (the store's first
  commit holds the rule alone): every unit compiled alone, killed at
  300 s, admissible at <= 41,120 B of stack on both arches
  (FreeBreakfast's bar, #779 / #789 / #795). The top classes were probed
  by hand first, as #802 asks (the module docstring has the figures).
  - **All 625 units are admissible on both arches**, so `SPH_REFUSED`
    is empty (held to the rows by the store's check). None was killed;
    no unit compiled for more than 13 s.
  - The top classes, option (a), each alone:

    | unit | class | `sm_86` stack | regs / spill stores | nvcc | `gfx1200` stack | regs / spill | hipcc |
    |---|---|---|---|---|---|---|---|
    | `sshkx_44_44` | (gg\|gg) | 40,752 B | 255 / 29,880 B | 11.1 s | 33,904 B | 192 / 2,866 | 11.9 s |
    | `sshkx_43_44` | (gf\|gg) | 33,376 B | 255 / 21,840 B | 9.4 s | 29,104 B | 192 / 2,454 | 11.1 s |
    | `sshkx_34_44` | (fg\|gg) | 33,232 B | 255 / 21,568 B | 9.2 s | 29,056 B | 192 / 2,407 | 9.8 s |
    | `sshkx_44_22` | (gg\|dd) | 29,568 B | 255 / 14,776 B | 6.7 s | 20,992 B | 192 / 1,341 | 8.7 s |
    | `sshkx_42_42` | (gd\|gd) | 21,936 B | 255 / 6,824 B | 5.9 s | 18,704 B | 192 / 1,288 | 9.0 s |

    (The class column is the integral `(ac|bd)` the name spells, `(la lc
    | lb ld)`; the density pairs `D_ab D_cd` straddle it.)
  - `sm_86`: worst stack `sshkx_44_44` at 40,752 B, **368 B under the
    bar**. That is the thinnest margin of any family held to it: the
    tower at `L + 2 = 18` is the frame. Next are `sshkx_44_43` at 37,696 B
    and `sshkx_44_34` at 37,488 B. Median 5.6 s and 10,928 B.
  - `gfx1200`: worst `sshkx_44_44` at 33,904 B; the slowest compile is
    `sshkx_44_34` at 13.0 s. Median 6.1 s and 9,120 B. The hip half shared
    the 4-core box with interpreted test runs, so its wall-clocks are
    upper bounds. The stack and register figures are the compiler's and
    do not depend on load.
  - The sm_86 frame is mostly spill (29,880 B of spill stores at 255
    registers at (gg|gg)): a variant that holds less of the tower live
    would buy margin. None was needed under the rule, so none was built.
- **Not done:** any card run or clock (#802 does not gate timing; this
  container has no card; the clock owed is one class at molecule scale,
  about 100k tasks, #807); option (b) and the d2 choice (#807); several
  densities a launch (`hkx` takes one; FreeBreakfast's CASSCF needs it for
  `J`, part 1, not for `K`). Parts 1, 3 and 4 of #802 are #804, #805 and
  #806.

## What is not done

- The gather of the derivative kets is the host's (the design's step 3),
  so the on-card chain reads `D1` back once, as the J chain reads `Dmax`
  back for its sort; the derivative kets are unsorted and unscreened (the
  chain's plan runs at tau = 0). The chain is witnessed on four bases, not
  on a molecule with f (the f cell is a synthetic two-atom s, f basis,
  held to the host; a libcint golden over cc-pVTZ is not built).
- The skeleton Coulomb and exchange terms and (below) the one-electron
  and DF `(P|Q)`, `(mn|P)` skeletons only. Not built: the nuclear
  repulsion as a
  kernel (it is host-side), the derivative Fock matrices `F^x` (only
  their exchange part, "The exchange derivative matrix", and their
  one-electron part, "The one-electron derivative matrices", are built;
  `J^x` is #688) and the CPHF response, so no whole RHF Hessian is
  assembled or checked against `pyscf.hessian.rhf`.
- The bra–ket term runs the `[p|q]` kernel `3 n_atom` times per class
  pair, each over the kets touching one atom (about `6 n_ket` kets in all),
  and `hjab` adds `18 n_atom` atomics per bra record whether or not the
  atom's `Jp1` row is zero. A per-atom ket mask or a block mapping is a
  follow-up.
- The ladder stops at (ff). Only the compile is measured
  (`data/measured/hjab.json`); no clock, rolled against unrolled or
  otherwise. Nothing is screened, Cartesian only.

## The one-electron Hessians (`S`, `T`, `V`)


**Status: implemented host-side and as generated kernels, compiled by
nvcc and hipcc and run on both cards** (H₂O/STO-3G and cc-pVDZ, classes
through (dd), against the host; the table below) -- in the unrolled
`d2v`; the low-stack `d2v`, the default from `la + lb = 4`, is interpreted
only, not compiled by a vendor compiler nor run on a card. This is
the derived note for the one-electron `derivative_order = 2` keys: the contracted
second nuclear derivatives of the overlap, the kinetic energy and the
nuclear attraction (its operator's centre–nucleus and nucleus–nucleus
terms included) -- the one-electron skeleton of an SCF hessian. It says
what is generated, what it is checked against, and what is not done. The
session that built it had no device compiler and no card (every ordered
class through (ff) passed clang 18's CUDA front end, `-fsyntax-only -Wall
-Wextra`, a proxy); a later session (2026-10-27) compiled and ran them.

**Nothing here is scored.** No published table covers these hessians; the
rule is McMurchie & Davidson's (`docs/references.md` entry 46) applied
twice, and the kernels are this repo's own design. No `claims.json`
record, cell or floor was added.

The spike this ports is `experimental/mmd/hessian/` (s and p, numpy),
which checked the same rule against libcint's `int1e_ipip*` / `_ip*ip`
and `pyscf.hessian.rhf` to ~1e-11 of max. That spike is not imported
anywhere; its two-electron second derivatives and its CPHF response are
not ported here (the skeleton Coulomb term is this note's first part).

### Their keys

`spec.DERIVATIVE_ORDERS` is `(0, 1, 2)`. Order 2 is legal on
`spec.HESSIAN_TARGETS` -- `S`, `T` and `V` beside `JAB`, `K`, `METRIC`
and `ERI3`, each on MMD -- and every
other target, and HGP, refuses it with `_HESSIAN_REFUSAL`. A hessian
class is its integral's class, so `overlap/d2/(2,1)/b1/s/literal`
differs from the d0 and d1 keys in the `d` segment alone, and every
existing key is byte-identical. Unbatched, for each target's d0 reason.

### What a d2 kernel writes

As at d1, not the derivative integrals (a `[n_atom, 3, n_atom, 3, n_ao,
n_ao]` tensor) but their contraction with a matrix:

    H[A, k, B, l] += SUM_mn M_mn d2X_mn / dR_{A,k} dR_{B,l}

`M = D` for `T` and `V`, `W` for `S`; the signs are the caller's. The
per-Cartesian-pair weights are `gradient.host.pair_weights`'
(`M[a, b] + M[b, a]` off the diagonal, `M[a, a']` on it), exact for any
`M`. `H` is zeroed by the caller; every kernel only adds.

### The rule

The gradient's rule (`gradient.md`) applied twice. On one axis factor
`f_ij` (`E^{ij}_t`, `S_ij`, or the kinetic `K_ij`):

    dA f_ij    = 2 alpha f_{i+1,j} - i f_{i-1,j}
    dA dA f_ij = 4 alpha^2 f_{i+2,j} - 2 alpha (2i + 1) f_ij + i (i - 1) f_{i-2,j}
    dA dB f_ij = dA (2 beta f_{i,j+1} - j f_{i,j-1})

and a component on two different axes is the product of the two first
derivatives. So the `E` tables are raised two above the class on each
side (`T`'s ket four, for the Laplacian), and `V`'s `[t]^(0)` two Hermite
orders above, from the same primitive pair. `V`'s operator moves with its
nucleus, `d/dC_k [t]^(0)(P - C) = -[t + 1_k]^(0)`:

    centre-centre    -Z SUM_t H^{XY,kl}_t [t]^(0)
    centre-nucleus   +Z SUM_t H^{X_k}_t   [t + 1_l]^(0)   at (X, k, C, l) and (C, l, X, k)
    nucleus-nucleus  -Z SUM_t H^0_t       [t + 1_k + 1_l]^(0)

No translational invariance is used: every ordered pair of centres and
nuclei is computed, so `SUM_A H[A, k, B, l] = 0` is a check.

### The host reference (`hessian/host_1e.py`)

`overlap_hessian`, `kinetic_hessian` and `potential_hessian(one_centre=)`
(`E_nuc`'s is `hessian.host`'s), pure Python on the AO layer, over
`gradient.host`'s sweep (shell pairs `i <= j`, `primitive_pairs` order,
`shell_atoms`, `pair_weights`). **By another route than the kernels**:
`experimental/mmd/hessian/ints2.py`'s, each 3-D Cartesian differentiated
as a list of `(coefficient, moved Cartesian)` (`d_centre`, `d2_centre`)
and every term an ordinary 3-D integral of moved Cartesians, `T` by the
3-D Laplacian on the ket. `absolute=True` takes every factor in `|.|`:
the round-off scale the kernel tests use.

### The kernels (`hessian/kernel_h1e.py`)

`build_h1e_kernel(spec | (target, la, lb))` → `d2s_`, `d2t_`,
`d2v_{la}{lb}` (not `hs_`: the HGP one-electron ladder has those names).
`kernel_g1e`'s record head, weights, table reader and launch are reused
unchanged, and so is its parameter block, with the one OUT
`H[n_atom, 3, n_atom, 3]`. One thread per primitive-pair record. Each
component `d/dX_k d/dY_l` is an operator per axis (`axis_ops`): `X` on
axis `k`, `Y` on axis `l`, both on one axis when `k == l`; every operated
factor is a pooled local declared where first read. 21 components per
record (`AA` and `BB` with `k <= l`, `AB` all nine), scattered with 36
`AtomicAdd`s (the symmetric blocks mirrored, `AB` written at `(A, k, B,
l)` and `(B, l, A, k)`).

- `d2s`: `PROD_d (op_d E)^{a_d b_d}_0`.
- `d2t`: the kinetic bracket `SUM_m PROD_d op_d (K on m, S elsewhere)`.
- `d2v`: the Hermite densities `H^{ops}_t = SUM_r w_r PROD_d (op_d E)_t`
  for every operator triple a component, a first derivative or nothing
  needs, once per record; then per nucleus, serially (`kernel_v`'s
  mapping), the plan's `[t]^(0)` at Hermite order `L + 2`
  (`kernel_v.v_plan((la, lb + 2))`, `recurrence_body` unchanged), the
  centre-centre accumulators and 45 nucleus atomics (36 centre-nucleus,
  9 nucleus-nucleus).

Text size (cuda, unrolled): `d2s` 16 KB at (ss) to 211 KB at (ff),
`d2t` 32 KB to 456 KB, `d2v` 35 KB, 190 KB at (pp), 440 KB at (pd),
1.08 MB at (dd) and 4.9 MB at (ff).

### The low-stack `d2v`

From `la + lb = 4` (`h1e_lowstack`: `V`'s Hermite order `la + lb + 2 >=
kernel_v.LOWSTACK_MIN_LSUM = 6`, the order at which `V`'s own low-stack form
takes over), `build_h1e_kernel` emits `d2v` in a looped form by default,
with the same name, parameters, launch and `H` contract;
`lowstack=True` / `False` forces either form of `V` at any class, and `S`
and `T` have one form (they refuse `True`). It forms no Hermite density.
Instead:

- the weights go into a local `W[n_rows]` by loops (the same rule);
- per nucleus, after the unchanged prelude and `recurrence_body`, the
  `[t]^(0)` go into a local `R` in `hermite_targets(L + 2)` order;
- per block row (`e_fragment.cartesian_loops`), each axis's operated
  factors `F{op}[d, t] = (op E)^{a_d b_d}_t` (`op` in `"" A B AA AB BB`)
  are filled by short loops, `operated`'s rule term for term (its
  `- n f` term behind an `If` on `0 < n` and its source's reach), so each
  entry is the unrolled pooled local's value bitwise;
- the 28 operator triples (21 components, 6 first derivatives, the plain
  density) are contracted as rolled `t` loops against `R[t + up]`, every
  shift a triple needs read in one pass, into 45 accumulators;
- then the same `hXY_kl -= Z_C q`, the same 45 nucleus atomics and the
  same 36-atomic scatter.

The sums are regrouped by row instead of by Hermite index, so the two
forms agree to rounding. Text (cuda): 113 KB at (pf), 115 KB at
(dd), 135 KB at (df), **161 KB at (ff)**, so every default hessian unit
through (ff), in both orientations and for both vendors, is under the
512 KiB file cap (`test_emit_hess_1e.py` asserts it). Below the rule the
unrolled text is unchanged byte for byte. The unrolled `d2v_22` is pinned
by its old digest, under the key `d2v_22.unrolled`.

The frame, read from clang 18's PTX (`-O3`, `__local_depot`; no ptxas
here, so not nvcc's figure): 7.4 KB at (dd) and 12.9 KB at (ff), of which
the `(la + 2, lb + 2)` axis tables, shared with `kernel_g1e`'s record
head, are 5.4 and 9.5 KB. The unrolled form shows no depot in PTX,
because its spills happen in ptxas. It keeps 1,760 densities (14 KB) live
across the nucleus loop at (dd) and 3,780 (30 KB) at (ff), and every
pooled factor besides. No `sm_86` or `gfx1200` frame, spill or timing is
measured for either form.

**Compact `d2v` tables (#1265)**, opt-in (`compact=True`, the low-stack
`d2v` only): the record head's tables keep only `t <= i + j`
(`kernel_gk.tables_fragment`, read through `operated_value(...,
index=kernel_gk.compact_index)`, `d2eri3`'s #1263 move), 216 doubles a
side at (ff) against 396; **bitwise** the dense low-stack form for every
ordered class through (ff), interpreted (`test_kernel_h1e.py`).
Stand-alone nvcc 13.0, `sm_86`: `d2v_33` 17,216 -> 13,024 B. Compiled by
nvcc and hipcc at (dd) and (ff). Timed on the RX 9060 XT (FreeBreakfast#1265, CH2O cc-pVTZ, median of 15): 0.98x at (pf), 1.01x at (df), 1.05x at (dd), 1.08x at (ff) the dense form's time, bit-identical on the card.

### The low-stack `d2s` and `d2t` (#1263)

`S` and `T` read only `E^{ij}_0`, so their unrolled frame is not the
tables: ptxas scalarizes the constant-indexed tables, and the 23,192 B of
`sm_86` stack at `d2t_33` (9,544 B at `d2s_33`) is the spill of the
pooled operated factors, every one live across the 21 components. The
opt-in low-stack form (`lowstack=True`; the default stays the unrolled
text, byte for byte) keeps the column `t = 0` alone
(`e_fragment.axis_overlap_tables_fragment`, the same recurrence with the
locals nothing stored reads dropped), fills `W` by the low-stack `d2v`'s
loops, and per block row declares each axis's operated factors at `t = 0`
by `operated`'s rule with the row's indices at run time (`S`, and for `T`
the kinetic `K` from the same column), then adds `w_r` times the same
products into the 21 components. The rows run in `block_rows` order and
every expression is the unrolled one's, so the two forms agree
**bitwise**, interpreted, for every ordered class through (ff)
(`test_kernel_h1e.py`). Read off a FreeBreakfast build (nvcc 13.0, `sm_86`,
device-linked): `d2t_33` 1,952 B, `d2t_23` 1,440 B, `d2t_22` 1,136 B,
`d2s_33` 1,664 B. Compiled by nvcc and hipcc at (dd) and (ff)
(`test_emit_hess_1e.py`); not run on a card here, not timed.

### The generator

`python -m felizjueves.emit --hess-one-e-l [LMAX]` (2 bare, 0..3, a 2 above)
adds `d2s_`, `d2t_`, `d2v_{la}{lb}` for every `la <= lb <= LMAX` beside
the J ladders; never in the no-flag output and not in `KERNEL_GEN_CMD`.
The goldens are the six classes (ss) through (dd) per backend
(`test/golden/{cuda,hip}/d2{s,t,v}_*`), plus `d2v_33` (the low-stack form
at (ff)); the unrolled `d2v_22`, over the 512 KiB file cap, is pinned by
byte count and sha256 in `test/golden/hessian_digests.json`.

### Witnesses, and what ran where

| What | Against | Where | Worst |
|---|---|---|---|
| `hessian.host_1e`, `S` `T` `V` | central FD (`h = 1e-4`) of `gradient.host`, itself FD-held to the libcint-witnessed integrals | H₂O/STO-3G, a two-atom s/p basis; H₂O/cc-pVDZ `slow` (`test_hessian_host_1e.py`) | ~3e-9 – 8e-9 of `max\|H\|` (`O(h²)`), gate 1e-7 |
| the same | `SUM_A H = 0`; `H = H^T` | the same | invariance 4.5e-12 of `max\|H\|` (`T`, the O 1s cancellation; gate 1e-10); symmetry ~5e-16 (gate 1e-13) |
| `kernel_h1e`, interpreted | `hessian.host_1e` per class, `M` non-symmetric | every ordered class (ss)–(ff) on HF/cc-pVTZ (above L + 2 = 4 `slow`); whole H₂O/STO-3G (`test_kernel_h1e.py`) | 0.35 eps of the absolute twin (`d2v_12`), gate 16 eps |
| the low-stack `d2v`, interpreted | the same, every class also in the form its default does not pick | every ordered class (ss)–(ff) on HF/cc-pVTZ; whole H₂O/STO-3G (`test_kernel_h1e.py`) | 0.27 eps of the absolute twin (`d2v_12` forced), gate 16 eps |
| the units | clang 18 CUDA front end, `-Wall -Wextra` | all 48 ordered classes through (ff), here; the low-stack `d2v_22` and `d2v_33` | no diagnostic (a proxy) |
| nvcc / hipcc compile | #92's warning filter | `test_emit_hess_1e.py`'s `cuda` / `hip` cases, `sm_86` and `gfx1200` | passed, no warning in generated text |
| on a card | `hessian.host_1e`, within 1e-14 of the absolute twin | `test_hess_device.py` (generator `test/hess_driver.py`, on the shared runner since #659, which ran on both cards on 2026-10-30), H₂O/STO-3G, cc-pVDZ `slow`; RTX 3080 and RX 9060 XT, 6 cases per card, the UNROLLED `d2v` (before the low-stack form) | 1.57e-16 (CUDA), 2.30e-16 (HIP) of the scale, both `d2v` on cc-pVDZ |
| the low-stack `d2v` on a card | the same | `test_hess_device.py` | **not run** (no card or vendor compiler in that session) |

### What is not done

- The two-electron second derivatives are this note's first part and
  "The exchange Hessian" (through (ff|ff), #691); no CPHF response, no assembled
  RHF hessian; `experimental/mmd/hessian` has the
  rest for s and p, in numpy.
- Nothing above (dd) has run on a card; nothing measured.
- The low-stack `d2v` is not measured: no frame, spill or clock on
  either card, and nothing says which form is faster. Its frame is mostly
  the shared `(la + 2, lb + 2)` axis tables, which keep slots no read
  reaches (`t > i + j`, the doubly raised corner); packing them is a
  follow-up. `S` and `T` stay unrolled (`d2t_33` is 456 KB).
- No screening, Cartesian only.

## The dipole and quadrupole Hessians (`hessian/kernel_d2mu.py`)

**Status: generated, interpreted through (ff) against the host, the host
held to central differences of the libcint-witnessed d1 host; every unit
through (ff) compiled warning-free by nvcc 13.0 (sm_86) and hipcc / ROCm
7.2.4 (gfx1200), 2026-11-08, a device-less cloud container;
not run on a card, not measured.**

`Target.DIPOLE` and `Target.QUADRUPOLE` at `derivative_order = 2`, MMD
only: `dipole/d2/(la,lb)/b1/dipole/literal` and
`quadrupole/d2/(la,lb)/b1/quadrupole/literal` (the HGP moment at d2 is
`kernel_hd2mu`'s, the next section). The kernel writes, per component `c` of
`<a| q (r - C)^(ex,ey,ez) |b>` (x, y, z; or the raw second moments xx,
xy, xz, yy, yz, zz, `kernel_mu`'s order),

    H[c, A, k, B, l] += SUM_mn M_mn d2MU^c_mn / dR_{A,k} dR_{B,l}
                                                 H[n_comp, n_atom, 3, n_atom, 3]

the skeleton (fixed-density) term of the dipole's (or quadrupole's)
second nuclear derivative -- the electronic part of an IR intensity's
derivative of the atomic polar tensor, or the Raman / quadrupole analogue;
the response is the caller's. It is `d2s` with the overlap factor replaced
by the d1 kernel's moment factor: per axis `F^n_ij = SUM_{t <= min(n,
i+j)} E^{ij}_t M^n_t` (`kernel_gmu.moment_reader`, the Hermite moments
about `C` at the record's `P`), and `kernel_h1e.operated`'s rule once or
twice per axis (`kernel_h1e.axis_ops`, the 21 centre-centre components) on
`E` tables two indices up on each side. **The origin is fixed, not a
nucleus**: there is no operator term, so the blocks are centre-centre only,
as for `S`, and `SUM_B H^c[A, k, B, l]` is the origin shift of the d1
gradient -- `q delta_cl G_S[A, k]` for the dipole, `q (delta_cl
G_MU^d[A, k] + delta_dl G_MU^c[A, k])` for the quadrupole's `cd`, a check.
`C` and `q` are runtime scalars; `H` is zeroed by the caller; `36 n_comp`
`AtomicAdd`s per record. One form (unrolled): `d2mu_33` is 461 KB of CUDA
source and `d2quad_33` 815 KB, neither tracked.

The host reference is `hessian.host_1e.multipole_hessian` (one `H` per
component), by `host_1e`'s other route: each 3-D function differentiated
as moved Cartesians, then the 3-D moment of each.

| What | Against | Where | Worst |
|---|---|---|---|
| `host_1e.multipole_hessian` | central FD (`h = 1e-4`) of `gradient.host.multipole_gradient`, itself held to libcint's `int1e_irp` / `int1e_irrp` | H₂O/STO-3G (`test_kernel_d2mu.py`) | ~4e-9 / 6e-9 of `max\|H\|` (`O(h²)`), gate 1e-7 |
| the same | the origin shift through the d1 hosts; `q` an exact factor | H₂O/STO-3G | gate 1e-13 of `max\|H\|`; bitwise |
| `kernel_d2mu`, interpreted | the host per class, `M` non-symmetric | every ordered class (ss)–(ff) on HF/cc-pVTZ (above L + 2 = 4 `slow`); whole H₂O/STO-3G | 0.23 / 0.27 eps of the absolute twin (`d2mu_10`, `d2quad_10`), gate 16 eps |
| the goldens | text | (ss)–(dd), 12 per backend (`test_emit_hess_mu.py`) | -- |
| nvcc / hipcc compile | #92's warning filter | `test_emit_hess_mu.py`'s 40 `cuda` / `hip` cases through (ff) | passed, no warning in generated text (2026-11-08) |
| on a card | -- | -- | **not run**: no device harness, no card in that session |

Emit ladder `python -m felizjueves.emit --hess-mu-l [LMAX]` (2 bare,
0..3), never in the bare default nor `KERNEL_GEN_CMD`.

### What is not done

- No device harness and no card; nothing measured.
- No libcint d2 witness directly (`int1e_ipiprp`-style moment Hessians
  were not wired): the host is held to finite differences of the
  libcint-held d1 host instead.
- The traceless (Buckingham) quadrupole is the caller's linear map of the
  raw moments; the nuclear contribution and the response are the caller's.

## The dipole and quadrupole Hessians on HGP (`hessian/kernel_hd2mu.py`)

**Status: generated, interpreted through (ff) against the host and
against `d2mu_` / `d2quad_`; every unit through (ff) compiled by nvcc 13.0
(sm_86) and hipcc / ROCm 7.2.4 (gfx1200), 2026-11-09, a device-less cloud
container; not run on a card, not measured.**

The first `derivative_order = 2` key off its target's native engine:
`(DIPOLE, HGP)` and `(QUADRUPOLE, HGP)` are `spec.HESSIAN_OFF_NATIVE`,
keyed `dipole/d2/(la,lb)/b1/dipole.hgp/literal` and
`quadrupole/d2/(la,lb)/b1/quadrupole.hgp/literal` (on Rys a moment at d2
is still refused). The contraction is the previous section's, `H[c, A, k,
B, l] += SUM_mn M_mn d2MU^c_mn / dR_{A,k} dR_{B,l}`, `H[n_comp, n_atom, 3,
n_atom, 3]` zeroed by the caller, `C` and `q` runtime scalars; the route
is the HGP d1 kernels' (`gradient.kernel_hgmu`, `kernel_hgquad`):

- **The operator on the ket.** Each `(r - C)_d = (r - B)_d + BC_d`, `BC =
  B - C`, so `MU_d(a, b) = (a|b+1_d) + BC_d (a|b)` and `Q_de(a, b) =
  (a|b+1_d+1_e) + BC_e (a|b+1_d) + BC_d (a|b+1_e) + BC_d BC_e (a|b)`,
  every `(.|.)` an overlap.
- **The derivative rule twice, on the Gaussian.** `dA_k X(a, b) = 2 alpha
  X(a+1_k, b) - a_k X(a-1_k, b)` (`dB_k` likewise) applied twice, before
  the rewriting above, so `BC` is never differentiated and, `C` being fixed,
  there is no operator term: centre-centre blocks only (`AA`, `BB`, `AB`,
  `kernel_h1e.COMPONENTS`' 21), as `d2mu_`'s. Each block is a sum of terms
  `coef (2 alpha)^p (2 beta)^n X(a', b')`, `p + n <= 2`, like terms merged
  (`kernel_hd2mu.second`).
- **Six contracted tables.** `alpha` and `beta` are per primitive, so each
  weight -- `1`, `2 alpha`, `2 beta`, `4 alpha^2`, `4 beta^2`, `4 alpha
  beta` -- is folded into the boundary `(e|0)` before the contraction, as
  `kernel_hgs` folds two at d1; each table has its own HRR on contracted
  values (a table no term reads is left out: table 0 at (ss)). One overlap
  VRR per primitive pair to `la + lb + e + 2` feeds them all.
- One thread per contracted shell pair, both centres computed (no
  translational invariance), `36 n_comp` `AtomicAdd`s per shell pair.
  Staged by `gradient.host.pair_records(..., ket_centre=True)`, `hgquad_`'s
  parameter block with `H` for `G`.

One form (unrolled): `hd2mu_33` is ~2.0 MB of CUDA source and `hd2quad_33`
~4.3 MB, neither tracked -- four to five times `d2mu_33` / `d2quad_33`,
since every Cartesian pair's block reads its own HRR outputs where MMD
reads per-axis factors. A low-stack or rolled form is a follow-up.

| What | Against | Where | Worst |
|---|---|---|---|
| `kernel_hd2mu`, interpreted | `host_1e.multipole_hessian` per class, `M` non-symmetric, `C` off every nucleus | every ordered class (ss)–(ff) on HF/cc-pVTZ (above L + 2 = 4 `slow`) | 6.0 eps of the absolute twin (`hd2quad_32`), dipole 3.3 (`hd2mu_20`); gate 16 eps (`test_kernel_hd2mu.py`) |
| the same | `d2mu_` / `d2quad_` interpreted, per class | the same classes | the same gate |
| the same | the host, the symmetry `H[c,A,k,B,l] = H[c,B,l,A,k]`, and the origin shift through the d1 hosts | whole H₂O/STO-3G; CO/cc-pVTZ (`slow`) | the same gate; 1e-13 / 1e-12 of `max\|H\|` |
| the goldens | text | (ss) (sp) (pp), 6 per backend (`test_emit_hd2mu.py`) | -- |
| nvcc / hipcc compile | #92's warning filter | `test_emit_hd2mu.py`'s 40 `cuda` / `hip` cases through (ff) | passed, no warning in generated text (2026-11-09; 6m21s for the 40 at `-n 4`, `hd2quad_33` the longest) |
| on a card | -- | -- | **not run**: no device harness, no card in that session |

Emit ladder `python -m felizjueves.emit --hgp-hess-mu-l [LMAX]` (2 bare,
0..3), never in the bare default nor `KERNEL_GEN_CMD`; names `hd2mu_` and
`hd2quad_`, so none collides with another ladder's.

### What is not done

- No device harness and no card; nothing measured, no stack reading.
- No HGP Hessian of any other target: `S`, `T`, `V`, `J`, `K` at d2 on HGP
  stay refused.
- Everything the MMD section lists as not done (no direct libcint d2
  witness; the traceless form, the nuclear term and the response are the
  caller's).
## The one-electron Hessians on HGP (`hessian/kernel_hgd2.py`)

**Status: generated, interpreted through (ff) against the host and the MMD
kernels; every unit through (ff) compiled warning-free by nvcc 13.0
(sm_86) and hipcc / ROCm 7.2.4 (gfx1200), 2026-11-09, a device-less cloud
container; not run on a card, not measured.**

`S`, `T` and `V` at `derivative_order = 2` on `Engine.HGP`
(`spec.HESSIAN_OFF_NATIVE`): `overlap/d2/(la,lb)/b1/s.hgp/literal`,
`kinetic/d2/(la,lb)/b1/t.hgp/literal`, `nuclear/d2/(la,lb)/b1/v.hgp/literal`.
The same contraction as `d2s_` / `d2t_` / `d2v_` ("The one-electron
Hessians", above),

    H[X, k, Y, l] += SUM_mn M_mn d2X_mn / dR_{X,k} dR_{Y,l}

on the route of the d1 HGP kernels `hgs_`, `hgt_`, `ghv_`: Obara & Saika's
VRR per primitive pair, the contraction, Head-Gordon & Pople's HRR on
contracted values. Nothing of MMD's (no `E`, no Hermite `[t]^(0)`).

**The rule twice.** `D_k |a) = 2 alpha |a + 1_k) - a_k |a - 1_k)` composed
with itself gives

    D_l D_k |a) = 4 alpha^2 |a + 1_k + 1_l)
                  - 2 alpha [(a_l + d_kl) |a + 1_k - 1_l) + a_k |a - 1_k + 1_l)]
                  + a_k (a_l - d_kl) |a - 1_k - 1_l)

and `D^A_k D^B_l` is the rule once on each index. The exponents are per
primitive and the HRR's `AB` is not, so every power is folded into the
boundary before the contraction, `hgt_`'s device: one contracted table per
weight `(2 alpha)^p (2 beta)^q beta^n` that some term reads (`tables`), each
its own HRR, all on one VRR per record (to `la + lb + 2`; `T` two more on
the ket).

**Which blocks are computed.** `S` and `T` depend on `A - B` alone: the
kernel forms the six symmetric `h_kl = SUM_r w_r D^A_k D^A_l (r)` and adds
`+h` to the `AA` and `BB` blocks, `-h` to `AB` and `BA` (36 `AtomicAdd`s
per shell pair). `T`'s value is `hgt_`'s kinetic combination of the
`beta^n` tables at each derivative power. `V`'s one nucleus depends on
`A - C` and `B - C` alone, so per nucleus the kernel forms the 21
centre-centre sums (`AA`, `BB` symmetric, `AB` not) from six tables
`(2 alpha)^p (2 beta)^q`, `p + q <= 2`, writes the nucleus blocks by `dC =
-(dA + dB)` -- `H[A, C] = -(AA + AB)`, `H[B, C] = -(AB^T + BB)`, `H[C, C] =
AA + AB + AB^T + BB`, and their transposes, 45 `AtomicAdd`s per nucleus --
and accumulates the centre blocks over the nuclei, added once after the
loop (36). The record loop runs inside the nucleus loop, `ghv_`'s reason (a
contracted table is one nucleus's), so the seed and Boys values are
recomputed per nucleus.

One thread per contracted shell pair, `gradient.host.pair_records`'
staging, `kernel_g1e.weights`' `w_r` (exact for any `M`), `H[n_atom, 3,
n_atom, 3]` zeroed by the caller. One form, unrolled: at (ff) `hgd2t_33`
and `hgd2v_33` are ~1 MB of CUDA source each, 21,656 B and 19,200 B of
`sm_86` stack by one ptxas reading (13 s / 12 s of nvcc), not a stored row;
no low-stack form.

| What | Against | Where | Worst |
|---|---|---|---|
| `kernel_hgd2`, interpreted | `host_1e` per class, `M` non-symmetric, and `d2s_` / `d2t_` / `d2v_` interpreted on the same pairs | every ordered class (ss)–(ff) on HF/cc-pVTZ (above L + 2 = 4 `slow`) | 2.02 eps of the absolute twin (`hgd2t_30`); `S` 0.57, `V` 0.22; gate 16 eps |
| the same, whole | `host_1e`; `H = H^T`, `SUM_A H[A] = 0` | H₂O/STO-3G; CO/cc-pVTZ (`slow`) | 0.18 / 0.08 eps |
| the goldens | text | (ss) (sp) (pp), 9 per backend (`test_emit_hgp_hess.py`) | -- |
| nvcc / hipcc compile | #92's warning filter | `test_emit_hgp_hess.py`'s 60 `cuda` / `hip` cases through (ff) | passed, no warning in generated text (2026-11-09) |
| on a card | -- | -- | **not run**: no device harness, no card in that session |

Emit ladder `python -m felizjueves.emit --hgp-hess-l [LMAX]` (1 bare,
0..3), never in the bare default nor `KERNEL_GEN_CMD`.

### What is not done

- No device harness and no card; nothing measured.
- No low-stack form: the (ff) frames above #613's 14,000 B are a reading,
  not a decision.
- No HGP Hessian of any other target but the moments (`hd2mu_`, its own
  section): the two-electron energies and the DF integrals are refused
  with their reason.

## The one-electron derivative matrices (`S^x`, `T^x`, `V^x`, #687)

**Status: implemented host-side and as generated kernels, interpreted
through (ff) and held to libcint, compiled by nvcc and hipcc through (dd);
not run on a card** (the session that built them had both compilers and
no card; the device test is written, its compile-only twins green).

An analytic RHF Hessian needs, per perturbation `x = (atom X, axis k)`,
the CPHF right-hand side `B^x_ai = F^x_ai - eps_i S^x_ai - ...`, with
`F^x = h^x + J^x[D] - 1/2 K^x[D]` the skeleton derivative Fock matrix, and
`B^x` has to exist explicitly in occ x virt for all `3 n_atom`
perturbations. A d1 kernel writes a contraction, `G[atom, k] += SUM_mn
M_mn dX_mn/dR`, which cannot produce it. These kernels are the
one-electron half: `S^x` and `h^x = T^x + V^x` as `[3, n_ao, n_ao]`
Cartesian matrices, row-major (spherical is the caller's, `U X U^T`).

### Their keys

The matrix form is a kernel-body LEVER (`levers.VOCABULARY`), as the DF
metric's uncontracted derivative is (#693, `gradient.kernel_ipmetric`):
#693's `uncontracted`, widened to `S`, `T` and `V`, is the ip1 form, and
`rinv`, legal on `V` alone, is the operator term. Both are legal at d1
only (`levers.order_refusal`) and on MMD only (the `.hgp` / `.rys` slots
refuse them), and `kernel_ip1e` takes exactly one of them:
`overlap/d1/(2,1)/b1/s/uncontracted`, `nuclear/d1/(2,1)/b1/v/rinv`. A key
without either is the contraction, unchanged. The case registry counts
a lever as a variant of its d1 case (`ips_` is `(mmd, s, 1)`).

### What they write

The **ip1 form** (`ips_`, `ipt_`, `ipv_{la}{lb}`): the derivative on the
centre of the matrix's FIRST index, every atom in one launch per pair
class (the `gs` / `gt` / `gv` launch, one thread per record),

    X1[k, m, n] += d X_mn / dA_k        A the centre of m

libcint's `int1e_ipovlp` / `int1e_ipkin` / `int1e_ipnuc`, negated. A
record of shell pair `i <= j` on `A`, `B` writes its `(m, n)` block (the
`dA` rule) and, off the diagonal, its `(n, m)` block (the `dB` rule); a
diagonal pair's records are every ordered primitive pair, so its `dA`
sum is already the block's whole first-index derivative and it writes
that alone. The caller gets atom `X`'s matrix as the rows of `m` on `X`
plus that slab's transpose. `kernel_g1e`'s record head, rule and per-axis
tables (`axis_tables_fragment(la + 1, lb + 1)`, `lb + 3` for `T`) are
reused; `ips` and `ipt` are `gs` / `gt` per row with no weight, unrolled.
`ipv` holds the basis function's derivative with every nucleus's operator
fixed: per record the nuclei's potential in Hermite space, `U_t = -SUM_C
Z_C [t]^(0)(P - C)` over `|t| <= L + 1` (`kernel_v.v_plan((la, lb + 1))`
per nucleus, into a local `R`, added into `U`), then per block row the
low-stack `gv`'s rolled sums (`kernel_g1e.lowstack_derivative`) against
`U` -- one form at every class, the frame the tables, `R` and `U`.

**`V`'s operator term** (`iprv_{la}{lb}`, the rinv form) is not in ip1:
`d/dC_k` of the operator at nucleus `C` moved with it,

    XC[k, m, n] += d V^C_mn / dC_k = s Z_C SUM_t E^{ab}_t [t + 1_k]^(0)(P - C)

which is `-Z_C (iprinv + iprinv^T)` with libcint's `rinv` origin at `C`.
One launch per nucleus, its index the kernel argument `nuc` (PySCF's
`with_rinv_at_nucleus` form), writing `[3, n_ao, n_ao]`; `gv`'s
Hellmann–Feynman branch has the same term reduced against `M`. The matrix
is symmetric, so a row writes one value to `(m, n)` and `(n, m)`.

So `dV/dR_X = (X1 rows on X) + (that)^T + XC(X)`, and translational
invariance is `X1 + X1^T + SUM_C XC(C) = 0`; `S` and `T` have no operator
term (`X1 + X1^T = 0`).

### The host reference (`gradient/host.py`)

`overlap_ip1`, `kinetic_ip1`, `potential_ip1` and `potential_rinv`, on the
gradient sweep's shell pairs and records (`_matrix_sweep`), each row by
its own arithmetic: `gradient.host`'s per-axis `E`, derivative rule and
kinetic bracket, `[t]^(0)` injected (`one_centre=`).

### The generator

`python -m felizjueves.emit --ip-one-e-l [LMAX]` (2 bare, 0..3, a 2 above) adds
`ips_`, `ipt_`, `ipv_` and `iprv_{la}{lb}` for every `la <= lb <= LMAX`
beside the J ladders; never in the no-flag output and not in
`KERNEL_GEN_CMD`. The goldens are the six classes (ss) through (dd) per
backend (`test/golden/{cuda,hip}/{ips,ipt,ipv,iprv}_*`, 24 each); every
unit through (ff), both orders, is under the 512 KiB cap (the largest,
`ipt_33`, ~210 KB).

### Witnesses, and what ran where

| What | Against | Where | Worst |
|---|---|---|---|
| the host, `S` `T` `V` ip1 and `V`'s rinv at each nucleus | libcint, `-int1e_ip*` and `-Z_C (iprinv + iprinv^T)`, element by element (#550's gradient fixtures) | H₂O/STO-3G; H₂O/cc-pVDZ `slow` (`test_kernel_ip1e.py`) | 2.8e-15 of `max\|libcint\|` (`V`, cc-pVDZ), gate 1e-12 |
| the host | `X1 + X1^T + SUM_C XC(C) = 0` (`V`); `X1 + X1^T = 0` (`S`, `T`) | the same | 3.2e-16 of `max\|X1\|`, gate 1e-13 |
| `kernel_ip1e`, interpreted | the host per class, every form, `iprv` at two nuclei | every ordered class (ss)–(ff) on HF/cc-pVTZ (above L + 1 = 4 `slow`) | `ips`, `ipt` bitwise; `ipv`, `iprv` <= 2 eps of the class's `max\|X\|`, gate 16 eps |
| the same, whole matrices | libcint, and the invariance | H₂O/STO-3G; cc-pVDZ `slow` | as the host |
| nvcc / hipcc compile | #92's warning filter | `test_emit_ip1e.py`'s 24 units per backend, `sm_86` and `gfx1200`; `test_ip1e_device.py`'s runners | passed, no warning in generated text |
| on a card | the host within 1e-14 of `max\|X\|`, libcint within 1e-12 | `test_ip1e_device.py` (generator `test/ip1e_driver.py`), H₂O/STO-3G, cc-pVDZ `slow` | **not run** (no card in that session) |

### What is not done

- Not run on a card; nothing measured. Above (dd) interpreted only (the
  ladder emits through (ff); the compile goldens stop at (dd)).
- `F^x`'s Coulomb part `J^x` (#688; its exchange part `K^x` is "The
  exchange derivative matrix", #689); the CPHF solve and the whole RHF
  Hessian.
- The ladder emits `la <= lb` only, as `--hess-one-e-l` does; a build
  whose shell order puts the higher `l` first needs the `(lb, la)` units,
  which build and are interpreted but are not on the ladder.
- Cartesian only, no screening; `X1` takes `3 n_ao^2` doubles per matrix
  and `iprv` one launch and one matrix per nucleus.

## The DF metric Hessian (`(P|Q)`)

**Status: implemented host-side and as a generated kernel through (i|i),
interpreted against the host, compiled by nvcc and hipcc, and run on both
cards against the host** (#694). Every class `lP <= lQ <= 6`
is interpreted against the host and compiled by nvcc 13.0 for `sm_86`,
and by hipcc (ROCm 7.2.4) for `gfx1200`, with each unit's compile time
and frame recorded on both arches (`data/measured/d2_df_lowstack.json`).
The device test (`test_hess_df_device.py`) ran on the RTX 3080 and the
RX 9060 XT on 2026-10-31: H₂O/cc-pVDZ against cc-pVDZ-JKFIT (every class
through (f|f)) and the aux-i system per aux `l` (every class through (i|i),
each in its default form), within 9.0e-18 of the host's twin on both, the
bound 1e-14. Nothing is
scored: there is no published board and no claim was added.

### The key

`Target.METRIC` joins `spec.HESSIAN_TARGETS` (MMD only: `metric.hgp` at
d2 is refused). `am` is the aux pair `(lP, lQ)`, so
``coulomb/d2/(1,2)/b1/metric/literal`` differs from its d0 and d1 keys in
the `d` segment alone; every d0 and d1 key is byte-identical.

### What is computed

`H[A, k, B, l] += SUM_PQ W_PQ d2(P|Q) / dR_{A,k} dR_{B,l}` for any
`n_aux x n_aux` matrix `W`. A DF-J energy Hessian's metric term passes
`W = -1/2 d d^T` (the gradient's `W`, `gradient/host_df.py`), skeleton
only: `d`'s response and the assembled DF-J Hessian are not built (the
three-center `(mn|P)` Hessian is the next section).

### The rule: the Hermite shift twice

A single-center `E^a_t` does not depend on its centre, so moving `P`
moves only its Hermite Gaussians, and `[r]^(0)` reads `A - B`:

    d2(P|Q)/dA_k dA_l = SUM_t E^P_t SUM_tau (-1)^{|tau|} [t + tau + 1_k + 1_l]^(0) E^Q_tau =: h_kl
    d2(P|Q)/dA_k dB_l = -h_kl,      d2(P|Q)/dB_k dB_l = +h_kl

`kernel_gmetric`'s contraction with the tower read two indices up: no
raised `E`, and `h` symmetric, so six contractions per pair. It is exact,
not translational invariance assumed (`SUM_A H = 0` by construction).

### The host reference (`hessian/host_df.py`)

`metric_hessian(aux, W, nuclei, *, pq, pairs=, atoms=, absolute=)` takes
**another route**, `host_1e`'s: each aux function differentiated as a list
of moved Cartesians (`d_centre`, `d2_centre`), each term the ordinary
`(u|v)` on the single-center `E` two indices above the class, `[t|tau]`
injected. `absolute=True` is its round-off twin.

### The kernel (`hessian/kernel_d2metric.py`)

`build_d2metric_kernel(cls)`, `d2metric_{lP}{lQ}` (not `hmetric_`: that is
the HGP metric's, `eri/density_fit/kernel_hgp.py`). `kernel_gmetric`'s
mapping and parameter block, `H[n_atom, 3, n_atom, 3]` in place of `G`:
one thread per aux shell pair, both record ranges serially, the weighted
bra density once per bra record, the tower the plan of the `Target.J`
quartet `(lP + 2, 0 | lQ, 0)` at `L + 2` cut to the live
`t + tau + 1_k + 1_l` (`kernel_gmetric.live_body`), and once per pair 36
`AtomicAdd`s (`+h` on the two same-atom blocks, `-h` on the two mixed
ones). `H` is zeroed by the caller.

**The low-stack form (#694)** is the default from `lP + lQ >=
kernel_d2metric.LOWSTACK_MIN_L = 9` (`d2metric_lowstack`; `lowstack=`
forces either form, and the name, parameters, launch and `H` contract are
the same). It is `kernel_gmetric`'s low-stack form read one order up. No
`E` block, weight or density is held. Per record pair the tower is stored
into a local `R[n_t(L + 2)]` as it forms. Per Q row,
`U[t'] = SUM_tau R[t' + tau] E^b_tau` is formed for every `|t'| <= lP +
2` of `lP`'s parity. Per element, the weight is read from `M`, and the six
`h_kl +-= w wt SUM_t E^a_t U[t + 1_k + 1_l]` are rolled over the P
record's single-center tables. The floor is measured
(`devtools/measure.sh d2-df-lowstack-compile`, its rule declared before
any row): every unrolled class through `L = 8` is within #606's 14,000 B
of `sm_86` stack, and at `L = 9` the unrolled (d|i) is 19,216 B. The (g|h)
is 13,888 B there, but the floor is per level. The low-stack (i|i) is
9,200 B and 135 KB of text, and compiles in 1.9 s.

### The generator

`python -m felizjueves.emit --hess-metric-l [AUXMAX]` (2 bare, 0..6, a 2
above) adds `d2metric_{lP}{lQ}` for every `lP <= lQ <= AUXMAX` beside the
J ladders. AUXMAX is the aux `l` per shell, as `--grad-df-aux-l`'s
(#694); the flag was a total-`L` bound before. It is never in the
no-flag output and not in `KERNEL_GEN_CMD`. The 9 classes with `lP + lQ
<= 4` keep their goldens per backend, `test/golden/{cuda,hip}/d2metric_*`
(largest ~36 KB), unchanged by #694. The other 19 classes through (i|i)
are pinned by byte count and sha256 in
`test/golden/d2metric_digests.json`.

### Witnesses, and what ran where

| What | Against | Where | Worst |
|---|---|---|---|
| `hessian.host_df` | central FD (`h = 1e-4`) of `gradient.host_df.metric_gradient`, itself FD-held to the libcint-witnessed `(P|Q)` | a synthetic s/p aux basis on three centres; s/p/d and f/g bases `slow` (`test_hessian_host_df.py`) | ~2.5e-9 of `max\|H\|` (`O(h²)`), gate 1e-7 |
| the same | `SUM_A H = 0`; `H = H^T`; split atoms folded back | the same | gates 1e-12 and 1e-13 of `max\|H\|` |
| `kernel_d2metric`, interpreted | `hessian.host_df` per class, `W` non-symmetric | every class `lP + lQ <= 4` on `test_kernel_gmetric.py`'s aux basis (above `lP + lQ + 2 = 4` `slow`); a whole s/p aux basis (`test_kernel_d2metric.py`) | 0.17 eps of the absolute twin (`d2metric_02`), gate 16 eps |
| the same, the ladder (#694) | `hessian.host_df` per class | every class `lP <= lQ <= 6` in its default form, every class below the floor in the low-stack form forced, (d\|i) and (g\|h) unrolled forced, on a two-shell aux basis with a swapped and a diagonal pair (`test_kernel_d2_df_ladder.py`, 52 cases) | 0.34 eps of the twin (`d2metric_06`), gate 16 eps |
| nvcc 13.0, `sm_86` | #92's warning filter | all 28 classes (`test_emit_d2metric.py`), 2026-10-30 | clean |
| hipcc 7.2.4, `gfx1200` | #92's warning filter | all 28 classes, 2026-10-30 | clean |
| the same, frames | `d2-df-lowstack-compile` | every class low-stack on both arches; unrolled through `L = 9` (`sm_86`) and `L = 11` (`gfx1200`) | low-stack ≤ 9,200 B `sm_86`, ≤ 9,744 B `gfx1200` scratch; ≤ 10 s a unit |
| on a card | `test_hess_df_device.py`, `hess_driver.d2metric_launches`, `RUNS` = 2 runs into a zeroed `H` | RTX 3080 and RX 9060 XT, 2026-10-31: H₂O/cc-pVDZ against cc-pVDZ-JKFIT (10 classes through (f\|f)); the aux-i system, one program per `lQ` = 0..6 (all 28 classes through (i\|i), default forms) | 5.0e-18 (cuda) / 5.1e-18 (hip) of the twin on H₂O; ≤ 9.0e-18 on the ladder, bound 1e-14; ladder runs bit-identical, H₂O's not (atomics) |

### What is not done

- No `d` response, no assembled DF-J (or DF-K) Hessian (the three-center
  `(mn|P)` Hessian is the next section).
- Nothing against libcint directly (the chain is FD → gradient host →
  libcint's `(P|Q)`).
- No clock measured; Cartesian only.

## The three-center DF Hessian (`(mn|P)`)

**Status: implemented host-side and as generated kernels through (ff|i),
interpreted against the host, compiled by nvcc and hipcc, and run on both
cards against the host** (#694). Every class `la <= lb <= 3`,
`lP <= 6` is interpreted against the host and compiled by nvcc 13.0 for
`sm_86`, and by hipcc (ROCm 7.2.4) for `gfx1200`, with each unit's compile time
and frame recorded on both arches (`data/measured/d2_df_lowstack.json`).
The device test (`test_hess_df_device.py`) ran on the RTX 3080 and the
RX 9060 XT on 2026-10-31: H₂O/cc-pVDZ against cc-pVDZ-JKFIT (every class
through (dd|f)) and the aux-i system per aux `l` (all 70 classes through
(ff|i), each in its default form), within 1.2e-17 of the host's twin on
both, the bound 1e-14. This
section covers the first density-fitting `derivative_order = 2` key: the
contracted second nuclear derivatives of the three-center integral
`(mn|P)`, which is the three-center half of a DF-J skeleton Hessian.

**Nothing here is scored.** No published table covers it. The rule is
McMurchie & Davidson's (`docs/references.md` entry 46) applied twice, as
in the one-electron Hessians, and the kernel is this repo's own design.
No `claims.json` record, cell or floor was added.

### Its key

`Target.ERI3` joins `spec.HESSIAN_TARGETS` (MMD only; HGP refuses it with
`_HESSIAN_REFUSAL`). The
key is the d0 triple at `d2`, `coulomb/d2/(la,lb|lP)/b1/eri3/literal`, so
it differs from the d0 and d1 keys in the `d` segment alone. Every
existing key is byte-identical. Unbatched, for the d0 reason.

### What it writes

    H[X, k, Y, l] += SUM_mnP Gam_mnP d2(mn|P) / dR_{X,k} dR_{Y,l}

over the integral's three centres, `X, Y` in `{A, B, C}`. `Gam` is any
`[n_ao, n_ao, n_aux]` tensor (`eri3`'s layout), and it need not be
symmetric in `(m, n)`. The weights are `kernel_geri3`'s, applied per aux
function. A DF-J skeleton Hessian passes `Gam = D (x) d`, beside the
metric's `-1/2 d d^T` term (`kernel_d2metric`, the previous section). `H` is zeroed by the
caller, and the kernel only adds.

### The rule, on three centres

- **`A` and `B`**: the Cartesian rule, applied once or twice per axis,
  on the per-axis `E` two indices above the class. These are
  `kernel_h1e`'s `axis_ops` and `operated`, unchanged.
- **`C`**: the Hermite shift. The aux centre's single-center `E` does
  not depend on `C`, and `[r]^(0)` reads `P - C`, so
  `d/dC_l [r] = -[r + 1_l]` and `d2/dC_k dC_l [r] = +[r + 1_k + 1_l]`.

The 45 accumulators per cell (`AA`, `BB` and `CC` with `k <= l`; `AB`,
`AC` and `BC` all nine) are contractions of weighted Hermite densities
`H^{ops}_q,t`, one per operator triple and aux row, against the d0 inner
sum `u_t,q = SUM_tau [t + tau]^(0) Eket[q, tau]`:

- bra–bra: `u_t`;
- bra–aux: `-u_{t + 1_l}`;
- aux–aux: `u_{t + 1_k + 1_l}`.

Each carries the class sign `(-1)^{lP}`. The tower is the plan of the
`Target.J` quartet `(la + 2, lb | lP, 0)` at `L + 2`. Each cell ends with
81 `AtomicAdd`s into `H`, each value and its mirror.

### The host reference (`hessian/host_eri3.py`)

`eri3_hessian(basis, aux, Gam, nuclei, *, pq, cells=, atoms=, aux_atoms=,
absolute=)` takes `hessian.host_1e`'s route on every centre, the aux one
included. Each 3-D Cartesian is differentiated as a list of moved
Cartesians (`d_centre` / `d2_centre`), and each term is the ordinary
three-center integral `SUM E^{uv}_t [t|tau] E^x_tau` on `E` two up.

This is another route from the kernel's on every centre: moved 3-D
functions against per-axis operators, and the Cartesian rule on `C`
against the Hermite shift. `absolute=True` gives the round-off twin. The
sweep, the atoms and the injected `[t|tau]` are
`gradient.host_df.eri3_gradient`'s.

### The kernel (`hessian/kernel_d2eri3.py`)

`build_d2eri3_kernel(cls)` builds `d2eri3_{la}{lb}{lP}`. The name is not
`heri3_`, which is the HGP `(mn|P)`'s. Its mapping (#632) is one warp
per cell, blockDim `(1, lanes)`: the unrolled form's lanes stride over the
cell's bra records, the low-stack form's over the cell's (bra record, aux
record, aux row, bra row) items, and the warp sums the 45 accumulators
before lane 0's 81 atomics. Until #632 it was `kernel_geri3`'s one thread
per cell, and FreeBreakfast's water cc-pVTZ / cc-pVTZ-acCD-6-6 case spent
40.4 s in it on the RTX 3080 (about 3 s after). It reuses `kernel_geri3`'s parameter block (`H[n_atom,
3, n_atom, 3]` in place of `G`) and its weights, through `cell_weights`,
made public with its text byte-identical. The arrays are the d1 kernel's
(`test/df_grad_launch.run_d2eri3`).

The text of that form is straight-line and grows fast with the class:

| Class (L) | cuda text, unrolled | `sm_86` stack, unrolled | low-stack text | low-stack stack |
|---|---|---|---|---|
| `(ss\|s)` (0) | 40 KB | 376 B | — | — |
| `(pp\|s)` (2) | 206 KB | 7,680 B | — | — |
| `(pp\|p)` (3) | 504 KB | 20,280 B | 100 KB | 4,480 B |
| `(pd\|p)` (4) | 1.25 MB | not compiled | 115 KB | 6,752 B |
| `(ff\|s)` (6) | — | — | 178 KB | 19,904 B |
| `(ff\|i)` (12) | — | — | 293 KB | 24,544 B |

**The low-stack form (#694)** is the default from `la + lb + lP >=
kernel_d2eri3.LOWSTACK_MIN_L = 3` (`d2eri3_lowstack`; `lowstack=` forces
either form, and the name, parameters, launch and `H` contract are the
same). It is `kernel_geri3`'s low-stack form with the low-stack `d2v`'s
operated factors. No density and no weight is held. Per aux record, the
tower goes into a local `R[n_t(L + 2)]`. Per aux row,
`U[t] = SUM_tau R[t + tau] E^q_tau` is formed for every `|t| <= la + lb +
2`. Per element `(a, b, q)`, the weight is read from `M`, and each axis's
operated factors `F{op}[d, t]` (`op` in `"" A B AA AB BB`) are filled by
`kernel_h1e.operated_value`'s loops. Then the 28 operator triples are
contracted against `U[t + up]` by `kernel_h1e.rolled`, the low-stack
`d2v`'s contraction with `U` for `R`, into 45 accumulators. Per cell,
`hXY = s qXY`, `hXC = -s qX` and `hCC = s qC` (`s = (-1)^{lP}`) go out by
the same 81 atomics.

The floor is measured (`devtools/measure.sh d2-df-lowstack-compile`, its
rule declared before any row). Every unrolled class at `L <= 2` is within
#606's 14,000 B of `sm_86` stack. At `L = 3`, (sp|d), (sd|p), (pp|p) and
(pd|s) are not, at 14,768 to 20,280 B. **The low-stack frames are
recorded, not gated** (the rule says so, and why, before any row): the
bra tables two indices up are 9.5 KB alone at (ff|.), so 19 units exceed
14 KB on `sm_86` (9 on `gfx1200`, worst 20,640 B) ((pf|g) to (pf|i), (dd|g) to (dd|i), and every (df|.) from p and
every (ff|.)). The worst is (ff|i) at 24,544 B, 8 KB of it spill. Every unit compiles within 29 s ((df|p)), far inside the 300 s
budget. A form that brings (ff|.) under 14 KB is follow-up work.

**Compact tables (#1263)**, the first of those candidates, is opt-in
(`compact=True`, the low-stack form only; the unrolled form refuses it):
the bra tables keep only `t <= i + j`, at `kernel_gk.compact_offset(i, j,
lb + 2) + t` (`kernel_gk.tables_fragment`, read through
`operated_value(..., index=kernel_gk.compact_index)`), 216 doubles a side
at (ff|.) against 396. Only an entry's slot moves, so it is **bitwise**
the dense low-stack form, interpreted, for every class of the ladder
(`test_kernel_d2_df_ladder.py`). Read off a FreeBreakfast build (nvcc
13.0, `sm_86`, device-linked, so 22,560 B dense where the stand-alone unit
read 24,544): (ff|i) 18,912 B, (df|i) 15,280 B, (dd|i) 12,160 B, (dd|f)
9,360 B. It does not reach 14 KB at (ff|.): the per-lane tower `R`
(`n_t(L + 2)`, 680 doubles at (ff|i)) and `U` (165) stay, and shedding them
needs a different mapping (the tower shared across a warp, say), not a
layout. Compiled by nvcc and hipcc at (dd|f) and (ff|i)
(`test_emit_d2eri3.py`); not run on a card here, not timed.

**The warp-shared tower (#1265)**, opt-in (`shared=True`, the low-stack
form only): the bra tables and `R` move into SHARED memory, formed once
rather than once per item. Lane 0 forms a bra record's tables; its aux
records go in phases of `kernel_d2eri3.shared_slots(...)` records (enough
for 64 items a phase, within 2,048 doubles of shared memory with the
tables), one lane forming each pair's tower into its slot; between two
barriers the lanes take the phase's items at the places #632's global
stride gives them. Each lane forms the same values by the same statements
and adds the same items in the same order, so it is **bitwise** the
per-item form, interpreted, for every class of the ladder and for
contracted cells at several warp widths with a partial last phase
(`test_kernel_d2_df_ladder.py`). A lane keeps `U`, the six operated
factors, the aux tables and the Boys array: stand-alone nvcc 13.0,
`sm_86`, (ff|i) 18,880 -> 9,896 B of stack and 10,624 B of shared; (dd|f)
9,232 -> 4,416 B. **Its speed depends on the class.** Timed on the RX 9060
XT (FreeBreakfast#1265, compact tables both ways, the median of 15 runs,
every class against the per-item form): 0.80-0.92x at (dd|s..f) on CH2O
cc-pVDZ / cc-pVDZ-JKFIT; on CH2O cc-pVTZ / cc-pVTZ-acCD-6-6, 0.80-1.01x
for most classes from lP = 3 up, but 1.4-2.1x at lP <= 2 of (pf), (dd),
(df) -- many short aux records a cell, where the phases' shared memory
costs occupancy -- and 1.06-1.17x at (ff|s), (ff|f), (dd|i), (pf|i). The
RTX 3080 is not timed. Compiled by nvcc and hipcc at (dd|f) and (ff|i);
the caller picks the classes (FreeBreakfast#1265 takes it only where it
was as fast).

**The spanning windows (#1346)**, opt-in (`span=True`, over compact
tables, not with `shared`): the warp-shared tower's split, with the phases
taken in item space. The cell's items (#632's order) go in windows of
`window` consecutive items (32 by default, one round of a 32-lane warp),
cut at the cell's end and at the end of the `bra_slots`th (2) bra record
from the window's first, so a window spans pairs of several bra records.
Per window the lanes form, as one strided set of units, each spanned bra
record's tables an axis a lane (the per-axis recurrence reads only its
own axis's `X_PA`, `X_PB`, bound at run time) and each spanned pair's
tower, into shared slots; between two barriers each lane takes the
window's items at #632's places. **Bitwise** the per-item form,
interpreted, for every ladder class and for contracted cells whose windows
straddle pairs and bra records (`test_kernel_d2_df_ladder.py`); compiled
by nvcc and hipcc at (dd|f) and (ff|i). It removes the warp-shared tower's
serial steps (lane 0 forming the tables, phases that never span bra
records), not its shared memory, and at aux `l <= 2` -- where the
per-item form repeats a pair's tower only 3-36 times -- the slots' cost
in occupancy still loses. Timed on the RX 9060 XT (FreeBreakfast#1346, CH2O, compact tables
throughout, the median over 9 alternated rounds of paired ratios): against
the per-item form 0.75-0.99x at (sf|h,i), every (ff) class and from lP = 3
up on cc-pVTZ / cc-pVTZ-acCD-6-6 but for (pd|g) 1.14x and (pf|f) 1.09x,
0.80-0.89x at (dd|s..f) on cc-pVDZ / cc-pVDZ-JKFIT, and 1.13-1.65x at
lP <= 2 of (pf), (dd), (df) on cc-pVTZ / acCD; faster than the warp-shared
tower at (sf|h,i), (pd|i), (pf|i), (dd|i), (df|f,g,i) and every (ff)
class, slower at (pd|h), (pf|f,g,h), (dd|f,g,h), (df|h). The RTX 3080 is
not timed. FreeBreakfast#1346 takes it at the 15 classes where it was the
fastest of the three.

**A record pair a lane (FreeBreakfast#2541)**, the per-item form's own
(not `shared`, `span` or the unrolled form), chosen by class in the
emitter: `kernel_d2eri3.d2eri3_pair_lane`, `la >= 1` or `lb = 0`
(`pair_lane=` forces either, for the tests). The per-item form repeats a
(bra record, aux record) pair's bra tables, tower and aux tables in each
of its `n_q n_a` items, up to 15 x 6 = 90 times. A cell of at least a
warp's worth of pairs (`blockDim.y`, read at run time) instead gives each
lane whole pairs, strided: the lane forms them once, then loops the aux
rows `q` (each its `U`) and the bra rows `a`. A cell of fewer pairs takes
the per-item items, so no lane idles on a shallow cell; both forms sit in
one kernel under one `if`, with the same name, parameters, launch and `H`
contract. The same terms in another order: the per-item form to rounding,
interpreted, on contracted cells on both sides of the threshold at (pp|s),
(pp|p), (pd|p) (`test_kernel_eri3_deriv_spherical.py`). Timed on the RTX
3080 (FreeBreakfast#2541's `deep_contractions` probe, `ssd2eri3_`, every
launch whole and split at 3,125 cells, one run a system): the split pass
25.7 -> 18.1 s on ZnH2 cc-pVDZ / cc-pVDZ-acCD-6-6, 152.7 -> 103.1 s on
Zn(gly)2 and 17.7 -> 17.1 s on gly5 cc-pVDZ / cc-pVDZ-JKFIT; the deep
classes halve ((pd|f) 1.79 -> 0.82 s). `la = 0 < lb` keeps the per-item
form: paired, gly5's (sp|p..f) ran 1.20-1.25x and its pass 18.0 s, a pair
there having only `n_q` items to save. The stack is 1.3-1.7x the per-item
form's ((pd|d) 7,680 -> 13,120 B on `sm_86`). A register cap instead
(`-maxrregcount` 192 / 168 / 128) was 1-14% slower: the kernel spills at
255 already. The RX 9060 XT is not timed.

### The generator

`python -m felizjueves.emit --hess-eri3-l [LMAX] [--hess-eri3-aux-l
AUXMAX]` adds `d2eri3_{la}{lb}{lP}` for every `la <= lb <= LMAX`, `lP <=
AUXMAX`, beside the J ladders. The split is `--grad-df-l`'s (#694); the
flag was a total-`L` bound before:

- LMAX is 1 and AUXMAX 2 when the flags are bare or AUXMAX is omitted (9
  units). LMAX is accepted from 0 to 3 and AUXMAX from 0 to 6; above
  either, or `--hess-eri3-aux-l` without `--hess-eri3-l`, the CLI exits 2.
- It is never in the no-flag output and not in `KERNEL_GEN_CMD`.

The goldens are the seven classes with L <= 2, kept as files per backend
(`test/golden/{cuda,hip}/d2eri3_*`), unchanged by #694. Every other class
of the old ladder and the new one (71 in all, (sg|s) the old one's only)
is pinned in its default form by byte count and sha256 in
`test/golden/d2eri3_digests.json`. The 15 old classes at L = 3 and 4 also
keep their unrolled digests, unchanged, under `<name>.unrolled`.

### Witnesses, and what ran where

| What | Against | Where | Worst |
|---|---|---|---|
| `hessian.host_eri3` | central FD (`h = 1e-4`) of `gradient.host_df.eri3_gradient`, itself FD-held to the libcint-witnessed `(mn\|P)` | a three-atom s, p AO / s, p, d aux basis; H₂O/STO-3G against the cc-pVTZ-JKFIT s and p shells `slow` (`test_hessian_host_eri3.py`) | 4.8e-9 of `max\|H\|` (`O(h²)`), gate 1e-7 |
| the same | `SUM_A H = 0`; `H = H^T` | the same | 4e-15 / 4e-16 of `max\|H\|` (gates 1e-12, 1e-13) |
| `kernel_d2eri3`, interpreted | `hessian.host_eri3` per class, `Gam` random and non-symmetric | every class `la <= lb`, `la + lb + lP <= 4` on `test_kernel_geri3.py`'s bases (L + 2 > 4 `slow`); whole H₂O/STO-3G against JKFIT s, p `slow` (`test_kernel_d2eri3.py`) | 0.40 eps of the absolute twin (`d2eri3_110`), gate 16 eps |
| the same, the ladder (#694) | `hessian.host_eri3` per class | every class `la <= lb <= 3`, `lP <= 6` in its default form, every class below the floor in the low-stack form forced, (sp\|d) and (pp\|p) unrolled forced, on a two-shell AO basis with a swapped pair and, for `la == lb`, a diagonal one (`test_kernel_d2_df_ladder.py`, 79 cases, 2026-10-30) | every case within the gate; worst printed 0.49 eps of the twin (`d2eri3_010`, both forms; the 49 classes at L ≥ 5 ran under xdist, which kept no per-class figure), gate 16 eps |
| nvcc 13.0, `sm_86` | #92's warning filter | all 71 pinned classes (`test_emit_d2eri3.py`), 2026-10-30 | clean |
| hipcc 7.2.4, `gfx1200` | #92's warning filter | all 71 pinned classes, 2026-10-30 | clean |
| the same, frames | `d2-df-lowstack-compile` | every class low-stack on both arches; unrolled through `L = 3` | low-stack ≤ 24,544 B `sm_86`, ≤ 20,640 B `gfx1200` (recorded, not gated), ≤ 29 s a unit |
| on a card | `test_hess_df_device.py`, `hess_driver.d2eri3_launches`, `RUNS` = 2 | RTX 3080 and RX 9060 XT, 2026-10-31: H₂O/cc-pVDZ against cc-pVDZ-JKFIT (24 classes through (dd\|f)); the aux-i system, one program per `lP` = 0..6 (all 70 classes through (ff\|i), default forms, the over-14-KB low-stack frames included) | 4.5e-18 (cuda) / 3.2e-18 (hip) of the twin on H₂O; ≤ 1.2e-17 on the ladder (`lP` = 2), bound 1e-14; ladder runs bit-identical, H₂O's not (atomics) |

### What is not done

- The low-stack frames at f exceed #606's 14 KB (above). No clock is
  measured.
- No assembled DF-J Hessian. The DF-J Hessian is this term with
  `Gam = D (x) d`, plus the metric term (`d2metric_`) with
  `W = -1/2 d d^T`, plus the response of `d`. The last is not a skeleton
  term.
- No DF-K, no screen. Cartesian arithmetic; the spherical-Gamma input
  is below.

### The spherical-Gamma input (`ssd2eri3_`, `ssd3eri3_`, `ssd4eri3_`)

`build_d2eri3_kernel(cls, spherical=True)` and `build_dneri3_kernel(cls,
spherical=True)` read `Gam` in real solid harmonics on all three indices,
at spherical `off_a`, `off_b`, `off_p`, `n_ao` and `n_aux`
(`eri3.spherical_offsets` of each basis; `aux_harmonics`' convention, the
`ssperi3_` fit's), and compute in Cartesians: the derivative is linear in
`Gam`, so each kernel carries its own cell's block to the Cartesian
weights the rest of it reads, by `kernel_geri3.SphericalGamma` (gradient.md,
`ssgeri3_`'s low-stack machinery, unchanged): per Cartesian aux row a local
`(2la+1)(2lb+1)` block `Mq`, per element its weight from it, both rolled
over CSR `ir.Const` tables named after the kernel, read straight at s and
p. The operated factors, contractions, reduction and scatter are the
Cartesian kernel's text. `ssd2eri3_` is the low-stack form only, at every
class (`lowstack=False` is refused), with any of `compact`, `shared`,
`span`; `ssd{3,4}eri3_` is low-stack like its Cartesian twin.

Interpreted (`test_kernel_eri3_deriv_spherical.py`) against the Cartesian
kernel over `U Ms Uᵀ` on every index, within `16 eps` of the host's
absolute twin over `|U| |Ms| |U|ᵀ`: `ssd2eri3_` every class at `la + lb +
lP <= 3` (worst 0.03 eps) and its `compact` / `shared` / `span` variants at
(sd|p) (`slow`); `ssd3eri3_` / `ssd4eri3_` at test_kernel_dneri3.py's scope,
every class with an `l` above 0 (worst 0.01 eps). Emitted beside each
`d2eri3_` / `d{3,4}eri3_` by `--hess-eri3-l` / `--d3-eri3-l` /
`--d4-eri3-l` with `--eri3-deriv-spherical`, 70 classes each through
(ff|i) by digest (`test_emit_eri3_deriv_spherical.py`, goldens
`ssd2eri3_022`); compiled by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`) through (ff|i), every ladder class warning-free (device-less cloud container, 2026-11-30).
Up the ladder (#761, `test_kernel_ssd2eri3.py`): `ssd2eri3_` against
`d2eri3_` over the host-carried `Gam` at (ff|i), (sf|f) and (dd|f) (the
last two a seeded draw) on one-primitive bases, and on the RTX 3080 at
(pd|f) against the interpreter, each within `1e-12` of the absolute twin;
HIP has the same device test, not run. The unrolled form has no spherical
twin, by decision (FreeBreakfast emits the low-stack forms). Not measured.

## The three-center DF third and fourth derivatives (`d3eri3_`, `d4eri3_`)

**Status: implemented host-side and as generated kernels, low-stack
only, for any class; interpreted against the host at low L; compiled by
nvcc and hipcc through (ff|i); both cards OWED.** The host
(`hessian/host_dneri3.py`) is held to central differences of the
order below; the kernel (`hessian/kernel_dneri3.py`) is interpreted
against the host for every class with `la + lb + lP <= 3` at d3 and `<= 2`
at d4 (16 eps of the twin; measured <= 0.29 eps), and nvcc 13.0 (`sm_86`) compiles
every unit of both ladders through (ff|i) without a warning in the
generated text, and so does hipcc for `gfx1200` (2026-11-30, a
device-less container). No
device test is written; nothing ran on a card; nothing is timed.

**Nothing here is scored.** No published table covers it; the rule is
McMurchie & Davidson's (`docs/references.md` entry 46) applied up to four
times, and the kernel is this repo's own design. No `claims.json` record,
cell or floor was added.

### Their keys

`spec.DERIVATIVE_ORDERS` is `(0, 1, 2, 3, 4)`; orders 3 and 4 are legal on
`spec.HIGHER_ORDER_TARGETS` alone, on MMD: `ERI3` at 3 and 4, and since
#809 `JAB` and `K` at 3 only ("The Coulomb and exchange third
derivatives", below), every other target and engine refusing
(`_HIGHER_ORDER_REFUSAL`).
``coulomb/d3/(0,1|2)/b1/eri3/literal`` and
``coulomb/d4/(0,1|2)/b1/eri3/literal`` differ from the d2 key in one
segment. `levers.ORDERS` follows (`test_levers.py` pins the two); the
builder takes no lever.

### What they write

A contraction, as every derivative kernel here does:

    T[X1, k1, ..., Xn, kn] += SUM_mnP Gam_mnP d^n(mn|P) / dR_{X1,k1}...dR_{Xn,kn}

`T[n_atom, 3] * n` (`[n_atom, 3, n_atom, 3, n_atom, 3]` at d3), ZEROED BY
THE CALLER, every entry of the full tensor written (it is symmetric under
any permutation of its `(X, k)` pairs). At d3 it is the nuclear
derivative of `d2eri3_`'s `H`, at d4 of that again: the three-center
pieces of a DF-J skeleton third- and fourth-derivative (anharmonic force
constants), `Gam = D (x) d` there. `Gam` is any `[n_ao, n_ao, n_aux]`
tensor; the weights are `d2eri3_`'s.

### The rule

A component is a sorted multiset of `n` slots `(centre, axis)` over the
three centres (`C(n + 8, n)`: 165 at d3, 495 at d4); derivatives commute,
so one value serves every ordering. Its slots on `A` and `B` spell a word
`dA^p dB^q` per axis, applied to the per-axis `E` by the Cartesian rule
(`dA g_i = 2 alpha g_{i+1} - i g_{i-1}`); its slots on `C` shift the
Hermite tower (`[r + up]^(0)`, sign `(-1)^{|up|}`), with `(-1)^{lP}` from
the aux side's live `tau`, as at d2.

### The host reference (`hessian/host_dneri3.py`)

`eri3_derivative(basis, aux, Gam, nuclei, order, pq=)` for ANY `order >= 1`:
`host_eri3`'s route `n` times -- every centre, the aux one included,
moved as a list of Cartesians (`dn_centre`, `host_1e.d_centre` once per
slot), every term an ordinary three-center integral on `E` `n` indices
up -- then each component scattered into every ordering of its slots at
the cell's atoms. `absolute=True` is its round-off twin. Witnessed
(`test_hessian_host_dneri3.py`): order 1 is `gradient.host_df.
eri3_gradient` and order 2 `host_eri3.eri3_hessian` to 1e-14; order 3 is
the central difference (`h = 1e-4`) of the INDEPENDENT `host_eri3`
(8.5e-9 of `max|T|`) and order 4 of this module's order 3 (6.8e-9, `slow`),
both held to 1e-7; translational invariance in every slot (<= 1.8e-14)
and exact permutation symmetry.

### The kernel (`hessian/kernel_dneri3.py`)

`build_dneri3_kernel((n, la, lb, lP))`, names `d3eri3_{la}{lb}{lP}` and
`d4eri3_{la}{lb}{lP}`, written for any `n >= 3`. It is `d2eri3_`'s
LOW-STACK form with the order raised and its two unrolled parts rolled:
one warp per cell, the lanes striding over the items (bra record, aux
record, aux row, bra row) as #632's mapping does, and per item the bra
tables (COMPACT, `kernel_gk.tables_fragment(la + n, lb + n)`), the tower of
the `Target.J` quartet `(la + n, lb | lP, 0)` stored into `R`, the aux
tables and `U[t] = SUM_tau R[t + tau] E^q_tau` (`|t| <= la + lb + n`).
Then per element `(a, b, q)`:

- THE OPERATED FACTORS, `F[w, d, t] = (dA^p dB^q E)^{a_d b_d}_t` for every
  word `w` (`p + q <= n`: 10 at d3, 15 at d4), by a run-time coefficient
  recurrence: `(dA)^p g_i = SUM_s c_s g_{i + p - 2s}`, `c` built `p` times
  in place, then a double sum over the moved table entries that exist.
  `d2eri3_`'s `kernel_h1e.operated_value` unrolls each word into `2^len`
  reads instead, which at d4 made (ss|s) 505 KB of text.
- THE CONTRACTIONS, `Q[c] += wr SUM_t PROD_d F[w_d, d, t_d] U[t + up]` for
  every component, ONE loop over `c` reading each component's words and
  shift from the constant table `dn_ops`. The first draft unrolled them
  with literal indices, as `d2eri3_` does its 45; with 495 accumulators
  ptxas kept them in registers and spilled (11,648 B of `sm_86` stack at
  d4 (ss|s), 13 KB of spill).

Per cell the warp sums `Q` (one rolled `WarpReduce`), and the SCATTER is
rolled too: the lanes stride over the `9^n` ordered slot tuples, each
reading its component from `dn_comp` and its sign from `dn_sign`, and add
into `T` at the cell's atoms -- one `AtomicAdd` in the text. Per lane:
`Q[n_comp]`, `F[n_words, 3, la + lb + n + 1]`, `R`, `U`, the compact bra
tables. No weighted density, weight or unrolled sum is held.

FRAMES, RECORDED, NOT GATED (nvcc 13.0, `sm_86`, `-Xptxas -v`, 2026-11-30):
d3 (ss|s) 4,288 B (88 B spill), (dd|f) 16,128 B, (ff|i) 31,344 B; d4
(ss|s) 9,928 B, (dd|f) 30,656 B, (ff|i) 50,608 B (27 KB spill), each in
<= 6.1 s of nvcc. Above (ss|s) the excess is the straight-line tower at
`L + n` spilling, as it is `d2eri3_`'s at (ff|i) (24,544 B).

THE SPANNING WINDOWS (FJ#789, the default by `dneri3_span`): `d2eri3_`'s
#1346 windows with the order raised -- the bra tables and towers `R` in
shared memory a window, bitwise the per-item form. On the d3 ladder to
(gg|8) the per-item `ssd3eri3_` (device-linked, nvcc 13.0, `sm_86`,
2026-12-07) passed FreeBreakfast's 41,120 B stack bar at (fg|8), 41,792 B,
and (gg|1..8), 43,824 to 52,128 B; (gg|s) is 39,888 B and every other
class at most 39,872 B ((fg|7)). Those ten classes span: (fg|8) 16,688 B,
(gg|7) 17,296 B, (gg|8) 19,424 B, with one bra slot where two would pass
CUDA's 48 KiB of static shared memory ((gg|8): 36,928 B). `d3eri3_040`
is interpreted against the host; the spanned form bitwise the per-item one
at low classes.

THE TWO-CENTRE FORM (FJ#789, opt-in `two_centre=True`): the 56 components
with no aux slot contracted, the other 109 formed per cell in the scatter
by `d/dC = -(d/dA + d/dB)` (`expansion`, CSR in `dn_xptr` / `dn_xidx`);
the parameters, scatter and `T` unchanged. Interpreted against the host at
(ss|s), (sp|p), (pp|p), (pd|s). FreeBreakfast's probe (#2795) measured a
hand-patched (ff|g) at 0.52x; FreeBreakfast chooses per class.

### The generator

`--d3-eri3-l [LMAX]` and `--d4-eri3-l [LMAX]` with `--dn-eri3-aux-l
AUXMAX` for both (`emit.__main__.dn_eri3_classes`, `generate_dn_eri3`):
`la <= lb <= LMAX`, `lP <= AUXMAX`, 1 and 2 bare (9 units an order),
accepted 0..4 and 0..8 at d3 (FJ#789) and 0..3 and 0..6 at d4, a 2 above
either (the aux limit against each order given) and for the aux flag with
neither order; never in the bare default nor in `KERNEL_GEN_CMD`. Goldens
`test/golden/{cuda,hip}/d{3,4}eri3_000.*`; the other 203 units per backend
pinned by digest (`test/golden/dneri3_digests.json`,
`test_emit_dneri3.py`).

### Witnesses, and what ran where

- interpreted against the host (`test_kernel_dneri3.py`): every class
  `la + lb + lP <= 3` at d3 (13 classes) and `<= 2` at d4 (7), on
  `test_kernel_geri3.py`'s basis (swapped cells, diagonal and
  off-diagonal `la == lb` pairs, contracted shells), within 16 eps of the
  twin (measured <= 0.14 eps at d3, <= 0.29 eps at d4), plus invariance in every slot, symmetry, the warp width and `T`
  added to; L = `la + lb + lP + n` above 4 is `slow`;
- nvcc 13.0 (`sm_86`): all 140 units through (ff|i), #92's warning filter;
- hipcc (`gfx1200`): all 140 units, the same filter;
- FJ#789: all 135 d3 `ssd3eri3_` classes through (gg|8), each alone, by
  nvcc 13.0 (`sm_86`, `-rdc`, device-linked) and clang 23 `-x hip`
  (`gfx1200`), every one under 300 s;
- no card; no clock.

### What is not done

- both cards, a device test and driver;
- interpretation above `la + lb + lP = 3` (d3) / `2` (d4): the
  interpreter and the pure-Python host cost minutes a class there;
- no other target at d3 / d4 (the metric `(P|Q)` is the DF-J piece
  still missing), no HGP or Rys twin, no assembled DF-J anharmonic term;
- the warp-shared tower for the frame at high L (the spanning windows
  are carried, above); no screen; Cartesian arithmetic (the
  spherical-Gamma input `ssd{3,4}eri3_` is in "The three-center DF
  Hessian" above).

## The Coulomb and exchange third derivatives (`d3jab_`, `d2dq_`, `d3kx_`)

**Status: implemented host-side and as generated kernels through (dd|dd);
interpreted against the host; compiled by nvcc and hipcc through (dd|dd);
both cards OWED** (#809). The hosts (`hessian/host_d3.py`) are held to
central differences of `coulomb_hessian` / `exchange_hessian`; the
kernels are interpreted against the hosts (16 eps of the absolute twin);
every unit of both ladders compiles warning-free under nvcc 13.0
(`sm_86`) and hipcc 7.2.4 (`gfx1200`), each alone, in a device-less
container (2026-12-09). No device test is written; nothing ran on a card;
nothing is timed.

**Nothing here is scored.** No published table covers it; the rule is
McMurchie & Davidson's (`docs/references.md` entry 46) applied three
times, and the kernels are this repo's own design. No `claims.json`
record, cell or floor was added.

### Their keys

`Target.JAB` and `Target.K` join `spec.HIGHER_ORDER_TARGETS` at order 3
on MMD (`spec.THIRD_ORDER_ONLY`: order 4 refused for them), and
`Target.DQ` joins `HESSIAN_TARGETS` (the ket's second-derivative densities
are `DQ` at d2): ``coulomb/d3/(2,1)/b1/jab/literal``,
``coulomb/d2/(2,1)/b1/dq/literal``, ``coulomb/d3/(2,1|0,1)/b1/k/literal``.
The builders take no lever.

### What they write

    T[X, k, Y, l, Z, m] += d3 E / dR_{X,k} dR_{Y,l} dR_{Z,m}

for `E_J = 1/2 SUM D_ab D_cd (ab|cd)` and `E_K = 1/2 SUM D_ab D_cd (ac|bd)`
at a FIXED symmetric `D` (no response): the skeleton parts of an SCF
third derivative, one order above `hjab_` / `hkx_`. `T[n_atom, 3, n_atom,
3, n_atom, 3]`, ZEROED BY THE CALLER, every entry of the full tensor
written. The RHF factors and the response terms are the caller's.

### The split

Each `d/dR_X` is the bra's plus the ket's, so a third derivative is eight
bra/ket assignments; over every ordered quartet the renaming `(ab) <->
(cd)` (for K `(ac) <-> (bd)`) maps one onto its complement, the half
cancels, and the four with the first slot on the bra remain:

    T[x, y, z] = BBB(x, y, z) + BBK(x, y; z) + BBK(x, z; y) + BKK(x; y, z)

No one term is symmetric in all three slots; their sum over every quartet
is (`test_hessian_host_d3.py`).

### Coulomb: the J chain three orders up

- `d2dq_{lc}{ld}` (`hessian/kernel_d2dq.py`): per ket record, the 21
  densities of the ket's components of two slots, `D2[21, n_rec, n_q2]`,
  `hdq_`'s rolled form one order up, accumulated in place in the record's
  slab (a local block was 14 KB of `sm_86` stack at (dd));
- the d0 `[p|q]` kernel three times per bra class: `Jp3` at `(la + 3, lb |
  q)` over the plain kets, `Jk1` at `(la + 2, lb | lc + 1, ld)` over
  `hdq_`'s densities per atom-axis, `Jk2` at `(la + 1, lb | lc + 2, ld)`
  over `d2dq_`'s gathered per ORDERED pair of atom-axes (slab `((X, k),
  (Y, l))` is a ket of `((atom_X, k), (atom_Y, l))` and, when the slots
  differ, of the reverse);
- `d3jab_{la}{lb}` (`hessian/kernel_d3jab.py`): per bra record, the 56
  three-slot components against `Jp3` (BBB, scattered into every
  ordering), the 21 two-slot ones against `Jk1` per `(C, l)` (BBK, one
  row pass per component so only one `H2[n2]` is live: 44,480 B of stack
  became 19,056 B at (dd)), and the six one-slot ones against `Jk2` (BKK).

The host (`coulomb_cubic`) is the same split over `reference.pq`'s
`[r]^(0)`; `coulomb_d2kets` is its gather.

### Exchange: `hkx_` one order up

`d3kx_{la}{lc}_{lb}{ld}` (`hessian/kernel_d3kx.py`) is `kernel_hkx`'s
rolled form with the bra raised by three (`d3kx_pq_spec =
k_class_spec(la + 3, lc, lb, ld)`): per bra, `B3[108]` (kind `AAA AAC
ACC CCC` x three axes); per ket segment `B2K[162]` and `BK2[162]`; every
derivative the rule `2e [x + 1_k] - x_k [x - 1_k]` composed at run time on
the row the previous one moved, the axes loop variables. EVERY ordered
axis tuple is accumulated (about twice the canonical work) so the scatter
is rolled: each value goes once into each arrangement of its kind's
letters (`arrangements`). The canonical, unrolled scatter was ~860
`AtomicAdd`s and 531 KiB of CUDA at (dd|dd), over the repo's 512 KiB
file cap. `exchange_cubic` is the host.

FRAMES, RECORDED, NOT GATED (`-Xptxas -v`, nvcc 13.0, `sm_86`; hipcc
7.2.4 `gfx1200` scratch, 2026-12-09): `sm_86` stack at (dd) / (dd|dd), the largest classes: `d3jab_22` 19,056 B, `d2dq_22` 7,648 B, `d3kx_22_22` 20,384 B (no spill reported); `gfx1200` scratch 15,008 B, 6,480 B and 16,384 B. `d3kx_22_22` is 445 KiB of CUDA, the largest unit.

### Translational invariance

`SUM_X T[X k, ., .] = 0` is checked, not used: a two-centre form (one
centre's slots by `d/dC = -(d/dA + d/dB)`, as `d3eri3_`'s opt-in) is not
built. The issue asked for it only if cheap; on four centres every
eliminated slot still needs the other three's products, so it is left
for a measured need.

### The generator

`--d3-jab-l [LMAX]` (`d3jab_` and `d2dq_` for every ordered pair class)
and `--d3-k-l [LMAX]` (`d3kx_` for every K class), 1 bare, accepted 0..2,
a 2 above; never in the bare default nor in `KERNEL_GEN_CMD`. Goldens
`test/golden/{cuda,hip}/{d3jab_00,d2dq_00,d3kx_00_00}.*`; the other 96
units per backend pinned by digest (`test/golden/d3jk_digests.json`,
`test_emit_d3jk.py`).

### Witnesses, and what ran where

- the hosts (`test_hessian_host_d3.py`) against the central difference
  (`h = 1e-4`) of the d2 hosts, held to 1e-7 of `max|T|`: the two-atom
  s, p basis (measured 1.2e-8 J, 9.2e-9 K), H2O/STO-3G (6.0e-9 J) and
  H2O/STO-3G with a d shell (`slow`); symmetric under every permutation
  and translationally invariant to 1e-13; the parts sum to the whole;
- `d2dq_` against `ket_second_derivative_records`, every ordered class
  through (dd) (bitwise; held to 4 eps); `d3jab_` against `coulomb_cubic`,
  every class through (dd), the host's `J`s (<= 0.08 eps of the twin);
  the whole chain through the interpreted `[p|q]` kernel on the s, p
  basis (`test_kernel_d3jab.py`);
- `d3kx_` against `exchange_cubic` every class through (pp|pp) on the s,
  p basis (<= 0.25 eps), and one quartet at (dd|dd) and (dp|pd) on three
  centres (`test_kernel_d3kx.py`; `slow`);
- nvcc 13.0 and hipcc 7.2.4: all 99 units, each alone, #92's filter,
  each under 300 s (the slowest `d3jab_21` 95 s of nvcc, two workers sharing four cores with an interpreter run);
- no card; no clock.

### What is not done

- both cards: a device test and driver, H2O/cc-pVDZ against the host on
  a card (the issue's last acceptance line);
- f and above (`D3_*_L_MAX = 2`), a two-centre form, a spherical input,
  HGP or Rys twins;
- the response terms and RHF assembly of an SCF third derivative.

## The DF Hessians on HGP (`hgd2metric`, `hgd2eri3`)

**Status: generated, interpreted through L = 4 against the host and the
MMD kernels, and compiled by nvcc and hipcc for s and p shells; run on no
card, not measured.** `spec.HESSIAN_OFF_NATIVE` admits d2 on the two
off-native pairs `metric.hgp` and `eri3.hgp` (Rys stays refused), keys
``coulomb/d2/(lP,lQ)/b1/metric.hgp/literal`` and
``coulomb/d2/(la,lb|lP)/b1/eri3.hgp/literal``; every d0, d1 and MMD d2 key
is byte-identical. They are the HGP twins of `d2metric_` and `d2eri3_`, as
`hgmetric_` / `hgeri3_` are of the d1 kernels (`hgp_df.md`, `gradient.md`):
the same parameters and `H` contract, so `test/df_grad_launch.run_d2metric`
/ `run_d2eri3` take `engine=Engine.HGP` and change nothing else.

### The rule: the Cartesian one, twice

An HGP class has no Hermite tower to shift. With `D_k x = u [x + 1_k] -
x_k [x - 1_k]` on a side whose PRIMITIVE exponent gives `u = 2 alpha`:

    D_l D_k x = u^2 [x + 1_k + 1_l] - u (x + 1_k)_l [x + 1_k - 1_l]
              - u x_k [x - 1_k + 1_l] + x_k (x - 1_k)_l [x - 1_k - 1_l]
    D^s_k D^t_l = u_s u_t [s + 1_k, t + 1_l] - u_s t_l [s + 1_k, t - 1_l]
                - u_t s_k [s - 1_k, t + 1_l] + s_k t_l [s - 1_k, t - 1_l]

(the second for two different centres). Every weight belongs to a
primitive, so it is applied inside the record loops, never on contracted
values.

### `hessian/kernel_hgd2metric.py` (`hgd2metric_{lP}{lQ}`)

One thread per aux shell pair, `kernel_d2metric`'s staging and weights
(`kernel_hgmetric.pair_weights`, made public with its text unchanged). Per
primitive pair, ONE VRR whose targets are the bra two up, level and two
down (`|e|` in `{lP + 2, lP, lP - 2}`, `hgd2metric_dag`), and the six
symmetric `h_kl += u^2 S2 - u S1 + S0`; `(P|Q)` reads `A - B`, so `+h` on
the two same-centre blocks and `-h` on the mixed ones, 36 atomics
(`kernel_d2metric`'s).

### `hessian/kernel_hgd2eri3.py` (`hgd2eri3_{la}{lb}{lP}`)

One thread per cell (`kernel_hgeri3`'s mapping, NOT `kernel_d2eri3`'s warp
per cell, #632). The rule on all three centres -- the aux one too, by its
exponent-0 partner -- with nothing inferred, so `SUM_A H = 0` and `H = H^T`
are checks. Each term is a TABLE: a class `(x + dx, y + dy | lP + dc)`
weighted by a monomial of degree at most two in `2 xi`, `2 eta`, `2 gam`
(`hessian_tables`; nine at (ss|s), more as lowered terms appear), its bra
HRR run on boundary sums contracted with that weight, one accumulator per
(weight, boundary value) as in `kernel_hgeri3`, one VRR per primitive
quartet over the union of every boundary. 45 accumulators (`AA`, `BB`, `CC`
with `k <= l`; `AB`, `AC`, `BC` all nine), 81 atomics per cell.

### The generator

`python -m felizjueves.emit --hgp-hess-metric-l [LMAX]` and
`--hgp-hess-eri3-l [LMAX]`: `--hgp-metric-l`'s and `--hgp-eri3-l`'s classes
and bound (0..`HGP_DF_L_MAX` = 1, bare 1: 3 and 6 units), refused and
placed as they are, never in the bare default nor in `KERNEL_GEN_CMD`.
Eight goldens per backend; `hgd2eri3_111` (539 KB, over the pre-commit
hook's 512 KiB) is pinned by digest in `test/golden/hgd2_digests.json`
(`test_emit_hgp_hess_df.py`).

### Witnesses, and what ran where

| What | Against | Where | Worst |
|---|---|---|---|
| `kernel_hgd2metric`, interpreted | `hessian.host_df.metric_hessian`, and `kernel_d2metric` (gate 32 eps) | every class `lP <= lQ`, `lP + lQ <= 4` on `test_kernel_d2metric.py`'s system (L + 2 > 4 `slow`); the whole s, p aux basis (`test_kernel_hgd2metric.py`) | 0.32 eps of the absolute twin ((p\|d)), gate 16 eps |
| `kernel_hgd2eri3`, interpreted | `hessian.host_eri3.eri3_hessian`, and `kernel_d2eri3` (gate 32 eps); `SUM_A H = 0`, `H = H^T` | every class `la <= lb`, `la + lb + lP <= 4` on `test_kernel_geri3.py`'s bases (L + 2 > 4 `slow`); whole H₂O/STO-3G against JKFIT s, p `slow` (`test_kernel_hgd2eri3.py`) | 0.33 eps of the twin through L = 3, gate 16 eps |
| nvcc 13.0, `sm_86` | #92's warning filter | the 9 s / p units (`test_emit_hgp_hess_df.py`), a device-less cloud container, 2026-11-09 | clean |
| hipcc 7.2.4, `gfx1200` | #92's warning filter | the same 9 units, the same day | clean |

### What is not done

- **No card**, no device harness, no measurement (frames, clock).
- **d and above in the CLI.** The builders accept them and are interpreted
  through L = 4, but the ladders stop at p (`hgd2eri3_111` is already
  539 KB of straight-line text; no low-stack form exists).
- No assembled DF-J Hessian, as for the MMD kernels.

## The exchange derivative matrix (`kx1`, `kxc`)

**Status: implemented host-side and as generated kernels, interpreted
through (dd|dd) and at three f classes, held to PySCF, compiled by nvcc
and hipcc at every class through (ff|ff) (the local-memory frame
recorded); every class through (ff|ff) and three H₂O witnesses run on
the RX 9060 XT against the host and PySCF; not run on the RTX 3080**
(#689). The device-free half (PR #702) was built with no card; the device
test (`test/test_kx_device.py`, driver `hess_driver.kx_launches`) came
next, in a session whose RTX 3080 had dropped out of the container
(NVML "Unknown Error"), so the issue's "every class launches on the RTX
3080" is still owed.

**Nothing here is scored.** The rule is `kernel_gk`'s (`docs/references.md`
entry 46, McMurchie & Davidson); no `claims.json` record, cell or floor was
added.

### Why a matrix

The RHF Hessian's CPHF right-hand side needs, per perturbation `x =
(atom X, axis k)`, the skeleton derivative Fock matrix `F^x = h^x + J^x -
1/2 K^x` as an AO matrix, for all `3 N` perturbations. A d1 kernel writes a
contraction `G[atom, k]` (`spec.py`, "A GRADIENT CLASS"), which cannot give
it. This is the exchange part:

    K^X_ab = SUM_cd D_cd d(ac|bd) / dR_{X,k}        (K's pairing)

The one-electron half is #687 and `J^X` is #688; neither is built here.

### The two forms, and the assembly

`D_cd` straddles bra and ket, so there is no derivative density to reuse
(the reason `hkx` is one kernel), and both bra functions need a kernel:

- **ip1**, the derivative on the matrix index, every atom at once:
  `K1[k, a, b] = SUM_cd D_cd (dA_k a c|b d)`;
- **contracted**, the derivative on the contracted index, per atom:
  `KC_X[k, a, b] = SUM_{c on X} SUM_d D_cd (a dC_k c|b d)`.

For a symmetric `D`, the ket's two derivatives are the bra's transposed
(`(ac|b dd) = (b dd|a c)`), so

    K^X = P_X K1 + (P_X K1)^T + KC_X + KC_X^T

with `P_X` keeping the rows on `X`. That is PySCF's `hessian.rhf.make_h1`
exchange part times `-2`: its `vk1` is `KC_X^T`, and its `vk2` on the rows
of `X` is `P_X K1`. `K1` alone is `grad.rhf.get_jk`'s `vk`.

### Its keys

Two targets, `Target.KX1` (slot `kx1`) and `Target.KXC` (slot `kxc`). Each
is a K class in K's Hermite pairing `(la, lc | lb, ld)`, operator
`COULOMB`. They are legal at d1 **only** (`spec.D1_ONLY_TARGETS`: at d0 the
matrix is `Target.K`, and no d2 is asked for), and on MMD only:
`coulomb/d1/(la,lc|lb,ld)/b1/kx1/literal` and `.../kxc/literal`. One
builder makes both, as the dipole and quadrupole share one. No lever, one
batch.

### The kernel (`hessian/kernel_kx.py`)

`kx1_{la}{lc}_{lb}{ld}` and `kxc_{la}{lc}_{lb}{ld}` use `kernel_gk`'s
mapping: one warp per bra record, kets over the lanes, no shared memory,
no screen. They run `gk`'s plan (the d0 K class with the bra raised by
one). Both are built in the **rolled form only**, so #618's lesson applies
from the start: no `E` block and no straight-line fold. Each kernel holds:

- the bra's compact per-axis tables, one index up on the moved side only:
  `(la + 1, lc)` for `kx1`, `(la, lc + 1)` for `kxc`;
- `[r]^(0)` stored into a local `R`;
- the ket's compact tables, with the ket sign folded into their odd-`t`
  entries;
- one local scatter row `Y[3 n_a]`.

Then, per ket `b` row:

    Y = 0
    for every d row:  I[p] = s_bd SUM_q E^bd_q R[p + q]
        for every (a, c) row:  Y[k, a] += D_cd (2e SUM E^{+1_k} I - n_k SUM E^{-1_k} I)
    X[k, oa + a, ob + b] += s_ac Y[k, a]          AtomicAdd

There is no warp reduction: each lane's ket is its own, and lanes whose
kets share a shell pair meet in the atomics. `kxc` is launched once per
atom, with the bra records whose `c` sits on it
(`host_kx.kx_records(..., atom=X)`), so the atoms together cost one pass.
The output `X[3, n_ao, n_ao]` is zeroed by the caller. It is Cartesian;
spherical is the caller's.

### The host reference (`hessian/host_kx.py`)

`exchange_derivative_ip1`, `exchange_derivative_contracted(atom)` and
`exchange_derivative(atom)` (the assembly) sweep every ordered quartet as
`gradient.host.exchange_gradient` does: `E^{ac}` differentiated before the
fold, and `reference.pq`'s `[r]`. `absolute=True` is the round-off scale.
It is pure Python: H₂O/cc-pVDZ's `K1` takes ~5 min.

### Witnesses, and what ran where

| What | Against | Where | Result |
|---|---|---|---|
| `K1` (host) | the gradient fixtures' `vk1` (libcint `int2e_ip1`, `ijkl,jk->il`) | H₂O/STO-3G, + a d on O, cc-pVDZ (`slow`) | 8.9e-15 / 3.6e-14 / 8.3e-14 absolute |
| `K^X` per atom (host) | `test/oracle/k_deriv/*_kx.json`, PySCF's `make_h1` exchange part (`manifest.kx_witness`, `oracle.generate --kx`) | the same three (`slow`) | 2.3e-14 / 3.6e-14 / 1.5e-13 absolute |
| `K^X` (host) | central differences of `exchange_matrix` | a two-atom s basis (fast), the s, p basis (`slow`) | within 1e-7 of `max\|K^X\|` |
| `SUM_X K^X = 0` | — | host (s; s, p `slow`), the three witnesses, the kernels' assembly | 1e-13 of scale |
| `kx1`, `kxc` per class (interpreted) | the host, `quartets=` the class | every s, p class; every d class through (dd\|dd) (`slow` above L + 1 = 4); (ff\|ff), (fs\|fs), (fd\|pd) (`slow`) | within 16 eps of the absolute twin |
| nvcc / hipcc compile | #92's warning filter | `test_emit_hess_kx.py`: the 14 goldens and (ff\|ff) in both forms | 32 passed, no warning; slowest 6.0 s (`kx1_33_33`, hipcc) |
| frame | `data/measured/kx.json` (`devtools/measure.sh kx-compile`, rule declared before any row: stack ≤ 14,000 B, compile ≤ 30 s on both arches) | all 512 units, `sm_86` and `gfx1200` | every unit admissible on both: worst `kx1_33_33`, 9,824 B of `sm_86` stack (556 B spill stores at most) and 10,192 B of `gfx1200` scratch; slowest compile 5.6 s |
| `kx1`, `kxc` per class, on a card | the host over the witness's two quartets, `DEV_TOL = 1e-14` of the absolute twin | every class through (ff\|ff), both forms (512 programs), on `TRI_SPDF` (three atoms, one bra pair against two ket pairs; `slow` above L + 1 = 4, `high_l` from L = 8) | RX 9060 XT (2026-10-31): 512 passed (5m07s, six workers); witnesses `kx1_00_00`, `kxc_30_30`, `kx1_33_33`, `kxc_33_33` at most 2.0e-16 of the twin, the two runs bit-identical; RTX 3080: not run (card lost) |
| `K1`, `K^X` per atom, `SUM_X K^X`, on a card | the fixtures' `vk1` and `make_h1`'s exchange part, `1e-12` of `max\|PySCF\|`; the sum within `1e-13 max\|K1\|` | H₂O/STO-3G, its d case, cc-pVDZ, every class of the basis (`slow`) | RX 9060 XT (2026-10-31): `K1` 1.8e-15 / 1.8e-15 / 7.5e-15, `K^X` (worst atom) 1.1e-14 / 9.9e-15 / 5.9e-14 of `max\|PySCF\|`; `SUM_X K^X` at most 7.3e-15 of `max\|K1\|`; the runs differ by the atomics (6e-15 at cc-pVDZ); RTX 3080: not run |

### The generator

`python -m felizjueves.emit --hess-kx-l [LMAX]` writes both forms of every
K class with each `l <= LMAX`. Bare is 1 (32 units), and it accepts
0..3. It is never in the bare default nor in `KERNEL_GEN_CMD`. There are
14 goldens (7 classes in both forms) plus digests of the other 498 units
per backend (`test/golden/kx_digests.json`).

### What is not done

- **The RTX 3080.** Every unit compiles for `sm_86` (its frame recorded),
  but none has launched there: run `pytest -m "cuda and gpu"
  test/test_kx_device.py -n 2` (at most two workers on the card for the
  `high_l` cases, #691's lesson) when the card is back.
- `h^x`, `S^x` (#687) are not built (`J^X` is the next section), so
  `F^x` is not assembled, and neither is the CPHF right-hand side.
- Nothing is timed, and nothing is screened. A per-atom ket mask for
  `kxc`, or a block mapping, is a follow-up.

## The Coulomb derivative matrix (`J^X`)

**Status: host-side, held to PySCF; its bra kernel `jx_` generated,
interpreted through (ff) and compiled by nvcc and hipcc through (ff), not
run on a card** (#688). Its device test is written. The session that built
it had both compilers and no card.

The CPHF right-hand side of the RHF Hessian needs the derivative Fock
matrix `F^x` as an AO matrix, not contracted to `[atom, 3]`. Its
one-electron half is #687 and its exchange part `K^X` is #689 ("The
exchange derivative matrix", above). This is its Coulomb part: for atom `X` and axis `k`,

    J^X_mn = SUM_ls D_ls d(mn|ls) / dR_{X,k}

### The split

    J^X = BRA + KET
    BRA_mn = [m on X] J1[k, m, n] + [n on X] J1[k, n, m]
    J1[k, m, n] = SUM_ls (dA_k m n|ls) D_ls        A the centre of m
    KET_mn = SUM_ls (mn|d_{X,k}(ls)) D_ls

`J1` is the **ip1** form. It is PySCF's `grad.rhf.get_jk` `vj`, libcint's
`int2e_ip1` contracted `ijkl,lk->ij` and negated, since libcint's `nabla`
is minus the centre derivative. PySCF's `hessian.rhf.make_h1` builds the
same `J^X`: its `vj2` on X's rows plus the transpose is `BRA`, and its
`vj1 + vj1^T` is `KET`.

### Its key

`Target.JX`, a pair class `(la, lb)`, operator `COULOMB`, key
`coulomb/d1/(la,lb)/b1/jx/literal`. A target and not a lever, because it is
a different matrix from both `JAB`s: d0's `J`, and d1's contraction into
`G`. It exists at derivative order 1 **only** (`spec.D1_ONLY`); d0 and d2
are refused with the reason. It is unbatched for `JAB`'s structural reason,
and MMD only. Every earlier key is byte-identical.

### The bra kernel (`hessian/kernel_jx.py`)

`jx_{la}{lb}`, one per ordered bra class, all atoms in one launch. The
chain is `coulomb_gradient`'s (`gjab`) up to its last step. The ket phase
(`DQ`) is unchanged, and so is the raised `[p|q]` at `jx_pq_spec` =
`gjab_pq_spec`, `J_t` over `|t| <= la + lb + 1`. Then, per bra record (one
thread) and block row `(a, b)`:

    gA_k = s SUM_t (dA_k E^{ab})_t Jp[row, t]     J1[k, oa + i, ob + j] += gA_k
    gB_k = s SUM_t (dB_k E^{ab})_t Jp[row, t]     J1[k, ob + j, oa + i] += gB_k

These are `gjab`'s sums with no weight `M`. Where `gjab` contracts the rows
with `D` and adds into `G[atom]`, `jx` scatters each row the way `jab`
does. `J1` is not symmetric, so there is no mirror; the `B` term is the
transposed element.

A **diagonal shell pair** (`off_a == off_b`) writes the `A` term alone,
every `(i, j)`. Its records are every ordered primitive pair, so the `B`
term of `(i, j)` at `(p, q)` is the `A` term of `(j, i)` at `(q, p)`.

**One form, rolled.** The kernel takes `gjab`'s low-stack shape: the
per-axis tables one index up, and the six sums as loops
(`kernel_g1e.lowstack_derivative`, its weight the record scalar `s`)
reading the record's `Jp` row in global memory. Every row is its own output
here, so an unrolled form's text grows as rows × Hermite targets, with no
density to fold the rows first as `gjab`'s does. Whether an unrolled form
pays below some `L` is a measurement nobody has made, so it is not built.

The parameters are `jab`'s plus the exponents: `n_rec n_ao n_rows`,
`zeta_ab XPA XPB s ea_bra eb_ket off_a off_b row`, `Jp[n_rows, n_p1]`, and
the OUT `J1[3, n_ao, n_ao]`, zeroed by the caller. There is no `M` and no
atom; the caller's gather takes atom `X`'s rows.

### The ket half: no kernel

`KET` is the ordinary J build over the derivative kets of `(X, k)`.
`hdq_`'s `D1` slabs are gathered per atom and axis, as `hjab`'s bra–ket term
gathers them. Then the d0 `[p|q]` of `(la, lb | lc + ld + 1, 0)` runs over
them, and the d0 `jab_` scatters into `J`. Every piece is an existing
kernel. `test_kernel_jx.py` runs this chain interpreted.

### The host reference (`hessian/host_jx.py`)

`coulomb_ip1(basis, D, one_centre=)` is `J1`, by `gradient.host`'s sweep.
`J_t` comes from `coulomb_jp` at `L + 1`, and each derivative is formed
before the sum. It has an `absolute=True` twin, the kernel test's round-off
scale. `coulomb_derivative_matrix(basis, D, nuclei, one_centre=,
parts=)` is `J^X` (`parts` "both", "bra" or "ket"). Its ket half is a J
build over `hessian.host.coulomb_dkets`, the derivative kets whose records
`hdq_` writes.

### The generator

`python -m felizjueves.emit --jx-l [LMAX]` writes every ordered class with
each `l <= LMAX` (2 bare, 0..3). It is never in the bare default nor in
`KERNEL_GEN_CMD`. `test_emit_jx.py` holds 4 goldens per backend, (ss) (sp)
(ps) (pp).

### Witnesses, and what ran where

| What | Against | Where | Worst |
|---|---|---|---|
| `host_jx.coulomb_ip1` | PySCF `grad.rhf.get_jk` `vj` (golden `jx1_*`) | H₂O, `data/basis` STO-3G; cc-pVDZ `slow` (`test_kernel_jx.py`) | 1.37e-15 of `max\|J1\|` (STO-3G), gate 1e-12 |
| `host_jx.coulomb_derivative_matrix` | PySCF `hessian.rhf` `h1ao` Coulomb part (golden `jx_*`) | H₂O, STO-3G only | 4.32e-15 of `max\|J^X\|`, gate 1e-12 |
| the goldens, the host | `SUM_X J^X = 0`; each `J^X` symmetric | both goldens; an s, p pair | gate 1e-13 |
| `jx`, interpreted | `coulomb_ip1(pairs=)` per class, random symmetric `D` | every ordered class through (ff) on `test_kernel_gjab.py`'s s, p, d, f basis (L + 1 > 4 `slow`) | 0.73 eps of the absolute twin (`jx_00`; 0.10–0.62 elsewhere), gate 16 eps |
| the chain, interpreted | the host (`J1` and `J^X`); PySCF | an s, p pair; H₂O/STO-3G (`slow`, 59 s) | `J1` 0.39 eps of the absolute twin, `J^X` 1.8 eps of `max\|J^X\|` (gate 64 eps); against PySCF `J1` 1.07e-15, `J^X` 4.32e-15 |
| nvcc / hipcc compile | #92's warning filter | all 32 units through (ff) (`test_emit_jx.py`) | **pass** (nvcc 13.0 sm_86, hipcc gfx1200; 2026-10-30) |
| on a card | the host per class through (dd); PySCF on H₂O | `test_jx_device.py` | **not run**: no card in that session |

### What is not done

- Nothing has run on a card or been measured.
- The whole `J^X` over cc-pVDZ is not held to its golden by any test:
  the host's ket half there is nine J builds over ~10k derivative kets in
  pure Python, hours. `J1` over cc-pVDZ is (`slow`), and the `jx_` golden
  is tracked for a faster witness.
- No unrolled form, so no rule choosing between forms.
- No one-electron half (#687), so no assembled `F^x`; no CPHF solve.
- Cartesian only.

## The two-electron Hessians on HGP (`d2f_`, `d2hj_`, `d2hk_`)

**Status: generated, interpreted and compiled by nvcc and hipcc; on no
card, nothing measured.** One builder, `hessian/kernel_hgp2.py`, writes
the skeleton Hessian of three energies by the Head-Gordon–Pople
recurrence: the fused Fock build's two-electron energy `E_J - 1/2 E_K`
(`Target.F` at d2, its native engine), and `E_J` and `E_K` alone
(`Target.J` and `Target.K` at d2 on `Engine.HGP`, the new
`spec.HESSIAN_OFF_NATIVE`). Interpreted, every class through (dd|dd) on
synthetic bases against the MMD hosts of this note (`hessian.host`), and
H₂O/STO-3G against libcint; every ladder unit through (pp|pp) compiled
warning-free by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`) in a
device-less cloud container (2026-11-09). Nothing here is scored.

### Their keys

- `coulomb/d2/(la,lb|lc,ld)/b1/f/literal` — `d2f_{la}{lb}{lc}{ld}`;
- `coulomb/d2/(la,lb|lc,ld)/b1/j.hgp/literal` — `d2hj_{la}{lb}{lc}{ld}`;
- `coulomb/d2/(la,lc|lb,ld)/b1/k.hgp/literal` — `d2hk_{la}{lc}{lb}{ld}`,
  K's pairing, which for the ERI `(ac|bd)` is its AO order.

So every class is the ERI's AO order, and one stream serves all three:
`gradient.interpreted.gf_launches` (every unique quartet once, `diag` on
the batch diagonal), which `hessian/interpreted.py`'s `hgp2_hessian`
runs into one zeroed `H[n_atom, 3, n_atom, 3]`. MMD `J` at d2 stays
refused (its Hessian is `JAB`'s); F, J and K on Rys at d2 are refused.
No lever, unbatched.

### What is computed

    H[X, k, Y, l] += d2 E / dR_{X,k} dR_{Y,l}     for a fixed, symmetric D

the same `H` as `coulomb_hessian` (J), `exchange_hessian` (K, the RHF
`-1/2` the caller's, as for `hkx_`) and `coulomb - 1/2 exchange` (F).
No response term.

### The kernel (`hessian/kernel_hgp2.py`)

`gradient.kernel_gf`'s mapping, record (`GREC`, with the pair's two
exponents), staging, nest (ket primitives outer, bra inner), quartet
scalars and canonical half, imported unchanged. The weights are derived
from `kernel_gf`'s orbit count (8 Coulomb images, 4 per exchange
pairing): per unique quartet `w = deg (cJ D_ab D_cd + cK (D_ac D_bd +
D_ad D_bc))` with `(cJ, cK) = (4, -1)` for F, `(4, 0)` for J and
`(0, 2)` for K.

The rule `d/dX_k phi = 2x phi_{+1_k} - t_k phi_{-1_k}`, composed twice
symbolically per ERI target (`second`), gives for centres at AO positions
`p != q` the four terms `[X+k Y+l]^{2x 2y} - t_Yl [X+k Y-l]^{2x} - t_Xk
[X-k Y+l]^{2y} + t_Xk t_Yl [X-k Y-l]`, and on one centre `[X+2k]^{4x^2}
- (2t_k + 1) [X]^{2x} + t_k (t_k - 1) [X-2k]` (and its `k != l` twin).
`[..]^w` is the contracted integral with every primitive quartet weighted
by `w`, so the kernel reads up to fifteen weight families (1, `2x` per
centre, `2x 2y` per unordered pair, squares included). The HRR holds on
contracted values with any primitive weights, so per primitive quartet
ONE VRR runs to Boys order `L + 2` over the union of every family's
boundary, each family accumulates `w [e0|f0]^(0)`, and after the nest one
HRR per `(family, shifted class)` (`derivative_terms`; 14 at (ss|ss))
gives that class's ERIs. All four centres are differentiated; no
translational invariance is assumed, so zero net force and `H = H^T` are
checks.

The write: 78 component sums (nine per centre pair, six per centre), the
bra-bra ones carried over the thread's ket loop and added once (36
`AtomicAdd`s), the rest per quartet (108); each off-diagonal sum is also
added at its transpose. `H` is zeroed by the caller. No screen.

### The generator

`python -m felizjueves.emit --hess-hgp-l [LMAX]` writes `d2f_`, `d2hj_`
and `d2hk_` of every F ladder class with each `l <= LMAX` (1 bare: 6
classes, 18 units; 0..2 accepted, a 2 above), never in the bare default
nor in `KERNEL_GEN_CMD`. The three `(ss|ss)` texts are goldens per
backend; the other 15 units through (pp|pp) are pinned in
`test/golden/hgp2_digests.json` (`test_emit_hess_hgp.py`). The units are
unrolled and large: 76 KB at (ss|ss), 3.7 MB at (pp|pp), 0.5–66 MB for a d
class, so the d classes are neither digested nor compiled.

### Witnesses, and what ran where

| What | Against | Where | Result |
|---|---|---|---|
| whole bases, interpreted | `coulomb_hessian`, `exchange_hessian`, `J - K/2` | a three-atom s basis (fast); with a p and a d shell (`slow`; the d one reaches every ladder class through (dd\|dd)) | worst 1.7e-14 of `max\|H\|` (F, d basis); J 7.1e-15, K 4.5e-15; gate 1e-13; `H = H^T` and `SUM_X H = 0` to 1e-12 |
| H₂O/STO-3G, interpreted | libcint, the numeric goldens `hjab_h2o_sto3g_bse` (J) and `hkx_h2o_sto3g_bse` (K) (`slow`) | `test_kernel_hgp2.py` | J 8.0e-13, K 2.4e-13 of `max\|H\|` (the store's 1e-12 tier) |
| a wrong weight | J with `cJ = 2` | the s basis | half the host's, and seen |
| nvcc / hipcc compile | #92's warning filter | all 18 units through (pp\|pp) (`test_emit_hess_hgp.py`) | **pass**; worst `d2f_1111` 125 s nvcc / 79 s hipcc (one 4-worker run, not a stored row) |
| on a card | — | — | **not run**: no card in that session; no device harness |

### What is not done

- No device harness, no card run, nothing measured; no frame or spill
  reading is stored.
- No rolled or low-stack form: the unrolled text grows to 66 MB at
  (dd|dd), so nothing above (pp|pp) is compiled.
- No screen; no response term, so no whole RHF Hessian.
- Cartesian only.
