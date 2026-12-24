# CLAUDE.md

## What this is

`FelizJueves` — **Python code generation of GPU kernels** for
high-angular-momentum electron repulsion integrals (ERIs) and Coulomb-matrix
(`J`) construction: the McMurchie-Davidson recurrences and sub-batching of
Palethorpe & Barca, emitted as CUDA and HIP source rather than written by hand.

**Why a generator.** One kernel per `(l₁l₂|l₃l₄)` class, and the recurrence
tree, the register and shared-memory budget, and the chosen sub-batch split are
all functions of that class. The reviewable artefact is the thing that emits the
kernels, not the hundreds of kernels — so the generator is the product, and a
kernel is its output.

**Both vendors, from one source.** This box has an RTX 3080 (sm_86, CUDA 13.0)
and an RX 9060 XT (gfx1200, RDNA4, ROCm 7.2.4), and a generated kernel has to
satisfy **both** device compilers. `hipcc` is clang and `nvcc` is not, so they
disagree about more than their flags; that disagreement is this project's main
portability risk, and `.devcontainer/combined/` exists to put both in one shell.

`docs/references.md` is the citation of record: a flat numbered list, every
entry resolving by **DOI**. Cite by
number, or by the short key where one is defined — `[Fock]` is entry 23 and
`[JEngine]` is entry 35. A version inside a key, as in `[JEngine, v2, eq. 14]`,
means the ChemRxiv v2 preprint's equation numbering and not the journal
version's, which may renumber.

## The state of the tree — read this before trusting any tier

This is the map. The per-family detail (which kernels exist, what they were
checked against, which card each one ran on, what was measured and what was
decided) is in the **[tree-state](skills/tree-state/SKILL.md)** skill, one
reference file per family, moved there verbatim from this file. **Read the
relevant file before you claim, change or test anything in that family.**
Each family's design is in its `docs/implementation/*.md`. Each of those docs
opens with a status block, and it is the one place with the detail.

The pattern to expect everywhere: "generated" does not mean "run on a
card", and "run on a card" does not mean "measured". Many families are
**interpreted only** or **compiled only** on one card. The RX 9060 XT runs
that are still missing have no open issue: #431 closed on 2026-10-17 when
the card's detection was fixed (below), not when they were re-run, so the
list is each family's "RTX 3080 only" in the tree-state files.

| Family | Where it stands | Reference |
|---|---|---|
| `J` chain (`[p\|q]`, `DQ`, `JAB`, launch plan) | generated and run on both cards; `J` witnessed against libcint; low-stack `DQ`/`JAB` at (ff); one batch and the **literal** plan by decision | `j-chain.md` |
| packed full ERI, `J` and `K` by GEMV (`Target.ERI`) | small systems (`n_ao <= 150`), through (ff|ff) (`ERI_L_MAX = 3`), d and f in the low-stack form (no accumulator block, ~3.9 KB `sm_86` frame at (dd|dd), ~9.8 KB at (ff|ff); the unrolled form only through (pp|pp)); generated, interpreted against the host every class through (ff|ff) and PySCF's `vj` / `vk` at L <= 4 (`K` over the exchange-ordered `eri_kperm` matrix), nvcc-compiled (hipcc at L <= 4), on CUDA (an RTX A6000) every class at L <= 4 and H2 / H2O `J` and `K` against PySCF; the f device checks (host, libcint, CO/cc-pVTZ) are written but owed; HIP on no card | `j-chain.md` |
| dense J- and K-layout ERI, a row block per launch (`Target.ERI_DENSE`) | the multi-GPU path: no symmetry, no packing, any `D`, no `N_AO_MAX` (int32 per launch); through (ff|ff), d and f in the shared low-stack form; generated, interpreted every ordered class through (ff|ff) and H2 / H2O `J` and `K` (symmetric and non-symmetric `D`) against PySCF, nvcc-compiled, on CUDA (an RTX A6000) at L <= 4 only, the f device checks owed; hipcc never, HIP owed | `j-chain.md` |
| one-electron `S`, `T`, `V` | generated, run on both cards through (ff); low-stack `V` at (ff); not scored, not measured | `j-chain.md` |
| exchange `K` (milestone 10, **open**) | `kernel_k` on cards at L ≤ 2 only; block forms `kb` / `kbr` / `kbrc` (through d `kb`, at f `kbr`, at g `kbrc`); `kbd`, `kbrt` measured and not chosen | `k-exchange.md` |
| HGP engine, fused `F`, split HGP `J`/`K` | `F` on both cards and timed; split HGP on the RTX 3080 only; nothing above L = 4; `F`'s gradient `gf_` interpreted and compiled, not on a card (`gradients.md`) | `fock-hgp.md` |
| Schwarz `Q`, cross overlap `SX`, DF metric, `(mn\|P)` | generated; DF through (ff\|i) / (i\|i) on both cards with low-stack forms; a packed-output `(mn\|P)` (`peri3_`, FreeBreakfast#1680) bitwise the square kernel through (ff\|i) on CUDA only (an RTX A6000), HIP not run; its spherical-aux mode (`speri3_`, #743, low-stack only, any class) against the host contracted by `aux_harmonics` at (ll\|l), l <= 3, interpreted and on both cards; its fully spherical mode (`ssperi3_`, #745, the bra in solid harmonics too) at (aa\|p), a <= 3, p <= 6, interpreted and on CUDA only (a GH200), HIP not run; HGP DF twins on the RTX 3080 only, their F12 (Yukawa, Slater) twins `hy*` / `hs*` (#816, HGP at d0) interpreted against a decimal-held host, nvcc- and hipcc-compiled, no card; the MMD F12 twins `*_yukawa` / `*_slater` (#815, metric through (i\|i), `(mn\|P)` through (ff\|i) in every d0 mode) interpreted at L <= 4 against that host, nvcc- and hipcc-compiled, no card; Rys metric through (g\|h) and Rys `(mn\|P)` compiled by nvcc and hipcc, on no card, their F12 twins `ry*` / `rs*` (#814, Rys at d0 only, a new F12 Rys rule) interpreted against the same host for both operators, nvcc- and hipcc-compiled, no card | `schwarz-overlap-df.md` |
| dipole `MU`, quadrupole, octopole; one-electron on HGP and Rys | dipole on both cards through (ff) (#627; the f cases first ran on a card with #658's runner port); quadrupole (raw second moments) on both cards through (dd); HGP `S`/`T`/`V`/dipole at s and p on both cards; HGP dipole and quadrupole (`hmu_`, `hquad_`, `--hgp-mu-l`) through (ff) interpreted and nvcc- and hipcc-compiled, on no card above (pp); Rys `S`/`T`/`V` and dipole (`rmu_`, `--rys-one-e-l`) through (ff) interpreted and nvcc- and hipcc-compiled, no card; Rys quadrupole (`rquad_`, `--rys-quad-l`) the same through (ff); the octopole (raw third moments, `Target.OCTOPOLE`) on MMD, HGP and Rys (`oct_` / `hoct_` / `roct_`, `--oct-l`) through (ff) interpreted and held to libcint's `int1e_rrr_cart` at f, hipcc-compiled, nvcc never run, no card | `one-electron-extra.md` |
| gradients (d1) | `gs`/`gt`/`gv` and the on-card `gjab` chain (`DQ` → raised `[p\|q]` → `gjab`) on both cards through (ff); its spherical, several-density form `ssgjab_` / `dq_*_sph` (#795) interpreted through (gg\|gg) against the host and libcint, nvcc- and hipcc-compiled, no card, the 18 quartets at g past the one-batch `[p\|q]` claimed by a split `[p\|q]` (`PQ_SPLIT`, #796), with a several-density `[p\|q]` and the ket derivative's option (b) `gjb_` built and compiled beside it (the (a)/(b) clock owed); `gk`, DF-J terms on both cards; `gk`'s spherical twin `ssgk_` (#797) interpreted through (gg\|gg) against the rolled `gk`, the host and libcint, all 625 classes nvcc- and hipcc-compiled under the bar, no card; the Γ-gather `gsxeri_` (#798, the adjoint of `sxeri_`'s scatter, every class through (gg\|gg)) interpreted against a host held to central differences and libcint, nvcc- and hipcc-compiled, no card; the d1 scatter `xsxeri_` (#811, `sxeri_`'s blocks by all four centres, uncontracted, into a row and column window) interpreted through (ff\|ff) against a host from the square, nvcc- and hipcc-compiled through (ff\|ff), no card, and its row-pair form `rxsxeri_` (FreeBreakfast#3206, the m and n centres into the whole square) interpreted through (ff\|ff), nvcc-compiled, hipcc owed; the metric's HGP twin `hgmetric` interpreted and compiled only; the DF gradients on Rys, `rgmetric_` / `rgeri3_` (the HGP twins' seams with the Rys rule), interpreted through L = 8 against the host, the MMD and HGP kernels and libcint, nvcc- and hipcc-compiled on the bare ladders and at L = 8, no card; `J`, `K` and the fused `F` d1 on Rys (`grj_` / `grk_` / `grf_`) interpreted through (dd\|dd), nvcc- and hipcc-compiled, no card (`rys-and-boys.md`); the uncontracted metric derivative `ipmetric_` (`M1[3, n_aux, n_aux]`, #693) interpreted and held to libcint through (i\|i), and on both cards through (i\|i) against the host and libcint; the uncontracted `(∇m n\|P)` of `xeri3_` (aux blocks, #692) interpreted through (ff\|i), its host held to libcint, nvcc- and hipcc-compiled, no card; the fully spherical `(mn\|P)` d1 twins `ssgeri3_` (spherical Γ in) and `ssxeri3_` (spherical `X` out) interpreted against their Cartesian kernels at L <= 4, nvcc- (13.0, `sm_86`) and hipcc-compiled (7.2.4, `gfx1200`) through (ff\|i), no card; DF-K weights and the DF two-electron gradient host-side, held to PySCF; the whole RHF gradient assembled and held to PySCF interpreted, and on the RX 9060 XT only (s, p bases; CUDA not run), run to run within 1e-13 since the kernels' `atomicAdd`s make it non-bit-reproducible; nothing scored or timed, one `StructuralLimit` record (#567, with what AIMD still needs); `J` on HGP (`ghj_`) interpreted only, not emitted; `T`, `S` and `V` on HGP (`hgt_`, `hgs`, `ghv_`) interpreted and compiled through (ff), not on a card; their Rys twins (`rgt_`, `rgs_`, `rgv_`, `--rys-grad-l`) interpreted through (ff) against the host, the HGP twins and PySCF, nvcc- and hipcc-compiled through (ff), no card; `ghk` (`K` d1 on HGP) interpreted through (dd\|dd), nvcc- and hipcc-compiled through (dd\|pp), no card; the HGP `(mn\|P)` gradient `hgeri3` interpreted and compiled only; the fused HGP `F` gradient `gf_` interpreted through (dd\|dd) and held to PySCF, compiled through (pp\|pp), not on a card; the dipole and quadrupole gradients `gmu_`/`gquad_` interpreted through (ff), bitwise the host, the host held to libcint's `int1e_irp`/`int1e_irrp`, nvcc- and hipcc-compiled through (ff), no card; the dipole's and quadrupole's on HGP, `hgmu_` / `hgquad_`, interpreted through (ff) against that host and `gmu_` / `gquad_`, nvcc- and hipcc-compiled through (ff), no card | `gradients.md` |
| Hessians (d2) | the Coulomb Hessian `hjab`/`hdq` (rolled from `la + lb` = 3 / 5) on both cards through (ff), every class against the host and the whole on-card chain (`hdq` → gather → `[p\|q]` to L = 14 → `hjab`) against libcint on H₂O/cc-pVDZ and the host on an f basis (#690); unrolled `d2s`/`d2t`/`d2v` on both cards through (dd); the exchange Hessian `hkx` (rolled from L = 3) on both cards through (ff\|ff), every class against the host and H₂O/cc-pVDZ against libcint (#691); its spherical twin `sshkx_` (#802 part 2, option (a) only) interpreted through (gd\|gd) against the rolled `hkx`, the host and libcint, all 625 classes nvcc- and hipcc-compiled under the 41,120 B bar, no card; `d2metric` / `d2eri3` through (i\|i) / (ff\|i) on both cards against the host, with low-stack forms (#694); their HGP twins `hgd2metric` / `hgd2eri3` (`metric.hgp` / `eri3.hgp` at d2) interpreted through L = 4 against the host and the MMD kernels, nvcc- and hipcc-compiled for s and p, no card; `F^x`'s exchange part `kx1`/`kxc` (d1, #689) interpreted through (dd\|dd) and at f, compiled through (ff\|ff), every class through (ff\|ff) and H₂O (STO-3G, cc-pVDZ) against PySCF on the RX 9060 XT only (the RTX 3080 run owed); its one-electron part, the d1 derivative matrices `S^x`/`T^x`/`V^x` (`ips_`/`ipt_`/`ipv_`/`iprv_`, #687), interpreted through (ff) and held to libcint, compiled, not on a card; the CPHF right-hand side's Coulomb derivative matrix `J^X` (#688): host held to PySCF, its bra kernel `jx` (`Target.JX`, d1) interpreted and nvcc- and hipcc-compiled through (ff), not on a card; the dipole and quadrupole Hessians `d2mu_`/`d2quad_` interpreted through (ff) against the host, the host held to central differences of the libcint-held d1 host, nvcc- and hipcc-compiled through (ff), no card; their HGP twins `hd2mu_`/`hd2quad_` (`--hgp-hess-mu-l`, the one off-native d2 key) interpreted through (ff) against that host and `d2mu_`/`d2quad_`, nvcc- and hipcc-compiled through (ff), no card; the two-electron Hessians on HGP, `d2f_` (`F`), `d2hj_` / `d2hk_` (`J` / `K` on HGP, `HESSIAN_OFF_NATIVE`), interpreted through (dd\|dd) against the MMD hosts and H₂O/STO-3G against libcint, nvcc- and hipcc-compiled through (pp\|pp), no card; `S`, `T`, `V` on HGP (`hgd2s_`/`hgd2t_`/`hgd2v_`, `--hgp-hess-l`) interpreted through (ff) against the host and `d2s_`/`d2t_`/`d2v_`, nvcc- and hipcc-compiled through (ff), no card ; the `(mn\|P)` THIRD and FOURTH derivatives `d3eri3_` / `d4eri3_` (`DERIVATIVE_ORDERS` to 4, `ERI3` on MMD only; low-stack only, any class), the any-order host held to central differences of the order below, interpreted against it through `la + lb + lP` = 3 (d3) / 2 (d4), nvcc- and hipcc-compiled through (ff\|i), no card; the fully spherical-Γ twins of `d2eri3_` / `d3eri3_` / `d4eri3_` (`ssd2eri3_` / `ssd3eri3_` / `ssd4eri3_`, `--eri3-deriv-spherical`) interpreted against the Cartesian kernels, nvcc- (13.0, `sm_86`) and hipcc-compiled (7.2.4, `gfx1200`) through (ff\|i), no card; the Coulomb and exchange THIRD derivatives `d3jab_` (with `d2dq_`, the ket's second-derivative densities) and `d3kx_` (#809, `JAB` / `K` at d3 only), their hosts held to central differences of the d2 hosts, interpreted against them through (dd) / (pp\|pp) and at (dd\|dd), nvcc- and hipcc-compiled through (dd\|dd), no card | `hessians.md` |
| Rys `F` / `J` / `K` / `(mn\|P)` and their d1, device Boys | Rys `F` / `J` / `K` interpreted and emitted, never compiled by nvcc/hipcc (the Rys metric and `(mn\|P)` are, above, and their gradients `rgmetric_` / `rgeri3_`, `gradients.md`); their nuclear gradients `grj_` / `grk_` / `grf_` (`gradient/kernel_grys.py`, the HGP `ghj_` / `ghk_` / `gf_` with the Rys VRR, `--grad-rys-l`) interpreted through (dd\|dd) against the HGP twins, the host and PySCF, nvcc- and hipcc-compiled through (dd\|dd) (nvcc short of `grf_2222`, out of memory on a 15 GB box), no card; `fj_boys<M>`'s move left `kernels.json` pins **stale** | `rys-and-boys.md` |

Against the predecessor `jgen`, this is parity on its energy-order `J`
surface, with one difference: Table 4, declined. Which plan ships is a
decision, not a gap. The opt-in `tuned` lever exists but the **literal** plan
ships, because the searched one was measured on both cards and refused on
wall-clock (#166). The searched board PASSes `at_or_under` on Tables 1, 2 and
3 in all 40 cells: 22 land on the printed triple exactly and 18 come in under
it.

Every tier reports what it actually touched rather than implying more: a
`gpu`-marked test skips without a card, so a run can be **green and empty**;
`kernel-tier.sh` exits **2** in that case and whenever it could not run — read
a 2 as "could not run", never as a pass.

| | State |
|---|---|
| `docker/`, `.devcontainer/`, `devtools/` | **live.** Both toolchains build; `devtools/kernel-tier.sh` runs end to end on this box; `devtools/gate.sh` (the PR gate, #656) has run device-less only. |
| `test/` | **live, and thin — and it measures nothing.** Timing, counters and stored-row checks live in `measure/`. Markers: `cuda`/`hip` need a compiler, `gpu` a card, `slow` is L above `FAST_L_MAX`, a large input, or a compile-only case after the first of its kind (`tiers.sample_compiles`), `l_cut` beside `slow` when only those two cuts put it there (the gate's sampler draws from them), `oracle` PySCF, `claim(id)` a claims record. Per-family test files are listed in `test-dir.md`. `test/registry/` is the case registry (#648): every family's `(engine, quantity, deriv, L)` cases, the tiers and cards each reaches, and the rule mapping each device test's cases onto them, held to the collection both ways by `test_registry.py`; each case's `cost_s` (compile and `gpu` seconds per backend, measured or modelled) is `data/measured/registry_cost.json`, refreshed by `devtools/measure.sh registry-cost` (#652). `test/golden/numeric/` is the numerical golden store (#655): libcint/PySCF arrays as plain `.npy`, keyed by registry case, each over a `data/` basis file, plus an index of the `test/oracle/fixtures/` arrays it does not copy; `oracle.numeric.compare` is the one helper a test calls, and `oracle.generate --numeric` regenerates it bit for bit. It is not the **text** goldens beside it. `test/registry/sample.py` is the opt-in `--fj-sample` plugin over it (#653): every L ≤ 2 case (`FJ_MIN_L_MAX`), a seeded, budgeted, change-weighted draw above that never exceeds a band's budget; only `devtools/gate.sh` passes it. |
| `measure/` | **live, never a gate.** `devtools/measure.sh list` names the sweeps; `check` recomputes the tracked stores (no compiler, no card). A kernel-text change that moves a stored `source_sha256` fails `check`, not the PR gate. See `measure-dir.md`. |
| `src/felizjueves/` | **importable.** Root holds only `__init__`, `spec`, `engine`, `levers` (`test_root_layout.py` enforces it); everything else is in a package: `ao/`, `mmd/`, `hgp/`, `rys/`, `plan/`, `ir/`, `emit/`, `eri/` (`j_coulomb/`, `k_exchange/`, `fock/`, `hjk/`, `density_fit/`), `one_electron/`, `gradient/`, `hessian/`, `performance/`, `literature/`, `reference/`. `spec.Spec` is the key every subsystem joins on. See `src-dir.md`. |
| `src/felizjueves/plan/` | **live, host-side only.** Steps 1–3 of `[JEngine, v2, §6]` plus the schedule; counts, emits nothing. See `plan-dir.md`. |
| `data/` | **live.** Transcribed `[JEngine]` / `[Fock]` tables, claims and limits; the measured stores in `data/measured/`; FreeBreakfast's basis sets, verbatim, in `data/basis/` and `data/aux_basis/` (#650); the libcint fixtures in `test/oracle/fixtures/`. See `data-dir.md`. |
| the generator | **live.** `KERNEL_GEN_CMD` (`devtools/config.sh`) writes the PR gate's 47 units; every other family has its own opt-in `python -m felizjueves.emit --<family>-l` ladder, never in the bare default nor in `KERNEL_GEN_CMD`. See `generator.md`. |
| `pyproject.toml` | **a virtual uv project** — no `[build-system]`, nothing installed. `src/` is importable from pytest only, via `pythonpath = ["src"]`. Dev tooling plus numpy, and a lock. |
| `docs/` | `references.md` and the specifications in `implementation/`, each opening with a status block. See `docs-dir.md`. |

When you run something, say which of these it touched.

## Setup

```bash
uv sync                                   # creates .venv from uv.lock
pre-commit install                        # commit-time lint
pre-commit install --hook-type pre-push   # the fast test gate
devtools/doctor.sh                        # what is degraded, and the fix for each
```

`uv` is the only assumed host tool, and **`uv.lock` is the only place Python
dependency versions live** — after editing `pyproject.toml`, run `uv lock` and
commit the result; never `uv pip install`. Both images install with
`uv sync --frozen`, which fails rather than re-resolving, so a stale lock breaks
the image build instead of letting the container drift from the host.

The device toolchains live in the images, not in the repo's assumptions — though
on THIS host the CUDA 13.0 toolkit happens to be installed natively, so
`--backend cuda` works without a container and `--backend hip` does not.

## The tiers, and what each one proves

| Tier | Command | What a green run means |
|---|---|---|
| **gate** | `devtools/gate.sh` | **the one check that blocks a merge** (#656; the `pr` skill runs it and pastes its `summary.md` -- seed, budgets, every case drawn -- into the PR). lint + fast + the **compile sample** (nvcc and hipcc) everywhere, plus the **gpu sample** through `kernel-tier.sh` on each card `lib.sh`'s `card_present` enumerates. The two samples select `not slow or l_cut` (`GATE_*_TEST_ARGS`; `l_cut` is what `tiers.by_l` and `tiers.sample_compiles` add beside `slow`) and `--fj-sample` draws above the `min` band: L ≤ 2 on a card, L = 0 for the compile sample (`GATE_COMPILE_MIN_L_MAX`). With no card it ends after the compile sample, exits 0 and names cuda and hip unverified on card (`unverified-on-card`, #651). Needs both compilers in one shell: exit **2** on this box's host (no hipcc), so run it in the combined container. Device-less, 4-core cloud container, 2026-10-30: lint + fast + compile, exit 0; there the compile sample took 7m57s (371 cases) where the `not slow` selection below took 7m02s (272) back to back -- that box is about twice as slow as the one that timed the row below. **First run on both cards, 2026-10-31** (this box, combined container, exit 0, `unverified on card: none`): lint 0s, fast 315s (13,995), compile sample 136s (433), gpu cuda 480s (444) and gpu hip 207s (469). Read the cuda figure as an UPPER BOUND, not the steady-state cost: its device phase took 886 sccache misses against 2,974 hits -- cold compiles -- where hip's was fully warm (998 hits, 0 misses), which is most of the gap between them. A warm cuda sample has not been timed, so whether that phase sits inside the five-minute budget below is **not yet settled**. |
| lint | `ruff check .` | `E,F,I,UP,B`, no formatter. |
| fast | `pytest -m "not cuda and not hip and not gpu and not slow and not oracle"` (`FAST_TEST_ARGS`; a bare `pytest` applies no marker filter; 3m27s on `JOBS=8` with `XDIST_DIST=worksteal`, 2026-10-29; 4m51s on a 4-core Claude cloud container, where it took 10m25s before the interpreter and reference speed-ups, 2026-10-31 -- `JOBS` defaults to the core count, at most 8) | the Python side agrees with itself — and, through tracked fixtures, with libcint — **for classes with L ≤ 4** (`test/tiers.py`'s `FAST_L_MAX`, #419): anything that builds, emits, plans or integrates a class above it is `slow`, and a parametrized test is split at the cut, so the `[JEngine]` board replays and the plan search (every cell L 7–16) are slow-tier only; reads of stored rows and keys stay fast. Compiles nothing, launches nothing, needs no PySCF. |
| kernel | `devtools/kernel-tier.sh --backend cuda\|hip` | generate → compile with the real device compiler (a warning located in generated text fails the compile phase, exit 1 — #92) → run on the card → compare against the host reference, and against libcint for `J_µν` (`test_ao_j_ondevice.py`). The device phase is `gpu and <backend> and not slow` (`KERNEL_TEST_ARGS`): L ≤ `FAST_L_MAX` on small inputs (H₂, two H₂, H₂O/STO-3G), the PR gate's card phase before `gate.sh` sampled it, 3m59s on the RTX 3080 and 3m54s on the RX 9060 XT, each with `--no-cache` (every compile cold), 2026-10-29. |
| kernel, full | `devtools/kernel-tier.sh --backend cuda\|hip --full` | the same, every `gpu` test with **L ≤ 8** (`KERNEL_FULL_TEST_ARGS`): the L = 7 J and K subgrid cells, #259's L = 8 K check, the `[p\|q]` ladder through L = 8, the 6-31G / cc-pVDZ / cc-pVTZ builds, the per-class F lever checks. For a milestone's close or a kernel-text change above the cut. **Since #301 both kernel selections exclude `high_l`**, every case above `tiers.DEVICE_L_MAX = 8` (the L = 10, 13 and 16 J/K subgrid and asymmetric cells, the ladder's L = 9..16): one L = 10 K unit's compile alone outlasted an hour. They are kept: `pytest -m "gpu and <backend> and high_l"` runs them by hand. |
| compile | `pytest -n 4 --dist worksteal -m "(cuda or hip) and not gpu and not slow"` (3m24s and 3m56s in two cold runs on a 4-core Claude cloud container, no sccache, 2026-10-29) | every compile-only test function's emitted text survives nvcc **and** hipcc, needing no card — for the first case of each kind of unit it emits (`tiers.sample_compiles`: 276 of 2,551 cases, all 179 functions); the rest are `slow`, which the 28m38s full set in `test/compile-only-timings.xml` was. Proves no number. |
| measure | `devtools/measure.sh <sweep>` | **not a correctness tier**: timing, counters, ceilings, the recompile-against-stored-rows check and the stored reports recomputed (`check`). Nothing here blocks a PR. |
| oracle | `uv sync --group oracle`, then `pytest -m oracle` | the tracked fixtures in `test/oracle/fixtures/` still equal what PySCF computes today. Without the group these tests skip; a drift is news about PySCF until proven otherwise. |

**The kernel tier is the only place a numerical claim can be made.** No hosted
runner has a GPU. Two consequences worth internalising:

- **A device compiler needs no card.** nvcc and hipcc target an *architecture*,
  so the whole compile phase is green on a device-less box and proves nothing
  about a number.
- **A `gpu`-marked test SKIPS rather than fails** when no card is present, so a
  device-less run is green *and empty*. `devtools/doctor.sh` exists to make that
  visible, and `kernel-tier.sh`'s report prints `device ABSENT -- numbers
  unproven`.

`kernel-tier.sh` exits **2** for "could not run" (no compiler, no image, no
device group). Never read a 2 as a pass.

**A card is present when the kernel enumerates it, not when its device node
exists** (#431). `/dev/kfd` is there whenever `amdgpu` is loaded, bound card or
not — the module binds by PCI id, and kernel 6.8's in-tree one does not know
the RX 9060 XT's `1002:7590`, so this box takes `amdgpu` from DKMS and a kernel
upgrade it was not rebuilt for drops the card while leaving CUDA untouched. So
AMD enumeration is **a GPU node in kfd's topology** (a nonzero
`gfx_target_version`), asked in one rule by `lib.sh`'s `amd_enumerated`,
`conftest._amd_enumerated` and `doctor.sh`'s enumeration — no ROCm needed, and
the same answer inside a container as on the host. Before that, HIP reported
`device: present` with no usable card and every `gpu` test failed instead of
skipping, which from inside a container reads as broken passthrough. When HIP
goes dark while CUDA works, run **doctor** first: it names the unbound device
and the `dkms autoinstall` that fixes it.

The NVIDIA side had the same bug twice over, and now asks the same question.
**Enumeration** is a bound GPU in `/proc/driver/nvidia/gpus/`, not
`/dev/nvidiactl` exists — that node is there whenever the module is loaded,
card or not (`lib.sh`'s `nvidia_enumerated`, `conftest._nvidia_enumerated`).

**And enumerated is not usable, so `present` means usable** (#712). A container
can hold an enumerated card it is no longer allowed to *open*: `--gpus all`
lands in `HostConfig.DeviceRequests` and is injected by an OCI hook at
container **start**, so anything that regenerates the device cgroup afterwards
— a host driver reload, a `systemctl daemon-reload`, a `docker update` — drops
the grant while leaving every `/dev/nvidia*` node **visible** inside. That is
"the GPU dropped mid-session": every enumeration probe still says yes while
`open()` returns `EPERM`, and the vendor tool reports `Failed to initialize
NVML: Unknown Error`, naming neither cause nor fix. On 2026-10-31 it had
`doctor.sh` printing `verified on both cards` two lines under an `[ok]
nvidia:` row that was really an NVML failure, and `gate.sh` failing 311 cases
on `no CUDA-capable device is detected` instead of skipping.

So `card_present` / `card_absent` fold usability in — one rule, asked by
`gate.sh`'s gpu phase, `kernel-tier.sh`'s and `measure.sh`'s preflight,
`verify-unverified.sh`, `doctor.sh`'s verdict and `conftest`'s device fixtures
— and **a revoked card is ABSENT**: the gpu sample is skipped, the PR carries
`unverified-on-card` and merges, and `verify-unverified.sh` repays it. Exactly
the move #431 made for AMD. The probe is an `open(O_RDWR)` on the nodes a
backend needs (`gpu_nodes`): no CUDA or ROCm required, and the exact operation
the cgroup adjudicates. `gpu_usable` is the one point a test stubs.

It is never *silently* absent, and `card_revoked` — enumerated **and** denied,
which is the distinction `card_present` deliberately loses — is what keeps the
two apart:

- `doctor.sh`'s `card usable` row **FAILs**, naming the denied nodes; the
  `nvidia:` row above it no longer reads `[ok]` on an NVML failure, and the
  note says *"nvidia-smi is here but failed"* rather than blaming an absent one;
- `devcontainer.sh up`/`rebuild` warn, and **`devcontainer.sh gpu`** asks on
  demand (0 opens, 1 revoked, 2 could not run). A plain `up` reuses the
  container and **cannot** restore the grant; only a `rebuild` re-runs the hook;
- `kernel-tier.sh`'s `device: ABSENT` says *which* kind of absent, and the
  fixtures' skip reason names the nodes and the recreate instead of claiming
  the machine has no card.

The cuda and combined configs also name their NVIDIA nodes with `--device`, so
the grant lives in `HostConfig.Devices` — the list docker *rebuilds* the cgroup
from — and survives a regeneration rather than needing a recreate. Measured
both ways on this box: with the pin, a `docker update` leaves both cards
openable; without it, the same `docker update` leaves the card enumerated and
all three nodes answering `Operation not permitted`. Only the first card is
pinned; a second still rides on `--gpus all`.

## What is gated, and what is not

- **`git push`** runs the fast pytest tier, and only when the push touches a
  `.py` (the `files: \.py$` filter on the pre-push hook).
  `FAST_TEST_ARGS` in `devtools/config.sh` excludes the `cuda`/`hip`/`gpu`
  markers, so the gate cannot start invoking a device compiler — which it
  otherwise would, inside a container where both are present — and `slow`
  and `oracle` too.
- **The card is locked by the tests, not by a wrapper, one lock per card.**
  Every `gpu` test's device fixture (`test/conftest.py`, #91) takes an
  exclusive `flock` on the card at `GPU_LOCK_PATH` in `devtools/config.sh`
  (`/tmp/fj-gpu-{backend}.{index}.lock`) — under xdist the controller holds
  it — and a harness that carries the VRAM probe checks free memory on that
  card (device 0 of what the run sees) before its launch, failing with both
  figures rather than running out of memory. `{index}` is the physical card
  the run launches on: the first entry of `CUDA_VISIBLE_DEVICES`, or of
  `HIP_VISIBLE_DEVICES` read through `ROCR_VISIBLE_DEVICES`; card 0 when
  none is set (`lib.sh`'s `gpu_card_index`, conftest's `card_index`). So
  two runs on one card serialise and runs on different cards of a
  multi-card box do not; `kernel-tier.sh`, `measure.sh` and `gate.sh` take
  `--device N|auto` to choose (auto: the first card whose lock is free), and
  the presence probes and `doctor.sh`'s card-state row ask about that card.
  `GPU_LOCK_PATH` set in the environment wins as-is. An outer `flock` on the
  same path is recognised as an ancestor and is redundant, not harmful — it
  must name the card's path, `/tmp/fj-gpu-cuda.2.lock` for card 2.
- **A PR from a session without both cards may merge, labelled** (#651):
  after `devtools/gate.sh` is green there (lint, fast, compile sample), carrying `unverified-on-card` and naming
  the backend(s) no card ran. `lib.sh`'s `card_present` / `card_absent` decide
  it, and `doctor.sh`'s `card verdict` line prints the same answer; the `pr`
  skill has the rule.
- **The kernel tier is deliberately NOT a hook.** An unrolled high-L kernel is
  slow to compile and the tier costs minutes; a gate that costs minutes is one
  people bypass with `--no-verify`. `devtools/gate.sh` runs it (sampled) on
  each enumerated card before a PR merges, and its summary says which.
- **What blocks a PR, and its budget: under five minutes each.** One
  script, `devtools/gate.sh`: the fast tier (3m27s on this box, 4m51s on a 4-core cloud container), the compile sample, and
  the gpu sample per card (the kernel tier's own `not slow` selection took
  ~4m cold on either card; the sample's draw is budgeted to stay near it). The
  budget is the **intent**, and the first both-card run (2026-10-31, the gate
  row above) came in at 5m15s fast and 7m54s on the cuda gpu sample — over it,
  on a phase whose compiles were largely cold. Whether a warm run sits inside
  five minutes is unmeasured, so treat the budget as a target that has not yet
  been confirmed rather than a figure the gate is known to meet. Both test correctness only. A test that would push either
  past five minutes is `slow` (by L above `FAST_L_MAX`, or by a large input),
  never deleted: `--full` and a bare `pytest` still run it. Measurement is
  never a test: it goes in `measure/`, behind `devtools/measure.sh`.
- **There is no CI yet.** No `.github/` in this repo. When it lands it can lint,
  run the fast tier, and compile — never run a kernel.
- **`protect-main.py` guards the primary (`main`) checkout** and is on by
  default. Set `CLAUDE_ALLOW_MAIN_EDITS=1` for a session deliberately editing it
  (repo setup, say); the guard's docstring has the rationale, and every bypass
  is logged to `.logs/protect-main.log`.

## Containers: four files, one diamond

```
                Dockerfile.base
                 /           \
  Dockerfile.cuda             Dockerfile.hip
            |                       :
  Dockerfile.combined ..............:  (reuses install-rocm.sh, not the hip image)
```

| File | What it is |
|---|---|
| `docker/Dockerfile.base` | g++ and clang, pinned CMake/Ninja/sccache/`gh`, a uv venv at `/opt/venv`. No GPU SDK. |
| `docker/Dockerfile.cuda` | `base` + the CUDA toolkit, `sm_86`, Nsight Systems. **The default.** |
| `docker/Dockerfile.hip` | `base` + ROCm's HIP compiler and profilers, `gfx1200`. No CUDA. |
| `docker/Dockerfile.combined` | `cuda` + ROCm. Both device compilers. |

The files chain by **tag**, not by stage — each child opens `FROM
${PARENT_IMAGE}` — so **build them only with `docker/build.sh
<base|cuda|hip|combined>`**, which walks the chain. Build a child by hand with
no parent tagged and docker tries to *pull* it and fails with `pull access
denied`.

**What is deliberately absent, because this tooling was adapted from a dense
linear algebra project:** no reference LAPACK, no cuTENSOR/NCCL/nvCOMP/cuGraph,
no hipCOMP, no clang-20 + libc++ module manifest — and ROCm is installed as the
**compiler plus profilers**, not as `rocm-hip-sdk`'s ~19GB of math libraries
that no generated kernel calls. **sccache is the one thing kept against that
grain**, because it caches nvcc and hipcc output and the kernel tier recompiles
the same generated translation units across runs. Add a library only with the
code that links it, and say what does.

**Two agents are pinned in the three GPU files**, as the last two installs in
each — `docker/install-claude-code.sh`, then `docker/install-agy.sh`, with only
the `USER ubuntu` switch and a toolchain check after them. So each
version is declared three times — bump Claude Code with
`devtools/claude-version.sh --apply`, which rewrites all three, and `agy` with
`devtools/agy-version.sh --apply`; `doctor.sh` reports when either disagrees
across the files or has fallen behind upstream.

`agy`'s pin is **two lines per file** (`ARG AGY_RELEASE` plus `ARG AGY_SHA512`)
because upstream's manifest serves only the current release: a version alone is
not addressable, so the pin is a release id — version plus an opaque build id —
and the sha512 of that exact tarball, which `install-agy.sh` verifies rather
than records. `agy-version.sh` rewrites the pair as one unit and reports a file
whose hash drifted from its release as `sha-differs`; `--verify` re-hashes the
pinned tarball (~62MB) without touching an image. `agy` is installed in the
images but **not logged in** — its state lives in `$HOME/.gemini`, which
nothing here binds.

`docker/README.md` has the build args, the compose services and the AMD
passthrough; the **devbox** skill drives it.

## Conventions

- **Python ≥3.12, `from __future__ import annotations` everywhere.** 3.12 and
  not 3.13 because that is the system interpreter on both sides (this host and
  `ubuntu:24.04`); raising it makes `uv sync` download a managed CPython in the
  image, which `UV_PYTHON_INSTALL_DIR` exists to keep reachable by uid 1000.
- **Lint is narrow (`E,F,I,UP,B`) with no formatter hook**, on purpose: the
  output that matters is generated kernel text, and a formatter arguing with the
  generator over its own string layout is noise. `ruff check .` is clean.
- **Generated kernel text that a test asserts against is a GOLDEN FILE** — it is
  tracked, reviewed, and a diff in it is the whole signal when the generator
  changes. There is no `*.cu` line in `.gitignore` for that reason; scratch
  emission goes to `.kernel-tier/`.
- **The markers separate the two axes**, and the distinction decides what a run
  proves: `cuda`/`hip` need a *compiler*, `gpu` needs a *card*. A test asks for
  exactly the fixtures it needs (`test/conftest.py`), so it skips for the right
  reason. Two more: `oracle` needs PySCF (to *regenerate* a fixture — a
  comparison against a tracked fixture carries no marker), and `claim(id)`
  ties a test to a record in `data/literature/*/claims.json`.
- **The host oracle is numpy, in the device's precision.** Computing a float32
  reference in float64 and then loosening the tolerance to match measures
  something other than the kernel.
- **No `-use_fast_math`, and nothing that reassociates arithmetic**, in
  `NVCC_FLAGS`/`HIPCC_FLAGS`. The tier's only assertion is agreement with the
  reference to a tolerance; a flag that changes the arithmetic changes the thing
  being measured. Add one per experiment, never to the defaults.
- **`devtools/config.sh` is the one file that knows the project.** The scripts
  are meant to survive being copied into the next repo unchanged — put a new
  setting there, not in a script. Two things it cannot reach and that must be
  kept in step by hand: the `.devcontainer/*/devcontainer.json` files, and the
  `FJ_` environment prefix spelled in `devcontainer.sh` and in those files.
- **Install the pre-commit hook from whichever side you commit on.** It bakes an
  absolute `INSTALL_PYTHON` into one file shared by every worktree; installed
  from the wrong side, commits fail with `No module named 'pre_commit'`. The
  **doctor** skill has the fix.

## Skills

Most of the how-to lives in `.claude/skills/`, and the detailed rationale lives
in the code it describes — script headers (`--help` prints them), `README.md`
files, and `docs/`. This file is the map; reach for the skill when you act.

| Skill | Reach for it to… |
|---|---|
| [tree-state](skills/tree-state/SKILL.md) | read the detailed state of a kernel family (what is generated, checked, run on which card, measured, decided) before claiming or changing anything in it; keep it updated in the same PR. |
| [test](skills/test/SKILL.md) | run the suites the right way and read the result honestly — the fast pytest tier, the kernel tier on each backend, the marker/fixture split, and what a green run does *not* prove. |
| [devbox](skills/devbox/SKILL.md) | drive the containers and the container-backed **sibling** worktrees — `devcontainer.sh` (up/rebuild/shell/test/down) and `worktree.sh` (add/rm/sync/gc). |
| [worktree](skills/worktree/SKILL.md) | create and clean up the lightweight `.claude/worktrees/<name>` checkouts — no container, cheap and disposable. |
| [doctor](skills/doctor/SKILL.md) | diagnose a degraded environment — `doctor.sh` plus the failures it cannot see. |
| [pr](skills/pr/SKILL.md) | ship the current work: commit → push → PR → merge, with this repo's gotchas. |
| [issue](skills/issue/SKILL.md) | resolve one GitHub issue end to end in a fresh worktree, tested on **both** cards, then `/pr full`. |
| [milestone](skills/milestone/SKILL.md) | turn a plan into a GitHub milestone plus a DAG of PR-sized issues. |
| [milestone-run](skills/milestone-run/SKILL.md) | execute a milestone with one subagent per ready issue. |
| [audit](skills/audit/SKILL.md) | verify that documentation (skills, READMEs, this file) still matches reality — extract each claim, check it, report drift. |
