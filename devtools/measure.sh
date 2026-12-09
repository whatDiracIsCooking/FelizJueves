#!/usr/bin/env bash
# Measure: time, count, recompile and re-derive -- everything the test
# suite does NOT do. test/ checks correctness only; what measures, or reads
# back what was measured, lives in measure/ and runs from here.
#
#   devtools/measure.sh <sweep> [--backend cuda|hip] [--device N|auto] [--full]
#                       [-- <pytest args>]
#   devtools/measure.sh list
#   devtools/measure.sh remeasure [<python -m felizjueves.performance.measured args>]
#
# THE SWEEPS (`list` prints them), by what each needs:
#
#   card + compiler, TIMED or PROFILED, run alone (MEASURE_TIMED_ARGS: no
#   xdist), each writing its store -- the variable defaults to the tracked
#   file (config.sh, MEASURE_*_STORE) unless already set:
#     wallclock     J subgrid wall-clock (#53; FJ_WALLCLOCK_BATCHES, _LEVER,
#                   _ASYM, _RESUME pass through)        FJ_WALLCLOCK_STORE
#     wallclock-k   K subgrid beside its J twins (#205) FJ_WALLCLOCK_STORE
#     wallclock-f   the fused F classes (#288, #290;
#                   FJ_WALLCLOCK_F_L selects by L)      FJ_WALLCLOCK_STORE
#     levers        every ledger arm against literal (#363;
#                   FJ_WALLCLOCK_ARMS restricts)         FJ_WALLCLOCK_STORE
#     builds        whole-molecule J build (#146)       FJ_LAUNCH_WALLCLOCK_STORE
#     sort-key      #147's sort-key A/B                 FJ_LAUNCH_WALLCLOCK_STORE
#     roofline      ncu counter rows (#112; sm_86 only) FJ_ROOFLINE_STORE
#     ceilings      the fp64 / triad ceilings (#109)    FJ_CEILINGS_STORE
#     kblock        the block K kernel against kernel_k,
#                   per class on H2O/cc-pVDZ (#481)     FJ_KBLOCK_STORE
#     scheme-ab     fused HGP F against MMD J + K, (ss|ss)
#                   and (pp|pp) on gly5/10/15 / 6-31G   FJ_SCHEME_AB_STORE
#                   (inputs: python -m oracle.polyglycine, PySCF)
#     kblock-split  the split block K kernel's registers and
#                   spill beside kb, (dd|dd) (#548; a
#                   compiler, no card)                  FJ_KBLOCK_SPLIT_STORE
#     kblock-rolled-compile  the rolled (kbr) and dense-Hermite
#                   (kbd) block K kernels' compile (source,
#                   wall, peak RSS, registers, spill,
#                   stack) at (dd|dd) and (ff|ff) beside
#                   kb (#571, #575; a compiler, no card) FJ_KBLOCK_ROLLED_STORE
#     kblock-rolled kb, kbr and kbd, (dd|dd) wall-clock,
#                   and kbr against kbd at (ff|ff)
#                   (#571, #575)                        FJ_KBLOCK_ROLLED_STORE
#     kblock-rolled-profile  kb_22_22 against kbr_22_22 under
#                   ncu, one launch each, and the three
#                   hypotheses read (#574; CUDA only)   FJ_KBLOCK_ROLLED_STORE
#     kblock-transpose  kbr with Ebd stored [n_ebd, n_ket]
#                   (rolled-T) against kb and kbr at
#                   (dd|dd), and kbr at (ff|ff) (#576;
#                   CUDA only)                          FJ_KBLOCK_ROLLED_STORE
#     kblock-transpose-profile  kbr_22_22 against kbrt_22_22
#                   under ncu, global-load sectors per
#                   request (#576; CUDA only)           FJ_KBLOCK_ROLLED_STORE
#     kblock-column-compile  kbr's column form (kbrc) at (dd|dd),
#                   (ff|ff) and (gg|gg), a 120 s budget a
#                   unit (#583; a compiler, no card)    FJ_KBLOCK_ROLLED_STORE
#     kblock-column  kbrc (rolled-C) against kb and kbr at
#                   (dd|dd), and kbr at (ff|ff) (#583;
#                   CUDA only)                          FJ_KBLOCK_ROLLED_STORE
#     kblock-column-profile  kbr_22_22 against kbrc_22_22 under
#                   ncu, occupancy and stall mix (#583;
#                   CUDA only)                          FJ_KBLOCK_ROLLED_STORE
#     df-lowstack-compile  every eri3 / metric class of the aux
#                   ladder through i in its default form, and
#                   the other form of the gate's classes:
#                   source, compile, RSS, registers, spill,
#                   stack, a 300 s budget a unit (#606; a
#                   compiler, no card)                  FJ_DF_LOWSTACK_STORE
#     df-lowstack   the low-stack against the unrolled DF
#                   kernels, wall-clock per class (#606) FJ_DF_LOWSTACK_STORE
#     spherical-bra ssperi3_ against speri3_ + the sbra3_ bra
#                   transform, compile rows and wall-clock
#                   per class of the eri3 ladder (#747)  FJ_SPHERICAL_BRA_STORE
#     df-grad-lowstack-compile  every gmetric / geri3 class of the
#                   DF gradient ladder in its low-stack form,
#                   and the unrolled form up the held-doubles
#                   order: source, compile, RSS, registers,
#                   spill, stack, a 300 s budget a unit (#613;
#                   a compiler, no card)          FJ_DF_GRAD_LOWSTACK_STORE
#     d2-df-lowstack-compile  every d2metric / d2eri3 class of
#                   the DF Hessian ladder in its low-stack
#                   form, and the unrolled form level by
#                   level in L: source, compile, RSS,
#                   registers, spill, stack, a 300 s budget a
#                   unit (#694; a compiler, no card)
#                                                 FJ_D2_DF_LOWSTACK_STORE
#     g1e-compile   every gs / gt / gv class through (ff)
#                   unrolled, and every gv class low-stack:
#                   source, compile, RSS, registers, spill,
#                   stack, a 300 s budget a unit (#614; a
#                   compiler, no card)                  FJ_G1E_STORE
#     gjab-compile  every gjab class through (ff), unrolled and
#                   low-stack: source, compile, RSS, registers,
#                   spill, stack, a 300 s budget a unit (#619; a
#                   compiler, no card)                  FJ_GJAB_STORE
#     gjab-g-compile  the spherical J gradient through g: every
#                   ssgjab_ class at max_dens 1 and 8, every
#                   dq_*_sph class, every [p|q] class the chain
#                   reads (to L = 17): source, compile, RSS,
#                   registers, spill, stack, a 300 s budget a
#                   unit (#795; a compiler, no card)   FJ_GJAB_G_STORE
#     gk-g-compile  the spherical K gradient through g: every
#                   ssgk_ class, each l <= 4 (625, [r] to
#                   L + 1 = 17): source, compile, RSS,
#                   registers, spill, stack, a 300 s budget a
#                   unit (#797; a compiler, no card)   FJ_GK_G_STORE
#     hkx-g-compile the spherical K Hessian through g: every
#                   sshkx_ class, each l <= 4 (625, [r] to
#                   L + 2 = 18): source, compile, RSS,
#                   registers, spill, stack, a 300 s budget a
#                   unit (#802; a compiler, no card)   FJ_HKX_G_STORE
#     gather-compile the Gamma-gather through g: every
#                   gsxeri_ class, la <= lb, lc <= ld, each
#                   l <= 4 (225, [r] to L + 1 = 17): source,
#                   compile, RSS, registers, spill, stack, a
#                   300 s budget a unit (#798; a compiler, no
#                   card)                              FJ_GATHER_STORE
#     j-g-compile   the J gradient at g past #795 (#796): the
#                   split [p|q] of each refused class, the
#                   several-density [p|q], options (a) and (b)
#                   of the ket derivative and every gjb_ class:
#                   source, compile, RSS, registers, spill,
#                   stack, shared, a 300 s budget a unit (a
#                   compiler, no card)                 FJ_J_G_STORE
#     gk-compile    every gk class through (ff|ff) rolled,
#                   and the unrolled form level by level in L
#                   to the first inadmissible level: source,
#                   compile, RSS, registers, spill, stack, a
#                   10 s budget a unit (#618; a compiler,
#                   no card)                            FJ_GK_STORE
#     kx-compile    every kx1 / kxc class through (ff|ff):
#                   source, compile, RSS, registers, spill,
#                   stack, a 30 s budget a unit (#689; a
#                   compiler, no card)                  FJ_KX_STORE
#     hkx-compile   every hkx class through (ff|ff) in its
#                   default form, each s, p class in its
#                   other: source, compile, RSS, registers,
#                   spill, stack, a 120 s budget a unit
#                   (#691; a compiler, no card)         FJ_HKX_STORE
#     hjab-compile  every hjab / hdq class through (ff), both
#                   forms where buildable, and every [p|q]
#                   class they read (to L = 14): source,
#                   compile, RSS, registers, spill, stack,
#                   a 120 s budget a unit (#690; a
#                   compiler, no card)                  FJ_HJAB_STORE
#     scatter-tail  F scatter write-back tail (#358), printed, no store
#     scatter-cuts  full_eri scatter passes' cuts (#773), hexane/cc-pVDZ,
#                   one process a class, printed, no store
#     probes        the profilers' counter witnesses and the ceiling probe's
#                   published-peak bound; nothing written
#   compiler, no card:
#     recheck       recompile and compare against the stored rows
#   neither (fast; xdist):
#     registry-cost every registry case's compile and gpu cost per
#                   backend, measured from the compile-only junit report
#                   and any kernel-tier reports, else modelled on L per
#                   family (#652; FJ_COMPILE_TIMINGS and
#                   FJ_KERNEL_TIER_REPORTS pass through, the latter
#                   defaulting to KERNEL_TIER_REPORTS)
#                                                       FJ_REGISTRY_COST_STORE
#     check         the tracked stores and reports are what their rows
#                   recompute to, and the recorded hashes today's text
#
# --backend picks the card / compiler (default KERNEL_BACKEND); `check`
# ignores it. --device N times card N of that backend (exporting
# CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES), --device auto the first whose
# lock is free; the sweep locks that card alone, and says which. --full adds the `slow` cases (the rows and cells above
# tiers.FAST_L_MAX) to `check` and `recheck`. `-- <args>` reach pytest, e.g.
# `-- --collect-only -q` to see what a sweep would run without running it.
#
# EXIT: pytest's, except 2 = COULD NOT RUN -- no pytest, no compiler, no
# card, or nothing collected. A device sweep whose card is absent is refused
# up front rather than run as a green, empty session. A SKIP in a timed
# sweep's summary is not a measurement: read the -rs lines.
#:
# --- for a reader of the file ----------------------------------------------
#
# WHY NOT kernel-tier.sh. The kernel tier is the PR gate on a card, run with
# xdist beside its own compiles; a timing taken there is contended, and a
# gate that measures is a gate that costs an hour. This script runs one sweep
# per invocation with nothing beside it, behind the card lock and the card
# gate that measure/conftest.py takes from test/conftest.py. It does not
# re-exec into the ROCm image the way kernel-tier.sh does: on a host without
# hipcc, run it inside the hip devcontainer (devtools/devcontainer.sh --hip
# shell).
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
cd "$REPO_ROOT"

usage() { usage_from_header "${BASH_SOURCE[0]}"; }
cannot() { echo "measure: cannot run: $*" >&2; exit 2; }

# name|kind|description -- kind: timed (card, store), device (card, no
# store), compile (compiler), check (neither)
SWEEPS=(
  "wallclock|timed|J subgrid wall-clock and its lever/asym arms -> kernels.json"
  "wallclock-k|timed|K subgrid wall-clock beside each J twin -> kernels.json"
  "wallclock-f|timed|fused F wall-clock per class -> kernels.json"
  "levers|timed|every ledger arm against its literal class -> kernels.json"
  "builds|timed|whole-molecule J build wall-clock -> builds.json"
  "sort-key|timed|#147's sort-key A/B -> builds.json"
  "roofline|timed|ncu counter rows of every subgrid batch kernel -> roofline.json"
  "ceilings|timed|fp64 and triad ceilings behind the gate -> ceilings.json"
  "kblock|timed|block K kernel vs kernel_k per class (H2O/cc-pVDZ) -> kblock.json"
  "scheme-ab|timed|fused HGP F vs MMD J+K, (ss|ss) (pp|pp), polyglycine -> scheme_ab.json"
  "kblock-split|compile|split block K kernel's registers/spill vs kb, (dd|dd) -> kblock_split.json"
  "kblock-rolled-compile|compile|kbr and kbd block K kernels' compile at (dd|dd), (ff|ff) vs kb (#571, #575) -> kblock_rolled.json"
  "kblock-rolled|timed|kb, kbr, kbd at (dd|dd), kbr vs kbd at (ff|ff), wall-clock (#571, #575) -> kblock_rolled.json"
  "kblock-rolled-profile|timed|kb_22_22 vs kbr_22_22 under ncu, CUDA only (#574) -> kblock_rolled.json"
  "kblock-transpose|timed|kbr with Ebd transposed vs kb, kbr at (dd|dd) and kbr at (ff|ff), CUDA only (#576) -> kblock_rolled.json"
  "kblock-transpose-profile|timed|kbr_22_22 vs kbrt_22_22 under ncu, CUDA only (#576) -> kblock_rolled.json"
  "kblock-column-compile|compile|kbr's column form kbrc at (dd|dd), (ff|ff), (gg|gg), 120 s a unit (#583) -> kblock_rolled.json"
  "kblock-column|timed|kbrc vs kb, kbr at (dd|dd) and kbr at (ff|ff), CUDA only (#583) -> kblock_rolled.json"
  "kblock-column-profile|timed|kbr_22_22 vs kbrc_22_22 under ncu, CUDA only (#583) -> kblock_rolled.json"
  "df-lowstack-compile|compile|eri3/metric aux ladder through i, both forms' compile (#606) -> df_lowstack.json"
  "df-lowstack|timed|eri3/metric low-stack vs unrolled wall-clock per class (#606) -> df_lowstack.json"
  "spherical-bra|timed|ssperi3 vs speri3 + sbra3 bra transform, compile and wall-clock per class (#747) -> spherical_bra.json"
  "df-grad-lowstack-compile|compile|gmetric/geri3 DF gradient ladder through (i|i)/(ff|i), both forms' compile (#613) -> df_grad_lowstack.json"
  "d2-df-lowstack-compile|compile|d2metric/d2eri3 DF Hessian ladder through (i|i)/(ff|i), both forms' compile (#694) -> d2_df_lowstack.json"
  "g1e-compile|compile|gs/gt/gv one-electron gradients through (ff), unrolled and gv low-stack compile (#614) -> g1e.json"
  "gjab-compile|compile|gjab Coulomb gradient through (ff), unrolled and low-stack compile (#619) -> gjab.json"
  "gjab-g-compile|compile|ssgjab/dq_sph spherical J gradient through g and the [p|q] classes it reads, compile (#795) -> gjab_g.json"
  "gk-g-compile|compile|ssgk spherical K gradient through (gg|gg), every class, compile (#797) -> gk_g.json"
  "hkx-g-compile|compile|sshkx spherical K Hessian through (gg|gg), every class, compile (#802) -> hkx_g.json"
  "gather-compile|compile|gsxeri Gamma-gather through (gg|gg), every class, compile (#798) -> gather.json"
  "j-g-compile|compile|J gradient at g: split [p|q], several-density [p|q], ket derivative (a)/(b), every gjb_ (#796) -> j_g.json"
  "gk-compile|compile|gk exchange gradient through (ff|ff), rolled and unrolled-to-the-floor compile, 10 s a unit (#618) -> gk.json"
  "kx-compile|compile|kx1/kxc exchange derivative matrix through (ff|ff), compile, 30 s a unit (#689) -> kx.json"
  "hkx-compile|compile|hkx exchange Hessian through (ff|ff), default form and s/p other form, compile, 120 s a unit (#691) -> hkx.json"
  "hjab-compile|compile|hjab/hdq Coulomb Hessian through (ff), both forms, and the [p|q] classes they read to L = 14, compile, 120 s a unit (#690) -> hjab.json"
  "scatter-tail|device|F scatter write-back tail, printed only"
  "scatter-cuts|device|full_eri scatter passes' two cost cuts (#773), printed only"
  "probes|device|profiler counter witnesses and the published-peak bound"
  "registry-cost|check|registry cases' compile and gpu cost per backend, measured or modelled (#652) -> registry_cost.json"
  "recheck|compile|recompile and compare against the stored rows (no card)"
  "check|check|tracked stores and reports recomputed (no compiler, no card)"
  "remeasure|driver|python -m felizjueves.performance.measured --remeasure <args>"
)

[ $# -gt 0 ] || { usage >&2; exit 64; }
sweep=$1; shift
case $sweep in
  -h|--help) usage; exit 0 ;;
  list)
    for s in "${SWEEPS[@]}"; do
      IFS='|' read -r name kind what <<<"$s"
      printf '  %-13s %-8s %s\n' "$name" "$kind" "$what"
    done
    exit 0 ;;
  remeasure)
    py=$(find_tool python) || cannot "no python in $VENV_PATHS or on PATH -- run 'uv sync'"
    exec env PYTHONPATH=src "$py" -m felizjueves.performance.measured --remeasure "$@" ;;
esac

kind=
for s in "${SWEEPS[@]}"; do
  IFS='|' read -r name k _ <<<"$s"
  [ "$name" = "$sweep" ] && kind=$k
done
[ -n "$kind" ] || { echo "measure: unknown sweep '$sweep' (try: list)" >&2; exit 64; }

backend=$KERNEL_BACKEND
device=
full=
pytest_extra=()
while [ $# -gt 0 ]; do
  case $1 in
    --backend) backend=${2:?--backend needs cuda or hip}; shift 2 ;;
    --cuda)    backend=cuda; shift ;;
    --hip)     backend=hip;  shift ;;
    --device)  device=${2:?--device needs a card index or auto}; shift 2 ;;
    --full)    full=1; shift ;;
    --)        shift; pytest_extra=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) echo "measure: unknown argument '$1'" >&2; usage >&2; exit 64 ;;
  esac
done
case $backend in
  cuda) compiler=$NVCC ;;
  hip)  compiler=$HIPCC ;;
  *) echo "measure: --backend must be cuda or hip, not '$backend'" >&2; exit 64 ;;
esac
if [ -n "$device" ]; then
  select_card "$backend" "$device" || exit $?
fi

M=$MEASURE_DIR
files=() select=() envs=()
case $sweep in
  wallclock)    files=("$M/measure_kernel_device.py"); select=(-k wallclock_over_the_subgrid)
                envs=("FJ_WALLCLOCK_STORE=${FJ_WALLCLOCK_STORE:-$MEASURE_KERNELS_STORE}") ;;
  wallclock-k)  files=("$M/measure_kernel_device.py"); select=(-k k_wallclock)
                envs=("FJ_WALLCLOCK_STORE=${FJ_WALLCLOCK_STORE:-$MEASURE_KERNELS_STORE}"
                      "FJ_WALLCLOCK_K=1") ;;
  wallclock-f)  files=("$M/measure_fock_ondevice.py"); select=(-k f_wallclock)
                envs=("FJ_WALLCLOCK_STORE=${FJ_WALLCLOCK_STORE:-$MEASURE_KERNELS_STORE}"
                      "FJ_WALLCLOCK_F=1") ;;
  levers)       files=("$M/measure_lever_clock_device.py"); select=(-k lever_clock)
                envs=("FJ_WALLCLOCK_STORE=${FJ_WALLCLOCK_STORE:-$MEASURE_KERNELS_STORE}"
                      "FJ_WALLCLOCK_LEVERS=1") ;;
  builds)       files=("$M/measure_j_launched_ondevice.py"); select=(-k build_wallclock)
                envs=("FJ_LAUNCH_WALLCLOCK_STORE=${FJ_LAUNCH_WALLCLOCK_STORE:-$MEASURE_BUILDS_STORE}") ;;
  sort-key)     files=("$M/measure_j_launched_ondevice.py"); select=(-k sort_key_ab)
                envs=("FJ_LAUNCH_WALLCLOCK_STORE=${FJ_LAUNCH_WALLCLOCK_STORE:-$MEASURE_BUILDS_STORE}") ;;
  roofline)     files=("$M/measure_kernel_device.py"); select=(-k roofline_over_the_subgrid)
                envs=("FJ_ROOFLINE_STORE=${FJ_ROOFLINE_STORE:-$MEASURE_ROOFLINE_STORE}") ;;
  ceilings)     files=("$M/measure_ceilings_device.py"); select=(-k record_ceilings)
                envs=("FJ_CEILINGS_STORE=${FJ_CEILINGS_STORE:-$MEASURE_CEILINGS_STORE}") ;;
  kblock)       files=("$M/measure_kblock_device.py"); select=(-k kblock_clock)
                envs=("FJ_KBLOCK_STORE=${FJ_KBLOCK_STORE:-$MEASURE_KBLOCK_STORE}") ;;
  scheme-ab)    files=("$M/measure_scheme_ab.py"); select=(-k scheme_ab_clock)
                envs=("FJ_SCHEME_AB_STORE=${FJ_SCHEME_AB_STORE:-$MEASURE_SCHEME_AB_STORE}") ;;
  kblock-split) files=("$M/measure_kblock_split.py"); select=(-k kblock_split_compile)
                envs=("FJ_KBLOCK_SPLIT_STORE=${FJ_KBLOCK_SPLIT_STORE:-$MEASURE_KBLOCK_SPLIT_STORE}") ;;
  kblock-rolled-compile) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_rolled_compile)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  kblock-rolled) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_rolled_clock)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  kblock-rolled-profile) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_rolled_profile)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  kblock-transpose) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_transpose_clock)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  kblock-transpose-profile) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_transpose_profile)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  kblock-column-compile) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_column_compile)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  kblock-column) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_column_clock)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  kblock-column-profile) files=("$M/measure_kblock_rolled.py"); select=(-k kblock_column_profile)
                envs=("FJ_KBLOCK_ROLLED_STORE=${FJ_KBLOCK_ROLLED_STORE:-$MEASURE_KBLOCK_ROLLED_STORE}") ;;
  df-lowstack-compile) files=("$M/measure_df_lowstack.py"); select=(-k df_lowstack_compile)
                envs=("FJ_DF_LOWSTACK_STORE=${FJ_DF_LOWSTACK_STORE:-$MEASURE_DF_LOWSTACK_STORE}") ;;
  df-lowstack)  files=("$M/measure_df_lowstack.py"); select=(-k df_lowstack_clock)
                envs=("FJ_DF_LOWSTACK_STORE=${FJ_DF_LOWSTACK_STORE:-$MEASURE_DF_LOWSTACK_STORE}") ;;
  spherical-bra) files=("$M/measure_spherical_bra.py"); select=(-k spherical_bra_clock)
                envs=("FJ_SPHERICAL_BRA_STORE=${FJ_SPHERICAL_BRA_STORE:-$MEASURE_SPHERICAL_BRA_STORE}") ;;
  df-grad-lowstack-compile) files=("$M/measure_df_grad_lowstack.py"); select=(-k df_grad_lowstack_compile)
                envs=("FJ_DF_GRAD_LOWSTACK_STORE=${FJ_DF_GRAD_LOWSTACK_STORE:-$MEASURE_DF_GRAD_LOWSTACK_STORE}") ;;
  d2-df-lowstack-compile) files=("$M/measure_d2_df_lowstack.py"); select=(-k d2_df_lowstack_compile)
                envs=("FJ_D2_DF_LOWSTACK_STORE=${FJ_D2_DF_LOWSTACK_STORE:-$MEASURE_D2_DF_LOWSTACK_STORE}") ;;
  g1e-compile)  files=("$M/measure_g1e.py"); select=(-k g1e_compile)
                envs=("FJ_G1E_STORE=${FJ_G1E_STORE:-$MEASURE_G1E_STORE}") ;;
  gjab-compile) files=("$M/measure_gjab.py"); select=(-k gjab_compile)
                envs=("FJ_GJAB_STORE=${FJ_GJAB_STORE:-$MEASURE_GJAB_STORE}") ;;
  gjab-g-compile) files=("$M/measure_gjab_g.py"); select=(-k gjab_g_compile)
                envs=("FJ_GJAB_G_STORE=${FJ_GJAB_G_STORE:-$MEASURE_GJAB_G_STORE}") ;;
  gk-g-compile) files=("$M/measure_gk_g.py"); select=(-k gk_g_compile)
                envs=("FJ_GK_G_STORE=${FJ_GK_G_STORE:-$MEASURE_GK_G_STORE}") ;;
  hkx-g-compile) files=("$M/measure_hkx_g.py"); select=(-k hkx_g_compile)
                envs=("FJ_HKX_G_STORE=${FJ_HKX_G_STORE:-$MEASURE_HKX_G_STORE}") ;;
  gather-compile) files=("$M/measure_gather.py"); select=(-k gather_compile)
                envs=("FJ_GATHER_STORE=${FJ_GATHER_STORE:-$MEASURE_GATHER_STORE}") ;;
  j-g-compile)  files=("$M/measure_j_g.py"); select=(-k j_g_compile)
                envs=("FJ_J_G_STORE=${FJ_J_G_STORE:-$MEASURE_J_G_STORE}") ;;
  gk-compile)   files=("$M/measure_gk.py"); select=(-k gk_compile)
                envs=("FJ_GK_STORE=${FJ_GK_STORE:-$MEASURE_GK_STORE}") ;;
  kx-compile)   files=("$M/measure_kx.py"); select=(-k kx_compile)
                envs=("FJ_KX_STORE=${FJ_KX_STORE:-$MEASURE_KX_STORE}") ;;
  hkx-compile)  files=("$M/measure_hkx.py"); select=(-k hkx_compile)
                envs=("FJ_HKX_STORE=${FJ_HKX_STORE:-$MEASURE_HKX_STORE}") ;;
  hjab-compile) files=("$M/measure_hjab.py"); select=(-k hjab_compile)
                envs=("FJ_HJAB_STORE=${FJ_HJAB_STORE:-$MEASURE_HJAB_STORE}") ;;
  registry-cost) files=("$M/measure_registry_cost.py"); select=(-k registry_cost_refresh)
                envs=("FJ_REGISTRY_COST_STORE=${FJ_REGISTRY_COST_STORE:-$MEASURE_REGISTRY_COST_STORE}"
                      "FJ_KERNEL_TIER_REPORTS=${FJ_KERNEL_TIER_REPORTS:-$KERNEL_TIER_REPORTS}") ;;
  scatter-tail) files=("$M/measure_f_scatter_tail.py") ;;
  scatter-cuts) files=("$M/measure_scatter_cuts.py") ;;
  probes)       files=("$M/measure_toolchain.py" "$M/measure_ceilings_device.py")
                select=(-k "not record_ceilings") ;;
  recheck|check) files=("$M") ;;
esac

PYTEST=$(find_pytest) || cannot "no pytest in $VENV_PATHS or on PATH -- run 'uv sync'"
config_args "$MEASURE_PYTEST_ARGS"; base=("${CONFIG_ARGS[@]}")

# A compiler, unless this is `check`. Looked for where conftest looks (PATH,
# then the SDKs' own bin directories), so the two never disagree.
if [ "$kind" != check ]; then
  found=$(find_tool "$compiler" || true)
  for d in /usr/local/cuda/bin /opt/rocm/bin; do
    [ -n "$found" ] || { [ -x "$d/$compiler" ] && found=$d/$compiler; }
  done
  [ -n "$found" ] || cannot "$compiler not found -- the device compilers live in the images
               (devtools/devcontainer.sh shell, or --hip shell)"
  echo "measure: $sweep on $backend, compiler $found"
fi

# A card, for the sweeps that launch: probed as kernel-tier.sh probes it.
if [ "$kind" = timed ] || [ "$kind" = device ]; then
  present=0
  case $backend in
    # Both through lib.sh since #712, so a card that is enumerated but cannot
    # be opened stops a sweep here rather than producing a store full of skips.
    cuda) nvidia_gpu_present && present=1 ;;
    hip)  amd_gpu_present && present=1 ;;
  esac
  collect_only=0
  for a in "${pytest_extra[@]}"; do
    case $a in --collect-only|--co) collect_only=1 ;; esac
  done
  if [ "$present" = 0 ] && [ "$collect_only" = 0 ]; then
    cannot "no $backend card $(gpu_card_index "$backend") enumerated (devtools/doctor.sh says why) -- a $sweep
               run here would skip every case and measure nothing"
  fi
  echo "measure: device: card $(gpu_card_index "$backend"), lock $(gpu_lock_path "$backend")"
fi

case $kind in
  timed|device)
    config_args "$MEASURE_TIMED_ARGS"; run=("${CONFIG_ARGS[@]}")
    marks=(-m "gpu and $backend") ;;
  compile)
    xdist_args; run=("${XDIST[@]}")
    marks=(-m "$backend and not gpu$([ -n "$full" ] || echo ' and not slow')") ;;
  check)
    xdist_args; run=("${XDIST[@]}")
    marks=(-m "not cuda and not hip and not gpu$([ -n "$full" ] || echo ' and not slow')") ;;
esac

for e in "${envs[@]}"; do echo "measure: $e"; done
set +e
env "${envs[@]}" "$PYTEST" "${base[@]}" "${run[@]}" "${marks[@]}" \
  "${files[@]}" "${select[@]}" "${pytest_extra[@]}"
rc=$?
set -e
if [ "$rc" = 5 ]; then
  echo "measure: $sweep collected nothing -- exit 2 (could not run)" >&2
  exit 2
fi
exit "$rc"
