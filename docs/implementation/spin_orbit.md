# The two-electron spin-orbit integrals (milestone 22)

**Status: host reference, libcint witness and the three targets declared
(#817). `Target.SOJ`, `SOK` and `SOERI3` exist; each (target, engine) is
refused until its kernel issue (#818..#826) lands. Landed: `soeri3_` on MMD
(#818), generated, interpreted against the host and libcint's witness,
nvcc- and hipcc-compiled through (dd|d), on no card, not measured
("`soeri3_`" below), and `soj_` on MMD (#819), the same through (dd)
("The Coulomb kernel `soj_`" below), `sok_` on MMD (#820), the same
through (dd|dd) ("The exchange kernel `sok_`" below), `soeri3_`'s HGP twin `hsoeri3_`
(#821), the same as `soeri3_` ("`hsoeri3_`" below), its Rys twin
`rsoeri3_` (#824), the same ("`rsoeri3_`" below), and `soj_`'s HGP twin
`hsoj_` (#822), the same through (dd|dd) ("`hsoj_`" below), and `sok_`'s
Rys twin `rsok_` (#826), the same through (dd|dd) ("`rsok_`" below),
and `rsoj_` on Rys (#825), the same ("The Rys Coulomb kernel
`rsoj_`" below), and `sok_`'s HGP twin `hsok_` (#823), the same through
(dd|dd) ("`hsok_`" below). Every (target, engine) pair is now built;
none is run on a card, measured or scored. No FreeBreakfast step consumes
these yet: the emitters are built ahead of one.**

## The integral

The Breit-Pauli two-electron spin-orbit integral is a Coulomb integral with
one gradient (electron 1's coordinate) on each function of electron 1:

    W_k(ab|cd) = ((nabla a x nabla b)_k | cd) = eps_kmn (d_m a d_n b | cd)

real, antisymmetric in `a, b`, symmetric in `c, d`, no symmetry between the
pairs: libcint's `int2e_p1vxp1`, in libcint's sign (no `i`, no
`alpha^2/2`). Every array carries the Cartesian axis `k` outermost: `[3,
...]`, x, y, z. Because the two gradients act on electron coordinates, not
on nuclei, a spin-orbit `Spec` is derivative order 0, operator `COULOMB`.

## The three targets

| Target | Class (`am`) | Quantity | Kernels (MMD / HGP / Rys) |
|---|---|---|---|
| `SOERI3` | triple `(la, lb, lP)` | `W_k(mn\|P) = ((nabla m x nabla n)_k\|P)`, libcint's `int3c2e_pvxp1` | `soeri3_` #818 / `hsoeri3_` #821 / `rsoeri3_` #824 |
| `SOJ` | pair `(la, lb)` (the output pair) | `J_k(mn) = SUM_ls D_ls W_k(mn\|ls)` | `soj_` #819 / `hsoj_` #822 / `rsoj_` #825 |
| `SOK` | quartet, K's Hermite pairing `(la, lc, lb, ld)` | `K_k(mn) = SUM_ls D_ls W_k(ml\|sn)` | `sok_` #820 / `hsok_` #823 / `rsok_` #826 |

`spec.SPIN_ORBIT_ISSUES` maps each `(target, engine)` to its issue and
kernel prefix; the refusal reads `engine <e> on target <t>: the ... is
declared, not built: its kernel <prefix> is #<n> (gradient.host_so is the
host reference it is held to)`. A kernel issue lifts its one refusal by
deleting its entry. The levers' default refusal covers the three slots.

Conventions every kernel follows:

- `D` symmetric. The exchange kernel writes `K_k` itself; the caller forms
  `K_k - K_k^T`. `K'_k(mn) = SUM_ls D_ls W_k(sn|ml) = -K_k(nm)`.
- The cross product removes the term with both gradients on one function,
  so `(nabla m x nabla n)_k = -eps_kmn d_r,n d_A,m (mn)`, `A` the centre of
  `m` and `d_r` the derivative of the whole pair distribution: one centre
  derivative and one raise.

## The host reference: `gradient/host_so.py`

    so_quartet(sa, sb, sc, sd, *, pq)   -> W[3, na, nb, nc, nd]
    so_eri(basis, *, pq)                -> W[3, n, n, n, n]
    so_j(basis, D, *, pq, W=None)       -> J[3, n, n]
    so_k(basis, D, *, pq, W=None)       -> K[3, n, n]
    so_k_prime(basis, D, *, pq, W=None) -> K'[3, n, n]
    so_eri3_block(sa, sb, sP, *, pq)    -> W[3, na, nb, nP]
    so_eri3(basis, aux, *, pq, aux_range=None) -> W[3, n, n, P1 - P0]

By a route independent of the kernels': each gradient acts on its own
function by the Cartesian rule, `d_m phi_i = i_m phi_{i-1_m} - 2 alpha
phi_{i+1_m}`, as shifted-`l` classes of the host ERI (`eri.eri.eri_block`)
and three-center integral (`eri.density_fit.eri3.eri3_block`): four
Cartesian classes `(l_a +- 1, l_b +- 1 | ...)` per quartet. `so_eri` and
`so_eri3` evaluate every ordered shell quartet / pair and mirror nothing, so
the pair symmetries are checks. `[p|q]` is injected (`reference.pq.pq`).
numpy, float64. Pure-Python cost: the whole tensor of the witness (13 AOs,
through d) is ~16 s on a 4-core cloud container.

## The witness

`python -m oracle.generate --spin-orbit` (`so_build`) writes
`test/oracle/spin_orbit/h2o_sto3g_d_grad_so.json` and `..._so3c.json`,
loaded by `oracle.manifest.so_witness()`, its inputs held exactly to the
parent gradient fixture `h2o_sto3g_d_grad` (H2O/STO-3G plus one d on O,
its recorded RHF density):

- `_so`: libcint's `int2e_p1vxp1_cart` as one ordered shell quartet per
  class `la <= lb`, `lc <= ld` through (dd|dd) (36 quartets), and its `J_k`,
  `K_k` with the density (every quartet of the tensor reaches them);
- `_so3c`: `int3c2e_pvxp1_cart` over an inline aux basis (s, p, d, f on O;
  s, p on each H; 28 Cartesian aux AOs) recorded in our convention.

Before writing, `so_build` asserts libcint's own symmetries and that `W_k`
is the cross product of `int2e_ipvip1` / `int3c2e_ipvip1` (`(nabla a nabla
b|.)`) to 1e-12: the sign above is libcint's.

## What was checked (test/test_so_host.py, test/test_spec_spin_orbit.py)

- Every recorded quartet, `J_k`, `K_k` and `W_k(mn|P)` (whole and an aux
  sub-range) against the witness at `oracle.tolerance.F64_REL` (1e-12) of
  the comparison's largest |want|: measured at most 2.4e-14 relative per
  quartet and 1.5e-14 for `W_k(mn|P)`, 2026-12-23. `slow` by `tiers.by_l`
  on the shifted class (`la + lb + 2 + ...`); the (ss|ss)..(sp|ss)-sized
  cases are fast.
- `W_k(ab|cd) = -W_k(ba|cd)`, `W_k(ab|cd) = W_k(ab|dc)`, `W_k(ab|P) =
  -W_k(ba|P)` on independent evaluations, `K' = -K^T` and `J_k = -J_k^T`
  for a symmetric density, to 1e-13 of the larger side, s through d.
- `oracle`: the witness is what PySCF 2.14.0 / libcint 6.1.3 computes today.
- Each `(target, engine)` pair still in `SPIN_ORBIT_ISSUES` is refused
  naming its issue.

## `soeri3_`: `W_k(mn|P)` on MMD (#818, `gradient/kernel_soeri3.py`)

`X[k, m, n, P - aux0] = W_k(mn|P)` over one aux block, in
`kernel_xeri3`'s layout, block, row window, `AtomicAdd` scatter (sub-cells
legal) and staging, less `eb_ket`. Keyed
`coulomb/d0/(la,lb|lP)/b1/soeri3/literal`; emitted by `--so-eri3-l [LMAX]`
(`la <= lb <= LMAX`, `lP <= LMAX`, 0..2, 6 units bare).

THE ROUTE, one centre derivative and one raise: `(d_i m)(d_j n) =
d_j[(d_i m) n] - (d_j d_i m) n`, the second term symmetric in `i, j` and
removed by the cross product, and `d_j Lambda_t = -Lambda_{t+1_j}`, so

    W_k(ab|q) = (-1)^lP s_ab s_aux eps_kij SUM_t (dA_i E^{ab})_t U[t + 1_j]

with `dA_i E = 2 alpha E^{a+1_i,b} - a_i E^{a-1_i,b}` (`xeri3_`'s rule on
the `a` side) and `U[t] = SUM_tau [t + tau]^(0) E^q_tau` read one index up
(`rolled_e_sum(up=j)`). The bra tables are `axis_tables_fragment(la + 1,
lb)`, `U` runs to `|t| <= la + lb + 2`, the tower is the plan's for
`(la+1, lb+1|lP, 0)`. The `(n, m)` slot takes `-W` of the `(m, n)` one
(exact antisymmetry; no second route), a diagonal shell pair the `(m, n)`
slots alone.

Checked (`test/test_kernel_soeri3.py`, `test/test_emit_soeri3.py`,
2026-12-23, a device-less cloud container): interpreted, every class `la
<= lb <= 2`, `lP <= 2` on test_kernel_geri3.py's bases against
`host_so.so_eri3_block` (both orders evaluated by the host) within 16 eps
of the class's max (measured at most 13.95 eps, at (dd|s)); every class of
the witness's system (through (dd|f)) against libcint's
`int3c2e_pvxp1_cart` at `F64_REL` (measured 1.5e-14 of max|W|); the aux
block over a strict subset of cells, the row window (bitwise the whole
tensor's rows) and sub-cells (within 16 eps). All 18 classes through
(dd|d) compiled alone by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`)
with no warning in generated text. On no card; not measured. One form: no
compact, block-shared or spherical variant.

## The Coulomb kernel `soj_` (#819): `gradient/kernel_soj.py`

    build_soj_kernel(spec | (la, lb)) -> Kernel   soj_{la}{lb}
    soj_pq_spec(la, lb, lc, ld)       -> Spec     d0 [p|q], bra raised by two

`jx_`'s shape (`hessian/kernel_jx.py`) with the curl in the bra
back-transform. With `d_r m = -d_A m`, `d_r n = -d_B n` and `d_B (mn) =
-d_r (mn) - d_A (mn)`, the cross product drops the `d_A d_A` term and

    W_k(ab|D) = s eps_kij SUM_t (dA_i E^{ab})_t J_{t + 1_j}

`dA_i E = 2 alpha E^{a+1_i,b} - a_i E^{a-1_i,b}` (`gjab`'s rule), `J_t` the
J chain's pre-contracted ket vector at Hermite order `L + 2` (so the `[p|q]`
class is `(la + 2, lb | lc, ld)`, one bra order above `jx_pq_spec`'s). Per
bra record (one thread) and block row: six rolled sums `S_ij`, `i != j`
(`e_fragment.rolled_e_sum`, `up = j`), `w_k = s (S_ij - S_ji)`, and

    J[k, m, n] += w_k,    J[k, n, m] += s (S_ji - S_ij)  (= -w_k exactly)

the mirror skipped on a diagonal shell pair, whose ordered primitive
records already write every `(a, b)` (`jx`'s and `jab`'s rule). `J` is
zeroed by the caller. One rolled form; the `B` exponent is never read, so
`eb_ket` is no parameter. `python -m felizjueves.emit --soj-l [LMAX]`
writes every ordered class, `LMAX <= SOJ_L_MAX = 2` (1 bare), never in the
default nor KERNEL_GEN_CMD.

What was checked (test/test_kernel_soj.py, test/test_emit_soj.py),
2026-12-23, at the host suite's bar (`F64_REL` of max|want|):

- one interpreted launch per ordered class through (dd), `Jp` the host's
  (`gradient.host.coulomb_jp` at `L + 2`), against `host_so.so_quartet`
  contracted over every ket quartet, on a two-centre s/p/d basis that
  reaches all nine classes: at most 3.0e-15 relative;
- the chain on the s, p pair, `Jp` from the interpreted `[p|q]` kernel of
  `soj_pq_spec`, against `host_so.so_j`, and `J_k = -J_k^T` to 1e-13;
- every class of the witness (H2O/STO-3G + d, its RHF density) against
  libcint's `J_k` (1.3e-15) and `so_j` (5.6e-15), `slow`;
- goldens for (ss)..(pp) on both vendors; all 9 classes through (dd)
  compiled by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`), no warning
  in the generated text. No card, no device test, nothing measured.
## `hsoeri3_`: `W_k(mn|P)` on HGP (#821, `gradient/kernel_hsoeri3.py`)

`soeri3_`'s output, row window, aux block, `AtomicAdd` scatter (sub-cells
legal) and thread mapping, `kernel_xeri3`'s parameters (`soeri3_`'s plus
`eb_ket`). Keyed `coulomb/d0/(la,lb|lP)/b1/soeri3.hgp/literal`; emitted
by `--hgp-so-eri3-l [LMAX]` (0..2, 6 units bare).

THE ROUTE, four shifted classes. In the built orientation `(x, y) = (max,
min)` (`kernel_hgp.eri3_class`'s), with `d_i phi_x = x_i phi_{x-1_i} - 2
xi phi_{x+1_i}`,

    T(i, j) = (d_i X d_j Y|q) = 4 xi eta (x+1_i, y+1_j|q) - y_j 2 xi (x+1_i, y-1_j|q)
            - x_i 2 eta (x-1_i, y+1_j|q) + x_i y_j (x-1_i, y-1_j|q)

and `V_k = T(i, j) - T(j, i)` (cyclic `(k, i, j)`) is `W_k` of the built
`(X, Y)` functions, stored at `[k, X, Y]` and negated at `[k, Y, X]`. One
HGP VRR per primitive quartet over the union of the four classes'
boundaries (`kernel_hgeri3._vrr`), each boundary value accumulated with
its primitive weight (`4 xi eta`, `2 xi`, `2 eta`, 1), then each class's
bra HRR on its contracted values, then the curl. Fully unrolled; no sign
(HGP produces the integrals themselves).

Checked (`test/test_kernel_hsoeri3.py`, `test/test_emit_hsoeri3.py`,
2026-12-24, a device-less cloud container): interpreted, every class `la
<= lb <= 2`, `lP <= 2` on test_kernel_geri3.py's bases against
`host_so.so_eri3_block` at `F64_REL` of the class's max -- #817's suite's
bar; measured at most 36.99 eps (at (sd|d)), so the MMD twin's 16 eps is
NOT met: the shifted classes are each larger than the curl they cancel to
and round in another order than the host's; against `soeri3_` within 32
eps (`kernel_hgeri3`'s cross-engine `2 TOL`; measured at most 28.81 eps,
(dd|d)); every class of the witness's system (through (dd|f)) against
libcint's `int3c2e_pvxp1_cart` at `F64_REL` (measured 1.5e-14 of
max|W|); the aux block over a strict subset of cells (16 eps), the row
window (bitwise) and sub-cells (16 eps). All 18 classes through (dd|d)
compiled alone by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`) with no
warning in generated text. On no card; not measured. One form.
## `rsoeri3_`: `W_k(mn|P)` on Rys (#824, `gradient/kernel_rsoeri3.py`)

The Rys twin of `soeri3_`: the same `X`, the SAME PARAMETERS IN THE SAME
ORDER, staging, row window, diagonal rule and `AtomicAdd`s, so a caller
swaps the builder and nothing else. Keyed
`coulomb/d0/(la,lb|lP)/b1/soeri3.rys/literal` (`Target.SOERI3` joins
`spec._RYS_TARGETS`); emitted by `--rys-so-eri3-l [LMAX]` (0..2, 6 units
bare).

THE ROUTE: the gradients act on the Rys 2D integrals, per node, before the
quadrature sum. Per axis `d`, `rys.recurrence`'s VRR `I_d(i, 0, k)` (from
`A`, single-centre ket, `QC = 0`) and the 2D transfer `I(i, j + 1, k) =
I(i + 1, j, k) + AB_d I(i, j, k)`; then `Da_d = i I(i - 1) - 2 alpha I(i +
1)` (`d_d m`) and `Db_d = j I(j - 1) - 2 beta I(j + 1)` (`d_d n`), on two
different axes, so

    W_k += I_o (Da_i Db_j - Da_j Db_i),   (k, i, j) cyclic, o the third axis,

the weight `S w_n` in `I_z`'s seed, `S = s_ab K_AB s_aux (2/sqrt(pi))
theta`, `K_AB = exp(p X_PA . X_PB)`, `beta = zeta_ab - ea_bra`. The rule is
raised for the two extra units: `N = (la + lb + lP + 2) // 2 + 1`, so
`la + lb + lP <= 7` (`RSOERI3_L_MAX`) under `rys.roots.N_MAX = 5`. Fully
unrolled: one accumulator per `(k, a, b, q)`, summed over the cell's
records and nodes, one `AtomicAdd` per slot at the cell's end. The builder
reaches neither `plan/` nor the MMD engine (`test_layering.py`, rule
`rsoeri3_builder`).

Checked (`test/test_kernel_rsoeri3.py`, `test/test_emit_rsoeri3.py`,
2026-12-24, a device-less cloud container): interpreted, every class `la
<= lb <= 2`, `lP <= 2`, against `host_so.so_eri3_block` within 16 eps of
the class's max at `L = la + lb + lP + 2 <= 4` and 64 eps above
(test_kernel_rgeri3.py's two Rys bars; measured at most 14.58 eps at L <=
4, (pp|s), and 17.23 eps above, (dd|s)), and against the MMD twin
`soeri3_` within 32 eps (the Rys suites' cross-engine bar; measured at most
13.18 eps, (dd|p)); every class of the witness's system (through (dd|f), N
= 5) against libcint's `int3c2e_pvxp1_cart` at `F64_REL` (measured 1.49e-14
of max|W|); the aux block, the row window (bitwise) and sub-cells as
`soeri3_`'s. All 18 classes through (dd|d) compiled alone by nvcc 13.0
(`sm_86`) and hipcc 7.2.4 (`gfx1200`) with no warning in generated text.
On no card; not measured. One form.

## The exchange kernel `sok_` (#820)

`gradient/kernel_sok.py`, one unit `sok_{la}{lc}_{lb}{ld}` per K class
(`Target.SOK`, MMD, d0, `COULOMB`; `--sok-l [LMAX]`, 0..2, 1 bare, never in
the default nor in `KERNEL_GEN_CMD`):

    K_k(ab) = SUM_cd D_cd W_k(ac|db)       bra record (a, c), ket (b, d)

scattered by `atomicAdd` into a caller-zeroed `X[3, n_ao, n_ao]`; the
caller forms `K_k - K_k^T`. It is `hessian.kernel_kx`'s rolled form (one
warp per bra record, kets over `threadIdx.y`, per-axis compact tables,
`I_bd[p]` per `(b, d)` row, `Y[3 n_a]` per `b` row) with the curl in place
of one derivative: the electron gradient of a primitive is the negated
centre derivative, so the product of two is the product of the centre
derivatives, and on the tables, for `m != n`,

    S_mn = 2 alpha [2 gamma T(a+m, c+n) - c_n T(a+m, c-n)]
           - a_m   [2 gamma T(a-m, c+n) - c_n T(a-m, c-n)]
    W_k  = S_mn - S_nm,  (k, m, n) cyclic,  T(a', c') = SUM_p E^{a'c'}_p I[p]

Each axis's table is plain, moved on `a`, or moved on `c`, never both, so
the tables are one index up on both sides `(la + 1, lc + 1)` and `I[p]`
runs to `|p| <= la + lc + 2`: the plan is the d0 K class
`(la + 1, lc + 1 | lb, ld)` (`sok_pq_spec`). The issue's pair-distribution
form (`-eps_kmn d_r,n d_A,m (mn)`) is the same quantity; the per-function
form was chosen because it reuses `kernel_kx`'s table sums unchanged.

Checked (test/test_kernel_sok.py, interpreted): every K class through
(dd|dd) against `host_so.so_quartet` -- the s, p classes on a two-atom s, p
basis, the classes with a d on a two-atom s, p, d basis -- at
`oracle.tolerance.F64_REL` (1e-12) of a round-off scale (the host's route
with every term in `|.|`; a class whose `K_k` cancels to round-off, two s
shells on one line, is held to its terms), measured at most 1.2 eps of
that scale (6.6e-15 relative) on the fast classes, 2026-12-23; libcint's
36 recorded witness quartets contracted with the witness density, the
same bar; the whole `K_k` of the s, p basis against `host_so.so_k`; the
lane count a reassociation. Classes above `L + 2 = 4` are `slow`. Compiled
(test/test_emit_sok.py) by nvcc 13.0 (`sm_86`) and hipcc 7.2.4
(`gfx1200`) at six golden classes and (dd|dd). On no card; not measured.
The interpreted output (`sok_launch` / `sok_matrix` there) is the
comparison point for `hsok_` (#823) and `rsok_` (#826).

## `hsoj_`: `J_k` on HGP (#822, `gradient/kernel_hsoj.py`)

    build_hsoj_kernel((la, lb, lc, ld) | spec, ket=(lc, ld)) -> Kernel
    hsoj_spec(la, lb) -> Spec     coulomb/d0/(la,lb)/b1/soj.hgp/literal

`soj_`'s matrix on `kernel_hj`'s nest (one block per bra shell pair, one
thread per contracted quartet, `|ab)` and its exponents staged in shared
memory). The key is `SOJ`'s output pair; the HGP recurrence is unrolled per
quartet, so a key has one unit per ket class, `hsoj_{la}{lb}{lc}{ld}`, the
ket a builder argument (as `ERI_DENSE`'s layout is). `W_k` has no bra-ket
symmetry and the gradients break the bra's within-pair one, so every
ORDERED class is its own unit and every ordered quartet is visited once at
weight 1 (`hj_`'s orbit weights do not carry over; `kernel_ghj`'s one
class mode).

THE ROUTE, two centre derivatives (the two electron-coordinate signs
cancel): `W_k(ab|cd) = eps_kij d_A,i d_B,j (ab|cd)`, each by the Cartesian
rule, so

    d_A,i d_B,j (ab|cd) = 4 alpha beta (a+1_i, b+1_j|cd) - 2 alpha b_j (a+1_i, b-1_j|cd)
                        - 2 beta a_i (a-1_i, b+1_j|cd)   + a_i b_j (a-1_i, b-1_j|cd)

The exponent weights ride on the contraction (eq 28 is linear with
geometry-only coefficients, `kernel_ghj`'s argument): one VRR at Boys order
`L + 2` into four contractions `CAB` (`4 alpha beta`), `CA`, `CB`, `C`, and
an HRR per shifted class after the nest, each cut (`hrr.sub_dag`) to the
targets the curl reads (`i != j`, so never `(a+1_i, b+1_i)`), the VRR the
closure of what those read. Each HRR's targets are contracted with the
ket's density block first, `R(a', b') = SUM_cd D_cd H(a', b'|cd)`, then per
bra element the six `X_ij`, `w_k = X_ij - X_ji`, and `J[k, oa + a, ob + b]
+= w_k` by `AtomicAdd` (no mirror: the `(n, m)` element is the ordered
quartet with bra `(b, a)`). `J` zeroed by the caller; no screen (the ERI
bound does not bound a doubly differentiated integral); no lever (slot
`soj.hgp`, refused by default). `python -m felizjueves.emit --hsoj-l
[LMAX]`, `LMAX <= HSOJ_L_MAX = 2` (1 bare: 16 units), never in the default
nor KERNEL_GEN_CMD.

What was checked (test/test_kernel_hsoj.py, test/test_emit_hsoj.py),
2026-12-24, a device-less cloud container:

- every ordered class through (dd|dd), 81, interpreted on a three-centre
  s/p/d basis (on two centres every distribution sits on one axis and an
  s-only class's `W_k` vanishes) against `host_so.so_quartet` over the
  class's ordered quartets, at `F64_REL` of max|want|: at most 1.33e-14,
  at (pp|pd); classes with `L + 2 > FAST_L_MAX` are `slow`;
- whole `J_k`: the s, p pair against `so_j` (1.0e-15) and `J_k = -J_k^T`;
  against the MMD twin `soj_` (interpreted, `Jp` the host's) at the
  cross-engine bound 1e-12 of max (1.3e-15 on the pair, 2.9e-15 on the
  three-centre basis); the witness against libcint's `J_k` (5.3e-15), all
  `slow`;
- goldens for (ss|ss) and the four one-p classes on both vendors;
  every ordered class through (dd|dd) but (dd|dd) itself (80 units per
  vendor) compiled alone by nvcc 13.0 (`sm_86`) and hipcc 7.2.4
  (`gfx1200`), no warning in the generated text. (dd|dd) is out of the
  test's set (`UNCOMPILED`): its 5.7 MB unit took nvcc 1,021 s alone and
  was killed for memory beside other compiles; it compiled clean once by
  hand (nvcc) and through the test (hipcc, 400 s). No card, no device
  test, nothing measured.

## `rsok_`: `K_k` on Rys (#826, `gradient/kernel_rsok.py`)

`sok_`'s matrix `K_k(ab) = SUM_cd D_cd W_k(ac|db)` with the SAME
PARAMETERS IN THE SAME ORDER, the same records (`host_kx.kx_records`), the
same launch (one warp per bra record, kets over `threadIdx.y`) and the same
caller-zeroed `X[3, n_ao, n_ao]`: a caller swaps the builder and nothing
else (as `rsoeri3_` is `soeri3_`'s). Keyed
`coulomb/d0/(la,lc|lb,ld)/b1/sok.rys/literal` (`Target.SOK` joins
`spec._RYS_TARGETS`; levers slot `sok.rys`, refused by default); emitted
by `--rsok-l [LMAX]` (0..2, 16 units bare), `rsok_{la}{lc}_{lb}{ld}`.

THE ROUTE: the split Rys `K`'s rule (`rys.recurrence.quartet_rule`, the
nest `kernel_rk` runs) and, per node, the per-axis 2D integrals `I(a, c,
b, d)`: the VRR from `A` and `B` (`C00 = PA + x WP`, `D00 = QB + x WQ`),
the transfers `I(i, j+1, ..) = I(i+1, j, ..) + AC I(i, j, ..)` and `I(..,
k, l+1) = I(.., k+1, l) + BD I(.., k, l)`; then `Da_d = a I(a-1) - 2 alpha
I(a+1)` and `Dc_d = c I(c-1) - 2 gamma I(c+1)` on two different axes, and

    y_k(a, b) += SUM_cd D_cd I_o (Da_i Dc_j - Da_j Dc_i),  (k, i, j) cyclic,

the density contracted inside the root loop (`3 na nb` accumulators per
ket record), `X[k, oa + a, ob + b] += y_k(a, b)` by `AtomicAdd` after it.
`S = U_P U_Q (2/sqrt(pi)) theta`, `U_P = s_ac exp(zeta X_PA . X_PC)`,
`U_Q = s_bd exp(eta X_QB . X_QD)`. The rule is `N = n_roots(L + 1)`, not
`L + 2`: the top-degree part of `Da_i Dc_j` is `4 alpha gamma (r - A)_i (r
- C)_j`, and `(r - A) x (r - C)` is linear in `r`, so the curl's
integrand per node has degree `L + 1` (`kernel_rsoj`'s argument, #825);
(dd|dd) needs N = 5 = `rys.roots.N_MAX` (`RSOK_L_MAX = 8`). Fully unrolled,
one form; the builder reaches neither `plan/` nor the MMD engine
(`test_layering.py`, rule `rsok_builder`). The issue's pair-distribution
form is the same quantity; the per-function form is what the 2D integrals
take directly.

Checked (`test/test_kernel_rsok.py`, `test/test_emit_rsok.py`, 2026-12-24,
a device-less cloud container): interpreted, every K class through (dd|dd)
on `test_kernel_sok.py`'s two bases against `host_so.so_quartet` within 16
eps of `sok_`'s `|.|`-term round-off scale at `L + 2 <= 4` and 64 eps
above (the Rys suites' bars), and against `sok_` (interpreted on the same
records) within 32 eps (measured at most 1.21 eps of the scale against
each, at (pd|dp) and (dp|dp)); the `L + 1` rule against the `L + 2` one
at even `L` within 16 eps (measured at most 0.41 eps); libcint's 36 witness quartets with the witness density at `F64_REL`;
the whole `K_k` of the s, p basis against `so_k` (`slow`); the lane count
a reassociation. All 81 classes through (dd|dd) compiled alone by nvcc
13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`) with no warning in generated
text; the largest unit, (dd|dd), is ~0.46 MB. Goldens at `sok_`'s six
classes, digests of the other 75. On no card; not measured.

## The Rys Coulomb kernel `rsoj_` (#825): `gradient/kernel_rsoj.py`

    build_rsoj_kernel((la, lb, lc, ld) | spec, ket=) -> Kernel  rsoj_{la}{lb}{lc}{ld}
    rsoj_spec(la, lb)  -> Spec   coulomb/d0/(la,lb)/b1/soj.rys/literal
    n_roots_of(class)  -> n_roots(L + 1)

`soj_`'s matrix on the split Rys `J`'s nest: `kernel_hj`'s mapping (one
block per bra shell pair, one thread per contracted quartet, bra primitives
staged in shared memory, bra outer, ket inner) and records, with
`kernel_ghj`'s exponent staging `bra_exp[n_bra, k_ab, 2]`; the parameters
are the HGP twin `hsoj_`'s (#822). `Target.SOJ`'s class is the bra pair,
so the key `(la, lb)` has one unit per ket class `(lc, ld)`, the ket a
builder argument; every ordered class is its own unit (no orbits, no
mirror), and there is no screen (`kernel_ghj`'s position).

THE ROUTE: per primitive quartet the rule (`rys.recurrence.quartet_rule`)
and, per node, the 2D VRR `I(i, 0, k, 0)` moved onto `B` and `D` by the
transfers `I(i, j+1, k, l) = I(i+1, j, k, l) + AB I(i, j, k, l)` (and `CD`
on the ket); the gradients act on one axis's factor each,
`Da_d = a I(a-1) - 2 alpha I(a+1)`, `Db_d = b I(b-1) - 2 beta I(b+1)`, and
per `(k, a, b)`

    j_k(a, b) += SUM_cd D[c][d] I_o (Da_i Db_j - Da_j Db_i),   (k, i, j) cyclic

the density contracted inside the root loop (`3 na nb` accumulators per
thread), then `J[k, oa + a, ob + b] += j_k(a, b)` by `AtomicAdd`, `J`
zeroed by the caller.

THE RULE IS `n_roots(L + 1)`, NOT `L + 2`. Each `Da_i Db_j I_o` reaches
`L + 2`, but its top part is `4 alpha beta (r - A)_i (r - B)_j` times the
class's polynomial and the antisymmetry in `i, j` cancels `r_i r_j`:
`(r - A) x (r - B) = r x (A - B) + A x B`. The Rys transform is linear in
electron 1's polynomial at every node, so the combined integrand is of
degree `L + 1` in the node and `(L + 1) // 2 + 1` points are exact. With
`rys.roots.N_MAX = 5` that reaches (dd|dd) (`RSOJ_L_MAX = 8`), which an
`L + 2` rule would not (N = 6). `--rsoj-l [LMAX]` (0..2, 16 units bare)
writes every ordered class, never in the default nor KERNEL_GEN_CMD.

What was checked (test/test_kernel_rsoj.py, test/test_emit_rsoj.py),
2026-12-24, a device-less cloud container, at the host suite's bar
(`F64_REL` of max|want|) and the cross-engine bar (1e-12) against `soj_`:

- one interpreted launch group per ordered class, all 81 through (dd|dd),
  on a three-centre s/p/d basis (`SPD3`, two primitives on some shells),
  a random symmetric density, against `host_so.so_quartet` contracted over
  the same ordered quartets: at most 5.2e-15 relative ((dd|ds));
- the `L + 1` rule against the `L + 2` one (`nodes=`) at (ss|ss), (pp|ss),
  (pp|pp), (dd|pp): at most 8.8e-16;
- the s, p pair whole against `so_j` (8.7e-16) and the interpreted `soj_`
  (7.2e-16), `J_k = -J_k^T` to 1e-13; `SPD3` whole against `soj_`
  (9.7e-16); the witness against libcint's `J_k` (1.5e-15); the last two
  `slow`;
- goldens (ss|ss) and the four one-p classes on both vendors; all 81 classes
  through (dd|dd) compiled alone by nvcc 13.0 (`sm_86`) and hipcc 7.2.4
  (`gfx1200`) (162 cases, 9m12s at `-n 2`),
  no warning in the generated text. No card, no device test, nothing

## `hsok_`: `K_k` on HGP (#823, `gradient/kernel_hsok.py`)

    build_hsok_kernel((la, lc, lb, ld) | spec) -> Kernel   hsok_{la}{lc}_{lb}{ld}
    hsok_spec(la, lc, lb, ld) -> Spec   coulomb/d0/(la,lc|lb,ld)/b1/sok.hgp/literal

`sok_`'s matrix, `K_k(ab) = SUM_cd D_cd W_k(ac|db)`, on `kernel_hk`'s nest
(one block per bra shell pair, one thread per contracted quartet, the bra
record and its exponents staged in shared memory). `am` is K's Hermite
pairing, as `hk_`'s and `sok_`'s: the HGP bra pair `(a, c)` carries both
gradients (electron 1), the ket `(b, d)` none. `W_k` has no bra-ket
symmetry and the gradients break the bra's within-pair one, so `hk_`'s
orbits do not carry over: each K class is its own unit, every ordered
quartet visited once at weight 1 (`hk_`'s ordered mode, the only one).

THE ROUTE is `hsoj_`'s (#822) on the bra pair `(a, c)`: `W_k(ac|bd) =
eps_kij d_A,i d_C,j (ac|bd)`, each centre derivative by the Cartesian rule,
the four shifted classes `(a+-1_i, c+-1_j|bd)` with primitive weights `4
alpha gamma`, `2 alpha`, `2 gamma`, 1 riding on four contractions of one
VRR (Boys order `L + 2`), an HRR per shifted class after the nest, each cut
(`hrr.sub_dag`) to the targets the curl reads. THE DEPOSIT differs: the
density contracts `c`, which the curl moves, so nothing is pre-contracted;
per `(a, c, b, d)` the six `X_ij`, `w_k = X_ij - X_ji`, and `x_k(a, b) +=
D[c][d] w_k` into a thread-private buffer, then `K[k, oa + a, ob + b] +=
x_k(a, b)` by `AtomicAdd` (`3 na nb` per quartet; `kernel_hk._deposit`'s
shape). `D` read where the quartet puts it, no symmetry assumed, no mirror;
`K` zeroed by the caller, who forms `K_k - K_k^T`. No screen (`sok_`'s
reason), no lever (slot `sok.hgp`, refused by default). `python -m
felizjueves.emit --hsok-l [LMAX]`, `LMAX <= HSOK_L_MAX = 2` (1 bare: 16
units), never in the default nor KERNEL_GEN_CMD. The module is
self-contained over `kernel_hj` and `kernel_ghj` (it does not import
`kernel_hsoj`).

What was checked (test/test_kernel_hsok.py, test/test_emit_hsok.py),
2026-12-24, a device-less cloud container:

- every K class through (dd|dd), 81, interpreted on a three-centre s/p/d
  basis against `host_so.so_quartet` over the class's ordered quartets at
  `F64_REL` of max|want| (at most 188.3 eps, (dp|dp)), and against the MMD
  twin `sok_`'s interpreted launch of the same class at test_hgp_eri.py's
  cross-engine bound, 1e-12 of the larger side's max (at most 183.3 eps,
  (dp|dp)); classes with `L + 2 > FAST_L_MAX` are `slow`;
- libcint's 36 witness quartets (H2O/STO-3G + d, its RHF density), each
  launch restricted to the quartet's bra and ket pairs, at `sok_`'s witness
  bar, `F64_REL` of the `|.|`-term round-off scale (at most 26.3 eps of
  it): four quartets contract to exactly 0 in libcint, their `|.|` scale
  too, so max|want| is no scale there and the launch is held to exactly 0
  (it is);
- the whole `K_k` of the s, p pair against `so_k` (1.2e-15 of max) and
  `sok_matrix` (8.4e-16), `slow`;
- goldens for (ss|ss) and the four one-p classes on both vendors; every
  K class through (dd|dd) but (dd|dd) itself (80 units per vendor)
  compiled alone by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`), no
  warning in the generated text, slowest 236 s (nvcc, (pd|dd)). (dd|dd)
  (~6.5 MB of text, above `hsoj_`'s 5.7 MB unit that nvcc ran out of
  memory on beside other compiles) is out of the test's set
  (`UNCOMPILED`) and was not compiled. No card, no device test, nothing
  measured.
