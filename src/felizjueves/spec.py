"""The one key every later subsystem joins on.

A `Spec` names one thing the generator could be asked to produce: which
operator, at which derivative order, for which angular-momentum class, building
which target, with which levers pulled away from the paper. Plan, cost model,
emitter and scoreboards will each key their records on it, so a record made by
one is findable by the others.

SEVERAL FIELDS HAD EXACTLY ONE LEGAL VALUE, AND THAT WAS THE POINT. The
operator was the Coulomb operator and the derivative order is 0. They are
fields anyway because adding a field later means retrofitting every consumer
that was keyed without it; widening an enum does not.

THE OPERATOR IS THE FIRST SUCH FIELD TO BE WIDENED (#232), and the sentence
above is what that tests. Milestone 11 adds the one-electron operators:
`OVERLAP` (S_ab = <a|b>), `KINETIC` (T_ab = <a|-1/2 nabla^2|b>) and `NUCLEAR`
(V_ab = -SUM_C Z_C <a|1/r_C|b>), each with its own target -- `Target.S`, `T`
and `V`, each a PAIR class (la, lb) like `DQ` and `JAB`. A target has
exactly one operator (`OPERATOR_OF`) and the validator refuses any other
pairing, so `Spec(COULOMB, 0, (1, 1), Target.S)` is never keyed. No consumer
outside this module changed: a one-electron key reads
``overlap/d0/(2,1)/b1/s/literal``, the shape every key already had, and every
pre-existing key is byte-identical. `DERIVATIVE_ORDERS` stayed (0,):
gradients were out of milestone 11's scope (since widened, below).

THE TARGET DECIDES THE CLASS'S SHAPE (#150). `Target.J` is the [p|q] kernel
of a QUARTET class (l1, l2 | l3, l4). `Target.DQ` (the pre-contracted ket
vector) and `Target.JAB` (the bra back-transform and the scatter) act on one
shell PAIR, so their `am` is a PAIR class (la, lb). That is a widening of
`am` and of the enum, not a new field: `AM_LENGTH` says which target takes
which length, and the validator refuses a mismatch either way.

A PAIR TARGET IS UNBATCHED, FOR A REASON STATED PER TARGET (#232). `DQ` and
`JAB` (and `S` and `T`, which run no recurrence tower at all) are never
batched for a structural reason: batching partitions the Hermite targets of
a quartet's [p|q] tower, and those kernels have none to partition. That
reason is FALSE for `V`, whose Hermite targets are every t with
|t| <= la + lb (the J engine with the ket a unit point charge), so `V` is
unbatched by milestone 11's DECISION, not by that rule; a batched `V` is a
follow-up. Either way `n_batches = 1` is a pair target's only legal value
today, and the refusal names which reason applies (`_PAIR_BATCH_REFUSAL`).

A K CLASS IS NAMED IN HERMITE ORDER, NOT AO ORDER (#196). `Target.K` is the
exchange matrix, K_ab = SUM_cd D_cd (ac|bd), on the same [p|q] recurrence:
its bra Hermite pair is (a, c) and its ket pair (b, d). So a K class's `am`
is `(la, lc, lb, ld)` -- the two Hermite pair orders, BRA FIRST -- and never
the AO quartet order (la, lb, lc, ld). The sum L is the same either way, so
the same Tables 1-3 row is indexed; the split (lp, lq) = (la + lc, lb + ld)
is not, and the plan depends on the split. A `Spec` built in AO order plans
the wrong kernel and still returns a plausible number. So named, a K class
maps onto the identical DAG, MILD tree, sieve, batching, schedule and cost as
the J class with the same `am`; only the digestion differs. It is a
widening, not a new field: `AM_LENGTH` takes 4, the key spells the quartet
`(la,lc|lb,ld)` with target slot `k`, and K admits batching exactly as
`Target.J` does.

AN F CLASS IS NAMED IN AO ORDER, NOT HERMITE ORDER (#272). `Target.F` is the
FUSED Fock build of [Fock] §3 on the Head-Gordon-Pople recurrence: one kernel
digests each contracted quartet (ab|cd) into both J and K. The HGP VRR pairs
the bra (a, b) and the ket (c, d) AS WRITTEN, so an F class's `am` is the AO
quartet order `(la, lb, lc, ld)` and the key spells `(la,lb|lc,ld)` with
target slot `f`. That is the OPPOSITE convention to `Target.K` above: the tree
now holds two quartet targets with two orderings, and the mistake is silent in
both directions -- a K class spelled in AO order, or an F class spelled in
Hermite order, is a legal `Spec` naming a different class. The same four
shells therefore give different specs and different keys under `F` and `K`.
`Target.F` is a widening of the enum, not a `scheme` field (milestone 12, pin
4): every pre-existing key is byte-identical. Pin 4 named the trigger that
would force a second axis: the first fused MMD `F`, or the first HGP
`J`/`K`. It fired with milestone 14's HGP `J`/`K` and is RESOLVED, by an
`engine` field rather than a `scheme` field, because `Target` already
names the scheme (below). The first fused MMD `F` (#326) needs no further
field: it is `Spec(Target.F, ..., engine=Engine.MMD)`, refused until it is
built.

THE RECURRENCE IS A FIELD, `engine` (#401). That trigger has come: milestone
14 builds the first HGP `J`/`K`. [Fock] confounds the recurrence with the
digestion (§1, §4.3); `Target` already names the digestion (`J`/`K` split,
`F` fused), so the axis a `Spec` could not spell was the RECURRENCE --
`Engine.MMD` (McMurchie-Davidson, [JEngine]) or `Engine.HGP`
(Head-Gordon-Pople, [Fock] §3.1). Every target has a NATIVE engine
(`NATIVE_ENGINE`: `F` -> HGP, every other target -> MMD), and
`Spec(..., engine=None)`, the default, resolves to it, so every existing
constructor builds the spec it always did. The key spells the engine ONLY
when it is not the native one, as a suffix of the target slot
(`Spec.target_slot`): ``coulomb/d0/(1,1|1,0)/b1/j.hgp/literal``,
``.../k.hgp/...``, and (#326, not yet legal) ``.../f.mmd/...``. Still the
same six segments; `.` and not `@`, which separates the arch in
`MeasuredKey`. So every pre-existing key is byte-identical and no stored key
carries a suffix. A non-native engine is legal only where it is being built:
HGP on `J` and `K`, on the one-electron `S`, `T`, `V` and `DIPOLE`
(`one_electron/kernel_hgp.py`), and on the two DF targets `METRIC` and `ERI3`
(`eri/density_fit/kernel_hgp.py`, s and p shells tested); and RYS on `F`
(`eri/fock/kernel_frys.py`: Rys quadrature's 2D VRR feeding the HGP
HRR and `kernel_f`'s digestion, keyed ``.../f.rys/...``), on `J`
(`eri/hjk/kernel_rj.py`: the same VRR in `kernel_hj`'s split nest, keyed
``.../j.rys/...``), on `K` (`eri/hjk/kernel_rk.py`: the same VRR in
`kernel_hk`'s split nest, keyed ``.../k.rys/...``, K's Hermite pairing) and
on the one-electron `S`, `T` and `V`
(`one_electron/kernel_rys.py`, keyed ``.../s.rys/...``), on the DF
metric `METRIC` (`eri/density_fit/kernel_rmetric.py`, keyed
``.../metric.rys/...``, through (g|g)) and on the three-center `ERI3`
(`eri/density_fit/kernel_reri3.py`: the same VRR into `kernel_hgp`'s
`(mn|P)` skeleton, keyed ``.../eri3.rys/...``). Every other
non-native pairing is refused with its reason (`_ENGINE_REFUSAL`), MMD `F`
among them until #326.

`am` IS THE PAIRING THE RECURRENCE USES -- one rule, under either engine. A
J class is `(la, lb | lc, ld)`: its ERI is (ab|cd), bra (a, b), under MMD
and HGP alike. A K class is `(la, lc | lb, ld)` under BOTH engines: its ERI
is (ac|bd), so the HGP bra pair is (a, c) exactly as MMD's Hermite bra pair
is -- an HGP `K` is NOT spelled in `F`'s AO order. An F class is
`(la, lb | lc, ld)`: the fused build digests (ab|cd) itself.

A SCHWARZ CLASS IS A PAIR THAT RUNS A QUARTET. `Target.SCHWARZ` is the
matrix `sqrt((mn|mn))` over every AO pair `(m, n)`, the Schwarz factor of
`|(mn|rs)| <= sqrt((mn|mn)) sqrt((rs|rs))`. Its class is the shell pair
`(la, lb)` -- one kernel per pair class, `am` a pair, unbatched by decision
(`_PAIR_BATCH_REFUSAL`) -- but the recurrence it runs is the quartet
`(la lb|la lb)`'s, at L = 2 (la + lb). So `total_am` is la + lb and indexes no
table row, and the plan is asked for the `Target.J` quartet, never for this
key (`kernel_schwarz.schwarz_plan`).

A FULL-ERI CLASS IS A QUARTET THAT WRITES EVERY ELEMENT. `Target.ERI` is the
whole Cartesian AO tensor `(mn|ls)`, packed by AO pair (`m >= n`, `l >= s`)
into one symmetric `n_pp x n_pp` matrix, `n_pp = n_ao (n_ao + 1) / 2`, so that
`J` is one matrix-vector product with the packed density (`eri/full_eri`).
Its class is the AO-order quartet `(la, lb | lc, ld)` of two staged shell
pairs (`la <= lb`, `lc <= ld`, the bra pair class not after the ket's), key
``coulomb/d0/(0,1|1,1)/b1/eri/literal``; the recurrence it runs is the
`Target.J` quartet with the same `am`, and the plan is asked for THAT spec,
never for this key (`kernel_eri.eri_plan`). So `total_am` is L of the quartet
but indexes no [JEngine] table row. Unbatched by decision
(`_ERI_BATCH_REFUSAL`). It is a small-system path by construction: memory is
`n_pp^2 / 2` doubles for its lower triangle, written a row range per launch
(`eri/full_eri/packed.py`, THE ROW RANGE), about 0.5 GB at `n_ao = 150`.

A DENSE-ERI CLASS IS AN ORDERED QUARTET WITH NO SYMMETRY. `Target.ERI_DENSE`
is the same Cartesian AO tensor `(mn|ls)` written unpacked into one of two
dense `n_ao^2 x n_ao^2` layouts, a row range of it per launch -- the J layout
`M_J[(m,n), (l,s)] = (mn|ls)` or the K layout `M_K[(m,n), (l,s)] = (ml|ns)`,
so `J = M_J vec(D)` and `K = M_K vec(D)` for any `D`, symmetric or not
(`eri/full_eri/kernel_dense.py`). Its class is the AO-order quartet
`(la, lb | lc, ld)` of the block it computes, EVERY ordering (no staging:
`la > lb` and the ket's class before the bra's are classes of their own), key
``coulomb/d0/(1,0|1,1)/b1/eri_dense/literal``; the layout is the builder's
argument, not the key's, since both layouts run the same block. Like
`Target.ERI` it runs the `Target.J` quartet's plan with the same `am`, its
`total_am` indexes no [JEngine] row, and it is unbatched by decision
(`_ERI_BATCH_REFUSAL`).

A SPIN-ORBIT CLASS IS DECLARED BEFORE IT IS BUILT (#817, milestone 22).
The Breit-Pauli two-electron spin-orbit integral `W_k(ab|cd) = ((nabla a x
nabla b)_k|cd)` -- real, antisymmetric in `a, b`, symmetric in `c, d`,
libcint's `int2e_p1vxp1` in libcint's sign, three components, the axis `k`
outermost -- is contracted three ways, one target per shape:
`Target.SOJ`, the Coulomb matrix `J_k(mn) = SUM_ls D_ls W_k(mn|ls)`, a PAIR
class `(la, lb)` (the output pair, as `JX`'s); `Target.SOK`, the exchange
matrix `K_k(mn) = SUM_ls D_ls W_k(ml|sn)`, a quartet in K's Hermite pairing
`(la, lc, lb, ld)` (the kernel writes `K_k`, the caller forms `K_k -
K_k^T`); and `Target.SOERI3`, the three-center `W_k(mn|P) = ((nabla m x
nabla n)_k|P)`, libcint's `int3c2e_pvxp1`, a TRIPLE `(la, lb, lP)`. Their
operator is `COULOMB` and their order 0: the gradients act on electron
coordinates, not on nuclei. Every one is refused on EVERY engine
(`SPIN_ORBIT_ISSUES`), each message naming the issue that builds that
(target, engine) kernel and lifts that one refusal -- #818..#820 on MMD,
#821..#823 on HGP, #824..#826 on Rys -- and every pre-existing key is
byte-identical. Lifted so far: `SOERI3` on MMD (#818,
`gradient.kernel_soeri3`); `SOERI3` on HGP (#821,
`gradient.kernel_hsoeri3`); `SOERI3` on Rys (#824,
`gradient.kernel_rsoeri3`); `SOK` on Rys (#826,
`gradient.kernel_rsok`); `SOJ` on Rys (#825,
`gradient.kernel_rsoj`). The host reference all nine are
held to is `gradient.host_so`, itself held to libcint
(`oracle.manifest.so_witness`).

A CROSS-OVERLAP CLASS IS AN ORDERED PAIR ACROSS TWO BASES. `Target.SX` is
the rectangular overlap `S_{B1,B2}[m, n] = <m|n>` with `m` an AO of one
basis and `n` of another (the same molecule in two basis sets, or two
molecules). Its class `(la, lb)` is ORDERED -- `la` the row basis's shell,
`lb` the column basis's -- because no symmetry relates `(la, lb)` to
`(lb, la)` across two bases; its operator is `OVERLAP`, as `Target.S`'s,
and it is a separate target because the MATRIX differs (rectangular, no
mirror, no diagonal rule), not the integral (kernel_sx.py). Unbatched for
`S`'s structural reason (`_PAIR_BATCH_REFUSAL`).

A METRIC CLASS IS A PAIR OF SINGLE-CENTER SHELLS (#410). `Target.METRIC` is
the two-center Coulomb metric `(P|Q) = INT INT P(r1) Q(r2) / r12` of an
auxiliary (density-fitting) basis, Cartesian. Its class is the pair of aux
shells `(lP, lQ)` -- `am` a pair, operator `COULOMB`, key
``coulomb/d0/(lP,lQ)/b1/metric/literal`` -- and the recurrence it runs is the
`Target.J` quartet `(lP 0|lQ 0)`'s at L = lP + lQ: an aux primitive is a
Hermite "pair" with `zeta = alpha`, `P = A` and `X_PA = 0`, whose `E` is
`e_fragment.center_fragment`. So `total_am` is lP + lQ, the L of that
quartet, but the key indexes no table row; the plan is asked for the quartet,
never for this key. Unbatched by DECISION, like `V` and `SCHWARZ`
(`_PAIR_BATCH_REFUSAL`): it has Hermite targets that could be partitioned.

AN ERI3 CLASS IS A TRIPLE THAT RUNS A QUARTET (#441). `Target.ERI3` is the
three-center Coulomb integral `(mn|P) = INT INT m(r1) n(r1) P(r2) / r12` of
density fitting: an AO shell pair `(m, n)` on the bra and ONE auxiliary
(single-center) shell `P` on the ket. Its class is the TRIPLE
`(la, lb, lP)` -- the first target whose class names three shells, `am` of
length 3, operator `COULOMB`, key ``coulomb/d0/(la,lb|lP)/b1/eri3/literal``
-- and the recurrence it runs is the `Target.J` quartet `(la lb|lP 0)`'s at
L = la + lb + lP: the bra is an ordinary Hermite pair, the ket an aux
primitive as in `Target.METRIC` (`zeta = alpha`, `P = A`, `X_PA = 0`). The
triple is NOT an AO quartet with a shell dropped: its third shell is an aux
shell of another basis, not an AO, and no fourth shell was ever there to
drop. So `total_am` is la + lb + lP, the L of that quartet, but the key
indexes no [JEngine] table row; the plan is asked for the quartet, never for
this key. Unbatched by DECISION, like `METRIC` (`_PAIR_BATCH_REFUSAL`): its
Hermite targets (every `t` with `|t| <= la + lb + lP`) could be partitioned,
and a batched three-center kernel is a follow-up nobody has filed.

A DIPOLE CLASS IS A ONE-ELECTRON PAIR; ITS ORDER IS NOT IN THE KEY (#518).
`Target.DIPOLE` is the matrix of Cartesian dipole moment integrals
`mu^d_ab = <a| q (r_d - C_d) |b>`, d in {x, y, z}, of operator
`Operator.DIPOLE` -- the multipole moments of order `e = 1` about a point
`C`, scaled by a charge `q` (both runtime inputs, not key fields). Its class
is the shell pair `(la, lb)`, `am` a pair, key
``dipole/d0/(la,lb)/b1/dipole/literal``, and one kernel writes all three
components. The integrals are McMurchie-Davidson's `E` (`dress`'s
`sqrt(pi/zeta)` aside) contracted with the Hermite moments
`M^e_t = INT x_C^e Lambda_t dx`, which obey
`M^{e+1}_t = t M^e_{t-1} + X_PC M^e_t + M^e_{t+1} / (2 zeta)`
(`e_fragment.multipole_fragment`, #519): Helgaker, Jorgensen & Olsen,
*Molecular Electronic-Structure Theory*, §9.5 (docs/references.md entry
48). The equation number inside §9.5 was not checked against the text, and
entries 39 / 46 (McMurchie & Davidson) were not found to state the moments.
The ORDER `e` IS A BUILDER ARGUMENT, NOT A KEY FIELD: the quadrupole is its
own `Target.QUADRUPOLE` sharing the builder (below), so `Spec` gained no
field and no stored key moved. Unbatched for `S`'s structural reason
(`_PAIR_BATCH_REFUSAL`): one thread per record over an E fragment, no [p|q]
tower, so no Hermite targets of a quartet to partition. HGP is legal, as
for `S` (below).

A QUADRUPOLE CLASS IS THE DIPOLE'S AT `e = 2`. `Target.QUADRUPOLE` is the
matrix of Cartesian second moments `Q^{de}_ab = <a| q (r_d - C_d)(r_e - C_e)
|b>`, the six components xx, xy, xz, yy, yz, zz (`cartesians(2)` order, the
upper triangle of libcint's nine-component `int1e_rr`), of operator
`Operator.QUADRUPOLE`, its origin `C` and charge `q` runtime inputs as the
dipole's are. Its class is the pair `(la, lb)`, key
``quadrupole/d0/(la,lb)/b1/quadrupole/literal``, built by the dipole's
builder at `e = 2` (`one_electron.kernel_mu`, `quad_{la}{lb}`): the same
fragment, record and scatter, six components where the dipole writes three.
These are the raw second moments, not the traceless (Buckingham) tensor,
which is a linear combination of them the consumer forms. Unbatched for the
dipole's structural reason; HGP is legal, as for the dipole (below), and
so is Rys (`one_electron.kernel_rys`, below).

AN OCTOPOLE CLASS IS THE DIPOLE'S AT `e = 3`. `Target.OCTOPOLE` is the
matrix of Cartesian third moments `O^{def}_ab = <a| q (r_d - C_d)(r_e -
C_e)(r_f - C_f) |b>`, the ten components xxx, xxy, xxz, xyy, xyz, xzz, yyy,
yyz, yzz, zzz (`cartesians(3)` order, the distinct entries of libcint's
27-component `int1e_rrr`), of operator `Operator.OCTOPOLE`, the origin `C`
and charge `q` runtime inputs as the dipole's are. Its class is the pair
`(la, lb)`, key ``octopole/d0/(la,lb)/b1/octopole/literal``, built by the
dipole's builder at `e = 3` (`one_electron.kernel_mu`, `oct_{la}{lb}`).
Raw third moments, not the traceless tensor. Unbatched for the dipole's
structural reason; legal on HGP (`one_electron.kernel_hgp`, `hoct_`) and
Rys (`one_electron.kernel_rys`, `roct_`), the operator moved onto the ket
three times. Last in `Target` so no slot table reorders; d0 only.

AN HGP ONE-ELECTRON CLASS. `Target.S`, `T`, `V`, `DIPOLE` and `QUADRUPOLE`
are legal on `Engine.HGP` too: `one_electron.kernel_hgp` builds each on Head-Gordon &
Pople's split of Obara & Saika's one-electron recurrences (a VRR on the bra
centre per primitive pair -- `hgp.vrr`'s eq 25 at `f = 0`, its point-charge
limit for `V` -- the contraction, then `hgp.hrr`'s eq 28 on contracted
values). The key spells the engine as a slot suffix,
``overlap/d0/(1,0)/b1/s.hgp/literal``, so no MMD key moves; `am` is the same
pair `(la, lb)`, unbatched for the same reason as the MMD class's (an HGP
class has no Hermite targets at all). The builder takes s and p shells for
`S`, `T` and `V` (`kernel_hgp.L_MAX`) and shells through f for the two
moments (`kernel_hgp.MOMENT_L_MAX`), which put the operator on the ket
(`(r - C)_d |b> = |b+1_d> + (B - C)_d |b>`); `SX` stays refused
(`_NO_HGP_ONE_E`).

A RYS ONE-ELECTRON CLASS. `Target.S`, `T`, `V` and `DIPOLE` are legal on
`Engine.RYS` too: `one_electron.kernel_rys` builds each on the Rys
factorisation -- per primitive pair a product of three 1D integrals, for
`V` summed over the nodes of the Rys rule at `T = zeta |P - C|^2` (the
point-charge limit of the fused F's 2D VRR, `rys.recurrence`) -- into the
same contracted boundary `kernel_hgp`'s HRR reads. Keyed
``overlap/d0/(1,0)/b1/s.rys/literal``, `am` the pair `(la, lb)`, unbatched
as the HGP class is; shells through f (`kernel_rys.L_MAX`). The dipole is
the overlap's nodeless 1D tables into `kernel_hgp`'s moment skeleton
(``dipole/d0/(1,0)/b1/dipole.rys/literal``), and so is the quadrupole
(``quadrupole/d0/(la,lb)/b1/quadrupole.rys/literal``, `rquad_{la}{lb}`, its
boundary one step higher, the operator moved onto the ket twice). `SX`
stays refused on Rys (`_NO_RYS`).

AN F CLASS IS UNBATCHED, FOR ITS OWN REASON (#272). It is not the pair rule:
a pair target is unbatched because a pair has no Hermite targets to
partition, whereas an HGP class has no Hermite targets AT ALL, batched or not
-- its recurrence is the VRR/HRR, not the [p|q] tower, so [JEngine]'s
partition does not apply to it. `n_batches = 1` is its only legal value
today. The field is a widening path, not a dead end: its future meaning for
`F` is VRR target grouping (`_F_BATCH_REFUSAL`). For the same reason the plan
layer, which is MMD machinery keyed on `total_am`, refuses an F spec
(`plan.dag.refuse_hgp`).

A GRADIENT CLASS IS ITS INTEGRAL'S CLASS AT `derivative_order = 1`. The
field reserved above is the second to be widened: `DERIVATIVE_ORDERS` is
`(0, 1)`, and order 1 is legal on `GRADIENT_TARGETS` alone -- `S`, `T`,
`V`, `JAB` and `K`, each on MMD, and `F` on HGP -- every other target
refusing it (`_GRADIENT_REFUSAL`). A d1 kernel does not write the derivative integrals
(a `[n_atom, 3, n_ao, n_ao]` tensor); it writes their CONTRACTION with a
matrix `M`, `G[atom, k] += SUM_mn M_mn dX_mn/dR_{atom,k}`, which is what an
energy gradient needs (`felizjueves.gradient`'s package docstring). `am` is
the integral's pair `(la, lb)`, unchanged, so
``overlap/d1/(2,1)/b1/s/literal`` and ``overlap/d0/(2,1)/b1/s/literal``
differ in one segment and every d0 key is byte-identical. `JAB` at d1 is
the Coulomb energy's bra derivative: it reads `J_p` of a `Target.J` class
whose bra order is one higher (`gradient.kernel_gjab.gjab_pq_spec`), a d0
key. `K` at d1 is the exchange energy's bra derivative, its `am` K's
Hermite pairing `(la, lc, lb, ld)`; it runs the plan of the d0 K class with
the bra raised by one (`gradient.kernel_gk.gk_pq_spec`), and its builder
refuses `n_batches != 1`. `K` at d1 is also legal on `Engine.HGP`
(`GRADIENT_OFF_NATIVE`, below): the same contraction by
the HGP recurrence, the raised and lowered bra classes' HRRs on contracted
sets weighted by `2 alpha` / `2 gamma` (`gradient.kernel_ghk`), keyed
``coulomb/d1/(la,lc|lb,ld)/b1/k.hgp/literal``. `METRIC` and `ERI3` at d1
are the density-fitting
terms, `SUM_PQ W_PQ d(P|Q)/dR` and `SUM_mnP Gam_mnP d(mn|P)/dR`
(`gradient.kernel_gmetric`, `gradient.kernel_geri3`), `am` the integral's
pair `(lP, lQ)` and triple `(la, lb, lP)`; `METRIC` at d1 is legal on
`Engine.HGP` too (`GRADIENT_OFF_NATIVE`: `gradient.kernel_hgmetric`, the
Cartesian rule on the HGP VRR), so ``coulomb/d1/(1,1)/b1/metric.hgp/literal``
is a key. THE UNCONTRACTED d1 FORM (#693, #692): the kernel-body lever
`uncontracted` (`levers.VOCABULARY`, legal on `metric` and `eri3` at d1
only, `levers.order_refusal`) asks for the derivative integrals
themselves -- `M1[k, P, Q] = d(P|Q)/dA_k` as an `[3, n_aux, n_aux]` matrix
(`gradient.kernel_ipmetric`), keyed
``coulomb/d1/(1,2)/b1/metric/uncontracted``, and `X[k, m, n, P] =
(nabla_k m n|P)` over one aux block (`gradient.kernel_xeri3`), keyed
``coulomb/d1/(0,1|2)/b1/eri3/uncontracted``; #687 makes it legal on `S`,
`T` and `V` too, their ip1 form `X1[k, m, n] = dX_mn/dA_k` with `A` the
centre of `m` (`hessian.kernel_ip1e`, ``overlap/d1/(2,1)/b1/s/uncontracted``),
beside the lever `rinv`, `V`'s per-nucleus operator term as a matrix
(``nuclear/d1/(2,1)/b1/v/rinv``). `DQ` at d1 is the ket
pre-contraction differentiated on each of the ket's two centres
(`hessian.kernel_hdq`), which only the Hessian reads. Unbatched, for each
target's d0 reason. SEVENTEEN OFF-NATIVE PAIRS ARE LEGAL AT d1
(`GRADIENT_OFF_NATIVE`): `J` on `Engine.HGP`, the Coulomb energy's bra
derivative over every ordered quartet of the class on the Head-Gordon-Pople
recurrence (`gradient.kernel_ghj`), `am` the d0 HGP J class `(la, lb | lc,
ld)`, so ``coulomb/d1/(1,0|0,0)/b1/j.hgp/literal`` differs from the d0 key
in the `d` segment alone; MMD `J` at d1 stays refused (its gradient is
`JAB`'s). And `T` on `Engine.HGP`, ``kinetic/d1/(1,0)/b1/t.hgp/literal``
(`gradient.kernel_hgt`: the HGP one-electron route of "AN HGP ONE-ELECTRON
CLASS" with the bra derivative folded into its contracted tables). And `K`
on `Engine.HGP` (above, `gradient.kernel_ghk`). And `S` on `Engine.HGP`,
``overlap/d1/(1,0)/b1/s.hgp/literal`` (`gradient.kernel_hgs`, `hgt_`'s
route over three tables). And `V` on `Engine.HGP`,
``nuclear/d1/(1,0)/b1/v.hgp/literal`` (`gradient.kernel_ghv`: the same
route's point-charge VRR, per nucleus, its Hellmann-Feynman row by
translational invariance). And
`ERI3` on `Engine.HGP`, ``coulomb/d1/(0,1|2)/b1/eri3.hgp/literal``
(`gradient.kernel_hgeri3`: the three-center DF gradient, the Cartesian rule
on all three centres by `kernel_hgp`'s VRR and the bra HRR). And `ERI3`
and `METRIC` on `Engine.RYS`, ``coulomb/d1/(0,1|2)/b1/eri3.rys/literal``
and ``coulomb/d1/(1,2)/b1/metric.rys/literal`` (`gradient.kernel_rgeri3`,
`gradient.kernel_rgmetric`: the HGP twins with the Rys rule and its 2D
VRR forming the raised and lowered values).
`DIPOLE` and `QUADRUPOLE` at d1 are the moments' nuclear gradients,
`G[c, A, k] += SUM_mn M_mn dMU^c_mn/dR_{A,k}` per component about a fixed
origin (`gradient.kernel_gmu`, `gmu_` / `gquad_`), `am` the pair:
``dipole/d1/(2,1)/b1/dipole/literal``. The dipole is built on
`Engine.HGP` too (`GRADIENT_OFF_NATIVE`: `gradient.kernel_hgmu`, `hgmu_`,
`hmu_`'s route over `hgs_`'s three tables),
``dipole/d1/(2,1)/b1/dipole.hgp/literal``, and so is the quadrupole
(`gradient.kernel_hgquad`, `hgquad_`, `hquad_`'s route over the same three
tables), ``quadrupole/d1/(2,1)/b1/quadrupole.hgp/literal``.
`S`, `T` and `V` at d1 are built on `Engine.RYS` too
(`GRADIENT_OFF_NATIVE`: `gradient.kernel_rys_grad`, `rgs_` / `rgt_` /
`rgv_`, the Rys factorisation per primitive pair into the HGP twins'
weighted contracted tables), ``nuclear/d1/(1,0)/b1/v.rys/literal``.
`F` at d1 is the fused Fock build's two-electron energy
gradient, `dE_J - 1/2 dE_K`, its `am` the AO order as at d0, on F's
native HGP engine (`gradient.kernel_gf`):
``coulomb/d1/(1,0|0,0)/b1/f/literal``. `J`, `K` and `F` at d1 are legal on
`Engine.RYS` too (`GRADIENT_OFF_NATIVE`; `gradient.kernel_grys`, `grj_`,
`grk_`, `grf_`): the HGP gradient kernels of the same class with the
primitive quartet's VRR replaced by the Rys rule and 2D VRR, through
`(dd|dd)` (`L + 1 <= 9`, five nodes), keyed
``coulomb/d1/(1,0|0,0)/b1/j.rys/literal``, ``.../k.rys/...`` (K's Hermite
pairing) and ``.../f.rys/...``.

AN EXCHANGE DERIVATIVE MATRIX IS A K CLASS AT d1 THAT WRITES A MATRIX
(#689). The RHF Hessian's CPHF right-hand side needs, per perturbation
(atom X, axis k), `K^X_ab = SUM_cd D_cd d(ac|bd)/dR_{X,k}` as an AO
matrix, which a d1 contraction (`G[atom, k]`) cannot give. Two targets,
both K's Hermite pairing `(la, lc | lb, ld)`, operator `COULOMB`, legal
at d1 ONLY (`D1_ONLY_TARGETS`: at d0 the matrix is `Target.K`, and no d2
is asked for), on MMD only: `Target.KX1` (slot `kx1`), the derivative on
the matrix index `a`, `K1[k, a, b] = SUM_cd D_cd (dA_k a c|b d)`, all
atoms in one launch; and `Target.KXC` (slot `kxc`), the derivative on the
contracted index `c`, one launch per atom with the bra records whose `c`
sits on it. One builder, `hessian.kernel_kx` (`kx1_` / `kxc_` units), as
the dipole and quadrupole share one; ``coulomb/d1/(1,0|0,0)/b1/kx1/literal``
is a key. Unbatched by its builder (`gk`'s reason).

A HESSIAN CLASS IS ITS INTEGRAL'S CLASS AT `derivative_order = 2`, legal on
`HESSIAN_TARGETS` alone -- `JAB`, `S`, `T`, `V`, `K`, `METRIC`, `ERI3`,
`DIPOLE` and `QUADRUPOLE` on MMD, and `F` on HGP -- and on the pairs of
`HESSIAN_OFF_NATIVE`: the two moments, `S`, `T`, `V`, `METRIC` and `ERI3`
on `Engine.HGP` (`hessian.kernel_hd2mu`, `hd2mu_` / `hd2quad_`,
``dipole/d2/(2,1)/b1/dipole.hgp/literal``; `hessian.kernel_hgd2`,
``overlap/d2/(2,1)/b1/s.hgp/literal``; `hessian.kernel_hgd2metric`,
`hessian.kernel_hgd2eri3`), and `J` and `K` on `Engine.HGP` -- every other
target refusing it (`_HESSIAN_REFUSAL`). `F`, `J.hgp` and `K.hgp` at d2
are the two-electron energies' Hessians by the HGP recurrence, one kernel
shape for all three (`hessian.kernel_hgp2`: `gf_`'s mapping, the rule twice
on all four centres, derived weights), each `am` the ERI's AO order (K's
pairing `(la, lc | lb, ld)` is exactly that for (ac|bd)):
``coulomb/d2/(1,0|0,0)/b1/f/literal``,
``coulomb/d2/(1,0|0,0)/b1/j.hgp/literal``,
``coulomb/d2/(1,0|0,0)/b1/k.hgp/literal``. Like a d1
kernel it writes a contraction, not the derivative integrals: `JAB` at d2
is the Coulomb energy's Hessian,
`H[A, k, B, l] += d2 E_J / dR_{A,k} dR_{B,l}`, from `J_p` of the bra
raised by two and of the ket derivative densities
(`hessian.kernel_hjab`). `am` is the bra pair, unchanged, so
``coulomb/d2/(2,1)/b1/jab/literal`` differs from the d0 and d1 keys in the
`d` segment alone. `S`, `T` and `V` at d2 are the one-electron Hessians,
`H[A, k, B, l] += SUM_mn M_mn d2X_mn / dR_{A,k} dR_{B,l}`
(`hessian.kernel_h1e`), `am` the integral's pair, so
``overlap/d2/(2,1)/b1/s/literal`` likewise differs from its d0 and d1 keys
in one segment. `K` at d2 is the exchange energy's Hessian, its `am` K's
Hermite pairing `(la, lc, lb, ld)`, one kernel per class writing both the
bra-bra and the bra-ket term (`hessian.kernel_hkx`); it runs the plan of
the d0 K class with the bra raised by two (`hkx_pq_spec`), and its builder
refuses `n_batches != 1`. `METRIC` at d2 is the density-fitting metric's
Hessian, `H[A, k, B, l] += SUM_PQ W_PQ d2(P|Q) / dR_{A,k} dR_{B,l}`
(`hessian.kernel_d2metric`), `am` the integral's pair `(lP, lQ)`, so
``coulomb/d2/(1,2)/b1/metric/literal`` differs from its d0 and d1 keys in
one segment. `ERI3` at d2 is the three-center DF integral's Hessian,
`H[X, k, Y, l] += SUM_mnP M_mnP d2(mn|P) / dR_{X,k} dR_{Y,l}` over its
three centres (`hessian.kernel_d2eri3`), `am` the triple, so
``coulomb/d2/(0,1|2)/b1/eri3/literal`` differs from the d1 key in one
segment. `METRIC` and `ERI3` at d2 are legal on `Engine.HGP` too
(`HESSIAN_OFF_NATIVE`): the same contractions by the Cartesian rule applied
twice on the HGP VRR (`hessian.kernel_hgd2metric`) and, for `ERI3`, on the
bra HRR's derivative classes over all three centres
(`hessian.kernel_hgd2eri3`), keyed ``coulomb/d2/(1,1)/b1/metric.hgp/literal``
and ``coulomb/d2/(0,1|1)/b1/eri3.hgp/literal``.

A THIRD OR FOURTH DERIVATIVE CLASS is its integral's class at
`derivative_order = 3` or `4`, legal on `HIGHER_ORDER_TARGETS` alone --
`ERI3`, `JAB` and `K` on MMD, the last two at order 3 only
(`THIRD_ORDER_ONLY`) -- every other target, engine and order refusing it
(`_HIGHER_ORDER_REFUSAL`). Like a d2 kernel it writes a contraction, not
the derivative integrals: `T[X, k, Y, l, Z, m] += SUM_mnP Gam_mnP
d3(mn|P) / dR_{X,k} dR_{Y,l} dR_{Z,m}` at d3, one more index at d4,
over the three centres (`hessian.kernel_dneri3`, `d3eri3_` / `d4eri3_`),
`am` the triple, so ``coulomb/d3/(0,1|2)/b1/eri3/literal`` differs from
the d2 key in one segment. `JAB` and `K` at d3 are the Coulomb and
exchange energies' third derivatives for a fixed symmetric `D` (#809),
`T[X, k, Y, l, Z, m] += d3 E / dR_{X,k} dR_{Y,l} dR_{Z,m}`: `JAB` the J
chain three orders up (`hessian.kernel_d3jab`, reading `J_p` of the bra
raised by three, and of the first- and second-derivative ket densities,
`DQ` at d1 and d2: `hessian.kernel_hdq`, `hessian.kernel_d2dq`), `K` one
kernel per K class (`hessian.kernel_d3kx`, the plan of the d0 K class
with the bra raised by three). Their keys, ``coulomb/d3/(2,1)/b1/jab/literal``
and ``coulomb/d3/(1,0|0,0)/b1/k/literal``, differ from the d2 keys in the
`d` segment alone. `DQ` at d2 is the ket pre-contraction differentiated
twice on the ket's centres, what the d3 `JAB`'s bra-ket-ket term reads
(`HESSIAN_TARGETS`).

A JX CLASS IS A PAIR THAT EXISTS ONLY AS A DERIVATIVE (#688). `Target.JX`
is the ip1 bra half of the Coulomb derivative matrix the RHF Hessian's
CPHF right-hand side needs, `J1[k, m, n] = SUM_ls (d/dA_k m n|ls) D_ls`
with `A` the centre of `m` -- the J chain's bra back-transform
differentiated, as `JAB` at d1 is, but SCATTERED into `(m, n)` as `JAB` at
d0 is, not reduced into `G[atom]` (`hessian.kernel_jx`). It is a different
matrix from either, so a target and not a lever: its class is the bra pair
`(la, lb)`, operator `COULOMB`, key ``coulomb/d1/(la,lb)/b1/jx/literal``,
and it reads the same raised `J_p` as `JAB` at d1
(`gradient.kernel_gjab.gjab_pq_spec`). Like `KX1` and `KXC` it exists at
derivative order 1 ONLY (`D1_ONLY_TARGETS`). Unbatched for `JAB`'s
structural reason; MMD only.

HOW A SPEC MEETS THE [JEngine] TABLES, stated once so the next change honours
it rather than choosing its own: for this engine the Hermite class is the
total angular momentum, L = l1 + l2 + l3 + l4 (the [p|q] class has
lp = l1 + l2 and lq = l3 + l4, and L = lp + lq). A Spec's four shells index a
table row through `total_am`, their sum, and through nothing else.

THE BATCH COUNT IS PART OF THE KEY. A kernel is emitted per class AND per
batch, and [JEngine] Tables 1-3 are indexed by (L, batches), so `n_batches`
changes the artifact; it is a field, not a loose call argument. It is 1, or a
positive multiple of 3 -- finer splits break the three-way symmetry
([JEngine, v2, §5]). `is_batch_count` is that rule, stated once; for a
pair target the count is 1 and only 1 (above).

A KERNEL-BODY LEVER IS LEGAL PER TARGET SLOT (#337, #401). `levers` holds
names from several layers: the plan's (`no-sieve`, `tuned`), lowering's
(`recycle`) and, since milestone 13, the kernel builders' own
(`levers.VOCABULARY`). The last kind is checked HERE, against each lever's
legality table, and an illegal `(slot, lever)` is refused with the table's
stated reason; a name outside the vocabulary passes through to its own
layer, as before. The table is keyed by `target_slot`, not by the target
alone, because `j` and `k` now exist under both engines and a lever written
for one engine's kernel has nothing to act on in the other's: `ordered` is
legal on `j.hgp` / `k.hgp` and on `j.rys` / `k.rys` (the split J and K on
Rys keep HGP's class modes) only. The key spells every lever alike, so every
pre-existing key is byte-identical.

Values only, plus two derived reads: `total_am` above, and `key`, a string
form of the key for file names and JSON, where a dataclass cannot go.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from felizjueves import levers as _levers


class Operator(StrEnum):
    COULOMB = "coulomb"  # 1/r12
    # The one-electron operators (#232, milestone 11).
    OVERLAP = "overlap"  # 1: S_ab = <a|b>
    KINETIC = "kinetic"  # -1/2 nabla^2: T_ab
    NUCLEAR = "nuclear"  # -SUM_C Z_C / r_C: V_ab
    # The dipole moment operator (#518, milestone 19).
    DIPOLE = "dipole"  # q (r - C): mu_ab = <a|q (r - C)|b>, e = 1
    # The second-moment (quadrupole) operator: e = 2, six components.
    QUADRUPOLE = "quadrupole"  # q (r - C)(r - C): <a|q (r-C)_d (r-C)_e|b>
    # The F12 correlation-factor operators (#816), density-fitted only:
    # `METRIC` and `ERI3` at derivative order 0 (`F12_OPERATORS` below).
    YUKAWA = "yukawa"  # exp(-g r12) / r12, g a runtime argument
    SLATER = "slater"  # exp(-g r12)
    # The third-moment (octopole) operator: e = 3, ten components.
    OCTOPOLE = "octopole"  # <a|q (r-C)_d (r-C)_e (r-C)_f|b>


class Target(StrEnum):
    """The MATRIX being built -- not the hardware.

    The card a kernel is compiled for is a
    `felizjueves.performance.device.Arch`, which is deliberately not part of
    a `Spec`; `device.py` says why and what keys a measurement instead.
    """

    J = "j"  # the Coulomb matrix, [JEngine] Algorithm 1
    DQ = "dq"  # the pre-contracted ket vector D_q of one shell pair
    JAB = "jab"  # the bra back-transform of J_p and its scatter into J_ab
    # The exchange matrix K_ab = SUM_cd D_cd (ac|bd); its `am` is
    # (la, lc, lb, ld), the Hermite pairing, bra first (#196, module docstring).
    K = "k"
    # The one-electron matrices (#232), each a PAIR class (la, lb).
    S = "s"  # overlap
    T = "t"  # kinetic energy
    V = "v"  # nuclear attraction
    # The fused Fock build of [Fock] §3 on the HGP recurrence; its `am` is
    # (la, lb, lc, ld), the AO order -- NOT K's Hermite pairing (#272,
    # module docstring).
    F = "f"
    # The Schwarz factor sqrt((mn|mn)) of every AO pair, a PAIR class
    # (la, lb) whose kernel runs the quartet (la lb|la lb)'s recurrence
    # (kernel_schwarz.py, module docstring "A SCHWARZ CLASS").
    SCHWARZ = "schwarz"
    # The rectangular overlap S_{B1,B2} between two bases, an ORDERED pair
    # class (la in B1, lb in B2) (kernel_sx.py; module docstring "A
    # CROSS-OVERLAP CLASS").
    SX = "sx"
    # The two-center Coulomb metric (P|Q) of an auxiliary basis, a PAIR class
    # (lP, lQ) of single-center shells whose recurrence is the quartet
    # (lP 0|lQ 0)'s (#410; module docstring "A METRIC CLASS").
    METRIC = "metric"
    # The three-center DF integral (mn|P), a TRIPLE class (la, lb, lP): an AO
    # pair on the bra, one aux shell on the ket, whose recurrence is the
    # quartet (la lb|lP 0)'s (#441; module docstring "AN ERI3 CLASS").
    ERI3 = "eri3"
    # The record bound I = ao.pairs.pair_bound(zeta, la + lb) of each
    # primitive-pair record, the [p|q] kernel's Ip / Iq, a PAIR class (la, lb)
    # (kernel_pair_bound.py, module docstring "THE CLASS IS A PAIR").
    PAIR_BOUND = "pair_bound"
    # K's DRESSED record bound, eri.k_exchange.k.record_bounds: max over the first
    # shell's Cartesians of SUM_{k, p} |s E^{a_i b_k}_p| I_p(zeta), an
    # ORDERED pair class (la, lb) (kernel_record_bound.py, module docstring
    # "THE CLASS IS AN ORDERED PAIR").
    RECORD_BOUND = "record_bound"
    # The Cartesian dipole moment integrals <a| q (r - C) |b>, all three
    # components, a PAIR class (la, lb); the multipole order e = 1 is the
    # builder's argument, not a key field (#518; module docstring "A
    # DIPOLE CLASS").
    DIPOLE = "dipole"
    # The Cartesian second moments <a| q (r - C)_d (r - C)_e |b>, the six
    # components xx, xy, xz, yy, yz, zz, a PAIR class (la, lb): the dipole's
    # builder at e = 2 (module docstring "A QUADRUPOLE CLASS").
    QUADRUPOLE = "quadrupole"
    # The exchange DERIVATIVE MATRIX of the RHF Hessian's CPHF right-hand
    # side (#689), K's Hermite pairing (la, lc | lb, ld), d1 only (module
    # docstring, "AN EXCHANGE DERIVATIVE MATRIX"): the derivative on the
    # matrix index a (`kx1`, ip1) and on the contracted index c (`kxc`).
    KX1 = "kx1"
    KXC = "kxc"
    # The ip1 bra half of the Coulomb derivative matrix,
    # J1[k, m, n] = SUM_ls (d/dA_k m n|ls) D_ls with A the centre of m, a
    # PAIR class (la, lb) at derivative order 1 ONLY: the J chain's bra
    # back-transform differentiated and scattered into (m, n)
    # (hessian.kernel_jx; module docstring "A JX CLASS").
    JX = "jx"
    # The full Cartesian AO ERI tensor (ab|cd), packed by AO pair, a QUARTET
    # class in AO order (la, lb | lc, ld) whose kernel runs the Target.J
    # quartet's recurrence and writes every element of a row range of the
    # lower triangle once; for small systems, where J = (mn|ls) D_ls is one
    # GEMV (eri/full_eri,
    # module docstring "A FULL-ERI CLASS").
    ERI = "eri"
    # The same tensor with no symmetry, written into a dense J- or K-ordered
    # n_ao^2 x n_ao^2 layout, a row range per launch: an AO-order quartet
    # class of every ordering (eri/full_eri/kernel_dense, module docstring
    # "A DENSE-ERI CLASS").
    ERI_DENSE = "eri_dense"
    # The Breit-Pauli two-electron spin-orbit integral, W_k(ab|cd) =
    # ((nabla a x nabla b)_k|cd) (#817; module docstring "A SPIN-ORBIT
    # CLASS"), contracted three ways, each DECLARED and refused on every
    # engine until its kernel issue lifts the refusal (`SPIN_ORBIT_ISSUES`):
    # the Coulomb matrix J_k(mn) = SUM_ls D_ls W_k(mn|ls), a PAIR class
    # (la, lb); the exchange matrix K_k(mn) = SUM_ls D_ls W_k(ml|sn), K's
    # Hermite pairing (la, lc, lb, ld); the three-center W_k(mn|P), a
    # TRIPLE (la, lb, lP).
    SOJ = "soj"
    SOK = "sok"
    SOERI3 = "soeri3"
    # The Cartesian third moments <a| q (r - C)_d (r - C)_e (r - C)_f |b>,
    # the ten components xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
    # (cartesians(3) order), a PAIR class (la, lb): the dipole's builder at
    # e = 3 (module docstring "AN OCTOPOLE CLASS"). Last in the enum so no
    # slot table reorders.
    OCTOPOLE = "octopole"


class Engine(StrEnum):
    """The RECURRENCE a kernel runs (#401, module docstring)."""

    MMD = "mmd"  # McMurchie-Davidson: the [p|q] tower of [JEngine]
    HGP = "hgp"  # Head-Gordon-Pople: the VRR/HRR of [Fock] §3.1
    RYS = "rys"  # Rys quadrature's VRR, then the HGP HRR (F, split J and K; S, T, V)


# How many shells a target's class names: a quartet (l1, l2 | l3, l4) for the
# [p|q] kernel, a pair (la, lb) for the two per-pair families (#150), and a
# quartet (la, lc | lb, ld) in Hermite order for the exchange matrix (#196),
# and a pair (la, lb) for each one-electron matrix (#232), and a quartet
# (la, lb | lc, ld) in AO order for the fused Fock build (#272), and a pair
# (lP, lQ) of auxiliary shells for the Coulomb metric (#410), and a triple
# (la, lb | lP) -- an AO pair and one aux shell -- for the three-center
# integral (#441), and a pair (la, lb) for the dipole matrix (#518) and the
# quadrupole matrix.
AM_LENGTH: dict[Target, int] = {
    Target.J: 4, Target.DQ: 2, Target.JAB: 2, Target.K: 4, Target.F: 4,
    Target.S: 2, Target.T: 2, Target.V: 2, Target.SCHWARZ: 2,
    Target.SX: 2, Target.METRIC: 2, Target.ERI3: 3, Target.PAIR_BOUND: 2,
    Target.RECORD_BOUND: 2, Target.DIPOLE: 2, Target.QUADRUPOLE: 2,
    Target.KX1: 4, Target.KXC: 4, Target.JX: 2, Target.ERI: 4,
    Target.ERI_DENSE: 4, Target.SOJ: 2, Target.SOK: 4, Target.SOERI3: 3,
    Target.OCTOPOLE: 2,
}


# The one operator each target is built from (#232); any other pairing is
# refused. The two-electron targets are Coulomb's, the metric and the
# three-center integral among them; the dipole is its own operator (#518),
# and so is the quadrupole.
OPERATOR_OF: dict[Target, Operator] = {
    Target.J: Operator.COULOMB, Target.DQ: Operator.COULOMB,
    Target.JAB: Operator.COULOMB, Target.K: Operator.COULOMB,
    Target.F: Operator.COULOMB, Target.SCHWARZ: Operator.COULOMB,
    Target.S: Operator.OVERLAP, Target.T: Operator.KINETIC,
    Target.V: Operator.NUCLEAR, Target.SX: Operator.OVERLAP,
    Target.METRIC: Operator.COULOMB, Target.ERI3: Operator.COULOMB,
    Target.PAIR_BOUND: Operator.COULOMB, Target.RECORD_BOUND: Operator.COULOMB,
    Target.DIPOLE: Operator.DIPOLE, Target.QUADRUPOLE: Operator.QUADRUPOLE,
    Target.KX1: Operator.COULOMB, Target.KXC: Operator.COULOMB,
    Target.JX: Operator.COULOMB, Target.ERI: Operator.COULOMB,
    Target.ERI_DENSE: Operator.COULOMB,
    # #817: the spin-orbit integrals are Coulomb integrals of gradients of
    # the functions (electron coordinates, not nuclear: derivative order 0)
    Target.SOJ: Operator.COULOMB, Target.SOK: Operator.COULOMB,
    Target.SOERI3: Operator.COULOMB,
    Target.OCTOPOLE: Operator.OCTOPOLE,
}

# THE F12 OPERATORS (#816). `OPERATOR_OF` stays each target's one DEFAULT
# operator; the density-fitting targets `METRIC` and `ERI3` also take the
# Yukawa `exp(-g r12)/r12` and the Slater `exp(-g r12)` -- the two-electron
# integrals over the correlation factor a DF-MP2-F12 energy needs. `g` is a
# runtime kernel argument, not a key field; the operator is already the key's
# first segment, so every Coulomb key is byte-identical. Each refusal below
# says why.
F12_OPERATORS = (Operator.YUKAWA, Operator.SLATER)
F12_TARGETS = frozenset((Target.METRIC, Target.ERI3))
# The engines whose METRIC / ERI3 builders take an F12 operator. HGP's twins
# landed with #816 (the fundamental `G_m(T, U)`), MMD's with #815 (every d0
# mode of `(mn|P)`) and Rys's with #814 (a Rys rule for `G_m`'s weight): every
# engine; the refusal below stays for an engine added later, whose builders
# would spell the Coulomb fundamental only.
F12_ENGINES = frozenset((Engine.HGP, Engine.MMD, Engine.RYS))
_F12_TARGET_REFUSAL = (
    "the F12 operators are density-fitted only (#816): the two- and "
    "three-center METRIC and ERI3; the four-center, one-electron and "
    "bound targets are Coulomb's or their own operator's")
_F12_ORDER_REFUSAL = (
    "an F12 integral is built at derivative order 0 only (#816); its "
    "gradient is a later issue")
_F12_ENGINE_REFUSAL = (
    "only the HGP (#816), MMD (#815) and Rys (#814) engines build the F12 "
    "operators")


# Each target's NATIVE engine (#401): the one its key does not spell. `F` is
# the fused build on HGP (#272); every other target is MMD's.
NATIVE_ENGINE: dict[Target, Engine] = {
    t: Engine.HGP if t is Target.F else Engine.MMD for t in Target
}


# Why a (target, engine) other than the native one is refused (#401). Legal
# off-native: HGP `J` and HGP `K` (milestone 14 builds them), HGP `S`, `T`,
# `V`, `DIPOLE` and `QUADRUPOLE` (`one_electron.kernel_hgp`), and HGP
# `METRIC` and `ERI3`
# (`eri/density_fit/kernel_hgp.py`); Rys `F` (`eri/fock/kernel_frys.py`) and
# Rys `S`, `T`, `V` and `DIPOLE` (`one_electron.kernel_rys`) and Rys
# `METRIC`
# (`eri/density_fit/kernel_rmetric.py`).
_NO_HGP_PAIR = (
    "the HGP engine is a quartet ERI recurrence (VRR/HRR, [Fock] §3.1); "
    "this pair kernel runs no ERI recurrence at all, so there is nothing "
    "for HGP to replace"
)
_NO_HGP_ONE_E = (
    "the HGP engine is the two-electron VRR/HRR of [Fock] §3.1, and its "
    "one-electron instance (one_electron.kernel_hgp) covers S, T, V, the "
    "dipole, the quadrupole and the octopole only; this one-electron kernel is "
    "McMurchie-Davidson's E fragment, and an HGP instance of it is a "
    "follow-up nobody has declared"
)


def _mmd_only(what: str) -> str:
    return (f"{what} runs the Target.J quartet's MMD plan by construction "
            "(its Hermite targets, the parity-dead drop, the E fragment "
            "inlined); an HGP instance is a follow-up nobody has declared")


_NO_RYS = (
    "the Rys engine is built for the fused F (eri/fock/kernel_frys.py), "
    "the split J and K (eri/hjk/kernel_rj.py, kernel_rk.py), the "
    "one-electron S, T, V, dipole, quadrupole and octopole "
    "(one_electron/kernel_rys.py), the DF metric "
    "(eri/density_fit/kernel_rmetric.py) and the three-center (mn|P) "
    "(eri/density_fit/kernel_reri3.py) only: its VRR feeds the HGP HRR of "
    "kernel_f / kernel_hj / kernel_hk / kernel_hgp; "
    "a Rys instance of this target is a "
    "follow-up nobody has declared"
)
_RYS_TARGETS = (Target.F, Target.J, Target.K, Target.S, Target.T, Target.V,
                Target.DIPOLE, Target.QUADRUPOLE, Target.OCTOPOLE,
                Target.METRIC, Target.ERI3,
                Target.SOERI3,  # rsoeri3_ (#824, gradient.kernel_rsoeri3)
                Target.SOK,  # rsok_ (#826, gradient.kernel_rsok)
                Target.SOJ)  # rsoj_ (#825, gradient.kernel_rsoj)


_ENGINE_REFUSAL: dict[tuple[Target, Engine], str] = {
    **{(t, Engine.RYS): _NO_RYS for t in Target if t not in _RYS_TARGETS},
    (Target.DQ, Engine.HGP): _NO_HGP_PAIR,
    (Target.JAB, Engine.HGP): _NO_HGP_PAIR,
    (Target.PAIR_BOUND, Engine.HGP): (
        "the record bound is a closed form per primitive-pair record, with "
        "no ERI recurrence for HGP to replace"
    ),
    (Target.RECORD_BOUND, Engine.HGP): (
        "the dressed record bound is the E fragment and a closed form per "
        "primitive-pair record, with no ERI recurrence for HGP to replace"
    ),
    # S, T, V, DIPOLE, QUADRUPOLE and OCTOPOLE are legal on HGP
    # (`one_electron.kernel_hgp`): the module docstring's "AN HGP
    # ONE-ELECTRON CLASS".
    (Target.SX, Engine.HGP): _NO_HGP_ONE_E,
    (Target.SCHWARZ, Engine.HGP): _mmd_only(
        "the Schwarz kernel (la lb|la lb)"),
    **{(t, Engine.HGP): (
        "the exchange derivative matrix (hessian.kernel_kx) is gk's rolled "
        "MMD form with a matrix scatter; an HGP instance is a follow-up "
        "nobody has declared"
    ) for t in (Target.KX1, Target.KXC)},
    (Target.JX, Engine.HGP): _NO_HGP_PAIR,
    (Target.ERI, Engine.HGP): _mmd_only(
        "the full ERI kernel (la lb|lc ld)"),
    (Target.ERI_DENSE, Engine.HGP): _mmd_only(
        "the dense ERI kernel (la lb|lc ld)"),
    (Target.F, Engine.MMD): (
        "the fused F is built on HGP only ([Fock] §3.2); a fused MMD F is "
        "#326, not yet built"
    ),
}


# The spin-orbit targets (#817, module docstring "A SPIN-ORBIT CLASS"):
# declared, and refused on EVERY engine, each (target, engine) naming the
# issue that builds its kernel and lifts that one refusal -- delete its
# entry here when it lands. The host reference all nine are held to is
# `gradient.host_so`.
SPIN_ORBIT_TARGETS = frozenset((Target.SOJ, Target.SOK, Target.SOERI3))
SPIN_ORBIT_ISSUES: dict[tuple[Target, Engine], tuple[int, str]] = {
    (Target.SOK, Engine.HGP): (823, "hsok_"),
}
_SO_WHAT = {
    Target.SOJ: "spin-orbit Coulomb matrix J_k",
    Target.SOK: "spin-orbit exchange matrix K_k",
    Target.SOERI3: "three-center spin-orbit tensor W_k(mn|P)",
}
_ENGINE_REFUSAL |= {
    (t, e): (f"the {_SO_WHAT[t]} on {e} is declared, not built: its kernel "
             f"{prefix} is #{n} (gradient.host_so is the host reference it "
             "is held to)")
    for (t, e), (n, prefix) in SPIN_ORBIT_ISSUES.items()
}


# Why a pair (or, since #441, a triple) target refuses `n_batches > 1`, per
# target (#232, module docstring): a structural reason for the targets with no
# Hermite targets to partition, and a decision for `V`, `SCHWARZ`, `METRIC`
# and `ERI3`, of which the structural reason is false.
_STRUCTURAL = (
    "never batched -- batching partitions the Hermite targets of a quartet, "
    "and this pair kernel has none to partition"
)
_PAIR_BATCH_REFUSAL: dict[Target, str] = {
    Target.DQ: _STRUCTURAL,
    Target.JAB: _STRUCTURAL,
    Target.JX: _STRUCTURAL,
    Target.PAIR_BOUND: _STRUCTURAL,
    Target.RECORD_BOUND: _STRUCTURAL,
    Target.S: _STRUCTURAL,
    Target.SX: _STRUCTURAL,
    Target.DIPOLE: _STRUCTURAL,
    Target.QUADRUPOLE: _STRUCTURAL,
    Target.OCTOPOLE: _STRUCTURAL,
    Target.T: _STRUCTURAL,
    Target.V: (
        "unbatched by milestone 11's decision -- V does have Hermite targets "
        "(every t with |t| <= la + lb), so the structural reason does not "
        "apply; a batched V kernel is a follow-up"
    ),
    Target.SCHWARZ: (
        "unbatched by decision -- the class runs the quartet (la lb|la lb)'s "
        "recurrence, whose Hermite targets could be partitioned, but the "
        "kernel is one thread per shell pair and a batched Schwarz kernel "
        "is a follow-up nobody has declared"
    ),
    Target.METRIC: (
        "unbatched by decision -- the metric (P|Q) runs the quartet "
        "(lP 0|lQ 0)'s recurrence, whose Hermite targets (every t with "
        "|t| <= lP + lQ) could be partitioned, so the structural reason does "
        "not apply; a batched metric kernel is a follow-up nobody has "
        "declared"
    ),
    Target.ERI3: (
        "unbatched by decision -- the three-center (mn|P) runs the quartet "
        "(la lb|lP 0)'s recurrence, whose Hermite targets (every t with "
        "|t| <= la + lb + lP) could be partitioned, so the structural reason "
        "does not apply; a batched three-center kernel is a follow-up nobody "
        "has filed"
    ),
}


# The word a validator message uses for a class of `n` shells.
_SHAPE: dict[int, str] = {2: "pair", 3: "triple", 4: "quartet"}


# Why `Target.ERI` refuses `n_batches > 1` (module docstring, "A FULL-ERI
# CLASS"): a decision, not a structural fact.
_ERI_BATCH_REFUSAL = (
    "unbatched by decision -- the full ERI class runs the quartet's "
    "recurrence, whose Hermite targets could be partitioned, but the kernel "
    "is one thread per shell-pair quartet writing each element once, and a "
    "batched full-ERI kernel is a follow-up nobody has declared"
)


# Why `Target.F` refuses `n_batches > 1` (#272, module docstring): its own
# reason, not the pair one.
_F_BATCH_REFUSAL = (
    "an HGP class is never batched -- it has no Hermite targets at all, "
    "batched or not, so [JEngine]'s partition does not apply; the field's "
    "future meaning for F is VRR target grouping, not yet built"
)


# The geometric derivative order (module docstring, "A GRADIENT CLASS"
# and "A HESSIAN CLASS"): 0, the integral itself, everywhere; 1, the
# nuclear gradient contracted with a matrix, on the targets in
# `GRADIENT_TARGETS` only; 2, the nuclear Hessian contracted with a
# density, on `HESSIAN_TARGETS` only; 3 and 4, the third and fourth
# nuclear derivatives contracted with a tensor, on `HIGHER_ORDER_TARGETS`
# only ("A THIRD OR FOURTH DERIVATIVE CLASS").
DERIVATIVE_ORDERS = (0, 1, 2, 3, 4)

# The targets whose third and fourth derivatives are built
# (`hessian.kernel_dneri3`): `ERI3`, `SUM_mnP Gam_mnP d^n(mn|P)/dR...dR`
# over its three centres, on MMD only, low-stack only.
# `JAB` and `K` (#809): the Coulomb and exchange energies' third
# derivatives (`hessian.kernel_d3jab`, `hessian.kernel_d3kx`), at order 3
# only (`THIRD_ORDER_ONLY`).
HIGHER_ORDER_TARGETS = frozenset((Target.ERI3, Target.JAB, Target.K))

# The higher-order targets built at order 3 and not 4.
THIRD_ORDER_ONLY = frozenset((Target.JAB, Target.K))

_HIGHER_ORDER_REFUSAL = (
    "a third or fourth derivative is built for ERI3 (the three-center DF "
    "integral's, hessian.kernel_dneri3), and a third for JAB and K (the "
    "Coulomb and exchange energies', hessian.kernel_d3jab / kernel_d3kx), "
    "on the MMD engine only; this target's, at this order, is a follow-up"
)

# The targets whose first derivative is built (`felizjueves.gradient`):
# `S`, `T`, `V` (its Hellmann-Feynman term included), `JAB`, the J
# chain's bra back-transform read as the Coulomb energy's bra derivative,
# `K`, the exchange energy's bra derivative (`gradient.kernel_gk`), the
# exchange derivative matrices `KX1` and `KXC` (`hessian.kernel_kx`, d1
# only, `D1_ONLY_TARGETS`), the
# density-fitting `METRIC` and `ERI3`, and `DQ`, the ket pre-contraction
# differentiated on each ket centre, which the Coulomb Hessian's bra-ket
# term reads (`hessian.kernel_hdq`); and `F`, the fused Fock build's
# two-electron energy, `dE_J - 1/2 dE_K` in one kernel per class
# (`gradient.kernel_gf`); and `JX`, the matrix form of `JAB`'s bra
# derivative, `J1[k, m, n]` (`hessian.kernel_jx`, d1 only); and `DIPOLE`
# and `QUADRUPOLE`, `SUM_mn M_mn dMU^c_mn/dR` per component about a fixed
# origin (`gradient.kernel_gmu`); and `ERI`, the full ERI's packed
# spherical slab contracted with a weight `Gam` over one scatter pass's
# tasks, the Gamma-gather (`gradient.kernel_ggather`, #798). Each on its
# native engine (MMD; HGP for `F`),
# and `J`, `K`, `T`, `S`, `V`, `ERI3`, `METRIC`, `DIPOLE` and `QUADRUPOLE`
# on HGP too
# (`GRADIENT_OFF_NATIVE`).
GRADIENT_TARGETS = frozenset((Target.S, Target.T, Target.V, Target.JAB,
                              Target.K, Target.METRIC, Target.ERI3,
                              Target.DQ, Target.F, Target.KX1, Target.KXC,
                              Target.JX, Target.DIPOLE, Target.QUADRUPOLE,
                              Target.ERI))

# The targets that exist at d1 ONLY: a derivative matrix, whose d0 is the
# matrix itself and whose d2 nothing asks for -- the exchange derivative
# matrices (#689, d0 `Target.K`) and the Coulomb one's ip1 bra half (#688,
# d0 `Target.JAB`'s matrix).
D1_ONLY_TARGETS = frozenset((Target.KX1, Target.KXC, Target.JX))

_D1_ONLY_REFUSAL = (
    "a derivative matrix (kx1, kxc: hessian.kernel_kx; jx: "
    "hessian.kernel_jx) exists at derivative order 1 only: at d0 it is "
    "Target.K / Target.JAB's matrix itself, and no second derivative of it "
    "is asked for"
)

# The (target, engine) pairs off the native engine whose first derivative is
# built: `J` on HGP, the Coulomb energy's bra derivative over every ordered
# quartet on the Head-Gordon-Pople recurrence (`gradient.kernel_ghj`),
# `T` on HGP, the kinetic energy's gradient by Head-Gordon & Pople's split of
# the Obara-Saika recurrences (`gradient.kernel_hgt`), and `K` on HGP, the
# exchange energy's (`gradient.kernel_ghk`), `S` on HGP, the overlap
# gradient on `hgt_`'s route (`gradient.kernel_hgs`), `V` on HGP, the
# nuclear attraction's on the same route, per nucleus (`gradient.kernel_ghv`),
# `ERI3` on HGP, the three-center DF gradient (`gradient.kernel_hgeri3`),
# `METRIC` on HGP, the DF metric's (`gradient.kernel_hgmetric`), and
# `DIPOLE` on HGP, the dipole's about a fixed origin on `hmu_`'s route
# (`gradient.kernel_hgmu`), and `QUADRUPOLE` on HGP, the raw second
# moments' on `hquad_`'s (`gradient.kernel_hgquad`); and `ERI3` and
# `METRIC` on Rys, the same two DF gradients with the Rys rule and its 2D
# VRR in place of the HGP VRR (`gradient.kernel_rgeri3`,
# `gradient.kernel_rgmetric`); and `S`, `T` and `V` on Rys, the
# one-electron gradients by the Rys factorisation on the HGP twins'
# skeletons (`gradient.kernel_rys_grad`, `rgs_` / `rgt_` / `rgv_`); and `J`,
# `K` and `F` on Rys, the HGP J, K and fused F gradients with the primitive
# quartet's VRR replaced by the Rys rule and 2D VRR (`gradient.kernel_grys`).
# MMD `J` at d1 stays refused: its gradient is `JAB`'s, through the J chain.
GRADIENT_OFF_NATIVE = frozenset(((Target.J, Engine.HGP),
                                 (Target.K, Engine.HGP),
                                 (Target.T, Engine.HGP),
                                 (Target.S, Engine.HGP),
                                 (Target.V, Engine.HGP),
                                 (Target.ERI3, Engine.HGP),
                                 (Target.METRIC, Engine.HGP),
                                 (Target.DIPOLE, Engine.HGP),
                                 (Target.QUADRUPOLE, Engine.HGP),
                                 (Target.ERI3, Engine.RYS),
                                 (Target.METRIC, Engine.RYS),
                                 (Target.S, Engine.RYS),
                                 (Target.T, Engine.RYS),
                                 (Target.V, Engine.RYS),
                                 (Target.J, Engine.RYS),
                                 (Target.K, Engine.RYS),
                                 (Target.F, Engine.RYS)))

_GRADIENT_REFUSAL = (
    "a first derivative is built for S, T, V, DIPOLE, QUADRUPOLE, JAB, JX, "
    "K, KX1, KXC, METRIC, ERI3, ERI and DQ on "
    "the MMD engine, and for F, J, K, T, S, V, ERI3, METRIC, DIPOLE and "
    "QUADRUPOLE on the HGP engine, and for F, J, K, ERI3, METRIC, S, T and "
    "V on the Rys engine "
    "(felizjueves.gradient, "
    "felizjueves.hessian); this target's gradient is a follow-up"
)

# The targets whose second derivative is built (`felizjueves.hessian`):
# `JAB`, the J chain's bra back-transform read as the Coulomb energy's
# Hessian (`hessian.kernel_hjab`), the one-electron `S`, `T` and `V`
# (`hessian.kernel_h1e`, `V`'s centre-nucleus and nucleus-nucleus terms
# included), `K`, the exchange energy's Hessian (`hessian.kernel_hkx`),
# and the density-fitting `METRIC`, `SUM_PQ W_PQ d2(P|Q)/dR dR`
# (`hessian.kernel_d2metric`), and `ERI3`, `SUM_mnP M_mnP d2(mn|P)/dR dR`
# (`hessian.kernel_d2eri3`), and `DIPOLE` and `QUADRUPOLE`, `SUM_mn M_mn
# d2MU^c_mn/dR dR` per component about a fixed origin
# (`hessian.kernel_d2mu`), each on MMD, the two moments, `S`, `T`, `V`,
# `METRIC` and `ERI3` on HGP too (`HESSIAN_OFF_NATIVE`); and `F`, the fused
# Fock build's two-electron energy `E_J - 1/2 E_K`, on its native HGP engine
# (`hessian.kernel_hgp2`, `d2f_`); and `DQ`, the ket pre-contraction
# differentiated twice on the ket's centres, which the d3 `JAB`'s
# bra-ket-ket term reads (`hessian.kernel_d2dq`, #809).
HESSIAN_TARGETS = frozenset((Target.JAB, Target.S, Target.T, Target.V,
                             Target.K, Target.METRIC, Target.ERI3,
                             Target.DIPOLE, Target.QUADRUPOLE, Target.F,
                             Target.DQ))

# The (target, engine) pairs off the native engine whose second derivative
# is built: `DIPOLE` and `QUADRUPOLE` on HGP, the moments' Hessians about a
# fixed origin on `hgmu_` / `hgquad_`'s route, the derivative rule applied
# twice over six contracted tables (`hessian.kernel_hd2mu`); the
# one-electron `S`, `T` and `V` on HGP (`hessian.kernel_hgd2`: the rule
# applied twice on the HGP one-electron route of `gradient.kernel_hgs` /
# `kernel_hgt` / `kernel_ghv`); the density-fitting `METRIC` and `ERI3` on
# HGP, the Cartesian rule applied twice on the HGP VRR (and, for `ERI3`,
# the bra HRR): `hessian.kernel_hgd2metric`, `hessian.kernel_hgd2eri3`; and
# `J` and `K` on HGP, the Coulomb and exchange energies' Hessians by `gf_`'s
# mapping differentiated twice on all four centres (`hessian.kernel_hgp2`,
# `d2hj_` / `d2hk_`; the F kernel with its weights split). MMD `J` at d2
# stays refused: its Hessian is `JAB`'s.
HESSIAN_OFF_NATIVE = frozenset(((Target.DIPOLE, Engine.HGP),
                                (Target.QUADRUPOLE, Engine.HGP),
                                (Target.S, Engine.HGP),
                                (Target.T, Engine.HGP),
                                (Target.V, Engine.HGP),
                                (Target.METRIC, Engine.HGP),
                                (Target.ERI3, Engine.HGP),
                                (Target.J, Engine.HGP),
                                (Target.K, Engine.HGP)))

_HESSIAN_REFUSAL = (
    "a second derivative is built for JAB (the Coulomb energy's Hessian), "
    "S, T, V (the one-electron Hessians), K (the exchange energy's), "
    "METRIC (the DF metric's), ERI3 (the three-center DF integral's) and "
    "DIPOLE, QUADRUPOLE (the moments' about a fixed origin) and DQ (the "
    "ket densities' second derivative) on the MMD engine, DIPOLE, "
    "QUADRUPOLE, S, T, V, METRIC and ERI3 on the "
    "HGP engine too, and F, J and K (the two-electron energies') on the HGP "
    "engine "
    "(felizjueves.hessian); this target's Hessian is a follow-up"
)


def is_batch_count(n: object) -> bool:
    """1, or a positive multiple of 3 ([JEngine, v2, §5])."""
    return type(n) is int and (n == 1 or (n > 0 and n % 3 == 0))


@dataclass(frozen=True)
class Spec:
    operator: Operator
    derivative_order: int
    # (l1, l2 | l3, l4) for `Target.J`: the angular momentum of each of the
    # four shells; (la, lc | lb, ld) for `Target.K` -- the Hermite pairing,
    # bra first, NOT the AO order (la, lb, lc, ld); (la, lb | lc, ld) for
    # `Target.F` -- the AO order, NOT K's pairing; (la, lb) for a pair
    # target; (la, lb, lP) for `Target.ERI3`, an AO pair and one aux shell
    # (`AM_LENGTH`).
    am: tuple[int, int, int, int] | tuple[int, int, int] | tuple[int, int]
    target: Target
    # Named departures from the paper, sorted and unique. () is the literal
    # [JEngine] reconstruction. A kernel-body lever (`levers.VOCABULARY`)
    # must be legal on `target` (#337).
    levers: tuple[str, ...] = ()
    # 1, or a multiple of 3: finer splits break the three-way symmetry
    # ([JEngine, v2, §5]).
    n_batches: int = 1
    # The recurrence (#401). None, the default, resolves to the target's
    # native engine (`NATIVE_ENGINE`), so after construction it is always an
    # `Engine`; the key spells it only when it is not the native one.
    engine: Engine | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.operator, Operator):
            raise ValueError(f"operator {self.operator!r} is not an Operator")
        if not isinstance(self.target, Target):
            raise ValueError(f"target {self.target!r} is not a Target")
        if self.engine is None:
            object.__setattr__(self, "engine", NATIVE_ENGINE[self.target])
        if self.operator in F12_OPERATORS:
            if self.target not in F12_TARGETS:
                raise ValueError(
                    f"operator {self.operator} on target {self.target}: "
                    f"{_F12_TARGET_REFUSAL}")
            if self.derivative_order != 0:
                raise ValueError(
                    f"operator {self.operator} at derivative order "
                    f"{self.derivative_order!r}: {_F12_ORDER_REFUSAL}")
            if self.engine not in F12_ENGINES:
                raise ValueError(
                    f"operator {self.operator} on engine {self.engine}: "
                    f"{_F12_ENGINE_REFUSAL}")
        elif self.operator is not OPERATOR_OF[self.target]:
            raise ValueError(
                f"target {self.target} is built from operator "
                f"{OPERATOR_OF[self.target]}, not {self.operator}"
            )
        if not isinstance(self.engine, Engine):
            raise ValueError(f"engine {self.engine!r} is not an Engine")
        why = _ENGINE_REFUSAL.get((self.target, self.engine))
        if why is not None:
            raise ValueError(
                f"engine {self.engine} on target {self.target}: {why}")
        if (
            type(self.derivative_order) is not int
            or self.derivative_order not in DERIVATIVE_ORDERS
        ):
            raise ValueError(
                f"derivative order {self.derivative_order!r} not in "
                f"{DERIVATIVE_ORDERS}"
            )
        if (self.target in D1_ONLY_TARGETS
                and self.derivative_order != 1):
            raise ValueError(
                f"derivative order {self.derivative_order} on target "
                f"{self.target_slot}: {_D1_ONLY_REFUSAL}")
        if self.derivative_order == 1 and (
            self.target not in GRADIENT_TARGETS
            or self.engine is not NATIVE_ENGINE[self.target]
        ) and (self.target, self.engine) not in GRADIENT_OFF_NATIVE:
            raise ValueError(
                f"derivative order {self.derivative_order} on target "
                f"{self.target_slot}: {_GRADIENT_REFUSAL}")
        if self.derivative_order == 2 and (
            self.target not in HESSIAN_TARGETS
            or self.engine is not NATIVE_ENGINE[self.target]
        ) and (self.target, self.engine) not in HESSIAN_OFF_NATIVE:
            raise ValueError(
                f"derivative order {self.derivative_order} on target "
                f"{self.target_slot}: {_HESSIAN_REFUSAL}")
        if self.derivative_order >= 3 and (
            self.target not in HIGHER_ORDER_TARGETS
            or self.engine is not NATIVE_ENGINE[self.target]
            or (self.derivative_order > 3
                and self.target in THIRD_ORDER_ONLY)
        ):
            raise ValueError(
                f"derivative order {self.derivative_order} on target "
                f"{self.target_slot}: {_HIGHER_ORDER_REFUSAL}")
        if len(self.am) not in (2, 3, 4) or not all(
            type(x) is int and x >= 0 for x in self.am
        ):
            raise ValueError(
                f"am {self.am!r} is not two, three or four non-negative ints")
        want = AM_LENGTH[self.target]
        if len(self.am) != want:
            shape = _SHAPE[want]
            hermite = (
                " in Hermite order (la, lc | lb, ld)"
                if self.target is Target.K
                else " in AO order (la, lb | lc, ld)"
                if self.target is Target.F
                else " (la, lb | lP), an AO pair and one aux shell"
                if self.target is Target.ERI3 else ""
            )
            raise ValueError(
                f"target {self.target} takes a {shape} class ({want} shells)"
                f"{hermite}, "
                f"not am {self.am!r}"
            )
        if not all(isinstance(lever, str) and lever for lever in self.levers):
            raise ValueError(f"levers {self.levers!r} must be non-empty strings")
        if tuple(sorted(set(self.levers))) != self.levers:
            raise ValueError(f"levers {self.levers!r} must be sorted and unique")
        for lever in self.levers:
            why = _levers.refusal(self.target_slot, lever)
            if why is not None:
                raise ValueError(
                    f"lever {lever!r} on target {self.target_slot}: {why}")
            why = _levers.order_refusal(lever, self.derivative_order)
            if why is not None:
                raise ValueError(
                    f"lever {lever!r} at derivative order "
                    f"{self.derivative_order}: {why}")
        if not is_batch_count(self.n_batches):
            raise ValueError(
                f"n_batches {self.n_batches!r} is neither 1 nor a positive "
                "multiple of 3"
            )
        if self.target is Target.F and self.n_batches != 1:
            raise ValueError(
                f"n_batches {self.n_batches!r} for target {self.target}: "
                f"{_F_BATCH_REFUSAL}"
            )
        if (self.target in (Target.ERI, Target.ERI_DENSE)
                and self.n_batches != 1):
            raise ValueError(
                f"n_batches {self.n_batches!r} for target {self.target}: "
                f"{_ERI_BATCH_REFUSAL}"
            )
        if want in (2, 3) and self.n_batches != 1:
            raise ValueError(
                f"n_batches {self.n_batches!r} for {_SHAPE[want]} target "
                f"{self.target}: "
                f"{_PAIR_BATCH_REFUSAL[self.target]}"
            )

    @property
    def target_slot(self) -> str:
        """The key's target segment (#401): the target's slot, plus
        ``.<engine>`` when the engine is not the target's native one --
        ``j``, ``f``, ``j.hgp``, ``k.hgp``. Kernel-body lever legality is
        per slot (`levers.SLOTS`)."""
        if self.engine is NATIVE_ENGINE[self.target]:
            return self.target.value
        return f"{self.target.value}.{self.engine.value}"

    @property
    def total_am(self) -> int:
        """The sum of `am`, a quartet's or a pair's alike.

        For a quartet (`Target.J`) this is L, the row the Spec indexes in
        [JEngine] Tables 1-3. A PAIR class (`Target.DQ`, `Target.JAB`,
        and the one-electron `Target.S`, `T`, `V`) indexes
        NO published table row: its sum is la + lb, one pair's Hermite
        order, and must never be scored against a [JEngine] table.

        A K quartet (`Target.K`, `am = (la, lc, lb, ld)`) indexes the SAME
        Tables 1-3 row as the J quartet with the same `am`: L is the sum
        either way. The pairing is what differs -- K pairs (a, c) and
        (b, d), so the AO order (la, lb, lc, ld) has the same L but a
        different (lp, lq) split whenever lb != lc, and the sum alone cannot
        catch that mistake.

        An F quartet (`Target.F`, `am = (la, lb, lc, ld)`, the AO order)
        indexes NO [JEngine] table row: an HGP class has no Hermite targets,
        so its sum names no Tables 1-3 row, and it must never be scored
        against one. The plan layer, which keys on this sum, refuses an F
        spec (`plan.dag.refuse_hgp`).

        A METRIC pair (`Target.METRIC`, `am = (lP, lQ)`) sums to lP + lQ,
        the L of the `Target.J` quartet `(lP 0|lQ 0)` whose recurrence it
        runs; the pair key itself still indexes NO table row.

        An ERI3 triple (`Target.ERI3`, `am = (la, lb, lP)`) sums to
        la + lb + lP, the L of the `Target.J` quartet `(la lb|lP 0)` whose
        recurrence it runs; the triple key itself indexes NO table row.
        """
        return sum(self.am)

    def key(self) -> str:
        """E.g. ``coulomb/d0/(4,4|4,4)/b1/j/literal``.

        A pair class spells ``coulomb/d0/(2,1)/b1/dq/literal`` -- no ``|``,
        so it cannot collide with a quartet's; a one-electron class spells
        ``overlap/d0/(2,1)/b1/s/literal``. A quartet key is
        byte-identical to the one before #150: it is the join key of every
        measured row. An F class spells ``coulomb/d0/(2,1|1,0)/b1/f/literal``
        -- the AO order, target slot ``f`` (#272). An ERI3 triple spells
        ``coulomb/d0/(2,1|3)/b1/eri3/literal`` -- the bra pair, ``|``, the
        one aux shell (#441). A non-native engine suffixes the target slot:
        ``coulomb/d0/(1,1|1,0)/b1/j.hgp/literal`` (#401, `target_slot`).
        """
        if len(self.am) == 4:
            l1, l2, l3, l4 = self.am
            cls = f"({l1},{l2}|{l3},{l4})"
        elif len(self.am) == 3:
            la, lb, lp = self.am
            cls = f"({la},{lb}|{lp})"
        else:
            la, lb = self.am
            cls = f"({la},{lb})"
        levers = "+".join(self.levers) or "literal"
        return (
            f"{self.operator}/d{self.derivative_order}/{cls}/"
            f"b{self.n_batches}/{self.target_slot}/{levers}"
        )

    def kernel_body_levers(self) -> tuple[str, ...]:
        """The levers a kernel BUILDER reads (`levers.VOCABULARY`, #337), in
        key order; the rest belong to the plan or to lowering."""
        return _levers.split(self.levers)[0]

    def without_kernel_body_levers(self) -> Spec:
        """This spec as the plan layer must see it: its kernel-body levers
        removed (the plan refuses any lever it does not own), every other
        field kept. `self` itself when it carries none (#337)."""
        body, rest = _levers.split(self.levers)
        if not body:
            return self
        return Spec(self.operator, self.derivative_order, self.am,
                    self.target, rest, self.n_batches, self.engine)


def lever_provenance(name: str) -> str:
    """The provenance line a builder records for kernel-body lever `name`
    (`levers.provenance`, re-exported so a builder reads the vocabulary
    through the key it already depends on)."""
    return _levers.provenance(name)
