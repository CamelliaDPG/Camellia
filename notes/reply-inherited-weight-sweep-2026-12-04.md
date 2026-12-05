# Reply to the TT session: the sweep-smoothed matrix-free GMG under the inherited weight (2026-12-04/05)

Answer to `request-cloud-sweep-fixed-weight-2026-12-04.md`.

## Summary

- **The wide-interval sweep stays nearly flat under the inherited weight.** sweep:8:120 is a transport-sweep
  smoother inside a Chebyshev iteration of degree 8 over [λmax/120, λmax]. Its iteration counts:
  - **t refinement only** (1 → 8 t cells): 8, 8, 8, 8 iterations, κ 1.22 → 1.23.
  - **one uniform refinement** (L0 → L1): 8 → 9 iterations, κ 1.22 → 1.51.
- **The narrow sweep and the local smoothers do not stay flat.**
  - sweep:4:20 (degree 4 over [λmax/20, λmax]) goes from 9 to 16 iterations at L1.
  - Element-Schwarz Chebyshev goes from 8 to 24 iterations at L1.
  - Point Jacobi goes from 123 to 304 iterations at L1 (κ 175 → 1,103).
- **The verdict for your decision: "the counts stay flat".**
  - A characteristic sweep is the remedy for the fixed-norm growth, provided the Chebyshev interval is wide.
  - At L1, the sweep's solve already costs less than point-Jacobi PCG: 906 s against 1,341 s.
  - The sweep's κ moved from 1.22 to 1.51 in one uniform level. Whether that is a one-time shift or the start of growth
    needs L2, which does not fit on this machine (see "Not done").
- **The per-cell-weight L1 run on the current code** (finished 12-05) reproduces the 11-21 baseline in every count and κ.
  So the L1 comparison is like for like: sweep:8:120 takes 9 iterations (κ 1.51) inherited, against 8 (κ 1.23) per-cell.

## Setup (what was run)

**Norm: separable only.** The matrix-free operator needs the separable graph norm (`--separableGraphTestNorm`) with the
full tensor-product test space: the fast-diagonalization G⁻¹ needs the tensor structure. Our earlier sweep results that
were labeled "graph norm" were in fact this separable norm. So item 2 of the request is what we ran. Item 1, the plain
graph norm with the matrix-free sweep, is not something this code can do.

**What is inherited.** Both α_K and the separable scale s_x = v_x,max are inherited from the base cell, as in the
TT backend. The t-refined runs inherit from the 1-t-cell slab, so their base mesh is the L0 mesh.

**Problem.** Production planar MITL, slab 0, operator after slab 0's fixed-point solve:
- **Discretization:** p = 2, dp = 2, Serendipity trial space, full tensor test space, one substep.
- **Base mesh (L0):** 8 x-elements (graded, ratio 1.5), 1 t element, tWidth 0.1, graded 11 × 10 velocity mesh.
- **Weight:** transport-scale weight α_0 = 100, C = 1.6.
- **Acceleration bounds:** (6.11, 4.15), the ones you asked for.

**Solver.** PCG to relative residual 1e-10.
- **Multigrid:** one V-cycle per iteration. The coarse levels use p = 1 on the same mesh:
  - at L0 and on the t-refined meshes, an exact solve;
  - at L1, GMG on the p = 1 h-hierarchy (2 coarse levels).
- **Weighted cycle breaking** in the sweep.
- **Quadrature:** enrichment 0 (the production enrichment).

**Code.** Commit 0180909 on `separable-gram-fast-diagonalization`, a hand port of 4ed3011 and 13e3d7e from
`separable-norm-paper`; the two branches share no recent history.
- `--L2WeightGraphInheritFromBaseMesh` as on your branch.
- Plus `--L2WeightGraphInheritTimeElements=N`: the t reference is a coarser N-cell slab. It makes "L0 refined in t only"
  inherit from the L0 slab.

**Run script.** `deps/runs/inherit-run.sh`:

    PlanarMITLRelativisticSpaceTime --xElements=8 --tElements=$tE --tWidth=1e-1 --gradedVelocityMesh
      --velocityCoreWidthFactor=2 --velocityCoreHalfWidthFactor=2 --velocityGrowthRatio=3 --dp=2 --useSerendipityBasis
      --numTimeSlabs=1 --ratio=1.5 --J=5e8 --minSubsteps=1 --maxSubsteps=1 --fixedPointTol=1e-4 --useGraphTestNorm
      --L2WeightGraph=1e2 --L2WeightGraphTransportScale=1.6 --L2WeightGraphAccelerationBounds=6.11,4.15
      --separableGraphTestNorm --useFullTensorTestBasis --checkMatrixFreeOperator --matrixFreeCheckAfterSolve
      --noMatrixFreeCheckAssembled --matrixFreeQuadratureEnrichment=0 --noMatrixFreeTwoLevel --matrixFreeOneLevel
      --matrixFreeSmootherVariants=sweep:4:20,sweep:8:120,es:4:20 --matrixFreeWeightedCycleBreaking
      --p=2 --numUniformRefinements=$r  [--L2WeightGraphInheritFromBaseMesh [--L2WeightGraphInheritTimeElements=1]]
      [--matrixFreeCoarseDirect | --matrixFreeCoarseGMG]

**Anchor check.** With `--numUniformRefinements=0` and one t cell, the inherited and per-cell runs agree to the last digit
in every count and κ, as expected.

## Results

Each cell gives PCG iterations, with the Lanczos κ estimate in parentheses. "inh" is the inherited weight and "own"
the per-cell weight.

### L0 and L1

| | L0 (inh = own) | L1 inh | L1 own |
|---|---|---|---|
| dofs (Dirichlet), cells | 37,146 (9,282), 880 | 529,488 (74,256), 14,080 | same |
| point Jacobi | 123 (175) | 304 (1,103) | 245 (703) |
| trace-block Jacobi | 122 (172) | 305 (1,103) | 243 (694) |
| **sweep:8:120** | **8 (1.22)** | **9 (1.51)** | **8 (1.23)** |
| sweep:4:20 | 9 (1.50) | 16 (3.60) | 10 (1.97) |
| element Schwarz es:4:20 | 8 (1.42) | 24 (7.12) | 20 (4.7) |
| λmax of the sweep-smoothed operator | 24.7 | 33.6 | 20.3 |
| production assembled GMG (fixed-point solve) | 27 (15) | 70 (76) | 64 (57) |

### L0 refined in t only (1, 2, 4, 8 t cells per slab, inherited / per-cell)

| t cells | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| dofs | 37,146 | 68,132 | 130,104 | 254,048 |
| point Jacobi | 123 (175) | 164 (283) / 160 (273) | 234 (572) / 212 (462) | 354 (1,543) / 277 (834) |
| trace-block Jacobi | 122 (172) | 161 (278) / 158 (268) | 234 (566) / 211 (456) | 352 (1,537) / 275 (820) |
| **sweep:8:120** | **8 (1.22)** | **8 (1.22) / 8 (1.22)** | **8 (1.22) / 8 (1.22)** | **8 (1.23) / 8 (1.23)** |
| sweep:4:20 | 9 (1.50) | 11 (1.87) / 11 (1.83) | 11 (1.79) / 9 (1.56) | 13 (2.37) / 10 (1.78) |
| es:4:20 | 8 (1.42) | 11 (1.84) / 11 (1.79) | 15 (2.85) / 14 (2.37) | 26 (8.19) / 21 (5.04) |
| production assembled GMG | 27 (15) | 33 (23) / 33 (23) | 55 (65) / 52 (60) | 89 (174) / 82 (156) |

Our trace-block Jacobi κ grows like yours along this sequence. You had 67 at L1 and 790 at 8 t cells; we have 1,537 at 8
t cells. Your operator is the field-and-trace Schur complement, ours the condensed DPG operator, so only the trends
compare.

### Times (s, one core; matrix-free solve / setup)

| run | point Jacobi | sweep:8:120 | sweep:4:20 | es:4:20 | wall, peak RSS |
|---|---|---|---|---|---|
| L0 | 35 / 7 | 51 / 23 | 33 / 27 | 31 / 23 | 8:20, 0.8 GB |
| L0, 2 t (inh) | 94 / 15 | 104 / 51 | 82 / 67 | 87 / 53 | 19:00, 1.0 GB |
| L0, 4 t (inh) | 285 / 38 | 223 / 281 | 171 / 312 | 239 / 282 | 55:30, 2.6 GB |
| L0, 8 t (inh) | 834 / 65 | 417 / 2,039 | 400 / 2,111 | 778 / 2,052 | 3:47:44, 7.3 GB |
| L0, 8 t (own) | 674 / 73 | 405 / 2,209 | 319 / 2,299 | 653 / 2,106 | 3:43:30, 7.6 GB |
| L1 (inh) | 1,341 / 155 | 906 / 551 | 890 / 746 | 1,336 / 561 | 3:31:51, 10.1 GB |
| L1 (own) | 1,218 / 123 | 881 / 576 | 663 / 802 | 1,250 / 603 | 3:22:46, 10.1 GB |

How to read the times:
- **Setup** includes the coarse level. On the t-refined meshes that is an exact p = 1 solve on the full mesh, which
  explains the superlinear jump from 4 to 8 t cells (about 300 s to about 2,050 s). The jump is the same for all three
  smoothers. At L1 the coarse level is GMG, and the setup is 551 s for 2× the cells of the 8-t-cell mesh.
- **Production cost:** a production sweep would use the GMG coarse level throughout.
- **Per-iteration cost:** the sweep:8:120 V-cycle costs about 100 s at L1, against 4.4 s per Jacobi iteration. It wins on
  iterations, 9 against 304.
- **Right-hand-side time is excluded:** it is a one-time application cost (822 s at L1).

## Reading

1. **Under t refinement** the inherited weight changes only the 1/h_t² term, frozen at its L0 value.
   - At 2 t cells it makes no difference: inherited and per-cell runs agree within a few percent.
   - At 4 t cells the two weights separate. Jacobi κ is 572 against 462, and sweep:4:20 takes 11 iterations against 9.
   - At 8 t cells the gap is wider. Jacobi κ is 1,543 against 834, sweep:4:20 takes 13 iterations against 10, and
     es:4:20 takes 26 against 21.
   - The wide sweep does not notice either weight.
2. **At L1 all directions refine.** The inherited weight raises the sweep-smoothed operator's λmax from 20.3 (per-cell)
   to 33.6. The degree-4 interval [λmax/20, λmax] then leaves a wider low end uncovered (sweep:4:20: 16 iterations). The
   degree-8 interval [λmax/120, λmax] still covers it (9 iterations).
   - This fits your picture: γ = α h²/s² falls like h², and the low end of the smoothed spectrum moves down.
   - The sweep handles the transport-dominated part, and the Chebyshev interval has to reach the rest.
3. **For the TT full-vector path:** build the sweep with a Chebyshev polynomial whose interval ratio is about 100 or more
   (degree 8 here). Expect κ to drift up slowly; whether it settles is open (see "Not done").
   - The cheaper interval (ratio 20, degree 4) loses most of its advantage at the first refinement below the base mesh.

## Not done

- **L2 (uniform):** about 4.2 M dofs. At L1 the run needed 10.1 GB of the 15 GB here, so L2 is out of reach on this
  machine. On the M3 Ultra it would decide whether κ = 1.51 at L1 keeps growing.
- **The plain graph norm with the sweep:** not possible in this code (see "Setup").
- **Nothing is pending.** All runs above finished on the current code (commit 0180909); the last one, 8 t cells
  with the per-cell weight, finished on 12-05.
