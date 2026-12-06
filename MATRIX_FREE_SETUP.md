# Matrix-free DPG for planar MITL: setup, runs, code map and results

Written 2026-12-06 by the cloud session that built this code (branch `separable-gram-fast-diagonalization`). It is
for a session that will continue on a local machine and starts with only the repository. You are assumed to know
Camellia and DPG, but not this code or its history.

- **Where this file lives:** at the top of branch `separable-gram-fast-diagonalization`, not on `master` or
  `development-2.0`. That branch holds all the code, the notes and the results described here.
- **Run scripts and small logs:** `drivers/papers/RelativisticVlasovSpaceTime/matrix-free-results/`. The run-script
  paths in this note are relative to its `runs/` subdirectory.
- **Detailed notes:** `notes/`; Section 4 lists the ones that are still current.

Contents:

0. Branches and commits
1. Build
2. Run
3. Code map
4. Results
5. Known issues and limits
6. Open tasks
7. Answers to the TT auditor's two questions
8. What the code supports for porting the TT session's band refinement

---

## 0. Branches and commits

| branch | commit | what |
|---|---|---|
| `separable-gram-fast-diagonalization` | see the last line of this section | **all matrix-free work**, this note, the results directory |
| `anisotropic-refinement` | 304d9cf (origin) | the base this branch grew from (at c070e37); another session works there. Our only commit there (87d862d, a heap-overrun fix in `SeparableTensorIP`) is in it. |
| `316-tensor-native-mesh-for-planar-mitl-and-more` | a392b37 (origin) | older base; holds the same fix (cc88006) |
| `separable-norm-paper` | 4917bf1 (origin) | the TT session's branch. Its inherited-weight commits 4ed3011 and 13e3d7e were **ported by hand** to our branch as 0180909: the two branches share no recent history (merge base d4959cb). |

Nothing is unpushed. There are no separate run or result branches: results are committed on the main work branch.

Final commit of `separable-gram-fast-diagonalization`: given in the session's last message, and in the commit that
adds this file.

---

## 1. Build

### What was used

- **Machine:** Ubuntu 24.04.5, x86_64, a 4-core Xeon VM with 15 GB of RAM (cgroup limit, no swap).
- **Compilers:** GCC 13.3.0 through Open MPI 4.1.6 wrappers (`mpicc`, `mpicxx`).
- **Build tools:** CMake 3.28.3 and Ninja 1.11.1.
- **System packages (Ubuntu):** `libopenmpi-dev` 4.1.6, `libhdf5-openmpi-dev` 1.10.10, `libopenblas-dev` 0.3.26 (with
  the reference `libblas-dev` and `liblapack-dev` 3.12 installed alongside), `ninja-build`, `cmake`.
- **Trilinos:** commit c4e1b93 of github.com/trilinos/Trilinos (2024-12-20, "Merge Pull Request #13688 from
  .../master_merge_20241220"), version string 16.1.0-dev, checked out detached and unpatched.
  - **Kokkos backend:** Serial only, no OpenMP or CUDA. Nothing in the matrix-free code is threaded.
  - **Packages:** Amesos, Amesos2, Belos, Epetra, EpetraExt (with HDF5), Ifpack, Ifpack2, Intrepid, Intrepid2, Kokkos,
    ML, Shards, Teuchos, Tpetra, Zoltan.

### Configure lines

The exact scripts are in `matrix-free-results/trilinos-configure.sh` and `matrix-free-results/camellia-configure.sh`.
They are CPU-only variants of `build/elcap/trilinos-do-configure-tuolumne` and `build/elcap/camellia-do-configure`.

Trilinos, essentials:

    cmake -G Ninja -D BUILD_SHARED_LIBS=ON -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_FLAGS="-O1" \
      -D CMAKE_INSTALL_PREFIX=$PREFIX/trilinos -D CMAKE_C_COMPILER=mpicc -D CMAKE_CXX_COMPILER=mpicxx \
      -D TPL_ENABLE_MPI=ON -D TPL_ENABLE_BLAS=ON -D TPL_ENABLE_LAPACK=ON -D TPL_ENABLE_DLlib=ON -D TPL_ENABLE_HDF5=ON \
      -D HDF5_INCLUDE_DIRS=/usr/include/hdf5/openmpi -D HDF5_LIBRARY_DIRS=/usr/lib/x86_64-linux-gnu/hdf5/openmpi \
      -D TPL_HDF5_INCLUDE_DIRS=/usr/include/hdf5/openmpi \
      -D TPL_HDF5_LIBRARIES=/usr/lib/x86_64-linux-gnu/hdf5/openmpi/libhdf5.so \
      -D Trilinos_ENABLE_ALL_PACKAGES=OFF -D Trilinos_ENABLE_ALL_OPTIONAL_PACKAGES=OFF \
      -D Trilinos_ENABLE_EXPLICIT_INSTANTIATION=ON -D Trilinos_ENABLE_TESTS=OFF -D Trilinos_ENABLE_EXAMPLES=OFF \
      -D Trilinos_ENABLE_Fortran=OFF -D Trilinos_ENABLE_OpenMP=OFF -D Kokkos_ENABLE_SERIAL=ON \
      -D Trilinos_ENABLE_{Amesos,Amesos2,Belos,Epetra,EpetraExt,Ifpack,Ifpack2,Intrepid,Intrepid2,Kokkos,ML,Shards,Teuchos,Tpetra,Zoltan}=ON \
      -D EpetraExt_ENABLE_HDF5=ON -D Intrepid2_ENABLE_DEBUG_INF_CHECK=OFF \
      -D Trilinos_ASSERT_MISSING_PACKAGES=OFF -D Trilinos_IGNORE_MISSING_EXTRA_REPOSITORIES=ON \
      -D Trilinos_SHOW_DEPRECATED_WARNINGS=OFF \
      -B trilinos-build -S trilinos-src
    ninja -C trilinos-build install

(Expand the brace list by hand: one `-D Trilinos_ENABLE_<pkg>=ON` per package.)

Camellia:

    cmake -G Ninja -D BUILD_SHARED_LIBS=ON -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_FLAGS="-O1" \
      -D CMAKE_C_COMPILER=mpicc -D CMAKE_CXX_COMPILER=mpicxx -D CMAKE_CXX_EXTENSIONS=OFF \
      -D CMAKE_EXPORT_COMPILE_COMMANDS=ON -D TRILINOS_PATH=$PREFIX/trilinos \
      -D HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/openmpi -D HDF5_INCLUDE_DIRS=/usr/include/hdf5/openmpi \
      -B camellia-build -S camellia
    ninja -C camellia-build PlanarMITLRelativisticSpaceTime

What is custom:

- **Optimization flags:** `CMAKE_CXX_FLAGS="-O1"` together with the Release type gives `-O1 -O3 -DNDEBUG`. The last
  flag wins, so all timings here are **-O3**. Check `compile_commands.json` if in doubt.
- **No patches** to Trilinos or Camellia's CMake. No environment variables, except `OMP_NUM_THREADS=1` at run time,
  which is harmless with a Serial build.
- **On macOS or aarch64 Linux:** use the `build/macos/*` scripts for Homebrew or MPI paths, or the Spack recipes in
  `build/spack-based`. Only the Trilinos package list and the Serial Kokkos backend above matter for this code. A
  threaded Kokkos backend should work but has never been tried.

### Targets and build times

The times below are with 4 cores.

- **Trilinos:** about 1 hour (`ninja -j4`). Our first build stopped partway (a session limit) and was resumed; nothing
  failed.
- **Camellia:** the library and the driver take about 1 hour at `-j2`. After that, one driver file takes about 40 s
  (`ninja PlanarMITLRelativisticSpaceTime`).
- **What to build:**
  - `PlanarMITLRelativisticSpaceTime`: the driver, which pulls in the `Camellia` library.
  - `runTensorTests`: the matrix-free infrastructure unit tests.
  - `runTests`: the full unit-test suite. It is large and slow to compile. We built only the files we needed, with
    `matrix-free-results/build-and-test-v2.sh`, which compiles `SeparableTensorIPTests.cpp` and
    `BoxCellDPGOperatorTests.cpp` against the library and links a small test binary. Use `runTests` if you have the
    time.

### What was painful

- **Memory:** in a 15 GB container, never run two large jobs at once. L1 needs about 10 GB and the 8-t-cell L0 run
  7.5 GB. One L1 run was OOM-killed next to an 8-t-cell run. The cgroup killer gives no warning, so the log simply
  ends; look for `exit 137`.
- **Shallow clones:** a shallow clone of Camellia makes `git merge-base` fail ("unrelated histories"). Fetch with
  `--deepen` or a full clone before merging branches.
- **Repository URL:** GitHub prints "This repository moved"; the new URL is https://github.com/CamelliaDPG/Camellia.
  Pushes to the old URL still work.

---

## 2. Run

Everything matrix-free runs as a **check inside the production driver**:
1. The driver solves a slab with the production assembled solver: Belos PCG with Camellia's GMG.
2. It then builds the matrix-free operator for that slab's Vlasov system, with the current fields, and runs PCG
   solves with the requested preconditioners.

The matrix-free solver is **not** wired into `VlasovSpaceTimeFormulation::solve()`; see Section 6.

### The run script

`runs/inherit-run.sh label r tElements "extra options"` runs the driver from the build directory and writes
`runs/inherit/<label>.txt`. With the paths adjusted, it is:

    OMP_NUM_THREADS=1 ./PlanarMITLRelativisticSpaceTime \
      --xElements=8 --tElements=$tE --tWidth=1e-1 --gradedVelocityMesh --velocityCoreWidthFactor=2 \
      --velocityCoreHalfWidthFactor=2 --velocityGrowthRatio=3 --dp=2 --useSerendipityBasis --numTimeSlabs=1 \
      --ratio=1.5 --J=5e8 --minSubsteps=1 --maxSubsteps=1 --fixedPointTol=1e-4 \
      --useGraphTestNorm --L2WeightGraph=1e2 --L2WeightGraphTransportScale=1.6 \
      --L2WeightGraphAccelerationBounds=6.11,4.15 \
      --separableGraphTestNorm --useFullTensorTestBasis --solutionOutputFrequency=0 --outputDir=<dir> \
      --checkMatrixFreeOperator --matrixFreeCheckAfterSolve --noMatrixFreeCheckAssembled \
      --matrixFreeQuadratureEnrichment=0 --noMatrixFreeTwoLevel --matrixFreeOneLevel \
      --matrixFreeSmootherVariants=sweep:4:20,sweep:8:120,es:4:20 --matrixFreeWeightedCycleBreaking \
      --p=2 --numUniformRefinements=$r  <extra>

### The three runs asked for

| run | r | tElements | extra | wall, peak RSS (here) |
|---|---|---|---|---|
| **L0 anchor** | 0 | 1 | `--matrixFreeCoarseDirect` (add `--L2WeightGraphInheritFromBaseMesh` for the same result) | 8 min, 0.8 GB |
| **L1, inherited weight** | 1 | 1 | `--L2WeightGraphInheritFromBaseMesh --matrixFreeCoarseGMG` | 3 h 32 min, 10.1 GB |
| **L1, per-cell weight** | 1 | 1 | `--matrixFreeCoarseGMG` | 3 h 23 min, 10.1 GB |
| **t-refined, inherited** | 0 | 2, 4, 8 | `--L2WeightGraphInheritFromBaseMesh --L2WeightGraphInheritTimeElements=1 --matrixFreeCoarseDirect` | 19 min / 55 min / 3 h 48 min; 1.0 / 2.6 / 7.3 GB |
| **t-refined, per-cell** | 0 | 2, 4, 8 | `--matrixFreeCoarseDirect` | about the same |

Two notes on these runs:
- **L1 is a refinement of L0:** L1 = `--numUniformRefinements=1` refines every direction of the L0 base mesh once
  (14,080 cells). The t-refined runs instead use a finer base mesh with 2, 4 or 8 t elements and no refinement.
- **The t-refined inheritance:** `--L2WeightGraphInheritTimeElements=1` makes them inherit the weight from the 1-t-cell
  slab, the L0 mesh.

### Expected output of the L0 anchor (to verify a build)

    numVlasovDofs = 37146; setting useGeometricMultigrid to true.
    Iter    27, [ 1] :    8.704806e-10          <- production GMG-PCG, Condition number estimate: 15.1352
    space-charge-limited emission: substep 1, E(0) = 1.14828 (-0.586768 E0), n_emit = 1 n0 -> 0.5 n0, dE(0)/dn = 0 per n0
    checkMatrixFreeOperator: cell 0 trial dofs 61 (f: 1 x 5 (degree 1) \widehat{t}_n: 8 x 7 (degree 2) ), test dofs 625
    checkMatrixFreeOperator: 37146 dofs (9282 Dirichlet), 880 cells; PCG to relative residual 1e-10 (right-hand side 28.856 s):
      point Jacobi:       123 iterations, kappa ~ 175.124 (lambda in [0.0201101, 3.52174]), 34.7213 s (setup 7.30724 s)
      trace-block Jacobi: 122 iterations, kappa ~ 171.539 (lambda in [0.0204092, 3.50097]), 33.7179 s (setup 6.51887 s)
      multigrid variant sweep:4:20 (lambda_max 24.6989, Chebyshev interval [1.23495, 24.6989], 1 coarse level(s)): 9 iterations, kappa ~ 1.49628 (lambda in [0.668326, 1]), 32.6952 s (setup 27.4527 s)
      multigrid variant sweep:8:120 (lambda_max 24.6989, Chebyshev interval [0.205824, 24.6989], 1 coarse level(s)): 8 iterations, kappa ~ 1.22144 (lambda in [0.818707, 1]), 51.3491 s (setup 22.6781 s)
      multigrid variant es:4:20 (lambda_max 3.96284, Chebyshev interval [0.198142, 3.96284], 1 coarse level(s)): 8 iterations, kappa ~ 1.42273 (lambda in [0.702872, 1]), 30.6105 s (setup 23.4683 s)
    Time slab 0, f min: -4715.35
    Time slab 0, f max: 9572.15

How exactly a new build should match:
- **Iteration counts:** should match exactly.
- **κ:** to about 3 digits. Roundoff differs between compilers and BLAS.
- **Times:** depend on the machine.
- **f min, f max and E(0):** to several digits.

### The options that matter

**Test norm and spaces.** The matrix-free path declines without all three of these:
- `--useGraphTestNorm --separableGraphTestNorm`: the separable graph norm, whose Gram matrix is a Kronecker sum. It is
  required. The plain graph norm (`--fullGraphTestNorm`) has no fast inverse.
- `--useFullTensorTestBasis`: a full Q_k test space, required for the fast diagonalization. On a Serendipity test
  space P^T G_Q^{-1} P is not G_S^{-1}.
- `--useSerendipityBasis`: Serendipity **trial** space. It is supported and is what was used; full tensor trial works
  too.

**Weight.**
- `--L2WeightGraph=1e2 --L2WeightGraphTransportScale=1.6` gives the transport-scale weight
  α_K = α_0 + C[(v_x,max/h_x)² + 1/h_t² + Σ(a_u/h_u)²].
- `--L2WeightGraphAccelerationBounds=6.11,4.15` gives the a_u used in α_K and as the separable scales s_u. The old
  production values, 1.8 and 0.65, do not bound the actual acceleration.

**Inherited weight.**
- `--L2WeightGraphInheritFromBaseMesh`: α_K **and** the separable scale s_x = v_x,max come from the base-mesh cell that
  contains the cell's center. The base mesh is the mesh before `--numUniformRefinements`.
- `--L2WeightGraphInheritTimeElements=N`: the t reference grid is the slab with N t elements; N must divide
  `--tElements`.
- The weight is not inherited by the outflow-face weight or the per-cell acceleration scales. It is refused together
  with `--L2WeightGraphOutflowFaceTheta>0`.

**The check.**
- `--checkMatrixFreeOperator`: after slab `--matrixFreeCheckSlab` (default 0) is solved, build the matrix-free operator
  with the current fields and run the solves below. With `--matrixFreeCheckBeforeSolve` it runs on the initial fields
  and then stops.
- `--matrixFreeCheckAssembled` / `--noMatrixFreeCheckAssembled`: also assemble the same operator and compare S x
  against A x and the diagonals. Expect a relative difference of about 5e-4 at enrichment 0; see Section 5. It is
  expensive at L1, so it was off for the runs here.
- `--matrixFreeQuadratureEnrichment=q`: q_k = n_k + ceil(q/2) Gauss points per direction in the sum-factorized
  operator. 0 matches production's enrichment of 0, and the default is 2.

**One-level solves.** `--matrixFreeOneLevel` runs point-Jacobi and trace-block-Jacobi PCG.

**Multigrid** (all levels matrix-free on the fine level).
- `--matrixFreeSmootherVariants=kind:k:r,...` runs one multigrid-preconditioned PCG per entry, on the same operator:
  - `kind` is `sweep` (transport sweep) or `es` (element-block additive Schwarz);
  - the smoother is a Chebyshev polynomial of degree `k` over [λmax/r, λmax] of the operator preconditioned by that
    kind;
  - λmax is estimated by Lanczos (CG) times 1.1.
- One V-cycle per PCG iteration, with a pre-smooth and a post-smooth.
- `--noMatrixFreeTwoLevel`: skip the older single-smoother multigrid path (`--matrixFreeTwoLevel` with
  `--matrixFreeSweepSmoother`, `--matrixFreeChebyshevDegree`, ...). The variants list replaces it.
- **"One-level / two-level" in names** is historical. "Two-level" is the multigrid: fine level at order p, matrix-free,
  plus coarse levels.

**Coarse levels.** Both coarse options use a Galerkin coarse operator P^T S P on order 1 of the same mesh, assembled
without forming S.
- `--matrixFreeCoarseDirect`: that operator, factored (Amesos2/KLU2). Fine for L0. Its setup grows superlinearly: about
  300 s at 3,520 cells and about 2,100 s at 7,040.
- `--matrixFreeCoarseGMG`: below that, Camellia's assembled GMG on the order-1 h-hierarchy from
  `--numUniformRefinements` (additive Schwarz smoother, direct solve at the bottom). It needs r ≥ 1. Used at L1.

**Sweep.**
- `--matrixFreeWeightedCycleBreaking`: where the upwind face graph has cycles, lag the faces with the smallest
  |β·n|/h_n first. With fields on, the graph is one strongly connected component, so cycles are always present. Without
  this option the sweep lags the fewest faces instead, which was much worse (κ 769 against 109 for the sweep alone).

**Loose and warm solves (added 2026-12-06).**
- `--matrixFreeTolerance=t`: the relative residual reduction for the one-level and variant solves; default 1e-10.
- `--matrixFreeWarmStart`: start the solves from the production solution, whose fields predate the last field update.
  Each solve then works on S e = b − S x0, and t is a reduction of that residual. See Section 7.

**Diagnostics.**
- `--matrixFreeSlowModeDiagnose`: power iteration on the V-cycle's error propagator, and where its slowest mode
  lives.
- Other options (`--matrixFreeMultiplicativeSchwarz`, `--matrixFreeTxSweep`, `--matrixFreeDiagonalFit`, ...) are
  one-off studies and are documented in their `--help` strings.

---

## 3. Code map

All the new classes are in `src/ScratchPad/*.cpp`, with headers in `src/include/`. The driver is
`drivers/papers/RelativisticVlasovSpaceTime/PlanarMITLRelativisticSpaceTime.cpp`. Everything is opt-in: with default
options, production runs are unchanged.

| piece | where | what |
|---|---|---|
| Fast-diagonalization G⁻¹ | `SeparableGramInverse` (`SeparableGramInverse.{h,cpp}`) | On a box cell with a full tensor-product test basis, the separable Gram matrix is a Kronecker sum J_K(α_K M⊗M⊗M⊗M + Σ_d ξ_d K_(d)). Its inverse is V^{⊗4} diag(1/(J_K(α_K + Σ ξ_d λ_{j_d}))) (V^T)^{⊗4}, with V the 1D generalized eigenvectors of (K, M). The constant-mode weight is handled by a Sherman–Morrison correction, and anisotropic p is supported. Nothing is stored per cell. |
| Separable test norm | `SeparableTensorIP` (`SeparableTensorIP.{h,cpp}`) | The `IP` for `--separableGraphTestNorm`: assembles G from 1D factors, and supplies `applyInverseInnerProductMatrix()` (the fast inverse) through a new virtual hook in `IP.h`, used by `BF`, `Solution::computeErrorRepresentation` and `RieszRep` when it applies. |
| Tensor bases | `TensorBasisDecomposition` | A tensor-product (or Serendipity-in-tensor-layout) basis as 1D factors, for sum factorization. |
| Element operator | `BoxCellDPGOperator` (`BoxCellDPGOperator.{h,cpp}`) | Applies B_K, B_K^T and S_K = B_K^T G_K⁻¹ B_K by sum factorization on axis-aligned box cells, reading the terms off the `BF`. It caches the coefficient values at the quadrature points per cell; `clearCellData()` drops them when the fields change. Also provides the quantities the smoothers need: the diagonal and block entries of S_K in the shared eigenbasis (`schurQuadraticForms`, `schurFactorCoordinates`), the cell averages and ranges of β (`testDerivativeCoefficientAverages/Ranges`), and the load (`applyLoad`). |
| Global operator | `MatrixFreeDPGOperator` (`MatrixFreeDPGOperator.{h,cpp}`) | S = Σ_K P_K^T S_K P_K as a Tpetra operator, through the mesh's dof interpreter (hanging-node constraints included), with identity rows on Dirichlet dofs (`dirichletData`, `dirichletRightHandSide`). It also builds the diagonal, the trace-block Jacobi, the Galerkin coarse operator P^T S P (`galerkinCoarseOperator`, assembled without forming S), the element Schwarz blocks, the upwind cell order with cycle breaking (`upwindCellOrder`), and the sweep (`transportSweep`). |
| Transport sweep | `MatrixFreeDPGOperator::transportSweep` and `upwindCellOrder` | P = R⁻¹ W⁻¹ R^{-T}, from the exact splitting S = R^T W R + Q with Q ≥ 0: each cell owns its fields and its outflow fluxes, and solves its local DPG problem from its inflow. One backward sweep, the cell solves, then one forward sweep. Lagged faces (on cycles) are dropped from R in both sweeps, which keeps P SPD. The theory is in `notes/static-condensation-trace-structure.tex`. Per cell it stores the Cholesky factor of S_uu and T_K = −S_uu⁻¹ S_ui. |
| Chebyshev smoother | `ChebyshevSmoother` (`MatrixFreeDPGMultigrid.{h,cpp}`) | Degree-k Chebyshev on D⁻¹A over [λmax/r, λmax], with D⁻¹ any of the above (point, trace-block, element Schwarz, sweep). λmax comes from 20 Lanczos (CG) steps times 1.1; power iteration underestimates it, and Chebyshev of degree ≥ 3 then becomes indefinite. |
| Multigrid | `MatrixFreeDPGTwoLevel` (`MatrixFreeDPGMultigrid.{h,cpp}`) and `MatrixFreeGMGPreconditioner` (header only) | Fine level: matrix-free S at order p with the Chebyshev smoother. Prolongation P from Camellia's `GMGOperator::constructProlongationOperator` (fine order p to order 1 on the same mesh). Coarse level: P^T S P, either factored with Amesos2/KLU2 or with Camellia's `GMGSolver` on the order-1 h-hierarchy. `setupTimes()` gives the setup breakdown, which the driver prints per variant. |
| PCG | `Camellia::conjugateGradient` (`MatrixFreeDPGOperator.{h,cpp}`) | PCG from x = 0 to \|r\| ≤ tol \|b\|, with Lanczos estimates of λmin and λmax of M⁻¹A. |
| Inherited weight | `RelativisticVlasovSpaceTimeFormulation.{h,cpp}` (anonymous `cellBox()`, `TransportScaleL2Weight::_referenceVertices`, `VelocityComponentMax`, constructor argument `testSpaceL2WeightReferenceVertices`, `nextTimeSlab`), plus the driver's `getFormulation1D1T2V` | The reference grid is the base mesh's vertices per direction. α_K and s_x are evaluated on the reference cell containing the cell's center. Each new slab takes the next slab's base t vertices. Commit 0180909. |
| The check | driver: `checkMatrixFreeVlasovOperator()`, `MatrixFreeSolveOptions` | Builds everything above for one slab's operator and runs the solves listed in Section 2. |
| Unit tests | `unit_tests/BoxCellDPGOperatorTests.cpp`, `SeparableTensorIPTests.cpp`, `MatrixFree*Tests.cpp` (built into `runTensorTests`) | Element and global operator against assembly, including an anisotropically refined BoxGDA mesh with hanging faces and anisotropic p (matches to 1e-12 to 5e-15); the fast inverse against Cholesky. |

---

## 4. Results

All results are single-core and p = 2, with dp = 2, Serendipity trial and Q_2 test, the separable norm, one
substep, a = (6.11, 4.15), quadrature enrichment 0, PCG to 1e-10 from zero, and the operator taken after slab 0's
fixed-point solve. The logs are in `runs/inherit/` (`<label>.txt`) and the script is `runs/inherit-run.sh`. The
reply to the TT session with the same tables is `notes/reply-inherited-weight-sweep-2026-12-04.md`.

Each cell gives PCG iterations, with the Lanczos κ in parentheses. "inh" is the inherited weight and "own" the
per-cell weight.

### L0 and L1

| | L0 (inh = own) | L1 inh | L1 own |
|---|---|---|---|
| dofs (Dirichlet), cells | 37,146 (9,282), 880 | 529,488 (74,256), 14,080 | same |
| point Jacobi | 123 (175) | 304 (1,103) | 245 (703) |
| trace-block Jacobi | 122 (172) | 305 (1,103) | 243 (694) |
| **sweep:8:120** | **8 (1.22)** | **9 (1.51)** | **8 (1.23)** |
| sweep:4:20 | 9 (1.50) | 16 (3.60) | 10 (1.97) |
| es:4:20 | 8 (1.42) | 24 (7.12) | 20 (4.74) |
| λmax of the sweep-smoothed operator | 24.7 | 33.6 | 20.3 |
| production assembled GMG-PCG (fixed-point solve) | 27 (15) | 70 (76) | 64 (57) |

Reproduce with `inherit-run.sh L0-own 0 1 "--matrixFreeCoarseDirect"`,
`inherit-run.sh L1-inh 1 1 "--L2WeightGraphInheritFromBaseMesh --matrixFreeCoarseGMG"` and
`inherit-run.sh L1-own 1 1 "--matrixFreeCoarseGMG"`.

### L0 refined in t only (inherited / per-cell)

| t cells | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| dofs | 37,146 | 68,132 | 130,104 | 254,048 |
| point Jacobi | 123 (175) | 164 (283) / 160 (273) | 234 (572) / 212 (462) | 354 (1,543) / 277 (834) |
| trace-block Jacobi | 122 (172) | 161 (278) / 158 (268) | 234 (566) / 211 (456) | 352 (1,537) / 275 (820) |
| **sweep:8:120** | **8 (1.22)** | **8 (1.22) / 8 (1.22)** | **8 (1.22) / 8 (1.22)** | **8 (1.23) / 8 (1.23)** |
| sweep:4:20 | 9 (1.50) | 11 (1.87) / 11 (1.83) | 11 (1.79) / 9 (1.56) | 13 (2.37) / 10 (1.78) |
| es:4:20 | 8 (1.42) | 11 (1.84) / 11 (1.79) | 15 (2.85) / 14 (2.37) | 26 (8.19) / 21 (5.04) |
| production assembled GMG | 27 (15) | 33 (23) / 33 (23) | 55 (65) / 52 (60) | 89 (174) / 82 (156) |

Reproduce with `inherit-run.sh L0-t<N>-inh 0 <N> "--L2WeightGraphInheritFromBaseMesh --L2WeightGraphInheritTimeElements=1 --matrixFreeCoarseDirect"`
and `inherit-run.sh L0-t<N>-own 0 <N> "--matrixFreeCoarseDirect"`.

### Times (s; matrix-free solve / setup) and memory

| run | point Jacobi | sweep:8:120 | sweep:4:20 | es:4:20 | right-hand side | wall, peak RSS |
|---|---|---|---|---|---|---|
| L0 | 35 / 7 | 51 / 23 | 33 / 27 | 31 / 23 | 29 | 8:20, 0.8 GB |
| L0, 2 t (inh) | 94 / 15 | 104 / 51 | 82 / 67 | 87 / 53 | 62 | 19:00, 1.0 GB |
| L0, 4 t (inh) | 285 / 38 | 223 / 281 | 171 / 312 | 239 / 282 | 140 | 55:30, 2.6 GB |
| L0, 8 t (inh) | 834 / 65 | 417 / 2,039 | 400 / 2,111 | 778 / 2,052 | 335 | 3:47:44, 7.3 GB |
| L0, 8 t (own) | 674 / 73 | 405 / 2,209 | 319 / 2,299 | 653 / 2,106 | | 3:43:30, 7.6 GB |
| L1 (inh) | 1,341 / 155 | 906 / 551 | 890 / 746 | 1,336 / 561 | 822 | 3:31:51, 10.1 GB |
| L1 (own) | 1,218 / 123 | 881 / 576 | 663 / 802 | 1,250 / 603 | 690 | 3:22:46, 10.1 GB |

Notes on these times:
- **The 8-t-cell setups** are dominated by the KLU2 factorization of the order-1 coarse operator on the full mesh,
  since those runs use `--matrixFreeCoarseDirect`.
- **Peak RSS** includes the production assembled solve that runs first. The matrix-free part alone is much smaller;
  see below.

### Reading

- **Wide sweep:** sweep:8:120 is flat under t refinement with either weight. Under one uniform refinement it takes 8 → 9
  iterations with the inherited weight, κ 1.22 → 1.51, and stays at 8 (κ 1.23) with the per-cell weight.
- **Narrow sweep:** sweep:4:20 loses most of its advantage at the first refinement below the base mesh under the
  inherited weight.
- **The other smoothers:** local smoothers (es) and Jacobi grow under both weights, faster under the inherited one.
- **What this means for the TT path:** a characteristic sweep with a wide Chebyshev interval (ratio ≳ 100) is the
  remedy for the fixed-norm growth. L2 (about 4.2 M dofs) would show whether κ keeps drifting; it did not fit here.

### Earlier results that are still valid

The older notes are in `notes/`; their logs are under `runs/prod/`, `runs/mfcheck/`, `runs/sweep/` and `runs/modes/`.

- **`notes/handoff-anisotropic-refinement-2026-11-23.md`:** the best single summary of 11-14 to 11-23. It covers the
  fast inverse, the operator and its tests, why local smoothers give κ ~ h⁻², Chebyshev against Richardson, the sweep,
  Courant-number degradation, memory against production, and the test-norm and cell-scaling studies.
- **`notes/l1-multigrid-and-p4-trial-space-2026-11-21.md`:** L1 multigrid variants (per-cell weight, a = (6.11, 4.15)):
  sweep:8:120 at 8 iterations, sweep:4:20 at 10, sweep:4:120 at 13. Also the p = 4 trial-space comparison.
  - Command: `runs/l1-variants-detached.sh`, which calls `runs/prod-sweep.sh 1 2 variants "..."`.
- **`notes/sweep-update-2026-11-19.md`, `notes/tx-sweep-result-2026-11-20.md`:** the sweep alone with cycle breaking;
  the t–x-only sweep (worse than Jacobi).
  - Commands: `runs/sweep-study.sh`, `runs/sweepc.sh`, `runs/sweep-aniso.sh`.
- **`notes/percell-mode-tests-p3-2026-11-22.md`:** per-cell acceleration scales and mode tests at p = 3 and 4; the
  recommendation stays box-wide a = (6.11, 4.15).
  - Commands: `runs/modes-queue.sh`, `runs/percell-l0.sh`.
- **`notes/separable-gram-fast-diagonalization.md`:** the fast inverse's derivation and timings.
- **Matrix-free memory:** at p = 4 with 128 cells, 0.17–0.38 GB for matrix-free GMG against 2.66 GB for production. At
  2,048 cells, 1.2–5.4 GB against an estimated 14–40 GB.
  - Command: `runs/p4-study-mf.sh <r>`; the results are in `runs/p4-study-{1,2}.txt`.

---

## 5. Known issues and limits

- **The separable norm is required.** There is no matrix-free path for the plain graph norm. Its Gram matrix is not a
  Kronecker sum, so there is no fast inverse.
- **The test space must be full tensor-product Q_k.** The trial space may be Serendipity, which is what we use, or full
  tensor.
- **Cells must be axis-aligned boxes with a tensor-product structure.**
  - `BoxCellDPGOperator::supports()` declines, with a reason, for anything else: jump terms, test-space BCs, non-H¹ test
    bases, non-signed-permutation side maps.
  - The check then prints the reason and skips.
- **Serial only.** The Galerkin coarse operator, the element blocks and the sweep are single-rank: they throw, or are
  inexact, on more than one rank. No threading either.
- **Memory.** L1 at p = 2 needed 10.1 GB peak, of which the production assembled solve that runs first is a large part.
  The 8-t-cell L0 run needed 7.3–7.6 GB.
- **The coarse direct solve does not scale.** KLU2 setup grew from 300 s to 2,100 s from 3,520 to 7,040 cells. Use
  `--matrixFreeCoarseGMG`, which needs uniform refinements (r ≥ 1).
- **The sweep degrades with the cell Courant number ν = |v_x| Δt / h_x.**
  - Alone, κ(PS) is about 5 at ν ≈ 4, 13 at ν ≈ 15, and 1,059 at ν ≈ 1,900.
  - Production cathode cells have ν ≈ 13, which is fine.
  - Refining x without t raises ν; refining t lowers it.
- **The sweep is serial over cells, and with fields on the upwind graph is one strongly connected component.** Cycle
  breaking by weight (`--matrixFreeWeightedCycleBreaking`) is essential.
- **Quadrature.**
  - At enrichment 0, the matrix-free and assembled operators differ by about 5e-4 relative, and solutions by about 3%.
    The coefficients v = u/γ and the fields are not polynomial, and the assembled side uses fewer points.
  - Both converge to each other as the quadrature is enriched.
  - This probably affects production too, and has not been studied there. It is separate from development-2.0's
    d5c085f, a Dirichlet-projection fix.
- **The matrix-free solver is not integrated into the time-stepping solve.** It runs as a check on one slab's operator.
  The production solution, E(0) and so on come from the assembled solver.
- **The acceleration bounds.** The production bounds (1.8, 0.65) do not bound the actual acceleration: |a_uz| reaches
  about 4.2. All recent runs use (6.11, 4.15).
- **Per-cell acceleration scales** (`--L2WeightGraphPerCellAccelerationFloor` and related options) are an experiment.
  They were not adopted, and they make the norm depend on the fields.

---

## 6. Open tasks

1. **L2 with the inherited weight.** It decides whether sweep:8:120's κ (1.22 → 1.51 from L0 to L1) keeps growing.
   - Size: about 4.2 M dofs, probably 60–80 GB including the production solve.
   - Hardware: feasible on the M3 Ultra.
   - Cheaper alternatives:
     - skip the production solve and run the check before it, with `--matrixFreeCheckBeforeSolve` and the initial
       fields;
     - or L1 refined once more in t only.
2. **Integrate the matrix-free solver into `VlasovSpaceTimeFormulation::solve()`.** Use it as the Vlasov solver per
   substep, with setup reuse across substeps (Section 7.1) and loose warm solves (Section 7.2). This removes the
   assembled solve and most of the memory.
3. **A coarse hierarchy that does not need uniform refinements.** For band-refined meshes: aggregation, or GMG on the
   refinement history of anisotropic refinements. See Section 8.
4. **Parallelism.** The operator application and Jacobi are easy. The Galerkin coarse operator needs off-rank
   assembly, and the sweep needs a parallel strategy (rank-local sweeps with block-Jacobi coupling, which changes the
   smoother, or pipelined sweeps).
5. **The quadrature question** (Section 5) in production.
6. **Chebyshev smoothing for production GMG** (`GMGOperator::ApplySmoother`). It beat damped Richardson with the same
   additive Schwarz smoother, 7 against 18 iterations, but was never implemented there.

---

## 7. Answers to the TT auditor's two questions

### 7.1 Setup reuse across substeps

**What depends on the fields** (reasoned from the code).
- **The operator's coefficients:** the Vlasov form's coefficients of the u-derivative terms are the acceleration
  a(E, B, v). They change every substep.
- **What does not change:** the coefficients of the x- and t-derivative terms (v_x/γ and 1), the mesh, the bases and the
  test norm. The norm does not depend on the fields: α_K and s_x come from the mesh (and, inherited, from the base
  mesh), and s_u = a_u are the fixed bounds (6.11, 4.15).
- **Exception:** with the experimental per-cell acceleration scales the norm does depend on the fields; they are off in
  every run here.

The setup of one `MatrixFreeDPGTwoLevel` (one smoother variant), in the order the code builds it
(`MatrixFreeDPGTwoLevel::construct`):

| part | depends on the fields? | reuse | notes |
|---|---|---|---|
| Fast-diagonalization data: 1D generalized eigenpairs (V, λ) per distinct 1D element type, plus the six scalars per cell (J_K, α_K, ξ_d) | **no** | the whole run, while the mesh is fixed; rebuild only on refinement | `SeparableTensorIP`, `SeparableGramInverse`. It is cheap (1D eigenproblems) and nothing is stored per cell. |
| Per-type quadrature and basis tables in `BoxCellDPGOperator` | no | whole run | `TypeData` |
| Coefficient values at the quadrature points, per cell | **yes** (the u-direction coefficients) | redo each substep (`BoxCellDPGOperator::clearCellData()`) | Filled on the first application. The x and t parts could be kept, but they are stored together. |
| Prolongation P (order p → 1, then the h-hierarchy) | no | whole run | `GMGOperator::constructProlongationOperator`; mesh and bases only |
| Galerkin coarse operator P^T S P | **yes** | redo, or lag (see below) | built from S_K in the shared eigenbasis |
| Coarse factorization (KLU2), or the coarse GMG hierarchy's operators and smoothers | **yes** (they follow from P^T S P) | redo, or lag | For the coarse GMG, the meshes and its prolongations are field-independent; its coarse operators and Schwarz blocks are not. |
| Upwind cell order and cycle breaking | **yes, partly** | redo, or keep while the signs hold | The orientation of the x and t faces is fixed (sign v_x, and +1). The u faces are oriented by sign(a_u · n), which changes where the force changes sign, and the cycle-breaking weights \|β·n\|/h_n change. The order stays a valid preconditioner order even when stale: the sweep stays SPD, since lagged faces are dropped symmetrically. Only its quality degrades. |
| Sweep factors: per cell the Cholesky of S_uu and T_K = −S_uu⁻¹ S_ui | **yes** | redo each substep | Built from S_K, `cellMatrices()`. This is the bulk of the smoother setup. |
| Chebyshev λmax (20 Lanczos steps, times 1.1) | **yes**, weakly | keep and re-check, or re-estimate with fewer steps | Overestimating λmax costs a little convergence; underestimating it makes Chebyshev of degree ≥ 3 amplify the top modes. Keeping the old λmax with a larger boost (1.2–1.3) is safe if the fields change little. |

**Lagging the field-dependent parts.** Lagged parts (the coarse operator, the order, λmax, even the sweep factors) give
a fixed SPD preconditioner for a slightly different operator. PCG stays correct, and only the iteration count suffers.
Since the TT side's solves are loose (1e-2), keeping the whole multigrid for a slab and rebuilding it only when the
iteration count rises is a reasonable policy. We have not measured it: that would need the matrix-free solver inside
the fixed-point loop (open task 2).

**Measured setup breakdown** (L1, inherited weight, sweep:8:120): in 7.2. The prolongation is 37% of it and can be kept; the rest is field-dependent.

### 7.2 Cost at a loose, warm target

**How it was measured.** Two new driver options, added for this question:
- `--matrixFreeWarmStart` takes x0 = the production solution, solved with the fields **before** their last update,
  exactly as a previous substep's solution. Every PCG then solves S e = r0 = b − S x0 from zero.
- `--matrixFreeTolerance=1e-2` stops at |r| ≤ 1e-2 |r0|.

**Is the warm start correct?** Yes. After 6 substeps with converged fields, \|r0\|/\|b\| = 1.5e-6. After substep 1,
where E(0) swings from +E0 to −0.59 E0 and the emission boundary data change, \|r0\|/\|b\| = 0.97: the warm start is
worth nothing there.

**L0 (measured; 37,146 dofs, inherited = per-cell weight)**

| start | \|r0\|/\|b\| | point Jacobi to 1e-2 | trace-block Jacobi | sweep:8:120 to 1e-2 | sweep setup |
|---|---|---|---|---|---|
| cold (zero) | 1 | 15 its, 4.3 s | 15 its, 4.5 s | 2 V-cycles, 17.3 s | 30 s |
| warm, after substep 1 | 0.97 | 15 its, 4.2 s | 15 its, 4.2 s | 2 V-cycles, 17.5 s | 30 s |
| warm, after substep 6 (converged fields) | 1.5e-6 | 20 its, 6.1 s | 19 its, 5.8 s | 2 V-cycles, 17.9 s | 29 s |
| (cold, to 1e-10, for reference) | 1 | 123 its, 35 s | 122 its, 34 s | 8 V-cycles, 51 s | 23 s |

The logs are in `runs/warm/` (`L0-cold-2`, `L0-warm-2b`, `L0-warm-6sub`, `L0-cold-6sub`, `L0-warm-10`).

What L0 shows:
- **Cold and warm counts:** to 1e-2, PCG needs 15–20 Jacobi iterations whether started cold or warm. Warm residuals
  are slightly harder for Jacobi (20 against 15 at converged fields), presumably because their content is smoother. The
  sweep needs 2 V-cycles in every case.
- **Cost:** at L0, one sweep V-cycle (Chebyshev degree 8, so 16 sweep applications plus a coarse solve) costs about
  30 Jacobi iterations. At the loose target Jacobi is about 4× cheaper in the solve alone (4.3 s against 17.3 s). It
  is also about 4× cheaper with each method's setup counted: 12.6 s against 47 s, where Jacobi's setup is the
  diagonal.

**L1 and the 4-t-cell mesh (measured, inherited weight)**

| run | start | \|r0\|/\|b\| | point Jacobi to 1e-2 | sweep:8:120 to 1e-2 | sweep setup |
|---|---|---|---|---|---|
| L1, 529,488 dofs | cold | 1 | **29 its, 138 s** (+121 s diagonal) | **2 V-cycles, 282 s** | 794 s |
| L0, 4 t cells, 130,104 dofs | warm, after substep 6 | 1.7e-6 | 38 its, 46 s (+30 s) | 2 V-cycles, 70 s | 297 s (KLU2 coarse) |
| L1, for reference: to 1e-10, cold | cold | 1 | 304 its, 1,341 s | 9 V-cycles, 906 s | 551 s |

The logs are `runs/warm/L1-inh-cold-2.txt` and `runs/warm/L0-t4-inh-warm-6sub.txt`. `runs/warm-run.sh` is
`inherit-run.sh` with only the sweep:8:120 variant. Reproduce with:
- `warm-run.sh L1-inh-cold-2 1 1 "--L2WeightGraphInheritFromBaseMesh --matrixFreeCoarseGMG --matrixFreeTolerance=1e-2"`;
- `warm-run.sh L0-t4-inh-warm-6sub 0 4 "--L2WeightGraphInheritFromBaseMesh --L2WeightGraphInheritTimeElements=1 --matrixFreeCoarseDirect --matrixFreeWarmStart --matrixFreeTolerance=1e-2 --minSubsteps=6 --maxSubsteps=6 --fixedPointTol=1e-12"`;
- for the L0 rows, the same with r = 0, 1 t element and `--matrixFreeCoarseDirect`.
- **No warm L1 run:** a warm, converged-field L1 run needs 6 assembled L1 substeps first, more than this machine had
  time for. The L0 pair (cold 15 against warm 20 Jacobi iterations) suggests about 35–40 Jacobi iterations at L1 warm.
- **Contention:** the L1 run shared the machine with the 4-t-cell run, so its sweep setup (794 s) is higher than the
  551 s measured alone at 1e-10.

**Measured setup breakdown** (L1, inherited weight, sweep:8:120; s):

| prolongation | coarse operator P^T S P | coarse GMG hierarchy | sweep (order, cycle breaking, cell factors) | λmax (20 Lanczos steps) | total |
|---|---|---|---|---|---|
| 294 (37%) | 84 | 184 | 138 | 93 | 794 |

With Section 7.1's classification:
- **Field-independent:** the prolongation (294 s), kept for the whole run.
- **Field-dependent:**
  - the coarse operator, the sweep and λmax (315 s);
  - most of the coarse GMG hierarchy (184 s): its prolongations and meshes are fixed, but its Galerkin operators and
    Schwarz blocks are not.
- **The 4-t-cell mesh with the exact coarse solve:** prolongation 47 s, coarse operator 21 s, KLU2 factorization
  171 s, sweep 33 s, λmax 24 s.
- **Per substep:**
  - Without lagging, about 500 s of the 794 s must be redone each substep at L1.
  - With the coarse levels and λmax lagged over a slab, only the sweep factors (138 s) would be, and perhaps not even
    those.

**What this means for the TT side's loose, warm solves.**
1. **At a 1e-2 reduction the sweep needs 2 V-cycles at L0, at 4 t cells and at L1**, cold or warm: flat. Jacobi needs
   15 → 29 iterations from L0 to L1 (cold) and about 20 → 38 warm. That is the expected h⁻¹ growth: about 2× per
   uniform refinement, and about 1.4× per t bisection.
2. **But at L1 Jacobi is still cheaper per solve.** It takes 138 s against 282 s for the sweep, before setup. Per solve
   the sweep/Jacobi ratio fell from 4× at L0 to 2× at L1. Each refinement doubles Jacobi's iterations, while the
   V-cycle's cost per dof stays fixed.
3. **Extrapolation (reasoned, not measured):** at L2 the solves should cost about the same, and beyond L2 the sweep
   wins. The setup decides it.
   - With nothing reused, the sweep's setup (about 500–800 s at L1) is several Jacobi solves.
   - Reusing the prolongation for the run and lagging the rest over a slab of 5–10 substeps, the setup per substep
     drops to tens of seconds at L1.
   - At that point the sweep is competitive at L1 and clearly ahead at L2.
4. **The κ estimates from 2-iteration PCG runs (1.08–1.18) are not meaningful**, and neither are Jacobi's at 15–38
   iterations. Use the 1e-10 runs for κ.
5. **For the TT path specifically:** with loose solves on meshes at most one or two refinements below the base mesh,
   Jacobi-PCG is the right choice now. The sweep pays off only with setup reuse and on finer meshes, and it brings its
   flat iteration count to the inherited-weight growth that Jacobi suffers (Section 4).

---

## 8. What the code supports for porting the TT session's band refinement

**Meshes.**
- **No uniform tensor-product mesh is needed** for the operator. `BoxCellDPGOperator` works per cell: any axis-aligned
  box with a tensor-product element type, of any widths.
  - The production mesh is already graded in x and in both velocity directions.
  - `MatrixFreeDPGOperator` goes through the mesh's dof interpreter, so hanging-node constraints from anisotropic
    refinement are handled.
  - **Tested:** a BoxGDA mesh with cells of different widths, one cell h-refined in x and u_x only (hanging faces), and
    anisotropic p on half the cells. It matches assembly to 1e-12 (`unit_tests/BoxCellDPGOperatorTests.cpp`).
  - **Band-refined meshes in all four directions** are the same kind of mesh, so the operator, the Jacobi variants,
    element Schwarz and the Galerkin coarse operator should work. Only the operator has been tested on such meshes;
    the smoothers have not.
- **The sweep on hanging-node meshes is untested.** Neighbors are found through shared flux dofs, and the flux owner is
  assigned per dof. On a constrained face, the coarse side's dofs constrain the fine side's, and whether the ownership
  and the R splitting stay exact there has not been checked.
- **A different number of t cells per slab:** each slab has its own mesh and Solution (`nextTimeSlab`), and the check
  builds the operator for one slab's mesh. Nothing assumes the same t count across slabs.
  - The inherited weight takes each slab's base t vertices (`--L2WeightGraphInheritTimeElements` for a coarser t
    reference).
  - The multigrid's coarse h-hierarchy is per slab too.
- **Coarse levels on band-refined meshes are the real gap.** `--matrixFreeCoarseGMG` uses `GMGSolver::meshesForMultigrid`,
  which coarsens along the mesh's refinement history. It has only been used with uniform refinements, and the
  `GMGOperator` warning says anisotropic refinements in polynomial order are unsupported. h-anisotropy has not been
  tried. `--matrixFreeCoarseDirect` (order 1 on the same mesh, factored) works on any mesh but does not scale.

**Prolongation.**
- **Yes:** the multigrid's P is `GMGOperator::constructProlongationOperator()`, Camellia's general prolongation between a
  coarse and a fine mesh (h and p), through the dof interpreters. It is a Tpetra matrix.
- **Carrying a coarse solution to a band-refined mesh:** P applied to the coarse solution's global vector, or Camellia's
  usual route (a Solution registered with the mesh is projected on refinement; `Solution::projectOntoMesh`).
- **Both need nested meshes,** which band refinement gives.

**Energy.**
- **Yes, per element:**
  - `Solution::rankLocalEnergyError()` (a map from cell to error) and `energyErrorTotal()` compute the residual's dual
    norm for the Solution's current coefficients, element by element; check whether the per-cell values are squared.
    They go through `computeErrorRepresentation`, which uses the fast inverse through the `IP` hook when the separable
    norm and full tensor test space apply.
  - For a given trial vector, set it as the Solution's coefficients first: write the global vector (`getLHSVector()`),
    then `importSolution()`, or per cell with `setLocalCoefficientsForCell()`.
- **Matrix-free:** J_K(u) = (l_K − B_K u)^T G_K⁻¹ (l_K − B_K u) is three calls on `BoxCellDPGOperator`: `applyB`, the
  load, and `applyInverseGram`. That is about 10 lines and sum-factorized, but not written yet.
- **Scoring a refinement by coarse-to-fine prolongation:** compute J on the fine mesh of P u_coarse (an energy of a
  prolongated vector) and compare with J of the fine solution. All the pieces exist.

**What we expect to be hard.**
1. **Coarse spaces on band-refined meshes** (above). Without them the matrix-free multigrid needs an exact order-1 solve
   on the full mesh, whose setup grew 7× for 2× the cells.
2. **The sweep under x refinement.** Band refinement in x near the cathode raises the cell Courant number ν = |v_x| Δt
   / h_x, and the sweep degrades with ν (κ ≈ 13 at ν ≈ 15, ≈ 1,000 at ν ≈ 2,000). Refining t with x keeps ν down. A
   scoring rule that prefers x over t near the cathode will hurt the smoother.
3. **Hanging faces in the sweep** (the ownership question above).
4. **Serial execution.** Everything here is single-rank. The band-refined meshes the TT side wants may need more than
   one rank, and the sweep is the hard part to parallelize.
5. **Integration.** The matrix-free solver is not yet the production Vlasov solver (open task 2). Until it is, every
   matrix-free number comes after an assembled production solve, which dominates memory and time.
