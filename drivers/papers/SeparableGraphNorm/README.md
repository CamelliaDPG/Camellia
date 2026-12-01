# SeparableGraphNorm: reproducers for the separable-graph-norm paper

`SeparableNormTransport2D` solves constant-coefficient transport `beta . grad u = s` on `(0,X) x (0,T)`,
`beta = (b, 1)`, with ultraweak DPG (`ConvectionFormulation`, inflow data on the flux) and a choice of test norm
(`--norm graph|separable|l2`) and L^2 weight (`--weight const|ts|inherit`, `--alpha0`, `--C`, `--baseNx/--baseNt`).
Degrees follow the Vlasov formulations: H^1 order `--p`, field degree `p-1`, flux degree `p`, test degree `p+dp`.
It reports the exact relative L^2 error, the L^2 best-approximation error and their ratio, and with `--spectrum`
(serial, dense) the extreme eigenvalues of the field energy (traces eliminated, zero inflow) against the field mass.

| script                  | paper table                                   |
|-------------------------|-----------------------------------------------|
| `run_exact_law.sh`      | exact law lambda_min = mu/(mu+alpha)          |
| `run_spectrum_vs_h.sh`  | field-energy spectrum under refinement        |
| `run_enrichment.sh`     | practical vs ideal (enrichment dp)            |
| `run_accuracy.sh`       | pulse accuracy and smooth-solution rates      |
| `run_modes_figure.sh`   | lowest-eigenmode figure (`plot_modes.py`, needs matplotlib) |
| `run_transverse_rate.sh` | separable norm, constant weight: lambda_min under refinement (conjecture) |
| `run_vlasov4d_weights.sh` | 4D phase-space weight table (`EXE=.../VlasovManufactured4D`) |

`make_tables.py RESULTS OUT` turns the `summary.txt` files under `RESULTS/<script>/` into the LaTeX tables the paper
`\input`s (`OUT/<script>.tex`; standard-library Python).

`VlasovManufactured4D` is the conventional backend of the matched prescribed-field MITL comparison (ported from the
`boba-planar-mitl-amen` branch, `drivers/PlanarMITL/ComparisonProblem.hpp` / `ConventionalComparison.hpp`), reduced to
the manufactured quadratic-bubble problem in constant fields. `--inheritFrom=nx,nt,nux,nuz` evaluates the
transport-scale weight and the separable scales on the cells of a uniform reference grid
(`RelativisticVlasovSpaceTimeFormulation`'s `testSpaceL2WeightReferenceVertices`), so the test norm does not change
under refinement of that grid.

Usage: `EXE=<build>/drivers/papers/SeparableGraphNorm/SeparableNormTransport2D JOBS=4 bash run_exact_law.sh`;
logs and `summary.txt` go to `./results-<script>/`. Runs are serial; reruns skip completed logs.
