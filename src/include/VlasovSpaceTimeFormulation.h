// @HEADER
//
// © 2016 UChicago Argonne.  For licensing details, see LICENSE-Camellia in the licenses directory.
//
// @HEADER

//
//  VlasovSpaceTimeFormulation.h
//  Camellia
//
//  Created by Nate Roberts on January 11, 2022.
//
//

#ifndef Camellia_VlasovSpaceTimeFormulation_h
#define Camellia_VlasovSpaceTimeFormulation_h

#include <functional>
#include "CamelliaMemoryTools.h"
#include "TypeDefs.h"

#include "BF.h"
#include "ConfigurationSpaceFormulation.h"
#include "GMGSolver.h"
#include "PoissonFormulation.h"
#include "SolutionMomentFunction.h"
#include "SpatialIntegralOfSpaceTimeSolution.h"
#include "TensorUtilities.h"
#include "VarFactory.h"

namespace Camellia
{
  class TensorFunctionEvaluationContext;

  class VlasovSpaceTimeFormulation
{
public:
  //! Per-substep timing breakdown for the Vlasov solve; reported via setSubstepSolveProfileCallback().
  //! Solution timers are summed over MPI ranks (as Solution reports them); wall times are rank-local.
  struct SubstepSolveProfile
  {
    int substepOrdinal = -1;
    bool usedGeometricMultigrid = false;
    int iterationCount = -1; // -1 for direct solves
    GlobalIndexType numGlobalDofs = 0;
    double wallTimeGMGConstruction = 0;     // GMGSolver constructor (mesh hierarchy; not operator setup)
    double wallTimeVlasovSolve = 0;         // _vlasovSoln->solve(...), including assembly and GMG operator setup
    double wallTimeMomentUpdate = 0;        // Vlasov moments -> configuration-space sources (positivity limiter excluded)
    double wallTimeConfigurationSolve = 0;  // configuration-space (Maxwell/Poisson) solve
    double wallTimeConfigurationUpdate = 0; // updateConfigurationSpaceFunctions() and tensor-context notification
    double totalTimeLocalStiffness = 0;     // local stiffness determination (G, B, and local Schur), summed over ranks
    double totalTimeGlobalAssembly = 0;
    double totalTimeBCImposition = 0;
    double totalTimeSolve = 0;              // linear solve, including GMG operator setup for iterative solves
    std::map<std::string, double> gmgTimings; // GMGOperator::timingReportSumOfOperators(), rank-local; empty for direct solves
    std::vector<MemoryCheckpoint> memoryCheckpoints; // rank-local resident size / high-water mark at phase boundaries of the Vlasov solve
  };

  // strings naming variables:
  static const string S_F;       // trial variable - distribution function f
  static const string S_F_HAT;   // trace variable
  static const string S_T_N_HAT; // trace variable
  static const string S_W;       // test variable
  static const string S_PSI;     // latent trial variable for positivity preservation
  static const string S_PHI;     // latent test variable for positivity preservation
protected:
private:
  int _spaceDim;
  int _velocityDim;
  EBasisFamily _basisFamily;
  
  BFPtr _vlasovBF;
  int _H1Order;
  int _delta_k;
  
  int _maxMomentNumberForDriver;
  
  bool _useGeometricMultigrid = false;
  bool _enforceQuasiNeutrality = false;
  bool _enforcePositivity = false;
  
  double _alpha0 = 1.0;
  double _alphaMultiplier = 1.0;
  ParameterFunctionPtr _alphaPG;
  std::map<std::pair<GlobalIndexType,int>,double> _fluxLimitingWeightForCell; // last used positivity-preservation weight for MPI-local full space-time cells, keyed by (cellID,speciesOrdinal)
  std::map<std::pair<GlobalIndexType,int>,double> _expPsiForCell; // exponential of latent variable, keyed by (cellID,speciesOrdinal), available for MPI-local full space-time cells
  
  SolutionPtr _vlasovSoln;
  SolutionPtr _vlasovSolnPrev; // solution at the previous fixed point iteration; can be used to check convergence of fixed point iteration
  
  Teuchos::RCP<ConfigurationSpaceFormulation> _configurationSpaceFormulation; // could be Poisson or Maxwell (among others)
  Teuchos::RCP<TensorFunctionEvaluationContext> _tensorFunctionEvaluationContext; // tensor-native coefficient evaluator/cache state for coupled Vlasov/Maxwell paths
  MeshTopologyPtr _configurationSpaceMeshTopology; // space-time mesh, created during VlasovSpaceTimeFormulation construction
  
  std::vector<std::pair<SpatialFilterPtr,bool>> _configurationSpaceSideSetFilters; // we append one each time that createConfigurationMeshSideSetTag() is called.
  std::vector< std::tuple<int,VarPtr,FunctionPtr> > _configurationSpaceBCs; // (tag, var, value): arguments for each call to addConfigurationSpaceBC().
  
  int _numSpecies;
  std::vector<double> _q;
  std::vector<double> _m;
  std::vector<std::string> _speciesLabels;
  std::vector<std::string> _f_names, _w_names, _tn_hat_names, _f_hat_names, _psi_names, _phi_names;
  std::vector<FunctionPtr> _expPsiSoln;
    
  std::vector< Teuchos::RCP<SolutionMoments> > _solutionMoments;
  ParameterFunctionPtr _n0; // if quasi-neutrality is enforced, this is set when initial conditions are set, as the integral of f0 over the whole of phase space, divided by the measure of the configuration-space mesh.  Quasi-neutrality is not supported for multi-species formulations (to support it, we'd need to change the definition of _n0 to be a charge-weighted weighted sum of f_i, and reflect that change in the configuration-space formulations as well).
  
  std::vector<FunctionPtr> _fSoln; // Camellia Function defining the solution of distribution f (refers to _vlasovSoln)
  std::vector<FunctionPtr> _fDiff; // fixed-point step in Vlasov field f

  int _minSubsteps = 3;  // minimum number of fixed-point iterations to run (alternating vlasov, configuration-space solves)
  int _maxSubsteps = 15; // maximum number of fixed-point iterations to run
  bool _lastFixedPointConverged = true; // the last solveFixedPoint() reached its tolerance before _maxSubsteps
  double _fixedPointTolerance = 1e-5; // relative difference in f between fixed-point substeps
  
  int _aztecOutputLevel = 0; // AZ_none -- no output.
  double _cgTol = 1e-6;
  std::vector<double> _cgTols; // one per substep; allows looser CG tolerances for early fixed-point steps
  int _maxIters = 10000;
  int _coarseSolverChoice = -1; // a Solver::SolverChoice; -1 means Solver::getDirectSolver()
  bool _configurationSolutionSeeded = false; // true once seedConfigurationSolution() has been called

  std::function<void(const SubstepSolveProfile &)> _substepSolveProfileCallback;
  std::function<bool(VlasovSpaceTimeFormulation &, int)> _substepConfigurationCallback; // see setSubstepConfigurationCallback()
  std::function<double(VlasovSpaceTimeFormulation &, int)> _vlasovBackend; // see setVlasovBackend()

  // tags for BCs:
  static const int VLASOV_TAG_SPATIAL_INFLOW = 0; // region where (v \cdot n_x) < 0
  static const int VLASOV_TAG_TMIN           = 1; // initial time
  static const int VLASOV_TAG_VXMIN          = 2; // vx min
  static const int VLASOV_TAG_VXMAX          = 3; // vx max
  static const int VLASOV_TAG_VYMIN          = 4; // vy min
  static const int VLASOV_TAG_VYMAX          = 5; // vy max
  static const int VLASOV_TAG_VZMIN          = 6; // vz min
  static const int VLASOV_TAG_VZMAX          = 7; // vz max
  
  std::vector< std::vector<int> > _iterationCounts; // outer vector index: solve number; inner: substep number.
  std::vector< std::vector<double> > _fixedPointL2StepSizesVlasov; // outer vector index: solve number; inner: substep number.
  
  static const int CONFIGURATION_TAG_TMIN    = 0; // initial time
  int _nextConfigurationSpaceTag = CONFIGURATION_TAG_TMIN + 1;
  
  bool _exportViz = false;
  std::string _vizOutputDir = "/tmp";
  
  double _t0; // initial time for this slab
  double _t1; // final time for this slab
  
  std::vector<double> _temporalVertices; // the vertices passed in at construction
  
  // velocity-space vertices passed in at construction:
  std::vector<double> _velocitySpaceVertices_x;
  std::vector<double> _velocitySpaceVertices_y;
  std::vector<double> _velocitySpaceVertices_z;
  
  MeshTopologyPtr _spatialMeshTopology; // passed in at construction, potentially refined thereafter
  int _numUniformRefinements;
  
  std::vector<FunctionPtr> _f0;       // initial condition set by setInflowConditions() or setInitialAndInflowConditions()
  std::vector<FunctionPtr> _f_inflow; // inflow condition set by setInitialAndInflowConditions()
  
  // mass, momentum, energy conservation as functions of time:
  int _maxMomentForConservationDiagnostics = -1; // 0 for mass, 1 for mass + momentum, 2 for mass + momentum + energy
  std::vector<std::vector< Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> > >                _massIntegrals;     // one per slab in the solution history
  std::vector<std::vector< std::vector< Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> > > > _momentumIntegrals; // outer index: spatial dimension (0 for x, 1 for y, 2 for z); inner: slab index
  std::vector<std::vector< Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> > >                _energyIntegrals;   // one per slab in solution history
public:
  // mass, momentum, energy conservation distributionally, as integrals over space-time elements:
  struct ElementwiseConservationDiagnostics
  {
    double maxElementConservationFailure;
    IndexType elementWithMaxConservationFailure;
    double netGlobalConservationFailure;
    double sumOfAbsoluteConservationFailures;
  };
private:
  // outer index for all these is species number
  std::vector<std::vector< double > >                                            _w1ResidualNorm;               // one per slab in the solution history
  std::vector<std::vector< ElementwiseConservationDiagnostics > >                _elementwiseMassIntegrals;     // one per slab in the solution history
  std::vector<std::vector< std::vector< ElementwiseConservationDiagnostics > > > _elementwiseMomentumIntegrals; // second index: spatial dimension (0 for x, 1 for y, 2 for z); third: slab index
  std::vector<std::vector< ElementwiseConservationDiagnostics > >                _elementwiseEnergyIntegrals;   // one per slab in solution history
  
  void recordElementwiseConservationDiagnostics(int speciesOrdinal, std::vector< ElementwiseConservationDiagnostics > &diagnosticHistory, int slabOrdinal, const std::map<int,FunctionPtr> &testFunction);
  
  std::vector< double > _slabTemporalCoordinates; // for slab slabOrdinal, start time is at index slabOrdinal, end time at (slabOrdinal+1)
  
  vector<FunctionPtr> _a; // acceleration term. Set during construction as a function of configuration-space solution.
  
  std::vector<FunctionPtr> _density;
  std::vector<std::vector<FunctionPtr>> _momentum; // matches _spaceDim in number of components
  std::vector<FunctionPtr> _energy; // sum of the xx, yy, zz moments (in 3D)
  
  std::vector< std::pair<double,double> > timeSeriesForSpatialIntegral(Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> integral,
                                                                       const double &t0, const double &dt, const int &numValues) const;
  
  std::vector< std::pair<double,double> > timeSeriesForSlabSpatialIntegrals(const std::vector< Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> > &integrals,
                                                                            const double &t0, const double &dt, const int &numValues) const;
  bool _initialized = false;
  std::function<void(MeshPtr)> _nextSlabPreRefinement;
protected:
  //! Called during construction, by the most specialized subclass (allowing the most specialized of overridden methods to be invoked).
  void initialize();
  
  //! Copies all settings to the next slab, sets up Vlasov boundary conditions in terms of the current slab, and nullifies Vlasov BCs for current slab.  Used during nextTimeSlab().
  void configureNextSlab(Teuchos::RCP<VlasovSpaceTimeFormulation> otherForm);
  
  virtual map<int,int> testOrderEnhancements();
  virtual map<int,int> trialOrderEnhancements();
  
  virtual std::map<int,FunctionPtr> testForMassConservation(int i);
  virtual std::map<int,FunctionPtr> testForXMomentumConservation(int i);
  virtual std::map<int,FunctionPtr> testForYMomentumConservation(int i);
  virtual std::map<int,FunctionPtr> testForZMomentumConservation(int i);
  virtual std::map<int,FunctionPtr> testForEnergyConservation(int i);
public:
  VlasovSpaceTimeFormulation(std::vector<double> q, std::vector<double> m, vector<string> speciesLabels,
                             Teuchos::RCP<ConfigurationSpaceFormulation> configurationSpaceFormulation,
                             MeshTopologyPtr spatialMeshTopology,
                             std::vector<double> temporalVertices,
                             std::vector<double> velocitySpaceVertices_x,
                             std::vector<double> velocitySpaceVertices_y,
                             std::vector<double> velocitySpaceVertices_z,
                             const int H1Order, const int delta_k,
                             const int numUniformRefinements,
                             const EBasisFamily basisFamily = BASIS_FAMILY_HIERARCHICAL,
                             const int maxMomentNumberForDriver = 0,
                             const bool deferInitialization = false,
                             const bool enforcePositivity = false); // deferInitialization should be set to true for subclasses, which should then call initialize() within their own constructors.
  
  VlasovSpaceTimeFormulation(double q, double m, Teuchos::RCP<ConfigurationSpaceFormulation> configurationSpaceFormulation,
                             MeshTopologyPtr spatialMeshTopology,
                             std::vector<double> temporalVertices,
                             std::vector<double> velocitySpaceVertices_x,
                             std::vector<double> velocitySpaceVertices_y,
                             std::vector<double> velocitySpaceVertices_z,
                             const int H1Order, const int delta_k,
                             const int numUniformRefinements,
                             const EBasisFamily basisFamily = BASIS_FAMILY_HIERARCHICAL,
                             const int maxMomentNumberForDriver = 0,
                             const bool deferInitialization = false,
                             const bool enforcePositivity = false); // deferInitialization should be set to true for subclasses, which should then call initialize() within their own constructors.

  //! If true, formulations constructed afterwards build their phase-space mesh on a BoxMeshTopology (with a BoxGDA)
  //! instead of an ExtrudedMeshTopology.  Box meshes support anisotropic refinement, e.g. in the velocity directions
  //! only: vlasovMesh()->hRefine(std::map<GlobalIndexType,unsigned>).  Requires a non-periodic 1D spatial mesh given by
  //! its root cells.  Default: false.  See notes/anisotropic-refinement-design.md for what is supported.
  static void setUseBoxMeshForPhaseSpace(bool value);
  static bool useBoxMeshForPhaseSpace();
  //! For box phase-space meshes: the H^1 order their cells start at (0: the formulation's H1Order, the default).  For
  //! hp-adaptivity, which raises orders from there (BoxGDA::hpRefinements()); the configuration-space mesh keeps H1Order.
  static void setBoxMeshInitialH1Order(int H1Order);
  static int boxMeshInitialH1Order();

  //! Called with the next slab's phase-space mesh in nextTimeSlab(), before that mesh is matched to this slab's at the
  //! interface; passed on to the next slab's formulation.  E.g. to repeat refinements known to be needed on every slab
  //! (BoxGDA::refineToContain() with records of the first slab's boundary-data refinement).
  void setNextSlabPreRefinement(std::function<void(MeshPtr)> preRefinement) { _nextSlabPreRefinement = preRefinement; }

  //! take time step.
  void solve();
  
  //! clear previously computed solution
  void clearSolution();
  
  //! called during initialization of Vlasov Solution objects.  Subclasses must define a distribution field variable (f) with name VlasovSpaceTimeFormulation::S_F, a trace variable (t_n) with name VlasovSpaceTimeFormulation::S_T_N_HAT.  The former is used for moment computations, conservation diagnostics, and convergence criteria for the fixed-point iteration; the latter is used for boundary condition imposition.
  virtual VarFactoryPtr constructVlasovVarFactory();
  
  //! called from constructor, after Vlasov Solution and Mesh objects are constructed from the passed-in BF object.  Subclasses should fill this appropriately by calling addTerm().
  virtual void initializeVlasovBilinearForm(BFPtr emptyVlasovBF);
  
  //! called from constructor, after Vlasov BF object is initialized.  Returns the graph norm for the Vlasov BF.
  virtual IPPtr constructVlasovInnerProduct();
  
  // field variables:
  virtual VarPtr f(int i=0);         // Vlasov distribution (species i)
  std::string f_name(int i=0) const; // string label for field variable f_i for species i
  
  // traces:
  virtual VarPtr f_hat(int i=0);           // Vlasov conforming trace (species i)
  std::string f_hat_name(int i=0) const;   // string label for Vlasov conforming trace (species i)
  
  virtual VarPtr t_n_hat(int i=0);         // Vlasov non-conforming trace (species i)
  std::string t_n_hat_name(int i=0) const; // string label for Vlasov non-conforming trace (species i)
  
  // test variables:
  virtual VarPtr w(int i=0);         // Vlasov test variable (species i)
  std::string w_name(int i=0) const; // string label for Vlasov test variable (species i)
  
  // latent variables for positivity preservation:
  virtual VarPtr psi(int i=0);          // latent positivity field variable (species i)
  std::string psi_name(int i=0) const;  // string label for latent positivity field variable (species i)
  virtual VarPtr phi(int i=0);          // latent positivity test variable (species i)
  std::string phi_name(int i=0) const;  // string label for latent positivity test variable (species i)
  
  //! Returns the BF object corresponding to the Vlasov bilinear form.
  BFPtr vlasovBF();
  
  //! Returns the acceleration term, defined on the configuration space mesh, as an array of length velocityDim().
  vector<FunctionPtr> a(int speciesOrdinal=0);
  
  MeshPtr vlasovMesh();
  MeshPtr configurationSpaceMesh();
  
  int H1Order() const;
  int delta_k() const;
  MeshTopologyPtr spatialMeshTopology();
  int numUniformRefinements() const;
  
  Teuchos::RCP<ConfigurationSpaceFormulation> configurationSpaceFormulation();

  //! Returns the tensor-native evaluation context used for solution-dependent coefficient sampling.
  Teuchos::RCP<TensorFunctionEvaluationContext> tensorFunctionEvaluationContext();
  
  Teuchos::RCP<SolutionMoments> solutionMoments(int i=0);
      
  SolutionPtr vlasovSolution();
  SolutionPtr configurationSpaceSolution();
  
  SolutionPtr vlasovSolutionPreviousSubstep();
    
  bool hasL2Trace() const;
  
  //! Set proximal Galerkin alpha parameters used when positivity preservation is enabled.
  void setProximalGalerkinParameters(double alpha0, double alphaMultiplier);
  
  //! Returns true if proximal-Galerkin positivity preservation is enabled.
  bool enforcePositivity() const;
  
  //! Initializes the proximal-Galerkin alpha parameter function; intended for use by subclasses that override constructVlasovVarFactory().
  void initializeProximalGalerkinAlpha();
  
  //! Returns the proximal-Galerkin alpha parameter function.
  FunctionPtr proximalGalerkinAlpha() const;
  
  //! Returns the exponential of the latent variable psi for the specified full space-time cell and species (which must be active and owned by this MPI rank).  Only valid if positivity enforcement is turned on.
  double expPsiForCell(GlobalIndexType cellID, int speciesOrdinal);
  
  //! Returns the exponential of the latent variable psi for species 0 in the specified full space-time cell (which must be active and owned by this MPI rank).  Only valid if positivity enforcement is turned on.
  double expPsiForCell(GlobalIndexType cellID);
  
  //! Returns the flux-limiting weight for the specified full space-time cell and species (which must be active and owned by this MPI rank).  The weight is used to weight f and the exponential of the latent variable, psi.  A 1.0 weight means that f is given full weight (no limiting required); a 0 weight means f does not contribute at all.
  double fluxLimitingWeightForCell(GlobalIndexType cellID, int speciesOrdinal);
  
  //! Returns the flux-limiting weight for species 0 in the specified full space-time cell (which must be active and owned by this MPI rank).  The weight is used to weight f and the exponential of the latent variable, psi.  A 1.0 weight means that f is given full weight (no limiting required); a 0 weight means f does not contribute at all.
  double fluxLimitingWeightForCell(GlobalIndexType cellID);
  
  //! Applies the cell-wise proximal-Galerkin positivity limiter over full phase-space-time cells.  Only valid if positivity enforcement is turned on.
  void applyPositivityLimiter();
  
  //! Set the initial conditions for each species without setting inflow conditions (relevant for the periodic case).
  void setInitialConditions(std::vector<FunctionPtr> f0);
  
  //! Set the initial conditions without setting inflow conditions (relevant for the periodic case).  Single-species variant; calls the multi-species variant.
  void setInitialConditions(FunctionPtr f0);
  
  //! Set the initial, boundary conditions for Vlasov (relevant for the non-periodic case).
  void setInitialAndInflowConditions(std::vector<FunctionPtr> f0, std::vector<FunctionPtr> f_in, double timeRampWidthForInitialConditions = 0);
  
  //! Set the initial, boundary conditions for Vlasov (relevant for the non-periodic case).  Single-species variant; calls the multi-species variant.
  void setInitialAndInflowConditions(FunctionPtr f0, FunctionPtr f_in, double timeRampWidthForInitialConditions = 0);
  
  void setEnforceQuasiNeutrality(bool enforceQuasiNeutrality);
  bool enforceQuasiNeutrality() const;
  
  void setExportViz(bool exportViz, const std::string outputDir = "/tmp");
  bool exportViz() const;
  std::string vizOutputDir() const;
  
  /** \brief  Set the tolerance for the fixed point iteration.
      \param  fTol   [in]  - the target relative difference in f between one substep and the next, as measured in the L^2 norm.
  */
  void setFixedPointTolerance(const double fTol);
  double fixedPointTolerance() const;
  
  /** \brief  Set the minimum number of substeps to take for the fixed point iteration.
      \param  minSubsteps   [in]  - the minimum number of substeps to take for the fixed point solve.
  */
  void setFixedPointMinSubsteps(const int minSubsteps);
  int fixedPointMinSubsteps() const;
  
  /** \brief  Set the maximum number of substeps to take for the fixed point iteration.
      \param  maxSubsteps   [in]  - the maximum number of substeps to take for the fixed point solve.
  */
  void setFixedPointMaxSubsteps(const int maxSubsteps);
  int fixedPointMaxSubsteps() const;
  //! whether the last fixed-point solve reached its tolerance (and the configuration callback converged) before the cap
  bool lastFixedPointConverged() const;
  
  /** \brief  Set the tolerance for the iterative solve (relevant for geometric multigrid).
      \param  cgTols   [in]  - the tolerance for the conjugate gradient solve in each fixed-point step; used in the stopping criterion for the CG iteration
  */
  
  /** \brief  Set the level of console output.
      \param  azOutputLevel   [in]  - Corresponds to the Aztec output level (though Belos is doing the output); here, 0 means no output (the default); -1 means final residual + warnings; -2 means summary, final residual, and warnings; and -3 means only print warnings.  Positive number n means print out residual every n steps.
  */
  void setIterativeSolveOutputLevel(int azOutputLevel);
  int iterativeSolveOutputLevel() const;
  
  /** \brief  Set the tolerance for the iterative solve (relevant for geometric multigrid).
      \param  cgTol   [in]  - the tolerance for the conjugate gradient solve; used in the stopping criterion for the CG iteration
  */
  void setIterativeSolveTolerance(const double cgTol);
  double iterativeSolveTolerance() const;
  
  void setIterativeSolveTolerances(const std::vector<double> cgTols);
  std::vector<double> iterativeSolveTolerances() const;
  
  /** \brief  Set the maximum number of iterations for the iterative solve (relevant for geometric multigrid).
      \param  maxIters   [in]  - the maximum number of conjugate gradient iterations to take; will stop if either maxIters are reached, or the relative residual falls below the CG tolerance.
  */
  void setIterativeSolveMaxIterations(const int maxIters);

  //! Direct solver for the coarsest GMG level (default: Solver::getDirectSolver(), i.e. KLU2 unless MUMPS is available).
  //! SuperLUDist distributes the coarse factorization and uses a fill-reducing nested-dissection ordering; it requires
  //! Trilinos built with SuperLU_DIST.
  void setCoarseSolverChoice(Solver::SolverChoice coarseSolverChoice);

  //! Sets this slab's configuration-space E and B fields to those of previousConfigurationSolution at previousFinalTime,
  //! constant in time; called by configureNextSlab().  Without a seed, solve() first does a configuration-space solve
  //! for the current f, so that the first Vlasov solve does not see zero fields.  Collective.
  void seedConfigurationSolution(SolutionPtr previousConfigurationSolution, double previousFinalTime);
  int iterativeSolveMaxIterations() const;
  
  void setUseGeometricMultigrid(bool useGeometricMultigrid);
  bool useGeometricMultigrid() const;
  
  Teuchos::RCP<GMGSolver> constructGMGSolver();
  
  /** \brief  Create a tag for an indicated region of configuration space.
      \param  regionToMatch   [in]  - A SpatialFilterPtr that matches the region where BCs should be enforced.
      \param restrictToBoundary [in] - If true, the matching sides will be the intersection of the mesh boundary with the specified region; otherwise, it will be intersection of the mesh skeleton with the specified region.
      \return tag for the configuration-space mesh; can be used to set BCs.
   
   Note that the matching is performed immediately; this is not an appropriate method for setting a dynamic region of the mesh (as when the inflow region depends on the solution).  For dynamic mesh regions, SpatialFilter-based BCs are likely better suited than tags.
  */
  int createConfigurationMeshSideSetTag(SpatialFilterPtr regionToMatch, const bool restrictToBoundary);
  
  /** \brief  Create a tag for an indicated region of configuration space.
   \param  tag   [in]  - A tag representing the region in configuration space where the BC should be enforced.
   \param  configVariable   [in]  - the variable on which the BC should be enforced.
   \param  dirichletValue   [in]  - the value of the variable within the matched region.
   
   \see B_configurationSpaceTrace(), E_configurationSpaceTrace(). VE_configurationSpaceTrace().
  */
  void addConfigurationSpaceBC(const int tag, VarPtr configVariable, FunctionPtr dirichletValue);
  
  /** \brief Reset the BCs for the configuration space mesh; can be used prior to fresh calls to addConfigurationSpaceBC().
  */
  void clearConfigurationSpaceBCs();
  
  //! solve for the configuration-space solution, based on current Vlasov solution.
  void configurationSpaceSolve();
  
  //! Computes (or recomputes) the conservation diagnostics.  Typically, this is called during solve().  Only computes up to the maximum moment for conservation diagnostics (which defaults to -1).
  void computeConservationDiagnostics(bool updateSolutionMoments);
  
  const ElementwiseConservationDiagnostics & localMassConservationDiagnostics(int slabOrdinal, int speciesOrdinal = 0);
  const ElementwiseConservationDiagnostics & localXMomentumConservationDiagnostics(int slabOrdinal, int speciesOrdinal = 0);
  const ElementwiseConservationDiagnostics & localYMomentumConservationDiagnostics(int slabOrdinal, int speciesOrdinal = 0);
  const ElementwiseConservationDiagnostics & localZMomentumConservationDiagnostics(int slabOrdinal, int speciesOrdinal = 0);
  const ElementwiseConservationDiagnostics & localEnergyConservationDiagnostics(int slabOrdinal, int speciesOrdinal = 0);
  
  const double &conservationLawResidualNorm(int slabOrdinal, int speciesOrdinal = 0);
  
  void printLocalConservationReportForSlab(int slabOrdinal);
  
  /** \brief  A VarPtr for the B trace variable component specified, valid on the configuration-space mesh.
   \param  zeroBasedComp   [in]  - The component of B that is being requested; use 0 for B_x, 1 for B_y, and 2 for B_z.
   \return VarPtr for the specified B component; Teuchos::null if the ConfigurationSpaceFormulation does not include the specified component of B as a variable.
  */
  VarPtr B_configurationSpaceTrace(const int zeroBasedComp);
  
  /** \brief  A VarPtr for the E trace variable component specified, valid on the configuration-space mesh.
   \param  zeroBasedComp   [in]  - The component of E that is being requested; use 0 for E_x, 1 for E_y, and 2 for E_z.
   \return VarPtr for the specified B component; Teuchos::null if the ConfigurationSpaceFormulation does not include the specified component of B as a variable.
  */
  VarPtr E_configurationSpaceTrace(const int zeroBasedComp);
  
  /** \brief  A VarPtr for the VE trace variable (the potential), valid on the configuration-space mesh.
    \return VarPtr for the VE; Teuchos::null if the ConfigurationSpaceFormulation does not include a VE trace as a variable.
  */
  VarPtr VE_configurationSpaceTrace();
  
  //! Returns the spatial dimension of the mesh.
  int spaceDim() const;
  
  //! Returns the number of velocity dimensions in the mesh.
  int velocityDim() const;
  
  //! Returns the number of species.
  int numSpecies() const;
  
  /** \brief  Returns a tag matching the initial time side set on the configuration-space mesh.
        The initial-time side set is created during construction.  See createConfigurationMeshSideSetTag() for specification of arbitrary regions of the configuration-space mesh boundary.
  */
  int tagConfigurationInitialTime() const;
  
  int tagVlasovInitialTime() const;
  int tagVlasovSpatialInflow() const;
  int tagVlasovMaxVelocity(int zeroBasedComp) const;
  int tagVlasovMinVelocity(int zeroBasedComp) const;
  
  //! Constructs and returns a VlasovSpaceTimeFormulation for the time slab following the present.  Should be called after all refinements and solves have been completed on the present time slab; modifications to the present time slab after the next slab is created may result in an invalid/incorrect application of boundary conditions in the next slab.  Subclasses should override.
  virtual Teuchos::RCP<VlasovSpaceTimeFormulation> nextTimeSlab(double tWidth, int numTemporalElements);
  
  //! sets the maximum moment for which conservation diagnostics should be recorded.  Can be -1 (for no diagnostics), 0 (for mass), 1 (mass + momentum), or 2 (mass, momentum, and energy).
  void setMaxMomentForConservationDiagnostics(const int maxMomentForConservationDiagnostics);
  
  //! Returns the maximum moment for which conservation diagnostics should be recorded.  Can be -1 (for no diagnostics), 0 (for mass), 1 (mass + momentum), or 2 (mass, momentum, and energy).
  int maxMomentForConservationDiagnostics() const;
  
  //! Returns a time series for mass as recorded by conservation diagnostics.
  std::vector< std::pair<double,double> > totalMassTimeSeries(const double t0, const double dt, const int numValues, int speciesOrdinal = 0) const;
  
  //! Returns a time series for x momentum as recorded by conservation diagnostics.
  std::vector< std::pair<double,double> > totalXMomentumTimeSeries(const double t0, const double dt, const int numValues, int speciesOrdinal = 0) const;
  
  //! Returns a time series for y momentum as recorded by conservation diagnostics.  (Requires spaceDim > 1.)
  std::vector< std::pair<double,double> > totalYMomentumTimeSeries(const double t0, const double dt, const int numValues, int speciesOrdinal = 0) const;
  
  //! Returns a time series for Z momentum as recorded by conservation diagnostics.  (Requires spaceDim = 3.)
  std::vector< std::pair<double,double> > totalZMomentumTimeSeries(const double t0, const double dt, const int numValues, int speciesOrdinal = 0) const;
  
  //! Returns a time series for total energy as recorded by conservation diagnostics.
  std::vector< std::pair<double,double> > totalEnergyTimeSeries(const double t0, const double dt, const int numValues, int speciesOrdinal = 0) const;
  
  //! sets previous slab data for temporal divisions and conservation diagnostics.  Called during nextTimeSlab().
  void setSlabHistory(const std::vector<double>                                                                       &slabTemporalCoordinates,
                      const std::vector<std::vector< Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> > >             &massIntegrals,
                      const std::vector<std::vector<std::vector< Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> >>> &momentumIntegrals,
                      const std::vector<std::vector< Teuchos::RCP<SpatialIntegralOfSpaceTimeSolution> > >             &energyIntegrals,
                      const std::vector<std::vector< ElementwiseConservationDiagnostics > >                           &elementwiseMassIntegrals,
                      const std::vector<std::vector< std::vector< ElementwiseConservationDiagnostics > > >            &elementwiseMomentumIntegrals,
                      const std::vector<std::vector< ElementwiseConservationDiagnostics > >                           &elementwiseEnergyIntegrals,
                      const std::vector<std::vector< double> >                                                        &w1ResidualNorms
                      );
  
  //! returns the ordinal of this slab.  0 for first, 1 for second, etc.
  int slabOrdinal() const;
  
  //! Returns the m value passed in at construction.
  double m(int i=0) const;
  
  //! Returns the q value passed in at construction.
  double q(int i=0) const;
  
  /** \brief  Returns a Function representing the specified component of configuration space. */
  FunctionPtr x_i(const int zeroBasedComp) const;
  
  /** \brief  Returns a Function representing the time coordinate. */
  FunctionPtr t() const;
  
  // Returns the starting time for the current time slab.
  double t0() const;
  
  // Returns the ending time for the current time slab.
  double t1() const;
  
  //! v_x-dimension velocity space vertices passed in at construction
  std::vector<double> velocitySpaceVertices_x() const;
  
  //! v_y-dimension velocity space vertices passed in at construction
  std::vector<double> velocitySpaceVertices_y() const;
  
  //! v_z-dimension velocity space vertices passed in at construction
  std::vector<double> velocitySpaceVertices_z() const;
  
  /** \brief Returns the basis family employed by the discretizations.  */
  EBasisFamily basisFamily() const;
  
  /** \brief  Returns a Function representing the specified velocity-space coordinate.*/
  virtual FunctionPtr v_i(const int zeroBasedComp) const;
  
  //! Current-source helper used by Maxwell-like configuration-space formulations; default implementation uses raw first moments.
  virtual FunctionPtr currentDensity() const;
  virtual FunctionPtr currentX() const;
  virtual FunctionPtr currentY() const;
  virtual FunctionPtr currentZ() const;

  //! Tensor-native current-source reduction hooks; relativistic formulations override these.
  virtual bool useRelativisticCurrentMoments() const;
  virtual double currentMomentLightSpeed() const;
  
  //! Called once per fixed-point substep in solve(), after the Vlasov and configuration-space solves.
  void setSubstepSolveProfileCallback(std::function<void(const SubstepSolveProfile &)> callback);

  //! Called in each fixed-point substep, after the configuration-space solve, with this formulation and the substep
  //! ordinal.  The callback may update data the next Vlasov solve depends on (e.g., an emission boundary condition); it
  //! returns whether its own iteration has converged, and the fixed-point iteration does not stop (before
  //! fixedPointMaxSubsteps) until it has.  Carried to later slabs by nextTimeSlab().
  void setSubstepConfigurationCallback(std::function<bool(VlasovSpaceTimeFormulation &, int)> callback);

  //! Optional replacement of the Vlasov solve and the moment computation in each fixed-point substep (e.g. a
  //! tensor-train solver).  Called as backend(*this, substepOrdinal) when the configuration fields are current; it must
  //! solve for f with those fields and the current inflow data, set the configuration formulation's current sources
  //! (as the tensor-native moment handoff does), and return the relative L^2 change of f since the previous substep
  //! (any value on substep 0).  When set, the Camellia Vlasov Solution is not solved (it stays zero), the positivity
  //! limiter and the conservation diagnostics are skipped, and the backend is carried to the next slab.
  void setVlasovBackend(std::function<double(VlasovSpaceTimeFormulation &, int)> backend);
  bool hasVlasovBackend() const { return static_cast<bool>(_vlasovBackend); }
};

}

#endif
