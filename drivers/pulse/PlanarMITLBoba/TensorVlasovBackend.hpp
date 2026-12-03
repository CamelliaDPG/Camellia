#pragma once
// The TT Vlasov backend for the production planar MITL driver (VlasovSpaceTimeFormulation::setVlasovBackend): each
// fixed-point substep samples the current Maxwell fields on the slab's (x, t) quadrature grid, solves the slab by
// TensorVlasovSlab (explicit S + block AMEn, warm-started), and hands the moments at the configuration cubature
// points to the Maxwell formulation as its current sources.  One MPI rank; a tensor-product phase-space mesh.
#include "TensorVlasovSlab.hpp"

#include "BasisCache.h"
#include "ConfigurationSpaceFormulationMaxwell1D2V.h"
#include "Function.h"
#include "TensorMaxwell1D2VMomentReductionPipeline.h"
#include "TensorVlasovMomentSampling1D2V.h"
#include "VlasovSpaceTimeFormulation.h"

#include <filesystem>
#include <functional>
#include <sstream>
#include <memory>
#include <set>

namespace PlanarMITLBoba
{
struct TensorVlasovBackendState
{
  std::unique_ptr<TensorVlasovSlab> previousSlab;   // the previous slab (CAMELLIA_SCORE_FROZEN: its final trace)
  PlanarMITL::ComparisonProblem problem;   // TT settings; c, qOverM, inflow shape set by the driver
  std::function<double()> inflowDensity;   // the cathode Maxwellian's density for the current substep
  double fieldTolerance = 1e-10;           // relative SVD tolerance of the sampled (x, t) fields
  // inexact fixed point: each substep's AMEn and rounding tolerances are inexactFactor x the previous substep's relative
  // change in f, clamped to [the problem's tolerances, looseTolerance]; the first substep of a slab uses looseTolerance.
  // PLANAR_MITL_TT_EXACT_FIXED_POINT=1: the problem's tolerances on every substep.
  bool inexact = std::getenv("PLANAR_MITL_TT_EXACT_FIXED_POINT") == nullptr;
  double inexactFactor = 0.1, looseTolerance = 1e-2;
  double lastChange = 1.0;
  double lastEtaRel = -1;   // the previous substep's eta / sqrt(J0)
  // solver-error control of the inexact fixed point (PLANAR_MITL_TT_ERROR_RHO, default 0.35; 0: off): the AMEn tolerance
  // is also allowed up to the one predicted to give a solver error e_s/sqrt(J0) of errorRho x the fixed-point tolerance,
  // scaling the previous tolerance by (errorRho fp_tol) / (previous e_s/sqrt(J0)); the looser of that and the
  // change-based rule is used.  The change-based rule alone over-solved the last substeps of a slab: 25-slab p = 4 L1
  // run (11-24), slab 9 substep 3 tightened 1e-2 -> 1.5e-3 although e_s/sqrt(J0) was already 0.0044 against a
  // fixed-point tolerance of 0.0133, and AMEn took 553 s instead of ~140 s (e_s/eta 0.021, target 0.2).
  double errorRho = 0.35;
  double lastEsRel = -1;    // the previous substep's e_s / sqrt(J0)
  double lastAmenTol = -1;  // the previous substep's AMEn tolerance
  double etaRef = -1;       // the failed-solve guard's reference: min eta_rel over this slab's sound solves (or the last slab's)
  // the AMEn tolerance follows the solver error: x0.3 after a solve with e_s / eta > theta, x2 after one with
  // e_s / eta < theta / 4, within [0.01, 1] (p = 4: eta is ~4x smaller than at p = 2, so the inexact tolerance alone
  // left e_s / eta ~0.3 and the fixed point could not converge)
  double amenScale = 1.0, theta = 0.2;
  std::string ttArgs;       // the TT settings (for the replay dumps)
  // warm start a new slab's first solve from the previous slab's iterate (PLANAR_MITL_TT_NO_SLAB_WARM_START=1: cold)
  bool slabWarmStart = std::getenv("PLANAR_MITL_TT_NO_SLAB_WARM_START") == nullptr;
  // fixedPointTheta > 0: the substep loop's tolerance becomes max(fixedPointTolerance, fixedPointTheta x eta_rel), with
  // eta_rel = eta / sqrt(J(0)) of the substep's solve -- stop iterating once f changes by much less than the
  // discretization error estimate.  0: the driver's --fixedPointTol only.
  double fixedPointTheta = 0;
  double userFixedPointTolerance = -1;   // the driver's tolerance, read on the first substep
  // the trace-trace blocks of S~, shared by all slabs (field-independent; keyed by mesh shape and norm)
  std::shared_ptr<PlanarMITLBoba::ExplicitSchurOptions::SCache> sCache = std::make_shared<PlanarMITLBoba::ExplicitSchurOptions::SCache>();
  std::unique_ptr<TensorVlasovSlab> slab;  // the current slab
  double slabT0 = std::numeric_limits<double>::quiet_NaN();
  int slabOrdinal = -1;
  double seconds = 0;                      // total backend time
};

namespace BackendDetail
{
/// sorted distinct values of coordinate `component` over the vertices of the active cells of a mesh
inline std::vector<double> meshCoordinates(Camellia::MeshPtr mesh, int component)
{
  std::vector<double> all;
  for (auto cellID : mesh->getActiveCellIDsGlobal())
  {
    const auto nodes = mesh->physicalCellNodesForCell(cellID);   // (1, nodes, dim)
    for (int n = 0; n < nodes.dimension(1); ++n) all.push_back(nodes(0, n, component));
  }
  std::sort(all.begin(), all.end());
  std::vector<double> out;
  const double scale = all.empty() ? 1.0 : std::max(std::abs(all.front()), std::abs(all.back())) + 1e-300;
  for (double v : all) if (out.empty() || v - out.back() > 1e-12 * scale) out.push_back(v);
  return out;
}
} // namespace BackendDetail

/// the moments of the slab's f at the configuration cubature points (cells in cellIDsInPartition order), in the layout
/// of computeVlasovMomentsByPhaseSpaceCell1D2V
inline Camellia::TensorVlasovMoments1D2V tensorMomentsAtConfigurationCubature(const TensorVlasovSlab &slab,
                                                                                Camellia::MeshPtr configurationMesh,
                                                                                bool relativistic)
{
  const auto &cellSet = configurationMesh->cellIDsInPartition();
  std::vector<double> x, t;
  int pointsPerCell = -1;
  for (auto cellID : cellSet)
  {
    auto basisCache = Camellia::BasisCache::basisCacheForCell(configurationMesh, cellID);
    const auto &points = basisCache->getPhysicalCubaturePointsFC();   // (1, P, 2)
    if (pointsPerCell < 0) pointsPerCell = points.dimension(1);
    if (points.dimension(1) != pointsPerCell) throw std::runtime_error("TT backend: configuration cells differ in cubature");
    for (int p = 0; p < pointsPerCell; ++p) { x.push_back(points(0, p, 0)); t.push_back(points(0, p, 1)); }
  }
  const auto m = slab.moments(Eigen::Map<Eigen::VectorXd>(x.data(), Eigen::Index(x.size())),
                              Eigen::Map<Eigen::VectorXd>(t.data(), Eigen::Index(t.size())), relativistic);
  Camellia::TensorVlasovMoments1D2V out;
  out.numConfigurationCells = int(cellSet.size());
  out.numPointsPerConfigurationCell = pointsPerCell;
  out.numVelocityPoints = 0;
  auto toStd = [](const Eigen::VectorXd &v) { return std::vector<double>(v.data(), v.data() + v.size()); };
  out.moments = Camellia::TensorPlanar1D2VSpeciesMoments(toStd(m.density), toStd(m.x), toStd(m.z));
  return out;
}

/// the backend function: (formulation, substep) -> relative L2 change in f
inline std::function<double(Camellia::VlasovSpaceTimeFormulation &, int)>
makeTensorVlasovBackend(std::shared_ptr<TensorVlasovBackendState> state)
{
  return [state](Camellia::VlasovSpaceTimeFormulation &form, int substep) -> double {
    using namespace Camellia;
    const auto start = std::chrono::steady_clock::now();
    if (form.numSpecies() != 1) throw std::invalid_argument("TT Vlasov backend: one species");
    auto configurationMesh = form.configurationSpaceMesh();
    auto maxwell = Teuchos::rcp_dynamic_cast<ConfigurationSpaceFormulationMaxwell1D2V>(form.configurationSpaceFormulation());
    if (maxwell == Teuchos::null) throw std::invalid_argument("TT Vlasov backend: 1D2V Maxwell configuration formulation");
    // a new slab: the axes from the phase-space mesh (coordinates x, t, u_x, u_z); t = t_n data from the last slab
    if (!state->slab || form.t0() != state->slabT0)
    {
      std::vector<std::vector<double>> vertices;
      for (int d = 0; d < 4; ++d) vertices.push_back(BackendDetail::meshCoordinates(form.vlasovMesh(), d));
      auto close = [](const std::vector<double> &a, const std::vector<double> &b) {
        if (a.size() != b.size()) return false;
        const double scale = std::max(std::abs(a.front()), std::abs(a.back())) + 1e-300;
        for (size_t i = 0; i < a.size(); ++i) if (std::abs(a[i] - b[i]) > 1e-10 * scale) return false;
        return true;
      };
      if (!close(vertices[0], BackendDetail::meshCoordinates(configurationMesh, 0)) || !close(vertices[1], BackendDetail::meshCoordinates(configurationMesh, 1)))
      {
        auto show = [](const std::vector<double> &v) {
          std::ostringstream o; o << v.size() << " [" << v.front() << " .. " << v.back() << "]:";
          for (size_t i = 0; i < std::min<size_t>(v.size(), 6); ++i) o << " " << v[i];
          return o.str();
        };
        std::ostringstream o;
        for (int d = 0; d < 4; ++d) o << "\n  phase " << d << ": " << show(vertices[size_t(d)]);
        for (int d = 0; d < 2; ++d) o << "\n  config " << d << ": " << show(BackendDetail::meshCoordinates(configurationMesh, d));
        throw std::runtime_error("TT Vlasov backend: phase-space and configuration (x, t) vertices differ" + o.str());
      }
      size_t cells = 1;
      for (const auto &v : vertices) cells *= v.size() - 1;
      if (form.vlasovMesh()->numActiveElements() != cells)
        throw std::runtime_error("TT Vlasov backend: the phase-space mesh is not the tensor product of its axes ("
                                 + std::to_string(form.vlasovMesh()->numActiveElements()) + " cells, product " + std::to_string(cells) + ")");
      auto next = std::make_unique<TensorVlasovSlab>(state->problem, vertices);
      next->shareSCache(state->sCache);
      if (state->slab && state->slab->solved())
      {
        next->setInitialTrace(*state->slab);
        if (state->slabWarmStart) next->warmStartFrom(*state->slab);
      }
      state->lastChange = 1.0;
      if (state->lastEtaRel > 0) state->etaRef = state->lastEtaRel;
      state->lastEtaRel = -1;
      state->lastEsRel = -1; state->lastAmenTol = -1;
      state->previousSlab = std::move(state->slab);   // kept for the frozen-data score (its final trace)
      state->slab = std::move(next);
      state->slabT0 = form.t0();
      ++state->slabOrdinal;
      std::cout << "TT Vlasov backend: slab " << state->slabOrdinal << " t in [" << form.t0() << ", " << form.t1() << "], "
                << vertices[0].size() - 1 << " x " << vertices[1].size() - 1 << " x " << vertices[2].size() - 1 << " x "
                << vertices[3].size() - 1 << " cells" << std::endl;
    }
    TensorVlasovSlab &slab = *state->slab;
    // fields at the slab's (x, t) quadrature grid, evaluated cell by cell: the TT x and t cells are the configuration
    // cells, so each config cell's points are a tensor grid of the TT points strictly inside it
    using clock = std::chrono::steady_clock;
    auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    const auto tSample = clock::now();
    auto solution = form.configurationSpaceSolution();
    FunctionPtr E = Function::solution(maxwell->E_fieldVar(0), solution);
    FunctionPtr B = Function::solution(maxwell->B_fieldVar(1), solution);
    int fallbackCells = 0;
    // E_x, B_y at a slab's (x, t) quadrature grid (also for the refined slabs of CAMELLIA_SCORE_FROZEN)
    auto sampleFields = [&](const TensorVlasovSlab &target, Eigen::MatrixXd &Ex, Eigen::MatrixXd &By) {
    const auto &xp = target.xPoints(), &tp = target.tPoints();
    Ex = Eigen::MatrixXd::Constant(xp.size(), tp.size(), std::nan("")); By = Ex;
    for (auto cellID : configurationMesh->cellIDsInPartition())
    {
      const auto nodes = configurationMesh->physicalCellNodesForCell(cellID);
      double x0 = nodes(0, 0, 0), x1 = x0, t0 = nodes(0, 0, 1), t1 = t0;
      for (int n = 1; n < nodes.dimension(1); ++n)
      {
        x0 = std::min(x0, nodes(0, n, 0)); x1 = std::max(x1, nodes(0, n, 0));
        t0 = std::min(t0, nodes(0, n, 1)); t1 = std::max(t1, nodes(0, n, 1));
      }
      std::vector<Eigen::Index> is, js;
      // points strictly inside the cell; a point on a cell boundary (a coarser target mesh: its Gauss midpoint on a
      // configuration vertex, CAMELLIA_COARSE_OP_TEST_AT) is taken from the first cell that has it
      const double ex = 1e-12 * (1 + std::abs(x1)), et = 1e-12 * (1 + std::abs(t1));
      for (Eigen::Index i = 0; i < xp.size(); ++i) if (xp(i) > x0 - ex && xp(i) < x1 + ex) is.push_back(i);
      for (Eigen::Index j = 0; j < tp.size(); ++j) if (tp(j) > t0 - et && tp(j) < t1 + et) js.push_back(j);
      const int n = int(is.size() * js.size());
      if (n == 0) continue;
      Camellia::FieldContainer<double> ref(n, 2);
      for (size_t b = 0; b < js.size(); ++b)
        for (size_t a = 0; a < is.size(); ++a)
        {
          ref(int(a + is.size() * b), 0) = 2 * (xp(is[a]) - x0) / (x1 - x0) - 1;
          ref(int(a + is.size() * b), 1) = 2 * (tp(js[b]) - t0) / (t1 - t0) - 1;
        }
      auto basisCache = BasisCache::basisCacheForCell(configurationMesh, cellID);
      basisCache->setRefCellPointsFC(ref);
      const auto &physical = basisCache->getPhysicalCubaturePointsFC();   // (1, n, 2)
      bool mapped = true;
      for (int k = 0; k < n && mapped; ++k)
        mapped = std::abs(physical(0, k, 0) - xp(is[size_t(k) % is.size()])) <= 1e-12 * (1 + std::abs(x1))
              && std::abs(physical(0, k, 1) - tp(js[size_t(k) / is.size()])) <= 1e-12 * (1 + std::abs(t1));
      if (mapped)
      {
        Camellia::FieldContainer<double> ev(1, n), bv(1, n);
        E->values(ev, basisCache); B->values(bv, basisCache);
        for (int k = 0; k < n; ++k)
        {
          const Eigen::Index ii = is[size_t(k) % is.size()], jj = js[size_t(k) / is.size()];
          if (std::isfinite(Ex(ii, jj))) continue;   // a boundary point already taken from a neighbouring cell
          Ex(ii, jj) = ev(0, k); By(ii, jj) = bv(0, k);
        }
      }
      else
      {
        ++fallbackCells;   // the reference axes are not (x, t) on this cell: point evaluation
        for (auto i : is) for (auto j : js)
        {
          if (std::isfinite(Ex(i, j))) continue;
          Ex(i, j) = E->evaluate(configurationMesh, xp(i), tp(j));
          By(i, j) = B->evaluate(configurationMesh, xp(i), tp(j));
        }
      }
    }
    if (!Ex.allFinite() || !By.allFinite()) throw std::runtime_error("TT Vlasov backend: a TT (x, t) point lies in no configuration cell");
    };
    Eigen::MatrixXd Ex, By;
    sampleFields(slab, Ex, By);
    const double sampleSeconds = since(tSample);
    slab.setFields(Ex, By, state->fieldTolerance);
    slab.setInflowDensity(state->inflowDensity());
    if (state->inexact)
    {
      const double amenFinal = state->problem.tolerance, roundFinal = state->problem.chebTolerance;
      double target = std::min(state->looseTolerance, state->inexactFactor * state->lastChange);
      if (const char *rho = std::getenv("PLANAR_MITL_TT_ERROR_RHO")) state->errorRho = std::atof(rho);
      const double fpTol = form.fixedPointTolerance();
      if (state->errorRho > 0 && state->lastEsRel > 0 && state->lastAmenTol > 0 && fpTol > 0)
      {
        const double byError = std::min(state->looseTolerance, std::max(amenFinal,
                                        state->lastAmenTol * state->errorRho * fpTol / state->lastEsRel));
        if (byError > target)
          std::cout << "TT Vlasov backend: AMEn tolerance " << byError << " (solver error " << state->lastEsRel << " vs "
                    << state->errorRho << " x fixed-point tolerance " << fpTol << "; change rule " << target << ")" << std::endl;
        target = std::max(target, byError);
      }
      const double scale = state->amenScale * std::max(1.0, target / amenFinal);
      slab.setSolveTolerances(amenFinal * scale, roundFinal * scale);
      state->lastAmenTol = amenFinal * scale;
    }
    // PLANAR_MITL_TT_DUMP=<slab>:<substep>:<dir> (substep 1-based): write this solve's inputs for a standalone replay;
    // or <slab>:<substep>[,<slab>:<substep>...]@<base>: one dump per listed substep, in <base>/s<slab>k<substep>
    // (the replay benchmark set, 11-26 audit A.1).  The dump carries the AMEn and rounding tolerances the error control
    // set for this solve and the S~ cache's grown sketch sizes, so a replay solves the same problem the same way.
    if (const char *dumpEnv = std::getenv("PLANAR_MITL_TT_DUMP"))
    {
      std::string spec(dumpEnv), dir;
      bool hit = false;
      const auto at = spec.find('@');
      if (at != std::string::npos)
      {
        std::stringstream list(spec.substr(0, at)); std::string item;
        while (std::getline(list, item, ','))
        {
          int ds = -1, dk = -1;
          if (std::sscanf(item.c_str(), "%d:%d", &ds, &dk) == 2 && ds == state->slabOrdinal && dk == substep + 1) hit = true;
        }
        if (hit)
        {
          dir = spec.substr(at + 1) + "/s" + std::to_string(state->slabOrdinal) + "k" + std::to_string(substep + 1);
          std::filesystem::create_directories(dir);
        }
      }
      else
      {
        int ds = -1, dk = -1; char d[4096] = {0};
        if (std::sscanf(dumpEnv, "%d:%d:%4095s", &ds, &dk, d) == 3 && ds == state->slabOrdinal && dk == substep + 1) { hit = true; dir = d; }
      }
      if (hit)
      {
        std::ostringstream meta;
        const auto tol = slab.solveTolerances();
        meta << std::setprecision(17) << "c " << state->problem.c << "\nqOverM " << state->problem.qOverM << "\ninflowU0 "
             << state->problem.inflowU0 << "\ninflowSigma " << state->problem.inflowSigma << "\namenScale " << state->amenScale
             << "\nlastChange " << state->lastChange << "\namenTol " << tol.first << "\nroundTol " << tol.second << "\n";
        if (state->sCache)
          for (const auto &kv : state->sCache->sketch) meta << "sketch " << kv.first.first << " " << kv.first.second << " " << kv.second << "\n";
        meta << "ttArgs " << state->ttArgs << "\n";
        slab.dump(dir, Ex, By, meta.str());
      }
    }
    slab.setSlabOrdinal(state->slabOrdinal);
    double change = slab.solve();
    // guard: a failed solve must not reach Maxwell -- residual above that of zero, non-finite eta, or eta_rel more than
    // 3x this slab's best sound value (or the previous slab's last)
    auto unhealthy = [&]() {
      const double e = slab.relativeEta();
      // PLANAR_MITL_TT_ETA_GUARD: the factor (default 3); eta rises ~2x at the start of slab 1 when the emission stops,
      // and more than 3x when slab 0's eta is small (weight inheritance, 12-01)
      static const double factor = std::getenv("PLANAR_MITL_TT_ETA_GUARD") ? std::atof(std::getenv("PLANAR_MITL_TT_ETA_GUARD")) : 3.0;
      return !slab.healthy() || (state->etaRef > 0 && e > factor * state->etaRef);
    };
    if (unhealthy())
    {
      std::cout << "TT Vlasov backend: slab " << state->slabOrdinal << " substep " << substep + 1 << " solve FAILED (|r~|/|c~| "
                << slab.energy().residual << ", eta_rel " << slab.relativeEta() << "); retrying" << std::endl;
      slab.rollback();
      bool recovered = false;
      if (slab.lastSolveReusedS())
      {
        // a reused S~ can be too stale: rebuild it and solve with normal settings before the expensive retry
        std::cout << "TT Vlasov backend: the solve used a reused S~; rebuilding it" << std::endl;
        slab.forbidReuseOnce();
        change = slab.solve();
        recovered = !unhealthy();
        if (!recovered) { std::cout << "TT Vlasov backend: still FAILED with a rebuilt S~; retrying" << std::endl; slab.rollback(); }
      }
      if (!recovered)
      {
        slab.setRetry(true);
        change = slab.solve();
        if (unhealthy())
          throw std::runtime_error("TT Vlasov backend: the solve failed twice (slab " + std::to_string(state->slabOrdinal) + ", substep "
                                   + std::to_string(substep + 1) + "); stopping rather than passing a bad f to Maxwell");
      }
    }
    // CAMELLIA_SCORE_FROZEN=1 (banded-refinement study, audit 3): with this substep's data frozen -- fields, emission,
    // incoming trace -- solve the slab once on each one-direction refinement (all cells of x, t, u_x or u_z bisected) and
    // score it against this solution (CoarseScore: rho = 1 - J_fine(u_fine) / J_fine(P u_coarse)).  Linear solves only;
    // nothing feeds back.  The log line before each score names the direction.
    // CAMELLIA_COARSE_OP_TEST_AT="slab:substep" (12-03 preconditioner audit, measurement 4): Galerkin vs rediscretized
    // coarse operator.  For random coarse vectors u on the base mesh (CAMELLIA_WEIGHT_BASE_MESH), the quadratic forms
    // q_c(u) = u^T S_c u (base mesh, its own S in the fixed norm) and q_f(Q u) = (Q u)^T S (Q u) (this mesh; Q the scoring
    // prolongation, new-face traces field-defined; also with the new-face traces minimized), each from the score's J
    // values: q(y) = (J(2y) - 2 J(y) + J0) / 2.  Three kinds of u: fields only, traces only, both.  Frozen data of this
    // substep.  Prints COARSEOP lines.
    if (const char *co = std::getenv("CAMELLIA_COARSE_OP_TEST_AT"))
    {
      int cs = -1, ck = -1; std::sscanf(co, "%d:%d", &cs, &ck);
      if (cs == state->slabOrdinal && ck == substep + 1)
      {
        TestNormWeight wb; applyWeightBaseFromEnvironment(wb);
        if (wb.weightBase[0].empty()) throw std::runtime_error("CAMELLIA_COARSE_OP_TEST_AT needs CAMELLIA_WEIGHT_BASE_MESH");
        std::vector<std::vector<double>> bv(4);
        bv[0] = wb.weightBase[0]; bv[2] = wb.weightBase[2]; bv[3] = wb.weightBase[3];
        const auto &tv = slab.axes()[1].vertices; const int nbt = std::max(1, wb.weightBaseTCells);
        for (int k = 0; k <= nbt; ++k) bv[1].push_back(tv.front() + (tv.back() - tv.front()) * double(k) / nbt);
        auto prepare = [&](TensorVlasovSlab &s) {
          if (state->previousSlab && state->previousSlab->solved()) s.setInitialTraceProlongated(*state->previousSlab);
          Eigen::MatrixXd Ec, Bc; sampleFields(s, Ec, Bc); s.setFields(Ec, Bc, state->fieldTolerance);
          s.setInflowDensity(state->inflowDensity()); s.setSlabOrdinal(state->slabOrdinal);
        };
        TensorVlasovSlab coarse(state->problem, bv);
        prepare(coarse);
        std::cout << "COARSEOP: base-mesh solve for the block structure" << std::endl;
        coarse.solve();
        const auto structure = coarse.scoreDump();
        std::vector<std::vector<double>> fv; for (const auto &ax : slab.axes()) fv.push_back(ax.vertices);
        TensorVlasovSlab fine(state->problem, fv);
        prepare(fine);
        std::mt19937 gen(7); std::normal_distribution<double> nd;
        const int nVec = std::getenv("CAMELLIA_COARSE_OP_VECTORS") ? std::atoi(std::getenv("CAMELLIA_COARSE_OP_VECTORS")) : 3;
        for (int kind = 0; kind < 3; ++kind)
          for (int v = 0; v < nVec; ++v)
          {
            CoarseScore::SlabDump u = structure, u2 = structure;
            for (size_t b = 0; b < u.blocks.size(); ++b)
            {
              const bool isField = u.blocks[b].normal < 0;
              const bool on = kind == 2 || (kind == 0 && isField) || (kind == 1 && !isField);
              for (Eigen::Index i = 0; i < u.blocks[b].values.size(); ++i) u.blocks[b].values(i) = on ? nd(gen) : 0.0;
              u2.blocks[b].values = 2.0 * u.blocks[b].values;
            }
            const char *kindName[3] = {"fields", "traces", "both"};
            // coarse: q_c(u) on the base mesh itself (prolongation = identity, no new faces)
            coarse.setScoreCoarse(u); coarse.clearScoreCandidates(); coarse.addScoreCandidate("2u", u2); coarse.setScoreOnlyNext();
            std::cout << "COARSEOP vector " << kindName[kind] << " " << v << ": base mesh" << std::endl;
            coarse.solve();
            // fine: q_f(Q u) on this mesh (no solve: J of the prolongated candidates only)
            fine.setScoreCoarse(u); fine.clearScoreCandidates(); fine.addScoreCandidate("2u", u2); fine.setScoreOnlyNext();
            std::cout << "COARSEOP vector " << kindName[kind] << " " << v << ": this mesh" << std::endl;
            fine.solve();
          }
      }
    }
    // CAMELLIA_SCORE_FROZEN_SUBSTEP=k: score only at substep k of each slab (1-based)
    // =last: the substep the fixed point will stop after -- its change already below the fixed-point tolerance (past
    // the minimum), or the substep cap CAMELLIA_SCORE_MAX_SUBSTEPS (default 10) reached
    const char *fzSub = std::getenv("CAMELLIA_SCORE_FROZEN_SUBSTEP");
    const int maxSub = std::getenv("CAMELLIA_SCORE_MAX_SUBSTEPS") ? std::atoi(std::getenv("CAMELLIA_SCORE_MAX_SUBSTEPS")) : 10;
    const bool lastSubstep = (substep >= 1 && change < form.fixedPointTolerance()) || substep + 1 >= maxSub;
    const bool scoreThisSubstep = !fzSub || (std::string(fzSub) == "last" ? lastSubstep : std::atoi(fzSub) == substep + 1);
    if (const char *fz = std::getenv("CAMELLIA_SCORE_FROZEN"); fz && std::atoi(fz) != 0 && scoreThisSubstep)
    {
      const auto coarseDump = slab.scoreDump();
      const char *names[5] = {"x", "t", "u_x", "u_z", "all (union)"};
      // moment-change score (audit 4, 5): |n_trial - n_coarse| / |n_coarse| and the same for J_x, on a 200 x 10 (x, t) grid
      // over the slab -- what Maxwell sees; a refinement that does not move the moments cannot move the coupled solution
      const bool rel = form.useRelativisticCurrentMoments();
      Eigen::VectorXd gx, gt;
      {
        const auto &vx = slab.axes()[0].vertices, &vt = slab.axes()[1].vertices;
        const int nx = 200, ntp = 10; gx.resize(nx * ntp); gt.resize(nx * ntp);
        for (int j = 0; j < ntp; ++j) for (int i = 0; i < nx; ++i)
        { gx(i + nx * j) = vx.front() + (vx.back() - vx.front()) * (i + 0.5) / nx; gt(i + nx * j) = vt.front() + (vt.back() - vt.front()) * (j + 0.5) / ntp; }
      }
      const auto mc = slab.moments(gx, gt, rel);
      std::vector<std::pair<std::string, TensorVlasovSlab::Moments>> trialMoments;   // for the signed score against the union
      auto momentScore = [&](const TensorVlasovSlab &trial, const std::string &label) {
        const auto mt = trial.moments(gx, gt, rel);
        trialMoments.push_back({label, mt});
        std::cout << "TT Vlasov backend: moment score [" << label << "]: dn/n " << (mt.density - mc.density).norm() / std::max(1e-300, mc.density.norm())
                  << " dJx/Jx " << (mt.x - mc.x).norm() / std::max(1e-300, mc.x.norm()) << std::endl;
      };
      std::vector<std::pair<std::string, CoarseScore::SlabDump>> trialDumps;
      // CAMELLIA_SCORE_FAST=1 (audit-note-band-loop-2026-12-01, 3): the loop's trial phase -- of the one-direction trials
      // only t (the loop marks t as a whole; x, u_x, u_z enter as bands), and the union mesh only evaluates J of the
      // candidates (no union solve, so no union-solution scores or moment comparisons)
      const bool fast = std::getenv("CAMELLIA_SCORE_FAST") && std::atoi(std::getenv("CAMELLIA_SCORE_FAST")) != 0;
      auto bisect = [](const std::vector<double> &v) {
        std::vector<double> r;
        for (size_t i = 0; i + 1 < v.size(); ++i) { r.push_back(v[i]); r.push_back(0.5 * (v[i] + v[i + 1])); }
        r.push_back(v.back()); return r;
      };
      // d = 0..3: one direction refined; d = 4 (CAMELLIA_SCORE_FROZEN=2): every direction refined (the union mesh), solved
      // too, and the coarse and the four one-direction solutions scored on it in its common norm
      const size_t nTrials = std::atoi(fz) >= 2 ? 5 : 4;
      // CAMELLIA_SCORE_FROZEN=3: also every single-band trial (one cell of one direction bisected), each scored on the
      // union mesh with the others (the band scores of Nate's refinement algorithm, in one common norm)
      std::vector<std::pair<std::string, CoarseScore::SlabDump>> bandDumps;
      if (std::atoi(fz) >= 3)
        for (size_t k = 0; k < 4; ++k)
          for (size_t i = 0; i + 1 < slab.axes()[k].vertices.size(); ++i)
          {
            // CAMELLIA_SCORE_BANDS="x:0,u_x:5,...": only these bands (the loop's preselection); t bands only with one t cell
            // (the solver needs a uniform t mesh; the whole-t trial covers t)
            if (k == 1 && slab.axes()[1].vertices.size() > 2) continue;
            if (const char *only = std::getenv("CAMELLIA_SCORE_BANDS"))
            {
              const std::string want = std::string(",") + only + ",", me = std::string(",") + names[k] + ":" + std::to_string(i) + ",";
              if (want.find(me) == std::string::npos) continue;
            }
            std::array<std::vector<double>, 4> verts;
            for (size_t m = 0; m < 4; ++m) verts[m] = slab.axes()[m].vertices;
            verts[k].insert(verts[k].begin() + long(i) + 1, 0.5 * (verts[k][i] + verts[k][i + 1]));
            std::vector<std::vector<double>> vv(verts.begin(), verts.end());
            TensorVlasovSlab band(state->problem, vv);
            if (state->previousSlab && state->previousSlab->solved()) band.setInitialTraceProlongated(*state->previousSlab);
            Eigen::MatrixXd Eb, Bb; sampleFields(band, Eb, Bb);
            band.setFields(Eb, Bb, state->fieldTolerance);
            band.setInflowDensity(state->inflowDensity());
            band.setScoreCoarse(coarseDump);
            band.setSlabOrdinal(state->slabOrdinal);
            const std::string label = std::string("band ") + names[k] + ":" + std::to_string(i);
            std::cout << "TT Vlasov backend: frozen score, slab " << state->slabOrdinal << " substep " << substep + 1 << ", " << label << std::endl;
            band.solve();
            momentScore(band, label);
            bandDumps.push_back({label, band.scoreDump()});
          }
      for (size_t d = 0; d < nTrials; ++d)
      {
        if (fast && d != 1 && d != 4) continue;
        std::array<std::vector<double>, 4> verts;
        for (size_t k = 0; k < 4; ++k) verts[k] = (d == 4 || k == d) ? bisect(slab.axes()[k].vertices) : slab.axes()[k].vertices;
        std::vector<std::vector<double>> vv(verts.begin(), verts.end());
        TensorVlasovSlab fine(state->problem, vv);
        if (state->previousSlab && state->previousSlab->solved()) fine.setInitialTraceProlongated(*state->previousSlab);
        Eigen::MatrixXd Ef, Bf; sampleFields(fine, Ef, Bf);
        fine.setFields(Ef, Bf, state->fieldTolerance);
        fine.setInflowDensity(state->inflowDensity());
        fine.setScoreCoarse(coarseDump);
        if (d == 4) for (const auto &td : trialDumps) fine.addScoreCandidate(td.first, td.second);
        if (d == 4) for (const auto &bd : bandDumps) fine.addScoreCandidate(bd.first, bd.second);
        fine.setSlabOrdinal(state->slabOrdinal);
        std::cout << "TT Vlasov backend: frozen score, slab " << state->slabOrdinal << " substep " << substep + 1 << ", refined in " << names[d] << std::endl;
        if (fast && d == 4) fine.setScoreOnlyNext();
        fine.solve();
        if (!(fast && d == 4)) momentScore(fine, names[d]);
        if (d == 4 && !fast)
        {
          // signed moment score (11-30): how much closer each trial's moments are to the union solution's than the coarse
          // solution's are -- (|m_c - m_U| - |m_trial - m_U|) / |m_c - m_U|, for n and J_x; the union solve (every direction
          // refined, same frozen data) as the local reference
          const auto mU = fine.moments(gx, gt, rel);
          const double en = (mc.density - mU.density).norm(), ej = (mc.x - mU.x).norm();
          for (const auto &tm : trialMoments)
          {
            if (tm.first == names[4]) continue;
            std::cout << "TT Vlasov backend: signed moment score [" << tm.first << "]: n " << (en - (tm.second.density - mU.density).norm()) / std::max(1e-300, en)
                      << " Jx " << (ej - (tm.second.x - mU.x).norm()) / std::max(1e-300, ej) << std::endl;
          }
        }
        if (d < 4) trialDumps.push_back({names[d], fine.scoreDump()});
        else if (std::atoi(fz) == 2)
        {
          // Experiment B (audit 3): the union solution restricted to each one-direction mesh (refined in d only), scored
          // on the union mesh like the one-direction solutions above; no further solves
          const auto unionDump = fine.scoreDump();
          fine.clearScoreCandidates();
          for (size_t k = 0; k < 4; ++k)
          {
            std::array<std::vector<double>, 4> cv;
            for (size_t m = 0; m < 4; ++m) cv[m] = m == k ? bisect(slab.axes()[m].vertices) : slab.axes()[m].vertices;
            fine.addScoreCandidate(std::string("B:") + names[k],
                                   CoarseScore::restrict(unionDump, fine.axes(), cv, state->problem.p, state->problem.dp, state->problem.quadratureDegree));
          }
          // control: restricted all the way to the coarse mesh (its J against the coarse solution's own J(P u_coarse))
          {
            std::array<std::vector<double>, 4> cv;
            for (size_t m = 0; m < 4; ++m) cv[m] = slab.axes()[m].vertices;
            fine.addScoreCandidate("B:coarse", CoarseScore::restrict(unionDump, fine.axes(), cv, state->problem.p, state->problem.dp, state->problem.quadratureDegree));
            // round trip: the coarse solution prolongated to the union mesh and restricted back must be the coarse solution
            // (J equal to J(P u_coarse) to round-off): a check of restrict against prolongate
            std::vector<std::string> nm{""}; std::vector<Sizes> sz{Sizes{}}; std::vector<BlockLayout> ly{BlockLayout{}};
            for (const auto &b : unionDump.blocks)
            {
              nm.push_back(b.name); Sizes z; for (size_t m = 0; m < 4; ++m) z[m] = b.sizes[m]; sz.push_back(z);
              BlockLayout l; l.exterior = b.exterior; l.cellStart = b.cellStart; ly.push_back(l);
            }
            std::vector<Eigen::VectorXd> pv, pm;
            CoarseScore::prolongate(coarseDump, fine.axes(), state->problem.p, state->problem.dp, state->problem.quadratureDegree, nm, sz, ly, pv, pm);
            CoarseScore::SlabDump pd = unionDump;
            for (size_t b = 0; b < pd.blocks.size(); ++b) pd.blocks[b].values = pv[b];
            fine.addScoreCandidate("B:roundtrip-check", CoarseScore::restrict(pd, fine.axes(), cv, state->problem.p, state->problem.dp, state->problem.quadratureDegree));
          }
          std::cout << "TT Vlasov backend: frozen score, slab " << state->slabOrdinal << " substep " << substep + 1 << ", union solution restricted per direction (Experiment B)" << std::endl;
          fine.setScoreOnlyNext();
          fine.solve();
        }
      }
      // CAMELLIA_SCORE_REFERENCE="<depth>[:<p>][,...]" (audit addendum 3.2): frozen-data reference solves on the coarse
      // mesh bisected <depth> times in every direction (at degree p, default the run's), and the L2 distance of f to each
      // reference for the coarse solution and every trial: |f_v - f_ref| / |f_ref| and the reduction 1 - d_v^2 / d_coarse^2
      if (const char *refSpec = std::getenv("CAMELLIA_SCORE_REFERENCE"))
      {
        std::vector<std::pair<std::string, CoarseScore::SlabDump>> all;
        all.push_back({"coarse", coarseDump});
        for (size_t k = 0; k < trialDumps.size(); ++k) all.push_back(trialDumps[k]);
        for (const auto &bd : bandDumps) all.push_back(bd);
        std::stringstream rs(refSpec); std::string item;
        while (std::getline(rs, item, ','))
        {
          int depth = 2, pRef = state->problem.p;
          std::sscanf(item.c_str(), "%d:%d", &depth, &pRef);
          std::array<std::vector<double>, 4> verts;
          for (size_t m = 0; m < 4; ++m) { verts[m] = slab.axes()[m].vertices; for (int r = 0; r < depth; ++r) verts[m] = bisect(verts[m]); }
          std::vector<std::vector<double>> vv(verts.begin(), verts.end());
          auto refProblem = state->problem; refProblem.p = pRef;
          TensorVlasovSlab ref(refProblem, vv);
          if (state->previousSlab && state->previousSlab->solved()) ref.setInitialTraceProlongated(*state->previousSlab);
          Eigen::MatrixXd Er, Br; sampleFields(ref, Er, Br);
          ref.setFields(Er, Br, state->fieldTolerance);
          ref.setInflowDensity(state->inflowDensity());
          // CAMELLIA_SCORE_REF_COARSE_DATA=1 (audit 5, 2.1): the reference gets the coarse mesh's projected inflow data
          if (std::getenv("CAMELLIA_SCORE_REF_COARSE_DATA")) ref.setInflowDataMesh(slab.axes()[2].vertices, slab.axes()[3].vertices);
          ref.setSlabOrdinal(state->slabOrdinal);
          std::cout << "TT Vlasov backend: reference solve, depth " << depth << ", p " << pRef << std::endl;
          ref.solve();
          const auto refDump = ref.scoreDump();
          const CoarseScore::BlockDump *rf = nullptr;
          for (const auto &b : refDump.blocks) if (b.name == "f") rf = &b;
          // the reference mesh's field mass per direction, and each candidate's f projected onto it (exact: nested meshes,
          // candidate degree <= reference degree)
          std::array<Eigen::MatrixXd, 4> Mref;
          for (size_t m = 0; m < 4; ++m) { const Axis &A = ref.axes()[m]; Mref[m] = A.field.transpose() * A.weights.asDiagonal() * A.field; }
          auto massNorm2 = [&](const Eigen::VectorXd &v) {
            std::array<size_t, 4> n = rf->sizes; Eigen::VectorXd w = v;
            for (size_t m = 0; m < 4; ++m) w = CoarseScore::applyMode(w, n, m, Mref[m]);
            return v.dot(w);
          };
          const double refNorm2 = massNorm2(rf->values);
          double dCoarse2 = -1;
          for (const auto &cand : all)
          {
            const CoarseScore::BlockDump *cf = nullptr;
            for (const auto &b : cand.second.blocks) if (b.name == "f") cf = &b;
            Eigen::VectorXd v = cf->values; std::array<size_t, 4> n = cf->sizes;
            for (size_t m = 0; m < 4; ++m)
            {
              const Axis &F = ref.axes()[m];
              const Axis C(cand.second.vertices[m], state->problem.p, state->problem.dp, state->problem.quadratureDegree);
              const Eigen::MatrixXd P = Mref[m].ldlt().solve(F.field.transpose() * F.weights.asDiagonal() * C.fieldValuesAt(F.points));
              v = CoarseScore::applyMode(v, n, m, P);
            }
            const double d2 = massNorm2(v - rf->values);
            if (cand.first == "coarse") dCoarse2 = d2;
            std::cout << "TT Vlasov backend: reference distance [depth " << depth << " p " << pRef << "] [" << cand.first << "]: |f - f_ref|/|f_ref| "
                      << std::sqrt(d2 / refNorm2) << " reduction " << (dCoarse2 > 0 ? 1.0 - d2 / dCoarse2 : 0.0) << std::endl;
          }
        }
      }
      slab.activateFields();
    }
    state->lastChange = change;
    const double etaRel = slab.relativeEta();
    state->lastEtaRel = etaRel;
    state->lastEsRel = (slab.energy().eta > 0 && etaRel > 0) ? slab.energy().es / slab.energy().eta * etaRel : -1.0;
    if (etaRel > 0 && (state->etaRef < 0 || etaRel < state->etaRef)) state->etaRef = etaRel;
    if (slab.energy().eta > 0)
    {
      const double ratio = slab.energy().es / slab.energy().eta;
      if (ratio > state->theta) state->amenScale = std::max(0.01, 0.3 * state->amenScale);
      else if (ratio < 0.25 * state->theta) state->amenScale = std::min(1.0, 2 * state->amenScale);
    }
    if (state->userFixedPointTolerance < 0) state->userFixedPointTolerance = form.fixedPointTolerance();
    if (state->fixedPointTheta > 0 && etaRel > 0)
      form.setFixedPointTolerance(std::max(state->userFixedPointTolerance, std::min(0.05, state->fixedPointTheta * etaRel)));
    const auto tMoments = clock::now();
    // the current sources for the Maxwell solve that follows
    const auto moments = tensorMomentsAtConfigurationCubature(slab, configurationMesh, form.useRelativisticCurrentMoments());
    const int entries = moments.numConfigurationCells * moments.numPointsPerConfigurationCell;
    std::vector<double> n0Values(size_t(entries), 0.0);
    auto data = TensorMaxwell1D2VMomentAdapter::buildRHSMomentData(moments.numConfigurationCells, moments.numPointsPerConfigurationCell,
                                                                  {form.q(0)}, maxwell->eps0(), {moments.moments}, n0Values);
    maxwell->setCurrentSources(data);
    const double momentSeconds = since(tMoments);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    state->seconds += seconds;
    std::cout << "TT Vlasov backend: slab " << state->slabOrdinal << " substep " << substep + 1 << " field ranks "
              << slab.fieldRanks()[0] << "," << slab.fieldRanks()[1] << " |E| max " << Ex.cwiseAbs().maxCoeff() << " |B| max "
              << By.cwiseAbs().maxCoeff() << " n_emit " << state->inflowDensity() << " rel_change " << change << " eta_rel " << etaRel << " e_s/eta "
              << (slab.energy().eta > 0 ? slab.energy().es / slab.energy().eta : -1.0)
              << (slab.energy().J0 < 0 ? "" : slab.energy().checkPassed ? " check passed" : slab.energy().esLowerBound ? " check FAILED (e_s/eta a lower bound)" : " check not passed")
              << " fixed_point_tol " << form.fixedPointTolerance() << " amen_scale " << state->amenScale
              << " seconds " << seconds << " (sampling " << sampleSeconds << (fallbackCells ? " with point fallback" : "") << ", moments "
              << momentSeconds << ")" << std::endl;
    return change;
  };
}
} // namespace PlanarMITLBoba
