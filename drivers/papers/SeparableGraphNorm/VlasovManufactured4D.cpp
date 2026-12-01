//
// VlasovManufactured4D: reproducer for the four-dimensional (x, t, u_x, u_z) experiments of the separable-graph-norm
// paper.  The conventional (Camellia) backend of the matched prescribed-field MITL comparison, ported from the
// boba-planar-mitl-amen branch (drivers/PlanarMITL/ComparisonProblem.hpp, ConventionalComparison.hpp), reduced to the
// manufactured problem:
//
//   relativistic Vlasov transport  f_t + v_x f_x + a . grad_u f = s  in prescribed constant fields E_x, B_y
//   (c, q/m; a_x = (q/m)(E_x - v_z B_y), a_z = (q/m) v_x B_y), exact solution the product of quadratic bubbles
//   f = prod_d 4 z_d (1 - z_d) on the box, s = beta . grad f, zero data on every exterior face.
//
// Test norm: graph (default) or separable (--separableTestNorm); L^2 weight constant (--alpha), transport-scale
// (--alphaTransportScale=C, acceleration bounds --accelerationBounds), or transport-scale inherited from a coarser uniform
// reference grid (--inheritFrom=nx,nt,nux,nuz; the norm, including the separable scales, is then that of the reference
// grid's cells).  Degrees as in production: H1 order p (fluxes), fields p-1, test p+dp.
//
// Reported: relative_exact_l2_error (tensor Gauss rule of degree --sampleDegree per direction), f_l2_norm, f_integral,
// timings.  One MPI rank, direct solve (KLU).
//

#include "Camellia.h"
#include "ConfigurationSpaceFormulationMaxwell1D2V.h"
#include "CubatureFactory.h"
#include "MonomialFunctions.h"
#include "RelativisticVlasovSpaceTimeFormulation.h"
#include "GramStudy.hpp"

#include <Kokkos_Core.hpp>
#include <Teuchos_GlobalMPISession.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace Camellia;
using namespace std;

namespace
{
  using Clock = std::chrono::steady_clock;
  double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

  double properVelocityFromBeta(double beta, double c)
  {
    TEUCHOS_TEST_FOR_EXCEPTION(!(c > 0.0) || !(beta > -1.0 && beta < 1.0), std::invalid_argument, "need c > 0, -1 < beta < 1");
    return c * beta / std::sqrt(1.0 - beta * beta);
  }
  vector<double> uniformVertices(double left, double width, int n)
  {
    vector<double> v(n + 1);
    for (int i = 0; i <= n; i++) v[i] = left + double(i) / double(n) * width;
    return v;
  }
  vector<double> parseList(const string &s)
  {
    vector<double> out; std::stringstream in(s); string item;
    while (std::getline(in, item, ',')) out.push_back(std::stod(item));
    return out;
  }

  //! the reference formulation with the electromagnetic fields frozen to constants
  class PrescribedFields : public ConfigurationSpaceFormulationMaxwell1D2V
  {
    FunctionPtr _E, _B;
  public:
    PrescribedFields(double qOverM, double Ex, double By)
      : ConfigurationSpaceFormulationMaxwell1D2V(qOverM, 1), _E(Function::constant(Ex)), _B(Function::constant(By)) {}
    FunctionPtr E_i(int i) override { return i == 0 ? _E : Function::zero(); }
    FunctionPtr B_i(int i) override { return i == 1 ? _B : Function::zero(); }
  };

  double bubble(double y, double a, double b) { const double z = (y - a) / (b - a); return 4 * z * (1 - z); }
}

int main(int argc, char *argv[])
{
  Teuchos::GlobalMPISession mpiSession(&argc, &argv, NULL);
  Kokkos::initialize(argc, argv);
  {
  int nx = 4, nt = 2, nux = 4, nuz = 4, p = 2, dp = 2, quadratureDegree = 20, sampleDegree = 10;
  double beta0 = 0, betaMax = 0.5, c = 1, qOverM = -1, Ex = -1, By = 0.5, xWidth = 1, tWidth = 1;
  double alpha = 1, alphaTransportScale = 0;
  string accelerationBounds = "auto", inheritFrom = "";
  bool separableTestNorm = false, serendipity = false;
  bool gramStudy = false, gramStudyOnly = false, gramSelfCheck = false; int gramStudyCells = 8; double gramTol = 1e-8;
  Teuchos::CommandLineProcessor cmd(false, true);
  cmd.setDocString("Manufactured relativistic Vlasov transport (quadratic bubble product) in prescribed constant fields.\n");
  cmd.setOption("nx", &nx); cmd.setOption("nt", &nt); cmd.setOption("nux", &nux); cmd.setOption("nuz", &nuz);
  cmd.setOption("p", &p, "H1 order (flux degree p, field degree p-1)"); cmd.setOption("dp", &dp, "test enrichment (test degree p+dp)");
  cmd.setOption("quadratureDegree", &quadratureDegree, "minimum cubature degree of the bilinear form and Gram matrices");
  cmd.setOption("sampleDegree", &sampleDegree, "per-direction Gauss degree of the exact-error integral");
  cmd.setOption("beta0", &beta0, "lower end of u_x as v/c"); cmd.setOption("betaMax", &betaMax, "upper end of |u| as v/c");
  cmd.setOption("c", &c); cmd.setOption("qOverM", &qOverM); cmd.setOption("Ex", &Ex); cmd.setOption("By", &By);
  cmd.setOption("xWidth", &xWidth); cmd.setOption("tWidth", &tWidth);
  cmd.setOption("alpha", &alpha, "L^2 weight (alpha_0 with the transport scale)");
  cmd.setOption("alphaTransportScale", &alphaTransportScale,
                "C > 0: alpha_K = alpha + C [ (v_x,max/h_x)^2 + 1/h_t^2 + (a_x/h_ux)^2 + (a_z/h_uz)^2 ]");
  cmd.setOption("accelerationBounds", &accelerationBounds, "a_x,a_z, or auto: |q/m| (|Ex| + v_max |By|), |q/m| v_max |By|");
  cmd.setOption("inheritFrom", &inheritFrom,
                "nx,nt,nux,nuz of a uniform reference grid: evaluate the transport-scale weight and separable scales on its cells");
  cmd.setOption("separableTestNorm", "graphTestNorm", &separableTestNorm, "separable graph norm (needs alphaTransportScale)");
  cmd.setOption("serendipity", "fullTensor", &serendipity, "Serendipity bases (production) or full tensor-product bases");
  cmd.setOption("gramStudy", "noGramStudy", &gramStudy, "question G: kappa(G_sep^-1 G_graph) and PCG iterations on sampled cells");
  cmd.setOption("gramStudyOnly", "solveToo", &gramStudyOnly, "with --gramStudy: skip the solve");
  cmd.setOption("gramStudyCells", &gramStudyCells, "cells for --gramStudy (evenly spaced through the cell list; <= 0: all)");
  cmd.setOption("gramTol", &gramTol, "PCG reduction of the preconditioned residual");
  cmd.setOption("gramSelfCheck", "noGramSelfCheck", &gramSelfCheck, "use the graph IP for both (kappa = 1)");
  if (cmd.parse(argc, argv) != Teuchos::CommandLineProcessor::PARSE_SUCCESSFUL) return -1;
  TEUCHOS_TEST_FOR_EXCEPTION(Teuchos::GlobalMPISession::getNProc() != 1, std::invalid_argument, "one MPI rank");
  TEUCHOS_TEST_FOR_EXCEPTION(separableTestNorm && !(alphaTransportScale > 0) && !gramStudyOnly, std::invalid_argument, "separable norm needs alphaTransportScale");
  TEUCHOS_TEST_FOR_EXCEPTION(quadratureDegree < 2 * (p + dp) || sampleDegree < 2 * std::max(2, p - 1), std::invalid_argument,
                             "underintegrated bilinear form or error quadrature");

  const auto start = Clock::now();
  const double uMax = properVelocityFromBeta(betaMax, c), uMin = properVelocityFromBeta(beta0, c);
  const std::array<double, 4> lower = {0, 0, uMin, -uMax}, width = {xWidth, tWidth, uMax - uMin, 2 * uMax};
  const std::array<int, 4> counts = {nx, nt, nux, nuz};
  vector<vector<double>> vertices(4);
  for (int d = 0; d < 4; d++) vertices[d] = uniformVertices(lower[d], width[d], counts[d]);

  vector<double> bounds;
  if (accelerationBounds == "auto")
    bounds = {std::abs(qOverM) * (std::abs(Ex) + betaMax * c * std::abs(By)), std::abs(qOverM) * betaMax * c * std::abs(By)};
  else bounds = parseList(accelerationBounds);
  TEUCHOS_TEST_FOR_EXCEPTION(bounds.size() != 2, std::invalid_argument, "accelerationBounds: two values");

  vector<vector<double>> reference;
  if (!inheritFrom.empty())
  {
    const auto base = parseList(inheritFrom);
    TEUCHOS_TEST_FOR_EXCEPTION(base.size() != 4, std::invalid_argument, "inheritFrom: four counts");
    for (int d = 0; d < 4; d++)
    {
      const int nb = int(base[d]);
      TEUCHOS_TEST_FOR_EXCEPTION(nb < 1 || counts[d] % nb != 0, std::invalid_argument, "inheritFrom counts must divide the mesh counts");
      reference.push_back(uniformVertices(lower[d], width[d], nb));
    }
  }

  auto spatial = MeshFactory::intervalMeshTopology(vertices[0]);
  auto fields = Teuchos::rcp(new PrescribedFields(qOverM, Ex, By));
  RelativisticVlasovSpaceTimeFormulation form(c, qOverM, 1, fields, spatial, vertices[1], vertices[2], vertices[3], {}, p, dp, 0,
      RelativisticVlasovSpaceTimeFormulation::GraphTestSpaceInnerProduct, alpha,
      serendipity ? BASIS_FAMILY_SERENDIPITY : BASIS_FAMILY_HIERARCHICAL, 0, false,
      0.0, {}, alphaTransportScale, bounds, separableTestNorm, reference);
  std::cout << "setup nx=" << nx << " nt=" << nt << " nux=" << nux << " nuz=" << nuz << " p=" << p << " dp=" << dp
            << " test_norm=" << (separableTestNorm ? "separable" : "graph") << " alpha=" << alpha
            << " alphaTransportScale=" << alphaTransportScale << " acceleration_bounds=" << bounds[0] << "," << bounds[1]
            << " inheritFrom=" << (inheritFrom.empty() ? "none" : inheritFrom)
            << " basis=" << (serendipity ? "serendipity" : "full_tensor") << "\n";

  auto solution = form.vlasovSolution();
  auto mesh = solution->mesh();
  if (gramStudy)
  {
    // question G: the formulation with the other test norm (same weight, scales and mesh) supplies the second IP
    RelativisticVlasovSpaceTimeFormulation other(c, qOverM, 1, fields, spatial, vertices[1], vertices[2], vertices[3], {}, p, dp, 0,
        RelativisticVlasovSpaceTimeFormulation::GraphTestSpaceInnerProduct, alpha,
        serendipity ? BASIS_FAMILY_SERENDIPITY : BASIS_FAMILY_HIERARCHICAL, 0, false,
        0.0, {}, alphaTransportScale, bounds, !separableTestNorm, reference);
    IPPtr ipThis = solution->ip(), ipOther = other.vlasovSolution()->ip();
    IPPtr ipGraph = separableTestNorm ? ipOther : ipThis, ipSep = separableTestNorm ? ipThis : ipOther;
    if (gramSelfCheck) ipSep = ipGraph;   // sanity check: kappa = 1, one PCG iteration
    const auto cell = *mesh->getActiveCellIDsGlobal().begin();
    const int enrichment = std::max(0, quadratureDegree - BasisCache::basisCacheForCell(mesh, cell, true)->cubatureDegree());
    SeparableGraphNorm::gramPreconditionerStudy(mesh, ipGraph, ipSep, gramStudyCells, gramTol, enrichment);
  }
  if (!gramStudyOnly)
  {
  auto bc = BC::bc();
  bc->addDirichlet(form.t_n_hat(), SpatialFilter::allSpace(), Function::zero());
  solution->setBC(bc);

  // manufactured source s = beta . grad f, beta = (v_x, 1, a_x, a_z), f = prod_d 4 z_d (1 - z_d)
  std::array<FunctionPtr, 4> bubbleFn, derivative;
  for (int d = 0; d < 4; ++d)
  {
    auto z = (MonomialFunction::xi_n(d, 1) - lower[d]) / width[d];
    bubbleFn[d] = 4 * z * (1 - z);
    derivative[d] = 4 * (1 - 2 * z) / width[d];
  }
  auto a = form.a();
  std::array<FunctionPtr, 4> beta = {form.v_i(0), Function::constant(1), a[0], a[1]};
  FunctionPtr source = Function::zero();
  for (int d = 0; d < 4; ++d)
  {
    FunctionPtr term = beta[d];
    for (int e = 0; e < 4; ++e) term = term * (e == d ? derivative[e] : bubbleFn[e]);
    source = source + term;
  }
  auto rhs = RHS::rhs();
  rhs->addTerm(source * form.w());
  solution->setRHS(rhs);
  solution->setUseCondensedSolve(false);
  const auto cell0 = *mesh->getActiveCellIDsGlobal().begin();
  const int baseDegree = BasisCache::basisCacheForCell(mesh, cell0, false)->cubatureDegree();
  solution->setCubatureEnrichmentDegree(std::max(0, quadratureDegree - baseDegree));
  const double setupSeconds = elapsed(start);
  const auto solveStart = Clock::now();
  const int status = solution->solve(Solver::getSolver(Solver::KLU, false));
  TEUCHOS_TEST_FOR_EXCEPTION(status != 0, std::runtime_error, "solve failed");
  const double solveSeconds = elapsed(solveStart);

  // exact relative L^2 error by a tensor Gauss rule on each cell
  auto cubature = CubatureFactory().create(CellTopology::line(), sampleDegree);
  auto q = cubature->allocateCubaturePoints();
  auto w = cubature->allocateCubatureWeights();
  cubature->getCubature(q, w);
  const int n = q.extent_int(0), nq = n * n * n * n;
  FieldContainer<double> refPoints(nq, 4);
  vector<double> weights(nq);
  for (int k = 0; k < nq; ++k)
  {
    int ordinal = k; weights[k] = 1;
    for (int d = 0; d < 4; ++d) { const int i = ordinal % n; ordinal /= n; refPoints(k, d) = q(i, 0); weights[k] *= w(i); }
  }
  auto f = Function::solution(form.f(), solution);
  double norm2 = 0, error2 = 0, fNorm2 = 0, fIntegral = 0;
  for (const auto cellID : mesh->getActiveCellIDsGlobal())
  {
    auto cache = BasisCache::basisCacheForCell(mesh, cellID);
    cache->setRefCellPointsFC(refPoints);
    const auto &nodes = cache->getPhysicalCellNodes();
    double jacobian = 1;
    for (int d = 0; d < 4; ++d)
    {
      double lo = nodes(0, 0, d), hi = lo;
      for (int node = 1; node < nodes.dimension(1); ++node) { lo = std::min(lo, nodes(0, node, d)); hi = std::max(hi, nodes(0, node, d)); }
      jacobian *= (hi - lo) / 2;
    }
    const auto &points = cache->getPhysicalCubaturePointsFC();
    FieldContainer<double> values(1, nq);
    f->values(values, cache);
    for (int k = 0; k < nq; ++k)
    {
      double exact = 1;
      for (int d = 0; d < 4; ++d) exact *= bubble(points(0, k, d), lower[d], lower[d] + width[d]);
      const double value = values(0, k), weight = jacobian * weights[k];
      norm2 += weight * exact * exact; error2 += weight * (value - exact) * (value - exact);
      fNorm2 += weight * value * value; fIntegral += weight * value;
    }
  }
  std::cout << std::setprecision(12) << "result relative_exact_l2_error=" << std::sqrt(error2 / norm2)
            << " f_l2_norm=" << std::sqrt(fNorm2) << " f_integral=" << fIntegral << " dofs=" << mesh->numGlobalDofs()
            << " setup_seconds=" << setupSeconds << " solve_seconds=" << solveSeconds << " total_seconds=" << elapsed(start) << "\n";
  } // !gramStudyOnly
  }
  Camellia::finalize(false);
  return 0;
}
