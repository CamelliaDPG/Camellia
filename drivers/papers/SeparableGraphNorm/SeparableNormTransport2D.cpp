//
// SeparableNormTransport2D: reproducer for the separable-graph-norm paper (two-dimensional experiments).
//
// Ultraweak DPG for constant-coefficient linear transport  beta . grad u = s  on (0,X) x (0,T), beta = (b, 1), with the
// field u, the flux trace q_n = (beta . n) u on the mesh skeleton (ConvectionFormulation), inflow data imposed on the flux,
// and a broken test space.  Degrees as in the Vlasov formulations (and the paper): with H1 order p,
//
//   field Q_{p-1}, flux traces of degree p (trial order enhancement +1 on the flux), test space Q_{p + dp}.
//
// --fluxEnhancement=0 gives flux traces of degree p-1 instead (the convention of the Python prototype, for cross-checks).
//
// Test norms on each cell K (sides h_x, h_t):
//   graph:      alpha_K |v|^2 + |beta . grad v|^2
//   separable:  alpha_K |v|^2 + s_x^2 |d_x v|^2 + s_t^2 |d_t v|^2        (s_x = |b|, s_t = 1 unless overridden)
//   l2:         alpha_K |v|^2
// Weights:
//   const:      alpha_K = alpha0
//   ts:         alpha_K = alpha0 + C [ (s_x / h_x)^2 + (s_t / h_t)^2 ]              (transport scale)
//   inherit:    the ts formula with the sides of the cell of a uniform base mesh (baseNx x baseNt) containing K
//
// Reported (key=value lines):
//   relative L^2 error of u, L^2 best-approximation error (elementwise L^2 projection), their ratio, mass error, min u;
//   with --spectrum: the extreme generalized eigenvalues of (S_f, M_f), where S_f is the energy (DPG stiffness matrix)
//   with all free traces eliminated (Schur complement) and the inflow traces removed (zero data), and M_f the field
//   L^2 mass matrix.  These are the constants of  lambda_min |u|^2 <= min_traces |(u, q)|_E^2 <= lambda_max |u|^2.
//   The spectrum path is serial and dense: meant for meshes up to ~16 x 16 at p <= 3.
//
// Exact solutions (--solution): zero (spectrum only), smooth: sin(pi x) e^{-t} + x t, pulse: exp(-((x - b t - x0)/w)^2).
//

#include "Camellia.h"
#include "ConvectionFormulation.h"
#include "GlobalDofAssignment.h"
#include "SerialDenseWrapper.h"
#include "GramStudy.hpp"

#include <Kokkos_Core.hpp>
#include <Teuchos_GlobalMPISession.hpp>
#include <Teuchos_LAPACK.hpp>

#include <algorithm>
#include <fstream>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <set>

using namespace Camellia;
using namespace std;

namespace
{
  //! a scalar function given by a C++ callable of (x, t)
  class Lambda2D : public SimpleFunction<double>
  {
    std::function<double(double, double)> _f;
  public:
    explicit Lambda2D(std::function<double(double, double)> f) : SimpleFunction<double>("Lambda2D", 2), _f(std::move(f)) {}
    double value(double x, double y) override { return _f(x, y); }
  };
  FunctionPtr lambda2D(std::function<double(double, double)> f) { return Teuchos::rcp(new Lambda2D(std::move(f))); }

  //! sqrt(alpha_K), constant on each cell; alpha_K from the cell's box (ts) or the base-mesh cell containing it (inherit)
  class SqrtCellWeight : public TFunction<double>
  {
    string _weight;
    double _alpha0, _C, _sx, _st, _Hx, _Ht;
  public:
    SqrtCellWeight(string weight, double alpha0, double C, double sx, double st, double Hx, double Ht)
        : TFunction<double>(0), _weight(std::move(weight)), _alpha0(alpha0), _C(C), _sx(sx), _st(st), _Hx(Hx), _Ht(Ht) {}
    double alpha(double hx, double ht) const
    {
      if (_weight == "const") return _alpha0;
      if (_weight == "ts") return _alpha0 + _C * ((_sx / hx) * (_sx / hx) + (_st / ht) * (_st / ht));
      return _alpha0 + _C * ((_sx / _Hx) * (_sx / _Hx) + (_st / _Ht) * (_st / _Ht));   // inherit (uniform base mesh)
    }
    void values(Camellia::FieldContainer<double> &values, BasisCachePtr basisCache) override
    {
      const auto &nodes = basisCache->getPhysicalCellNodes();   // (C, N, D)
      const int numCells = values.dimension(0), numPoints = values.dimension(1), numNodes = nodes.dimension(1);
      for (int c = 0; c < numCells; c++)
      {
        double xmin = nodes(c, 0, 0), xmax = xmin, tmin = nodes(c, 0, 1), tmax = tmin;
        for (int n = 1; n < numNodes; n++)
        {
          xmin = std::min(xmin, nodes(c, n, 0)); xmax = std::max(xmax, nodes(c, n, 0));
          tmin = std::min(tmin, nodes(c, n, 1)); tmax = std::max(tmax, nodes(c, n, 1));
        }
        const double w = std::sqrt(alpha(xmax - xmin, tmax - tmin));
        for (int p = 0; p < numPoints; p++) values(c, p) = w;
      }
    }
  };

  //! extreme eigenvalues of the field energy (traces eliminated) against the field mass; serial, dense
  //! with modesFile: also the lowest numModes eigenvectors, written as cell means (mode, lambda, x, t, mean) to a CSV file
  void fieldEnergySpectrum(SolutionPtr soln, MeshPtr mesh, BCPtr bcZero, VarPtr u, int numToPrint,
                           const string &modesFile = "", int numModes = 0)
  {
    soln->initializeLHSVector();
    soln->initializeStiffnessAndLoad();
    soln->populateStiffnessAndLoad();   // stiffness before BCs are imposed
    Camellia::FieldContainer<double> K;
    SerialDenseWrapper::extractFCFromTMatrix(soln->getStiffnessMatrix(), K);
    const int N = K.dimension(0);

    Camellia::FieldContainer<GlobalIndexType> bcIndices; Camellia::FieldContainer<double> bcValues;
    mesh->boundary().bcsToImpose(bcIndices, bcValues, *bcZero, mesh.get());
    std::set<int> bcDofs;
    for (int i = 0; i < bcIndices.size(); i++) bcDofs.insert(bcIndices[i]);

    // field dofs (global) and the field mass matrix in that numbering
    std::vector<int> fieldDofs;
    std::map<int, int> fieldPos;
    const auto cellIDs = mesh->getActiveCellIDsGlobal();
    for (auto cellID : cellIDs)
      for (auto g : mesh->globalDofAssignment()->globalDofIndicesForFieldVariable(cellID, u->ID()))
      {
        fieldPos[g] = fieldDofs.size(); fieldDofs.push_back(g);
      }
    const int nf = fieldDofs.size();
    std::vector<double> M(nf * nf, 0.0);
    struct CellMean { double x, t, area; std::vector<std::pair<int, double>> integrals; };
    std::vector<CellMean> cellMeans;
    for (auto cellID : cellIDs)
    {
      BasisCachePtr bc = BasisCache::basisCacheForCell(mesh, cellID);
      BasisPtr basis = mesh->getElementType(cellID)->trialOrderPtr->getBasis(u->ID());
      auto vals = bc->getTransformedValues(basis, OP_VALUE);
      auto wvals = bc->getTransformedWeightedValues(basis, OP_VALUE);
      const auto g = mesh->globalDofAssignment()->globalDofIndicesForFieldVariable(cellID, u->ID());
      const int F = basis->getCardinality(), P = vals->dimension(2);
      {
        const auto &nodes = bc->getPhysicalCellNodes();
        double xmin = nodes(0, 0, 0), xmax = xmin, tmin = nodes(0, 0, 1), tmax = tmin;
        for (int n = 1; n < nodes.dimension(1); n++)
        {
          xmin = std::min(xmin, nodes(0, n, 0)); xmax = std::max(xmax, nodes(0, n, 0));
          tmin = std::min(tmin, nodes(0, n, 1)); tmax = std::max(tmax, nodes(0, n, 1));
        }
        CellMean cm{0.5 * (xmin + xmax), 0.5 * (tmin + tmax), (xmax - xmin) * (tmax - tmin), {}};
        for (int i = 0; i < F; i++)
        {
          double s = 0; for (int p = 0; p < P; p++) s += (*wvals)(0, i, p);
          cm.integrals.push_back({fieldPos[g[i]], s});
        }
        cellMeans.push_back(cm);
      }
      for (int i = 0; i < F; i++)
        for (int j = 0; j < F; j++)
        {
          double s = 0; for (int p = 0; p < P; p++) s += (*vals)(0, i, p) * (*wvals)(0, j, p);
          M[fieldPos[g[i]] + nf * fieldPos[g[j]]] += s;
        }
    }
    std::vector<int> traceDofs;
    for (int i = 0; i < N; i++)
      if (!fieldPos.count(i) && !bcDofs.count(i)) traceDofs.push_back(i);
    const int nt = traceDofs.size();

    {
      int zeroDiag = 0, zeroDiagTrace = 0;
      for (int i = 0; i < N; i++) if (K(i, i) == 0.0) { zeroDiag++; if (!fieldPos.count(i) && !bcDofs.count(i)) zeroDiagTrace++; }
      std::cout << "spectrum dofs=" << N << " (matrix " << K.dimension(0) << "x" << K.dimension(1) << ") field=" << nf
                << " bc=" << bcDofs.size() << " free_trace=" << nt << " zero_diagonals=" << zeroDiag
                << " (free trace: " << zeroDiagTrace << ")";
      if (nt > 0) std::cout << " K_tt(0,0)=" << K(traceDofs[0], traceDofs[0]) << " first_trace_dof=" << traceDofs[0];
      std::cout << std::endl;
    }
    // S = K_ff - K_ft K_tt^{-1} K_tf   (column-major)
    Teuchos::LAPACK<int, double> lapack;
    std::vector<double> Ktt(nt * nt), Ktf(nt * nf), S(nf * nf);
    for (int j = 0; j < nt; j++) for (int i = 0; i < nt; i++) Ktt[i + nt * j] = K(traceDofs[i], traceDofs[j]);
    for (int j = 0; j < nf; j++) for (int i = 0; i < nt; i++) Ktf[i + nt * j] = K(traceDofs[i], fieldDofs[j]);
    for (int j = 0; j < nf; j++) for (int i = 0; i < nf; i++) S[i + nf * j] = K(fieldDofs[i], fieldDofs[j]);
    int info = 0;
    lapack.POTRF('L', nt, Ktt.data(), nt, &info);
    TEUCHOS_TEST_FOR_EXCEPTION(info != 0, std::runtime_error, "trace block not SPD, info = " << info);
    std::vector<double> X = Ktf;
    lapack.POTRS('L', nt, nf, Ktt.data(), nt, X.data(), nt, &info);
    for (int j = 0; j < nf; j++)
      for (int i = 0; i < nf; i++)
      {
        double s = 0; for (int k = 0; k < nt; k++) s += Ktf[k + nt * i] * X[k + nt * j];
        S[i + nf * j] -= s;
      }
    std::vector<double> W(nf), work(1);
    const char jobz = modesFile.empty() ? 'N' : 'V';   // 'V': S is overwritten by the M-orthonormal eigenvectors
    lapack.SYGV(1, jobz, 'L', nf, S.data(), nf, M.data(), nf, W.data(), work.data(), -1, &info);
    work.resize((int)work[0]);
    lapack.SYGV(1, jobz, 'L', nf, S.data(), nf, M.data(), nf, W.data(), work.data(), (int)work.size(), &info);
    TEUCHOS_TEST_FOR_EXCEPTION(info != 0, std::runtime_error, "SYGV failed, info = " << info);
    std::cout << std::setprecision(12) << "spectrum field_dofs=" << nf << " free_trace_dofs=" << nt
              << " bc_dofs=" << bcDofs.size() << " lambda_min=" << W[0] << " lambda_max=" << W[nf - 1] << "\n";
    std::cout << "spectrum lowest:";
    for (int i = 0; i < std::min(numToPrint, nf); i++) std::cout << " " << W[i];
    std::cout << "\n";
    if (!modesFile.empty())
    {
      std::ofstream out(modesFile);
      TEUCHOS_TEST_FOR_EXCEPTION(!out, std::runtime_error, "cannot write " << modesFile);
      out << std::setprecision(12) << "mode,lambda,x,t,mean\n";
      for (int j = 0; j < std::min(numModes, nf); j++)
        for (const auto &cm : cellMeans)
        {
          double s = 0; for (const auto &e : cm.integrals) s += S[e.first + nf * j] * e.second;
          out << j << ',' << W[j] << ',' << cm.x << ',' << cm.t << ',' << s / cm.area << '\n';
        }
      std::cout << "modes written=" << std::min(numModes, nf) << " file=" << modesFile << "\n";
    }
  }
}

int main(int argc, char *argv[])
{
  Teuchos::GlobalMPISession mpiSession(&argc, &argv, NULL);
  Kokkos::initialize(argc, argv);
  {
  Teuchos::CommandLineProcessor cmdp(false, true);
  int p = 2, dp = 2, fluxEnhancement = 1, nx = 8, nt = 8, baseNx = 4, baseNt = 4, cubatureEnrichment = 6, numToPrint = 4;
  double X = 1.0, T = 1.0, b = 0.5, alpha0 = 1.0, C = 1.6, sx = -1, st = 1.0, pulseWidth = 0.12, pulseX0 = 0.3;
  string norm = "graph", weight = "const", solution = "smooth";
  bool spectrum = false;
  bool gramStudy = false; int gramStudyCells = 4; double gramTol = 1e-8;
  string modesFile = ""; int numModes = 3;
  cmdp.setOption("p", &p, "H1 order: field Q_{p-1}, flux traces degree p (with fluxEnhancement 1)");
  cmdp.setOption("dp", &dp, "test enrichment relative to the H1 order: test Q_{p+dp}");
  cmdp.setOption("fluxEnhancement", &fluxEnhancement, "flux degree p - 1 + fluxEnhancement (1: Vlasov convention)");
  cmdp.setOption("nx", &nx); cmdp.setOption("nt", &nt);
  cmdp.setOption("X", &X); cmdp.setOption("T", &T);
  cmdp.setOption("b", &b, "beta = (b, 1)");
  cmdp.setOption("norm", &norm, "graph | separable | l2");
  cmdp.setOption("weight", &weight, "const | ts | inherit");
  cmdp.setOption("alpha0", &alpha0); cmdp.setOption("C", &C, "transport-scale constant (ts, inherit)");
  cmdp.setOption("baseNx", &baseNx, "inherit: uniform base mesh"); cmdp.setOption("baseNt", &baseNt);
  cmdp.setOption("sx", &sx, "separable-norm scale in x (< 0: |b|)"); cmdp.setOption("st", &st, "scale in t");
  cmdp.setOption("solution", &solution, "zero | smooth | pulse");
  cmdp.setOption("pulseWidth", &pulseWidth); cmdp.setOption("pulseX0", &pulseX0);
  cmdp.setOption("spectrum", "noSpectrum", &spectrum, "field-energy spectrum (serial, dense)");
  cmdp.setOption("numEigenvalues", &numToPrint, "number of lowest eigenvalues to print");
  cmdp.setOption("modesFile", &modesFile, "with --spectrum: write the lowest eigenmodes (cell means) to this CSV file");
  cmdp.setOption("numModes", &numModes, "number of eigenmodes for --modesFile");
  cmdp.setOption("gramStudy", "noGramStudy", &gramStudy, "question G: kappa(G_sep^-1 G_graph) and PCG iterations per cell");
  cmdp.setOption("gramStudyCells", &gramStudyCells, "cells for --gramStudy (evenly spaced; <= 0: all)");
  cmdp.setOption("gramTol", &gramTol, "PCG reduction of the preconditioned residual for --gramStudy");
  cmdp.setOption("cubatureEnrichment", &cubatureEnrichment);
  if (cmdp.parse(argc, argv) != Teuchos::CommandLineProcessor::PARSE_SUCCESSFUL) return -1;
  if (sx < 0) sx = std::fabs(b);
  TEUCHOS_TEST_FOR_EXCEPTION(norm != "graph" && norm != "separable" && norm != "l2", std::invalid_argument, "norm");
  TEUCHOS_TEST_FOR_EXCEPTION(weight != "const" && weight != "ts" && weight != "inherit", std::invalid_argument, "weight");
  TEUCHOS_TEST_FOR_EXCEPTION(p < 1 || dp < 0, std::invalid_argument, "need p >= 1, dp >= 0");
  TEUCHOS_TEST_FOR_EXCEPTION(spectrum && Teuchos::GlobalMPISession::getNProc() != 1, std::invalid_argument,
                             "the spectrum path is serial");

  FunctionPtr betaFn = Function::vectorize(Function::constant(b), Function::constant(1.0));
  ConvectionFormulation form(2, betaFn);
  BFPtr bf = form.bf();
  VarPtr u = form.u(), qHat = form.q_n_hat(), v = form.v();

  std::map<int, int> trialEnhancements;
  if (fluxEnhancement != 0) trialEnhancements[qHat->ID()] = fluxEnhancement;
  MeshPtr mesh = MeshFactory::rectilinearMesh(bf, {X, T}, {nx, nt}, p, dp, {}, trialEnhancements);

  FunctionPtr sqrtAlpha = Teuchos::rcp(new SqrtCellWeight(weight, alpha0, C, sx, st, X / baseNx, T / baseNt));
  IPPtr ip = IP::ip();
  ip->addTerm(sqrtAlpha * v);
  if (norm == "graph") ip->addTerm(betaFn * v->grad());
  else if (norm == "separable") { ip->addTerm(sx * v->dx()); ip->addTerm(st * v->dy()); }
  if (gramStudy)
  {
    // question G: graph-norm Gram vs the separable Gram as its preconditioner, on the same weight and test space
    IPPtr ipGraph = IP::ip(), ipSep = IP::ip();
    ipGraph->addTerm(sqrtAlpha * v); ipGraph->addTerm(betaFn * v->grad());
    ipSep->addTerm(sqrtAlpha * v); ipSep->addTerm(sx * v->dx()); ipSep->addTerm(st * v->dy());
    SeparableGraphNorm::gramPreconditionerStudy(mesh, ipGraph, ipSep, gramStudyCells, gramTol, cubatureEnrichment);
  }

  // exact solution and source s = beta . grad u
  std::function<double(double, double)> ue, se;
  if (solution == "zero") { ue = [](double, double) { return 0.0; }; se = ue; }
  else if (solution == "smooth")
  {
    ue = [](double x, double t) { return std::sin(M_PI * x) * std::exp(-t) + x * t; };
    se = [b](double x, double t) {
      const double ux = M_PI * std::cos(M_PI * x) * std::exp(-t) + t, ut = -std::sin(M_PI * x) * std::exp(-t) + x;
      return b * ux + ut; };
  }
  else if (solution == "pulse")
  {
    ue = [b, pulseWidth, pulseX0](double x, double t) {
      const double g = (x - b * t - pulseX0) / pulseWidth; return std::exp(-g * g); };
    se = [](double, double) { return 0.0; };   // constant along characteristics
  }
  else TEUCHOS_TEST_FOR_EXCEPTION(true, std::invalid_argument, "solution");
  FunctionPtr uExact = lambda2D(ue), sFn = lambda2D(se);

  RHSPtr rhs = RHS::rhs();
  rhs->addTerm(sFn * v);
  FunctionPtr n = Function::normal();
  FunctionPtr betaDotN = b * n->x() + n->y();
  // inflow boundary for constant beta = (b, 1): t = 0, and x = 0 (b > 0) or x = X (b < 0).  (SpatialFilter::inflowFilter
  // does not implement the device-view matching that BC imposition uses.)
  SpatialFilterPtr inflow = SpatialFilter::matchingY(0.0);
  if (b > 0) inflow = SpatialFilter::unionFilter(inflow, SpatialFilter::matchingX(0.0));
  if (b < 0) inflow = SpatialFilter::unionFilter(inflow, SpatialFilter::matchingX(X));
  BCPtr bc = BC::bc();
  bc->addDirichlet(qHat, inflow, betaDotN * uExact);
  BCPtr bcZero = BC::bc();
  bcZero->addDirichlet(qHat, inflow, Function::zero());

  {
    const auto cellID = *mesh->getActiveCellIDsGlobal().begin();
    auto et = mesh->getElementType(cellID);
    std::cout << "degrees field=" << et->trialOrderPtr->getBasis(u->ID())->getDegree()
              << " flux=" << et->trialOrderPtr->getBasis(qHat->ID(), 0)->getDegree()
              << " test=" << et->testOrderPtr->getBasis(v->ID())->getDegree() << "\n";
    std::cout << "setup norm=" << norm << " weight=" << weight << " alpha0=" << alpha0 << " C=" << C << " b=" << b
              << " sx=" << sx << " st=" << st << " X=" << X << " T=" << T << " nx=" << nx << " nt=" << nt
              << " p=" << p << " dp=" << dp << " fluxEnhancement=" << fluxEnhancement << " solution=" << solution << std::endl;
  }

  SolutionPtr soln = Solution::solution(bf, mesh, bc, rhs, ip);
  soln->setCubatureEnrichmentDegree(cubatureEnrichment);   // load, inflow-data projection
  if (solution != "zero")
  {
    soln->solve();
    FunctionPtr uh = Function::solution(u, soln);
    const double err = (uh - uExact)->l2norm(mesh, cubatureEnrichment);
    const double unorm = uExact->l2norm(mesh, cubatureEnrichment);
    SolutionPtr proj = Solution::solution(bf, mesh, bc, rhs, ip);
    proj->setCubatureEnrichmentDegree(cubatureEnrichment);  // the projection of a non-polynomial u needs it
    std::map<int, FunctionPtr> exactMap; exactMap[u->ID()] = uExact;
    proj->projectOntoMesh(exactMap);
    const double best = (Function::solution(u, proj) - uExact)->l2norm(mesh, cubatureEnrichment);
    const double mass = uh->integrate(mesh, cubatureEnrichment), massEx = uExact->integrate(mesh, cubatureEnrichment);
    const double umin = uh->minimumValue(mesh, cubatureEnrichment);
    std::cout << std::setprecision(8) << "accuracy l2err=" << err << " l2rel=" << err / unorm << " best=" << best
              << " ratio=" << err / best << " mass_err=" << mass - massEx << " umin=" << umin << "\n";
  }
  if (spectrum) fieldEnergySpectrum(Solution::solution(bf, mesh, bcZero, RHS::rhs(), ip), mesh, bcZero, u, numToPrint,
                                    modesFile, numModes);
  }
  Camellia::finalize(false);
  return 0;
}
