#pragma once
//
// Norm or preconditioner (separable-graph-norm paper, question G): on selected cells, the element Gram matrices of two test
// inner products A (the graph norm) and B (the separable norm) on the same test space, and
//   - the extreme generalized eigenvalues of (A, B), so kappa(B^{-1} A) = lambda_max / lambda_min;
//   - the number of preconditioned-CG iterations for A y = r with the exact B^{-1} as preconditioner (Cholesky of B, which
//     the fast diagonalization applies exactly), from y = 0, a fixed-seed random r, until the preconditioned residual
//     (r^T B^{-1} r)^{1/2} has fallen by the factor tol.
// Serial and dense per cell.  Output: one "gram cell=..." line per cell and a "gram summary" line (worst over the cells).
//

#include "Camellia.h"

#include <Teuchos_LAPACK.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace SeparableGraphNorm
{
  using Camellia::GlobalIndexType;
  struct GramCellResult { double lambdaMin, lambdaMax; int pcgIterations; int n; };

  inline GramCellResult gramCellStudy(Camellia::MeshPtr mesh, Camellia::IPPtr ipA, Camellia::IPPtr ipB, GlobalIndexType cellID,
                                      double tol, int cubatureEnrichment)
  {
    using namespace Camellia;
    auto testOrder = mesh->getElementType(cellID)->testOrderPtr;
    BasisCachePtr cache = BasisCache::basisCacheForCell(mesh, cellID, true, cubatureEnrichment);
    const int n = testOrder->totalDofs();
    FieldContainer<double> A(1, n, n), B(1, n, n);
    ipA->computeInnerProductMatrix(A, testOrder, cache);
    ipB->computeInnerProductMatrix(B, testOrder, cache);
    std::vector<double> a(n * n), b(n * n), bChol(n * n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
      {
        a[i + n * j] = 0.5 * (A(0, i, j) + A(0, j, i));
        b[i + n * j] = 0.5 * (B(0, i, j) + B(0, j, i));
      }
    bChol = b;
    Teuchos::LAPACK<int, double> lapack;
    int info = 0;
    lapack.POTRF('L', n, bChol.data(), n, &info);
    TEUCHOS_TEST_FOR_EXCEPTION(info != 0, std::runtime_error, "separable Gram not SPD on cell " << cellID << ", info = " << info);

    // preconditioned CG on A y = r
    std::mt19937 rng(12345 + cellID);
    std::normal_distribution<double> normal;
    std::vector<double> r(n), z(n), p(n), q(n), y(n, 0.0);
    for (auto &v : r) v = normal(rng);
    auto precondition = [&](const std::vector<double> &in, std::vector<double> &out) {
      out = in; int inf = 0; lapack.POTRS('L', n, 1, bChol.data(), n, out.data(), n, &inf);
    };
    auto dot = [&](const std::vector<double> &u, const std::vector<double> &v) {
      double s = 0; for (int i = 0; i < n; i++) s += u[i] * v[i]; return s;
    };
    precondition(r, z);
    double rz = dot(r, z);
    const double rz0 = rz;
    p = z;
    int it = 0;
    const int maxIt = 10 * n;
    while (it < maxIt && std::sqrt(rz / rz0) > tol)
    {
      for (int i = 0; i < n; i++) { double s = 0; for (int k = 0; k < n; k++) s += a[i + n * k] * p[k]; q[i] = s; }
      const double alpha = rz / dot(p, q);
      for (int i = 0; i < n; i++) { y[i] += alpha * p[i]; r[i] -= alpha * q[i]; }
      precondition(r, z);
      const double rzNew = dot(r, z);
      const double beta = rzNew / rz;
      rz = rzNew;
      for (int i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
      it++;
    }

    // generalized eigenvalues of (A, B)
    std::vector<double> W(n), work(1);
    lapack.SYGV(1, 'N', 'L', n, a.data(), n, b.data(), n, W.data(), work.data(), -1, &info);
    work.resize((int)work[0]);
    lapack.SYGV(1, 'N', 'L', n, a.data(), n, b.data(), n, W.data(), work.data(), (int)work.size(), &info);
    TEUCHOS_TEST_FOR_EXCEPTION(info != 0, std::runtime_error, "SYGV failed on cell " << cellID << ", info = " << info);
    return {W[0], W[n - 1], it, n};
  }

  //! the study on up to maxCells cells, evenly spaced through the active cell list (all if maxCells <= 0)
  inline void gramPreconditionerStudy(Camellia::MeshPtr mesh, Camellia::IPPtr ipGraph, Camellia::IPPtr ipSeparable,
                                      int maxCells, double tol, int cubatureEnrichment)
  {
    const auto cellSet = mesh->getActiveCellIDsGlobal();
    std::vector<GlobalIndexType> cells(cellSet.begin(), cellSet.end());
    std::vector<GlobalIndexType> chosen;
    if (maxCells <= 0 || maxCells >= int(cells.size())) chosen = cells;
    else for (int i = 0; i < maxCells; i++) chosen.push_back(cells[(size_t(i) * (cells.size() - 1)) / std::max(1, maxCells - 1)]);
    double worstKappa = 0, lmin = 1e300, lmax = 0; int itMax = 0, itMin = 1 << 30, n = 0;
    for (auto cellID : chosen)
    {
      auto res = gramCellStudy(mesh, ipGraph, ipSeparable, cellID, tol, cubatureEnrichment);
      const double kappa = res.lambdaMax / res.lambdaMin;
      std::cout << std::setprecision(6) << "gram cell=" << cellID << " test_dofs=" << res.n << " lambda_min=" << res.lambdaMin
                << " lambda_max=" << res.lambdaMax << " kappa=" << kappa << " pcg_iterations=" << res.pcgIterations << "\n";
      worstKappa = std::max(worstKappa, kappa); lmin = std::min(lmin, res.lambdaMin); lmax = std::max(lmax, res.lambdaMax);
      itMax = std::max(itMax, res.pcgIterations); itMin = std::min(itMin, res.pcgIterations); n = res.n;
    }
    std::cout << std::setprecision(6) << "gram summary cells=" << chosen.size() << " test_dofs=" << n << " kappa_max=" << worstKappa
              << " lambda_min=" << lmin << " lambda_max=" << lmax << " pcg_min=" << itMin << " pcg_max=" << itMax
              << " tol=" << tol << std::endl;
  }
}
