#pragma once
// Resolution of the inflow boundary condition by the DPG trace space (Nate, 11-30): before refining for the energy
// error, refine until the inflow data are resolved by the trace variable on the inflow face to a relative tolerance.
//
// The MITL inflow trace on the cathode face x = 0 is the flux
//   g(t, u_x, u_z) = n (u_x / gamma(u_x, u_z)) M(u_x - u_0) M(u_z),   u_x > 0   (0 for u_x <= 0, a vertex),
// M a Gaussian of width sigma.  The trace space is, per face cell, polynomials of degree p in each tangential direction
// (t, u_x, u_z).  g is constant in t and the amplitude n cancels in a relative error, so the resolution is a 2D
// question on the velocity mesh alone: the relative L2 error of the cellwise L2 projection of
//   h(u_x, u_z) = (u_x / gamma) exp(-(u_x - u_0)^2 / 2 sigma^2) exp(-u_z^2 / 2 sigma^2)
// onto Q_p (tensor Legendre) on the (u_x, u_z) cells.  No solve.  The projection is basis-independent (an L2 projection
// onto the polynomial space), so this matches the trace projection of the TT and conventional drivers.
//
// refineInflow(): greedy bisection of single velocity bands (one u_x cell or one u_z cell), each step taking the band
// with the largest reduction of the squared error per added cell, until the relative error is at most the tolerance.
// numUniformRefinements later bisections of every cell are accounted for (the error is evaluated on the refined mesh).
#include "PlanarMITLCommon.hpp"
#include <Eigen/Dense>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace PlanarMITL
{
struct InflowData { double u0 = 0, sigma = 1, c = 1; int p = 2; };

namespace InflowResolutionDetail
{
// Gauss-Legendre nodes and weights on [-1, 1]
inline void gauss(int n, Eigen::VectorXd &x, Eigen::VectorXd &w)
{
  x.resize(n); w.resize(n);
  for (int i = 0; i < n; ++i)
  {
    double z = std::cos(M_PI * (i + 0.75) / (n + 0.5)), dp = 0;
    for (int it = 0; it < 100; ++it)
    {
      double p0 = 1, p1 = z;
      for (int k = 2; k <= n; ++k) { const double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
      dp = n * (z * p1 - p0) / (z * z - 1);
      const double dz = p1 / dp; z -= dz;
      if (std::abs(dz) < 1e-15) break;
    }
    x(i) = z; w(i) = 2 / ((1 - z * z) * dp * dp);
  }
}
inline double legendre(int k, double z)
{
  double p0 = 1, p1 = z;
  if (k == 0) return 1;
  for (int j = 2; j <= k; ++j) { const double p2 = ((2 * j - 1) * z * p1 - (j - 1) * p0) / j; p0 = p1; p1 = p2; }
  return p1;
}
inline std::vector<double> bisectAll(std::vector<double> v, int times)
{
  for (int r = 0; r < times; ++r)
  {
    std::vector<double> o;
    for (size_t i = 0; i + 1 < v.size(); ++i) { o.push_back(v[i]); o.push_back(0.5 * (v[i] + v[i + 1])); }
    o.push_back(v.back()); v = o;
  }
  return v;
}
} // namespace InflowResolutionDetail

/// Squared projection error per (u_x cell, u_z cell) and the squared norm of h; returns the relative L2 error.
inline double inflowProjectionError(const std::vector<double> &vx, const std::vector<double> &vz, const InflowData &d,
                                    Eigen::MatrixXd *cellError2 = nullptr, double *norm2Out = nullptr)
{
  using namespace InflowResolutionDetail;
  const int nq = std::max(2 * d.p + 12, 24);
  Eigen::VectorXd q, w; gauss(nq, q, w);
  const size_t nx = vx.size() - 1, nz = vz.size() - 1;
  if (cellError2) cellError2->setZero(Eigen::Index(nx), Eigen::Index(nz));
  // Legendre values at the nodes, and their squared norms on [-1, 1]
  Eigen::MatrixXd L(nq, d.p + 1);
  for (int i = 0; i < nq; ++i) for (int k = 0; k <= d.p; ++k) L(i, k) = legendre(k, q(i));
  double norm2 = 0, err2 = 0;
  for (size_t a = 0; a < nx; ++a)
  {
    const double xa = vx[a], xb = vx[a + 1], jx = 0.5 * (xb - xa);
    if (xb <= 0) continue;   // h = 0 for u_x <= 0 (u_x = 0 is a vertex)
    for (size_t b = 0; b < nz; ++b)
    {
      const double za = vz[b], zb = vz[b + 1], jz = 0.5 * (zb - za);
      Eigen::MatrixXd H(nq, nq);
      for (int i = 0; i < nq; ++i)
      {
        const double ux = xa + jx * (1 + q(i));
        for (int j = 0; j < nq; ++j)
        {
          const double uz = za + jz * (1 + q(j));
          H(i, j) = ux > 0 ? ux * inverseGamma(ux, uz, d.c) * std::exp(-0.5 * (ux - d.u0) * (ux - d.u0) / (d.sigma * d.sigma))
                                 * std::exp(-0.5 * uz * uz / (d.sigma * d.sigma)) : 0.0;
        }
      }
      // cell integrals: |h|^2 and the Legendre coefficients (orthogonal: |Pi h|^2 = sum c_kl^2 |L_k|^2 |L_l|^2)
      double h2 = 0;
      for (int i = 0; i < nq; ++i) for (int j = 0; j < nq; ++j) h2 += w(i) * w(j) * H(i, j) * H(i, j);
      h2 *= jx * jz;
      double ph2 = 0;
      for (int k = 0; k <= d.p; ++k)
        for (int l = 0; l <= d.p; ++l)
        {
          double c = 0;
          for (int i = 0; i < nq; ++i) for (int j = 0; j < nq; ++j) c += w(i) * w(j) * H(i, j) * L(i, k) * L(j, l);
          const double nk = 2.0 / (2 * k + 1), nl = 2.0 / (2 * l + 1);
          // c (reference) = coefficient * nk * nl; |Pi h|^2 on the cell = jx jz sum coef^2 nk nl
          ph2 += c * c / (nk * nl);
        }
      ph2 *= jx * jz;
      const double e2 = std::max(0.0, h2 - ph2);
      norm2 += h2; err2 += e2;
      if (cellError2) (*cellError2)(Eigen::Index(a), Eigen::Index(b)) = e2;
    }
  }
  if (norm2Out) *norm2Out = norm2;
  return norm2 > 0 ? std::sqrt(err2 / norm2) : 0.0;
}

/// Greedy band refinement of the base velocity vertices until the relative inflow projection error (on the mesh after
/// `uniformRefinements` further bisections) is at most `tolerance` (or maxSteps).  Logs each step.  Returns the error.
inline double refineInflow(std::vector<double> &vx, std::vector<double> &vz, const InflowData &d, double tolerance,
                           int uniformRefinements = 0, int maxSteps = 200, bool verbose = true)
{
  using namespace InflowResolutionDetail;
  auto errorOf = [&](const std::vector<double> &ax, const std::vector<double> &az) {
    return inflowProjectionError(bisectAll(ax, uniformRefinements), bisectAll(az, uniformRefinements), d);
  };
  double e = errorOf(vx, vz);
  if (verbose) std::cout << "inflow BC resolution: start, " << vx.size() - 1 << " x " << vz.size() - 1 << " velocity cells, relative error " << e
                         << " (tolerance " << tolerance << ")" << std::endl;
  for (int step = 0; step < maxSteps && e > tolerance; ++step)
  {
    // candidates: bisect one u_x cell or one u_z cell; gain = reduction of e^2 per added cell (cells added: the other
    // direction's count)
    double best = -1; int bestDir = -1; size_t bestCell = 0; double bestE = e;
    for (int dir : {0, 1})
    {
      const auto &v = dir == 0 ? vx : vz;
      const double added = double(dir == 0 ? vz.size() - 1 : vx.size() - 1);
      for (size_t i = 0; i + 1 < v.size(); ++i)
      {
        auto t = v; t.insert(t.begin() + long(i) + 1, 0.5 * (v[i] + v[i + 1]));
        const double et = dir == 0 ? errorOf(t, vz) : errorOf(vx, t);
        const double gain = (e * e - et * et) / added;
        if (gain > best) { best = gain; bestDir = dir; bestCell = i; bestE = et; }
      }
    }
    if (bestDir < 0 || !(best > 0)) break;
    auto &v = bestDir == 0 ? vx : vz;
    v.insert(v.begin() + long(bestCell) + 1, 0.5 * (v[bestCell] + v[bestCell + 1]));
    e = bestE;
    if (verbose) std::cout << "inflow BC resolution: step " << step + 1 << " bisect " << (bestDir == 0 ? "u_x" : "u_z") << " cell " << bestCell
                           << " -> " << vx.size() - 1 << " x " << vz.size() - 1 << " cells, relative error " << e << std::endl;
  }
  return e;
}
} // namespace PlanarMITL
