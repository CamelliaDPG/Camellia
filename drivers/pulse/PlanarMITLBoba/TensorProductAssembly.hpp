#pragma once

#include "Basis.h"
#include "BasisFamily.h"
#include "CubatureFactory.h"
#include "../common/BlockAmenSolver.hpp"
#include "../../PlanarMITL/PlanarMITLCommon.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <sstream>
#include <fstream>
#include <array>
#include <string>
#include <vector>

namespace PlanarMITLBoba
{
static_assert(Kokkos::SpaceAccessibility<Kokkos::HostSpace, Camellia::DeviceMemorySpace>::accessible,
              "PlanarMITLBobaDriver currently requires host-accessible Camellia basis data");
using TTMatrix = host_tt_matrix<4>;
using TTVector = host_tt_vector<4>;
using BlockMatrix = boba::BlockOperator<TTMatrix>;
using BlockVector = boba::BlockVector<TTVector>;
using Sizes = boba::Array<size_t, 4>;

inline host_matrix hostMatrix(const Eigen::MatrixXd &matrix)
{
  host_matrix result({size_t(matrix.rows()), size_t(matrix.cols())});
  auto values = result.view();
  for (Eigen::Index j = 0; j < matrix.cols(); ++j)
  {
    for (Eigen::Index i = 0; i < matrix.rows(); ++i)
    {
      values({size_t(i), size_t(j)}) = matrix(i, j);
    }
  }
  return result;
}

inline Eigen::MatrixXd denseMatrix(const TTMatrix &matrix)
{
  auto full = matrix.decompress();
  auto values = full.const_view();
  Eigen::MatrixXd result(matrix.rows(), matrix.cols());
  for (Eigen::Index j = 0; j < result.cols(); ++j)
  {
    for (Eigen::Index i = 0; i < result.rows(); ++i)
    {
      result(i, j) = values({size_t(i), size_t(j)});
    }
  }
  return result;
}

/// 1D basis families for the test, field, and trace spaces ("nodal" or "hierarchical"; default nodal).  These span
/// the same spaces; the choice changes only the conditioning of the assembled blocks.
struct BasisChoice
{
  std::string test = "nodal", field = "nodal", trace = "nodal";
  static Camellia::BasisFamilyPtr family(const std::string &name)
  {
    if (name == "nodal") return Camellia::BasisFamily::nodalBasisFamily();
    if (name == "hierarchical") return Camellia::BasisFamily::hierarchicalBasisFamily();
    throw std::invalid_argument("basis family must be nodal or hierarchical, got " + name);
  }
};
inline BasisChoice &basisChoice() { static BasisChoice choice; return choice; }

/// Broken 1D bases on arbitrary increasing vertices; physical derivatives and weights.
struct Axis
{
  std::vector<double> vertices;
  Eigen::VectorXd points, weights;
  Eigen::MatrixXd test, derivative, field, trace, faces;
  Eigen::VectorXd lowerEnd;   // test basis values at the lower end of the axis (left end of cell 0), length cells * nb
  bool upperFaceFree = false; // faces has a last column for the upper exterior face (an outflow face, e.g. t = T)
  Camellia::BasisPtr fieldBasis;  // the 1D field (L2) basis, for evaluation at arbitrary points (fieldValuesAt)
  Camellia::BasisPtr traceBasis;  // the 1D trace basis (tangential directions of the trace blocks; traceValuesAt)

  Axis(const std::vector<double> &mesh, int p, int dp, int quadratureDegree) : vertices(mesh)
  {
    auto line = Camellia::CellTopology::line();
    const auto &choice = basisChoice();
    auto w = BasisChoice::family(choice.test)->getBasis(line, Camellia::efsForSpace(Camellia::HGRAD_DISC), p + dp);
    // BasisFamily takes H1 order, including for L2 bases (whose degree is one less).
    auto f = BasisChoice::family(choice.field)->getBasis(line, Camellia::efsForSpace(Camellia::L2), p);
    auto j = BasisChoice::family(choice.trace)->getBasis(line, Camellia::efsForSpace(Camellia::L2), p + 1);
    if (w->getCardinality() != p + dp + 1 || f->getCardinality() != p || j->getCardinality() != p + 1)
    {
      throw std::runtime_error("Unexpected Camellia one-dimensional basis order convention");
    }
    auto cubature = Camellia::CubatureFactory().create(line, quadratureDegree);
    auto q = cubature->allocateCubaturePoints();
    auto weightsRef = cubature->allocateCubatureWeights();
    cubature->getCubature(q, weightsRef);
    const int nq = q.extent_int(0), cells = int(vertices.size()) - 1;
    points.resize(cells * nq);
    weights.resize(cells * nq);
    for (int cell = 0; cell < cells; ++cell)
    {
      const double jac = (vertices[cell + 1] - vertices[cell]) / 2.0;
      if (!(jac > 0.0))
      {
        throw std::invalid_argument("Mesh vertices must be strictly increasing");
      }
      for (int k = 0; k < nq; ++k)
      {
        points(cell * nq + k) = vertices[cell] + jac * (1.0 + q(k, 0));
        weights(cell * nq + k) = jac * weightsRef(k);
      }
    }
    auto evaluate = [&](Camellia::BasisPtr basis, bool grad) {
      auto op = grad ? Intrepid2::OPERATOR_GRAD : Intrepid2::OPERATOR_VALUE;
      auto values = basis->allocateBasisValues(q, op);
      basis->getValues(values, q, op);
      const int nb = basis->getCardinality();
      Eigen::MatrixXd result = Eigen::MatrixXd::Zero(cells * nq, cells * nb);
      for (int cell = 0; cell < cells; ++cell)
      {
        const double jac = (vertices[cell + 1] - vertices[cell]) / 2.0;
        for (int k = 0; k < nq; ++k)
        {
          for (int b = 0; b < nb; ++b)
          {
            result(cell * nq + k, cell * nb + b) = grad ? values(b, k, 0) / jac : values(b, k);
          }
        }
      }
      return result;
    };
    test = evaluate(w, false);
    derivative = evaluate(w, true);
    field = evaluate(f, false);
    fieldBasis = f;
    trace = evaluate(j, false);
    traceBasis = j;
    Kokkos::DynRankView<double, Camellia::DeviceType> endpointStorage("MITL endpoints", 2, 1);
    Intrepid2::TensorPoints<double, Camellia::DeviceType> endpoints(endpointStorage);
    endpoints(0, 0) = -1.0;
    endpoints(1, 0) = 1.0;
    auto endpointValues = w->allocateBasisValues(endpoints, Intrepid2::OPERATOR_VALUE);
    w->getValues(endpointValues, endpoints, Intrepid2::OPERATOR_VALUE);
    const int nb = w->getCardinality();
    faces = Eigen::MatrixXd::Zero(cells * nb, cells - 1);
    for (int face = 1; face < cells; ++face)
    {
      for (int b = 0; b < nb; ++b)
      {
        faces((face - 1) * nb + b, face - 1) = endpointValues(b, 1);
        faces(face * nb + b, face - 1) = -endpointValues(b, 0);
      }
    }
    lowerEnd = Eigen::VectorXd::Zero(cells * nb);
    upperEnd = Eigen::VectorXd::Zero(cells * nb);
    for (int b = 0; b < nb; ++b)
    {
      lowerEnd(b) = endpointValues(b, 0);
      upperEnd((cells - 1) * nb + b) = endpointValues(b, 1);
    }
  }
  /// Make the upper exterior face a trace unknown (an outflow face, such as the slab's final time): appends its column
  /// (the last cell's values at its right end, outward normal +e_d, as for the interior faces' left neighbours).
  void freeUpperFace()
  {
    if (upperFaceFree) return;
    faces.conservativeResize(Eigen::NoChange, faces.cols() + 1);
    faces.col(faces.cols() - 1) = upperEnd;
    upperFaceFree = true;
  }
  Eigen::VectorXd upperEnd;   // test basis values at the upper end of the axis (right end of the last cell)

  /// Field basis values at physical points x (each inside [vertices.front(), vertices.back()]): (points x cells * nb),
  /// columns as in `field` (cell-major); a point on an interior vertex is taken in the cell to its left.
  Eigen::MatrixXd fieldValuesAt(const Eigen::VectorXd &x) const { return basisValuesAt(fieldBasis, x); }
  /// The same for the trace basis (columns as in `trace`).
  Eigen::MatrixXd traceValuesAt(const Eigen::VectorXd &x) const { return basisValuesAt(traceBasis, x); }
  Eigen::MatrixXd basisValuesAt(const Camellia::BasisPtr &basis, const Eigen::VectorXd &x) const
  {
    const auto &fieldBasis = basis;
    const int cells = int(vertices.size()) - 1, nb = fieldBasis->getCardinality();
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(x.size(), cells * nb);
    Kokkos::DynRankView<double, Camellia::DeviceType> refStorage("MITL point", 1, 1);
    Intrepid2::TensorPoints<double, Camellia::DeviceType> ref(refStorage);
    for (Eigen::Index i = 0; i < x.size(); ++i)
    {
      const auto it = std::lower_bound(vertices.begin() + 1, vertices.end() - 1, x(i));
      const int cell = int(it - vertices.begin()) - 1;
      const double a = vertices[size_t(cell)], b = vertices[size_t(cell) + 1];
      ref(0, 0) = 2.0 * (x(i) - a) / (b - a) - 1.0;
      auto values = fieldBasis->allocateBasisValues(ref, Intrepid2::OPERATOR_VALUE);
      fieldBasis->getValues(values, ref, Intrepid2::OPERATOR_VALUE);
      for (int k = 0; k < nb; ++k) out(i, cell * nb + k) = values(k, 0);
    }
    return out;
  }
};

/// Weighted SVD of h(ux,uz); its factors are values on physical quadrature points.
struct LorentzFactors
{
  Eigen::MatrixXd left, right;
  double relativeError;

  LorentzFactors(const Axis &ux, const Axis &uz, double c, double tolerance)
  {
    Eigen::MatrixXd weighted(ux.points.size(), uz.points.size());
    for (Eigen::Index i = 0; i < weighted.rows(); ++i)
    {
      for (Eigen::Index j = 0; j < weighted.cols(); ++j)
      {
        weighted(i, j) = std::sqrt(ux.weights(i) * uz.weights(j)) *
                         PlanarMITL::inverseGamma(ux.points(i), uz.points(j), c);
      }
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(weighted, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto singular = svd.singularValues();
    int rank = int(singular.size());
    double discarded = 0.0;
    while (rank > 1 && discarded + singular(rank - 1) * singular(rank - 1) <=
                         tolerance * tolerance * singular.squaredNorm())
    {
      discarded += singular(rank - 1) * singular(rank - 1);
      --rank;
    }
    left = ux.weights.array().sqrt().inverse().matrix().asDiagonal() *
           svd.matrixU().leftCols(rank) * singular.head(rank).asDiagonal();
    right = uz.weights.array().sqrt().inverse().matrix().asDiagonal() * svd.matrixV().leftCols(rank);
    relativeError = std::sqrt(discarded / singular.squaredNorm());
    std::cout << "inverse_gamma_rank=" << rank << " weighted_relative_error=" << relativeError << '\n';
  }
};

/// (x, t) profiles of the prescribed fields, multiplying the constants Ex, By:
///   analytic (variation != 0): E_x(x, t) = Ex eX(x) eT(t), B_y(x, t) = By bX(x) bT(t), each rank one in (x, t); with
///     s, tau the positions scaled to [0, 1] on the x and t axes and v = variation:
///     eX = 1 + v cos(pi s), eT = 1 + v tau, bX = 1 + v (2 s - 1), bT = 1 - 0.6 v tau;
///   low rank (setLowRank / fromGrid): E_x(x, t) = Ex sum_r X_r(x) T_r(t), given at the x and t axes' quadrature points
///     (e.g. from Maxwell fields sampled on that grid and compressed by an SVD).
/// variation = 0 and no low-rank factors (the default): constant fields.  Set by the driver; read by the assembly.
struct FieldProfile
{
  double variation = 0, x0 = 0, x1 = 1, t0 = 0, t1 = 1;
  bool lowRank = false;
  std::array<Eigen::MatrixXd, 2> X, T;   // per field (0 = E, 1 = B): (x points x rank), (t points x rank)
  std::array<double, 2> maxAbs{1, 1};    // max |profile| over the grid (low rank)
  double eX(double x) const { return 1 + variation * std::cos(M_PI * (x - x0) / (x1 - x0)); }
  double eT(double t) const { return 1 + variation * (t - t0) / (t1 - t0); }
  double bX(double x) const { return 1 + variation * (2 * (x - x0) / (x1 - x0) - 1); }
  double bT(double t) const { return 1 - 0.6 * variation * (t - t0) / (t1 - t0); }
  bool varying() const { return lowRank || variation != 0.0; }
  /// number of (x, t) terms of field 0 = E, 1 = B
  int rank(int field) const { return lowRank ? int(X[size_t(field)].cols()) : 1; }
  /// term r of the profile at an axis's quadrature points: field 0 = E, 1 = B; axis 0 = x, 1 = t
  Eigen::VectorXd values(const Eigen::VectorXd &points, int field, int axis, int r = 0) const
  {
    if (lowRank)
    {
      const Eigen::MatrixXd &F = axis == 0 ? X[size_t(field)] : T[size_t(field)];
      if (F.rows() != points.size()) throw std::runtime_error("FieldProfile: low-rank factors are not at these points");
      return F.col(r);
    }
    if (r != 0) throw std::runtime_error("FieldProfile: the analytic profile has rank one");
    Eigen::VectorXd v(points.size());
    for (Eigen::Index i = 0; i < points.size(); ++i)
      v(i) = field == 0 ? (axis == 0 ? eX(points(i)) : eT(points(i))) : (axis == 0 ? bX(points(i)) : bT(points(i)));
    return v;
  }
  /// set field 0 = E or 1 = B from factors at the x and t quadrature points
  void setLowRank(int field, const Eigen::MatrixXd &Xf, const Eigen::MatrixXd &Tf)
  {
    if (Xf.cols() != Tf.cols()) throw std::runtime_error("FieldProfile::setLowRank: factor ranks differ");
    lowRank = true; X[size_t(field)] = Xf; T[size_t(field)] = Tf;
    maxAbs[size_t(field)] = (Xf * Tf.transpose()).cwiseAbs().maxCoeff();
  }
  /// set field 0 = E or 1 = B from its values F(i, j) at x point i and t point j, compressed by an SVD to a relative
  /// Frobenius tolerance; returns the rank kept
  int fromGrid(int field, const Eigen::MatrixXd &F, double tolerance = 1e-12)
  {
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(F, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd sv = svd.singularValues();
    const double total = sv.squaredNorm(); double tail = total; int r = 0;
    while (r < int(sv.size()) && tail > tolerance * tolerance * total && sv(r) > 1e-14 * sv(0)) { tail -= sv(r) * sv(r); ++r; }
    r = std::max(r, 1);
    setLowRank(field, svd.matrixU().leftCols(r) * sv.head(r).asDiagonal(), svd.matrixV().leftCols(r));
    return r;
  }
  /// max over the domain of E_x / Ex and B_y / By
  double maxE() const { return lowRank ? maxAbs[0] : std::pow(1 + std::abs(variation), 2); }
  double maxB() const { return lowRank ? maxAbs[1] : 1 + std::abs(variation); }
};
inline FieldProfile &fieldProfile() { static FieldProfile profile; return profile; }

/// Layout of a trial block beyond the default (field: cell x basis; flux: faces in its normal direction, cell x basis in
/// the others).  An exterior-face flux block (exterior = -1 lower, +1 upper face of its normal direction) has one face
/// in the normal mode; cellStart[d] (if non-empty) restricts mode d to a subset of cells: cell c's dofs start at
/// cellStart[d][c] in the compact mode (-1: not in the block).
struct BlockLayout
{
  int exterior = 0;
  std::array<std::vector<long>, 4> cellStart;
};

struct System
{
  BlockMatrix matrix;
  TTMatrix transport, fieldValues;
  std::vector<std::string> names;
  std::vector<Sizes> sizes;
  std::vector<BlockLayout> layouts = {};   // per block (empty: all default)
};

/// The x-direction outflow parts of the exterior faces that are trial unknowns ("free outflow", as production's
/// inflow-only boundary condition): cathode x = x0 for u_x < 0, anode x = x1 for u_x > 0.  Needs u_x = 0 at a vertex.
struct OutflowFaces
{
  bool cathode = false, anode = false;
  bool any() const { return cathode || anode; }
};

/// Build sqrt(W)*L, then B=-L^T W F and G=L^T W L+alpha*M.
/// The four TT modes are (cell*basis) for x,t,ux,uz, with x fastest.
/// Graph-norm L^2 weight options.  meshScale > 0: alpha_K = max(alpha, meshScale / h_x^2).  transportScale > 0 (the
/// production weight, Camellia aa406de0): alpha_K = alpha + C [ (v_x,max(K) / h_x)^2 + 1 / h_t^2 + sum_u (a_u / h_u)^2 ],
/// v_x,max(K) = max |u_x| / gamma over K's velocity box, a_u fixed bounds on the acceleration per velocity direction.
struct TestNormWeight
{
  double alpha = 1, meshScale = 0, transportScale = 0, c = 1;
  std::array<double, 2> accelerationBounds = {0, 0}; // (u_x, u_z)
  /// N5: direction-separable graph norm alpha_K |w|^2 + sum_d s_d(K)^2 |d_d w|^2, s = (v_x,max(K), 1, a_x, a_z) (the
  /// acceleration bounds), instead of |beta.grad w|^2 (Camellia --separableGraphTestNorm).  Field-independent.
  bool separable = false;
  /// Variant A of the marching-compatible separable norm (agent-notes-uur/review-marching-compatible-separable-norm.md):
  /// theta > 0 replaces the symmetric C (v_x,max/h_x)^2 and C/h_t^2 parts of alpha_K by outflow-face terms
  /// mu_d int_{F+_d} w^2 in t (upper face) and x (upper face for u_x > 0, lower for u_x < 0), mu_d = theta s_d^2 / h_d.
  /// Then the 1D factor in direction d is s_d^2 (2/h_d) (K^ + theta/2 E+-) for every cell, so the fast-diagonalization
  /// eigenbasis stays shared (u_x < 0 cells: reflected).  theta = C matches the replaced terms' constant-mode strength.
  double outflowTheta = 0;
  bool marching() const { return outflowTheta > 0.0; }
  /// Weight inheritance (audit-note-band-loop-2026-12-01, section 2; adopted for band refinement 12-02, off by default):
  /// alpha_K and the derivative scale s_x = v_x,max of every cell are computed from the base-mesh cell that contains it
  /// (its widths, and its velocity box for v_x,max; the base cell's v_x,max bounds |v_x| on every child, so s_d >= |beta_d|
  /// holds), so the test norm is one fixed norm on every mesh nested in the base.  Per axis base vertices (empty: the cell
  /// itself); in t, weightBaseTCells > 0 instead means that many uniform base cells on the axis's own range (the slab).
  /// The other scales (1, a_x, a_z) do not depend on the cell.
  std::array<std::vector<double>, 4> weightBase;
  int weightBaseTCells = 0;
};

/// The interval each cell of `vertices` (axis d) uses for its alpha_K: the containing base cell when inheritance is on.
inline std::vector<std::pair<double, double>> weightCells(const std::vector<double> &vertices, const TestNormWeight &norm, size_t d)
{
  std::vector<double> base = norm.weightBase[d];
  if (d == 1 && norm.weightBaseTCells > 0)
  {
    base.clear();
    for (int k = 0; k <= norm.weightBaseTCells; ++k)
      base.push_back(vertices.front() + (vertices.back() - vertices.front()) * double(k) / norm.weightBaseTCells);
  }
  std::vector<std::pair<double, double>> out;
  for (size_t i = 0; i + 1 < vertices.size(); ++i)
  {
    const double a = vertices[i], b = vertices[i + 1];
    if (base.size() < 2) { out.push_back({a, b}); continue; }
    const double m = 0.5 * (a + b);
    size_t j = size_t(std::upper_bound(base.begin(), base.end(), m) - base.begin());
    j = std::min(std::max<size_t>(j, 1), base.size() - 1) - 1;
    const double tol = 1e-12 * (std::abs(base.front()) + std::abs(base.back()) + 1.0);
    if (a < base[j] - tol || b > base[j + 1] + tol)
      throw std::invalid_argument("weight inheritance: the mesh is not nested in the base mesh (axis " + std::to_string(d) + ")");
    out.push_back({base[j], base[j + 1]});
  }
  return out;
}

/// CAMELLIA_WEIGHT_BASE_MESH=<mesh file> (the PLANAR_MITL_MESH_FILE format: x, ux, uz vertices, tElements): turn on
/// weight inheritance from that mesh.
inline void applyWeightBaseFromEnvironment(TestNormWeight &norm)
{
  const char *path = std::getenv("CAMELLIA_WEIGHT_BASE_MESH");
  if (!path || !*path) return;
  std::ifstream in(path);
  if (!in) throw std::runtime_error(std::string("CAMELLIA_WEIGHT_BASE_MESH: cannot read ") + path);
  std::string line;
  while (std::getline(in, line))
  {
    std::istringstream ls(line); std::string key; ls >> key;
    if (!key.empty() && key.back() == ':') key.pop_back();
    std::vector<double> v; double a; while (ls >> a) v.push_back(a);
    if (key == "x") norm.weightBase[0] = v;
    else if (key == "ux") norm.weightBase[2] = v;
    else if (key == "uz") norm.weightBase[3] = v;
    else if (key == "tElements" && !v.empty()) norm.weightBaseTCells = int(v[0]);
  }
  std::cout << "weight inheritance: alpha_K from the base mesh " << path << " (" << norm.weightBase[0].size() - 1 << " x " << norm.weightBaseTCells
            << " x " << norm.weightBase[2].size() - 1 << " x " << norm.weightBase[3].size() - 1 << ")\n";
}

/// The sign of u_x on each u_x cell (+1 / -1); u_x = 0 must be a vertex.
inline std::vector<int> uxCellSigns(const std::vector<double> &uxVertices)
{
  std::vector<int> sign;
  for (size_t i = 0; i + 1 < uxVertices.size(); ++i)
  {
    const double a = uxVertices[i], b = uxVertices[i + 1];
    if (a >= 0.0) sign.push_back(1);
    else if (b <= 0.0) sign.push_back(-1);
    else throw std::invalid_argument("marching test norm: u_x = 0 must be a mesh vertex");
  }
  return sign;
}

/// v_x,max(K)^2 over the (u_x cell, u_z cell) pairs, split exactly as sum_k left_k(i) right_k(j) by an SVD.
inline std::vector<std::pair<std::vector<double>, std::vector<double>>> vxMaxSquaredTerms(const std::vector<Axis> &axes, double c,
                                                                                          Eigen::MatrixXd *matrix = nullptr,
                                                                                          const TestNormWeight *inherit = nullptr)
{
  const size_t nux = axes[2].vertices.size() - 1, nuz = axes[3].vertices.size() - 1;
  // the velocity boxes: the cells themselves, or (inherit) the containing base cells
  std::vector<std::pair<double, double>> bx, bz;
  if (inherit) { bx = weightCells(axes[2].vertices, *inherit, 2); bz = weightCells(axes[3].vertices, *inherit, 3); }
  else
  {
    for (size_t i = 0; i < nux; ++i) bx.push_back({axes[2].vertices[i], axes[2].vertices[i + 1]});
    for (size_t j = 0; j < nuz; ++j) bz.push_back({axes[3].vertices[j], axes[3].vertices[j + 1]});
  }
  Eigen::MatrixXd vmax2(nux, nuz);
  for (size_t i = 0; i < nux; ++i)
  {
    const double ux = std::max(std::abs(bx[i].first), std::abs(bx[i].second));
    for (size_t j = 0; j < nuz; ++j)
    {
      const double z0 = bz[j].first, z1 = bz[j].second;
      const double uz = (z0 <= 0.0 && z1 >= 0.0) ? 0.0 : std::min(std::abs(z0), std::abs(z1));
      const double v = ux * PlanarMITL::inverseGamma(ux, uz, c);
      vmax2(i, j) = v * v;
    }
  }
  if (matrix) *matrix = vmax2;
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(vmax2, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const auto sigma = svd.singularValues();
  std::vector<std::pair<std::vector<double>, std::vector<double>>> terms;
  for (Eigen::Index k = 0; k < sigma.size(); ++k)
  {
    if (sigma(k) <= 1e-14 * sigma(0)) break;
    std::vector<double> left(nux), right(nuz);
    for (size_t i = 0; i < nux; ++i) left[i] = sigma(k) * svd.matrixU()(i, k);
    for (size_t j = 0; j < nuz; ++j) right[j] = svd.matrixV()(j, k);
    terms.push_back({left, right});
  }
  return terms;
}

/// Values per cell, expanded to the axis's quadrature points.
inline Eigen::VectorXd cellValues(const Axis &axis, const std::vector<double> &perCell)
{
  const int cells = int(axis.vertices.size()) - 1, nq = int(axis.points.size()) / cells;
  Eigen::VectorXd values(axis.points.size());
  for (int cell = 0; cell < cells; ++cell) values.segment(cell * nq, nq).setConstant(perCell[cell]);
  return values;
}

/// Weighted test mass matrix: a sum of Kronecker terms, each a product of per-axis weights (given at quadrature points).
inline TTMatrix weightedTestMass(const std::vector<Axis> &axes, const std::vector<std::array<Eigen::VectorXd, 4>> &terms,
                                 double tolerance)
{
  TTMatrix mass;
  for (size_t k = 0; k < terms.size(); ++k)
  {
    boba::Array<host_matrix, 4> factors;
    for (size_t d = 0; d < 4; ++d)
    {
      const Eigen::VectorXd w = axes[d].weights.array() * terms[k][d].array();
      factors[d] = hostMatrix(axes[d].test.transpose() * w.asDiagonal() * axes[d].test);
    }
    auto term = boba::make_ttm_from_matrices<4, host_space, double>(factors);
    if (k == 0) mass = term; else { mass += term; DpgBoba::round(mass, tolerance); }
  }
  return mass;
}

/// The Kronecker terms of the L^2 weight alpha_K (see TestNormWeight).
inline std::vector<std::array<Eigen::VectorXd, 4>> testNormWeightTerms(const std::vector<Axis> &axes,
                                                                       const TestNormWeight &norm)
{
  std::array<Eigen::VectorXd, 4> ones;
  std::array<std::vector<double>, 4> widths;
  for (size_t d = 0; d < 4; ++d)
  {
    ones[d] = Eigen::VectorXd::Ones(axes[d].points.size());
    for (const auto &ab : weightCells(axes[d].vertices, norm, d)) widths[d].push_back(ab.second - ab.first);
  }
  auto inverseSquares = [&](size_t d, double scale) {
    std::vector<double> values;
    for (double h : widths[d]) values.push_back(scale / (h * h));
    return cellValues(axes[d], values);
  };
  std::vector<std::array<Eigen::VectorXd, 4>> terms;
  if (norm.transportScale > 0.0)
  {
    const double C = norm.transportScale;
    terms.push_back(ones); terms.back()[0] *= norm.alpha;
    if (!norm.marching()) { terms.push_back(ones); terms.back()[1] = inverseSquares(1, C); }
    for (int u = 0; u < 2; ++u)
    {
      const double a = norm.accelerationBounds[u];
      if (a == 0.0) continue;
      terms.push_back(ones); terms.back()[2 + u] = inverseSquares(2 + u, C * a * a);
    }
    // (v_x,max(K) / h_x)^2: v_x,max depends on the (u_x, u_z) cell pair; split that small matrix exactly by SVD.
    const size_t nux = widths[2].size(), nuz = widths[3].size();
    Eigen::MatrixXd vmax2;
    for (const auto &lr : vxMaxSquaredTerms(axes, norm.c, &vmax2, &norm))
    {
      if (norm.marching()) continue;   // moved to the x outflow faces (outflowFaceGram)
      terms.push_back(ones);
      terms.back()[0] = inverseSquares(0, C);
      terms.back()[2] = cellValues(axes[2], lr.first);
      terms.back()[3] = cellValues(axes[3], lr.second);
    }
    double lo = 1e300, hi = 0;
    for (size_t ix = 0; ix < widths[0].size(); ++ix)
      for (size_t it = 0; it < widths[1].size(); ++it)
        for (size_t i = 0; i < nux; ++i)
          for (size_t j = 0; j < nuz; ++j)
          {
            const double m = norm.marching() ? 0.0 : 1.0;
            const double w = norm.alpha + C * (m * vmax2(i, j) / std::pow(widths[0][ix], 2) + m / std::pow(widths[1][it], 2) +
                             std::pow(norm.accelerationBounds[0] / widths[2][i], 2) +
                             std::pow(norm.accelerationBounds[1] / widths[3][j], 2));
            lo = std::min(lo, w); hi = std::max(hi, w);
          }
    std::cout << "transport_scale_weight terms=" << terms.size() << " alpha_K range " << lo << " .. " << hi << '\n';
  }
  else
  {
    std::vector<double> values;
    for (double h : widths[0]) values.push_back(norm.meshScale > 0.0 ? std::max(norm.alpha, norm.meshScale / (h * h)) : norm.alpha);
    terms.push_back(ones); terms.back()[0] = cellValues(axes[0], values);
  }
  return terms;
}

/// The derivative terms of the N5 norm, sum_d s_d(K)^2 int d_d w d_d v, as Kronecker terms: (derivative axis, per-axis
/// weights at quadrature points).  s = (v_x,max(K), 1, a_x, a_z), the a_u the fixed acceleration bounds.
inline std::vector<std::pair<size_t, std::array<Eigen::VectorXd, 4>>> separableStiffnessTerms(const std::vector<Axis> &axes,
                                                                                               const TestNormWeight &norm)
{
  std::array<Eigen::VectorXd, 4> ones;
  for (size_t d = 0; d < 4; ++d) ones[d] = Eigen::VectorXd::Ones(axes[d].points.size());
  std::vector<std::pair<size_t, std::array<Eigen::VectorXd, 4>>> terms;
  for (const auto &lr : vxMaxSquaredTerms(axes, norm.c, nullptr, &norm))   // s_x = v_x,max: inherited too (12-02)
  {
    auto w = ones; w[2] = cellValues(axes[2], lr.first); w[3] = cellValues(axes[3], lr.second);
    terms.push_back({0, w});
  }
  terms.push_back({1, ones});
  for (int u = 0; u < 2; ++u)
  {
    const double a = norm.accelerationBounds[u];
    if (!(a > 0.0)) throw std::invalid_argument("separable test norm: acceleration bounds must be positive");
    auto w = ones; w[0] *= a * a;
    terms.push_back({size_t(2 + u), w});
  }
  return terms;
}

inline TTMatrix separableStiffness(const std::vector<Axis> &axes, const TestNormWeight &norm, double tolerance)
{
  TTMatrix sum; bool first = true;
  for (const auto &term : separableStiffnessTerms(axes, norm))
  {
    boba::Array<host_matrix, 4> factors;
    for (size_t d = 0; d < 4; ++d)
    {
      const Eigen::MatrixXd &A = d == term.first ? axes[d].derivative : axes[d].test;
      const Eigen::VectorXd w = axes[d].weights.array() * term.second[d].array();
      factors[d] = hostMatrix(A.transpose() * w.asDiagonal() * A);
    }
    auto t = boba::make_ttm_from_matrices<4, host_space, double>(factors);
    if (first) { sum = t; first = false; } else { sum += t; DpgBoba::round(sum, tolerance); }
  }
  return sum;
}

/// The outflow-face terms of the marching norm (TestNormWeight::outflowTheta) as a TT matrix on the test space:
/// t: sum over t cells of (theta / h_t) phi(+1) phi(+1)^T, physical test mass in the other slots;
/// x: (theta v_x,max(K)^2 / h_x) phi(+-1) phi(+-1)^T with the side from sign(u_x) of K's u_x cell (v_x,max^2 split by SVD).
inline TTMatrix outflowFaceGram(const std::vector<Axis> &axes, const TestNormWeight &norm, double tolerance)
{
  std::array<Eigen::MatrixXd, 4> mass;
  std::array<size_t, 4> cells, nb;
  for (size_t d = 0; d < 4; ++d)
  {
    mass[d] = axes[d].test.transpose() * axes[d].weights.asDiagonal() * axes[d].test;
    cells[d] = axes[d].vertices.size() - 1; nb[d] = size_t(axes[d].test.cols()) / cells[d];
  }
  // endpoint mass on each cell, weighted per cell; side +1: upper end, -1: lower end
  auto endpoint = [&](size_t d, const std::vector<double> &weight, const std::vector<int> &side) {
    const Eigen::VectorXd lo = axes[d].lowerEnd.head(nb[d]), hi = axes[d].upperEnd.tail(nb[d]);
    Eigen::MatrixXd E = Eigen::MatrixXd::Zero(cells[d] * nb[d], cells[d] * nb[d]);
    for (size_t c = 0; c < cells[d]; ++c)
    {
      const Eigen::VectorXd &phi = side[c] > 0 ? hi : lo;
      E.block(c * nb[d], c * nb[d], nb[d], nb[d]) = weight[c] * phi * phi.transpose();
    }
    return E;
  };
  auto width = [&](size_t d, size_t c) { return axes[d].vertices[c + 1] - axes[d].vertices[c]; };
  auto make = [&](const std::array<Eigen::MatrixXd, 4> &f) {
    boba::Array<host_matrix, 4> factors; for (size_t d = 0; d < 4; ++d) factors[d] = hostMatrix(f[d]);
    return boba::make_ttm_from_matrices<4, host_space, double>(factors);
  };
  // t
  std::vector<double> wt; for (size_t c = 0; c < cells[1]; ++c) wt.push_back(norm.outflowTheta / width(1, c));
  auto f = mass; f[1] = endpoint(1, wt, std::vector<int>(cells[1], 1));
  TTMatrix G = make(f);
  // x: for each u_x sign and each SVD term of v_x,max^2 (u_x cell i, u_z cell j)
  const auto sign = uxCellSigns(axes[2].vertices);
  std::vector<double> wx; for (size_t c = 0; c < cells[0]; ++c) wx.push_back(norm.outflowTheta / width(0, c));
  for (int s : {1, -1})
  {
    const Eigen::MatrixXd Ex = endpoint(0, wx, std::vector<int>(cells[0], s));
    for (const auto &lr : vxMaxSquaredTerms(axes, norm.c, nullptr, &norm))
    {
      auto g = mass; g[0] = Ex;
      Eigen::VectorXd ux = Eigen::VectorXd::Zero(axes[2].points.size()), uz = cellValues(axes[3], lr.second);
      const size_t nq2 = axes[2].points.size() / cells[2];
      for (size_t i = 0; i < cells[2]; ++i) if (sign[i] == s) ux.segment(i * nq2, nq2).setConstant(lr.first[i]);
      g[2] = axes[2].test.transpose() * (axes[2].weights.array() * ux.array()).matrix().asDiagonal() * axes[2].test;
      g[3] = axes[3].test.transpose() * (axes[3].weights.array() * uz.array()).matrix().asDiagonal() * axes[3].test;
      G += make(g); DpgBoba::round(G, tolerance);
    }
  }
  return G;
}

inline System assemble(const std::vector<Axis> &axes, const LorentzFactors &h,
                       double qOverM, double Ex, double By, const TestNormWeight &norm, double tolerance,
                       const OutflowFaces &outflow = {}, bool operators = true, bool transportOperator = true,
                       const TTMatrix *cachedGram = nullptr)
{
  // operators = false: the layout only (names, sizes, layouts, and the trace blocks, which are cheap); the Gram,
  // transport and volume blocks are zero placeholders.  For solvers that form their element operators themselves
  // (solveExplicitSchur's assemble-then-compress build).
  // transportOperator = false (separable norm only): System::transport is a zero placeholder and the field block
  // volume = -T^T F is summed directly, term by term: each transport term is a Kronecker product, so its contribution
  // is the Kronecker product of the 1D (test x field) matrices X_d^T diag(w_d c_d) Phi_d.  This skips forming and
  // rounding T (points x test modes), which took ~36 s per substep, serially, at p = 4 L1 (11-24).
  // cachedGram: the test Gram block from an earlier call with the same axes and norm (it does not depend on the
  // fields); with the separable norm it is then not rebuilt (~16 s per substep at p = 4 L1, serial, 11-25).
  boba::Array<host_matrix, 4> evaluation, fieldEvaluation;
  Sizes testSizes, fieldSizes, pointSizes;
  for (size_t d = 0; d < 4; ++d)
  {
    const Eigen::VectorXd sqrtW = axes[d].weights.array().sqrt();
    evaluation[d] = hostMatrix(sqrtW.asDiagonal() * axes[d].test);
    fieldEvaluation[d] = hostMatrix(sqrtW.asDiagonal() * axes[d].field);
    testSizes[d] = axes[d].test.cols();
    fieldSizes[d] = axes[d].field.cols();
    pointSizes[d] = axes[d].points.size();
  }
  TTMatrix transport, gram, volume;
  auto fieldValues = boba::make_ttm_from_matrices<4, host_space, double>(fieldEvaluation);
  if (!operators)
  {
    transport = zero_tt_matrix<4>(pointSizes, testSizes);
    gram = zero_tt_matrix<4>(testSizes, testSizes);
    volume = zero_tt_matrix<4>(testSizes, fieldSizes);
  }
  else
  {
  // Graph-norm L^2 term: a weighted test mass matrix, alpha_K constant on each element (TestNormWeight).
  const bool reuseGram = cachedGram != nullptr && norm.separable;
  TTMatrix mass;
  if (!reuseGram) mass = weightedTestMass(axes, testNormWeightTerms(axes, norm), tolerance);
  // field: -1 none, 0 E_x, 1 B_y: the (x, t) profile (FieldProfile) multiplies the x and t weights
  const auto &profile = fieldProfile();
  auto term = [&](size_t derivativeAxis, const Eigen::VectorXd &ux,
                  const Eigen::VectorXd &uz, double coefficient, int field = -1, int r = 0) {
    auto factors = evaluation;
    for (size_t d = 0; d < 4; ++d)
    {
      Eigen::VectorXd weight = axes[d].weights.array().sqrt();
      if (d == 2) { weight.array() *= ux.array(); }
      if (d == 3) { weight.array() *= uz.array(); }
      if (field >= 0 && profile.varying() && d < 2) { weight.array() *= profile.values(axes[d].points, field, int(d), r).array(); }
      factors[d] = hostMatrix(weight.asDiagonal() *
                              (d == derivativeAxis ? axes[d].derivative : axes[d].test));
    }
    return coefficient * boba::make_ttm_from_matrices<4, host_space, double>(factors);
  };
  const Eigen::VectorXd onesX = Eigen::VectorXd::Ones(axes[2].points.size());
  const Eigen::VectorXd onesZ = Eigen::VectorXd::Ones(axes[3].points.size());
  if (!transportOperator && norm.separable)
  {
    // The field block directly (see above), as one structured TT.  Every term's x and t factors depend only on its
    // type and field-profile index r, its u_x and u_z factors only on its type and Lorentz-factor index k, so the sum is
    // a TT with exact bonds (x|t) = sum over types of the profile ranks, (t|u_x) = the number of types, (u_x|u_z) = sum
    // over types of the k ranges; rounded once.  (Adding ~300 rank-one terms with a rounding per k took ~18 s per
    // substep at p = 4 L1, 11-25.)
    // type: its derivative axis, field, coefficient, and its (u_x, u_z) weight pairs over k
    struct Type { size_t derivativeAxis; int field; double coefficient; std::vector<std::pair<Eigen::VectorXd, Eigen::VectorXd>> u; };
    std::vector<Type> types;
    types.push_back({1, -1, 1.0, {{onesX, onesZ}}});
    if (Ex != 0.0) types.push_back({2, 0, qOverM * Ex, {{onesX, onesZ}}});
    {
      Type vxType{0, -1, 1.0, {}}, byU{2, 1, -qOverM * By, {}}, byZ{3, 1, qOverM * By, {}};
      for (Eigen::Index k = 0; k < h.left.cols(); ++k)
      {
        const Eigen::VectorXd vx = h.left.col(k).array() * axes[2].points.array();
        const Eigen::VectorXd vz = h.right.col(k).array() * axes[3].points.array();
        vxType.u.push_back({vx, h.right.col(k)});
        byU.u.push_back({h.left.col(k), vz});
        byZ.u.push_back({vx, h.right.col(k)});
      }
      types.push_back(vxType);
      if (By != 0.0) { types.push_back(byU); types.push_back(byZ); }
    }
    // the 1D factor X_d^T diag(w_d c) Phi_d (test x field), X_d the derivative in the type's derivative direction
    auto factor = [&](size_t d, size_t derivativeAxis, const Eigen::VectorXd &c) {
      const Eigen::MatrixXd &X = d == derivativeAxis ? axes[d].derivative : axes[d].test;
      return Eigen::MatrixXd(X.transpose() * (axes[d].weights.array() * c.array()).matrix().asDiagonal() * axes[d].field);
    };
    auto profileOrOnes = [&](size_t d, int field, int r) -> Eigen::VectorXd {
      if (field >= 0 && profile.varying()) return profile.values(axes[d].points, field, int(d), r);
      return Eigen::VectorXd::Ones(axes[d].points.size());
    };
    const size_t nT = types.size();
    std::vector<int> rCount(nT); std::vector<size_t> r0(nT + 1, 0), k0(nT + 1, 0);
    for (size_t a = 0; a < nT; ++a)
    {
      rCount[a] = (types[a].field >= 0 && profile.varying()) ? profile.rank(types[a].field) : 1;
      r0[a + 1] = r0[a] + size_t(rCount[a]); k0[a + 1] = k0[a] + types[a].u.size();
    }
    const std::array<size_t, 5> bond = {1, r0[nT], nT, k0[nT], 1};
    TTMatrix V(testSizes, fieldSizes);
    for (size_t d = 0; d < 4; ++d) { V.cores[d].resize({bond[d], testSizes[d], fieldSizes[d], bond[d + 1]}); V.cores[d].fill_with_zeros(); }
    auto put = [&](size_t d, size_t left, size_t right, const Eigen::MatrixXd &M, double scale) {
      auto v = V.cores[d].view();
      for (Eigen::Index j = 0; j < M.cols(); ++j) for (Eigen::Index i = 0; i < M.rows(); ++i) v({left, size_t(i), size_t(j), right}) += scale * M(i, j);
    };
    for (size_t a = 0; a < nT; ++a)
    {
      const Type &T = types[a];
      for (int r = 0; r < rCount[a]; ++r)
      {
        put(0, 0, r0[a] + size_t(r), factor(0, T.derivativeAxis, profileOrOnes(0, T.field, r)), 1.0);
        put(1, r0[a] + size_t(r), a, factor(1, T.derivativeAxis, profileOrOnes(1, T.field, r)), -T.coefficient);   // volume = -sum
      }
      for (size_t k = 0; k < T.u.size(); ++k)
      {
        put(2, a, k0[a] + k, factor(2, T.derivativeAxis, T.u[k].first), 1.0);
        put(3, k0[a] + k, 0, factor(3, T.derivativeAxis, T.u[k].second), 1.0);
      }
    }
    volume = V;
    DpgBoba::round(volume, tolerance);
    transport = zero_tt_matrix<4>(pointSizes, testSizes);
    if (reuseGram) gram = *cachedGram;
    else
    {
      gram = mass + separableStiffness(axes, norm, tolerance); if (norm.marching()) gram += outflowFaceGram(axes, norm, tolerance);
      DpgBoba::round(gram, tolerance);
    }
  }
  else
  {
  transport = term(1, onesX, onesZ, 1.0);
  if (Ex != 0.0) { for (int r = 0; r < profile.rank(0); ++r) transport += term(2, onesX, onesZ, qOverM * Ex, 0, r); }
  for (Eigen::Index k = 0; k < h.left.cols(); ++k)
  {
    Eigen::VectorXd vx = h.left.col(k).array() * axes[2].points.array();
    Eigen::VectorXd vz = h.right.col(k).array() * axes[3].points.array();
    transport += term(0, vx, h.right.col(k), 1.0);
    if (By != 0.0)
    {
      for (int r = 0; r < profile.rank(1); ++r)
      {
        transport += term(2, h.left.col(k), vz, -qOverM * By, 1, r);
        transport += term(3, vx, h.right.col(k), qOverM * By, 1, r);
      }
    }
    DpgBoba::round(transport, tolerance);
  }
  if (reuseGram) gram = *cachedGram;
  else
  {
    if (norm.separable) { gram = mass + separableStiffness(axes, norm, tolerance); if (norm.marching()) gram += outflowFaceGram(axes, norm, tolerance); }
    else gram = transport.transpose() * transport + mass;
    DpgBoba::round(gram, tolerance);
  }
  volume = -1.0 * (transport.transpose() * fieldValues);
  DpgBoba::round(volume, tolerance);
  }
  }
  std::vector<TTMatrix> bilinear = {volume};
  std::vector<std::string> names = {"test", "f"};
  std::vector<Sizes> sizes = {testSizes, fieldSizes};
  const std::array<std::string, 4> directions = {"x", "t", "ux", "uz"};
  for (size_t normal = 0; normal < 4; ++normal)
  {
    // Homogeneous exterior normal flux; a one-cell direction has no free faces.
    if (axes[normal].faces.cols() == 0) { continue; }
    boba::Array<host_matrix, 4> factors;
    Sizes traceSizes;
    for (size_t d = 0; d < 4; ++d)
    {
      Eigen::MatrixXd matrix;
      if (d == normal) { matrix = axes[d].faces; }
      else { matrix = axes[d].test.transpose() * axes[d].weights.asDiagonal() * axes[d].trace; }
      factors[d] = hostMatrix(matrix);
      traceSizes[d] = matrix.cols();
    }
    bilinear.push_back(boba::make_ttm_from_matrices<4, host_space, double>(factors));
    names.push_back("flux_" + directions[normal]);
    sizes.push_back(traceSizes);
  }
  std::vector<BlockLayout> layouts(names.size());
  // free outflow parts of the x exterior faces: one face in x, the u_x cells of one sign (the trace's t^ is the +x flux
  // v_x f: at the lower face the cell sees -w(x0) t^, at the upper face +w(x1) t^, as for the interior faces)
  for (int side : {-1, 1})
  {
    if ((side < 0 && !outflow.cathode) || (side > 0 && !outflow.anode)) continue;
    const auto &ux = axes[2];
    const size_t uCells = ux.vertices.size() - 1, nbJ = size_t(ux.trace.cols()) / uCells;
    BlockLayout layout; layout.exterior = side;
    layout.cellStart[2].assign(uCells, -1);
    long count = 0;
    for (size_t c = 0; c < uCells; ++c)
    {
      const double a = ux.vertices[c], b = ux.vertices[c + 1];
      if (a < 0.0 && b > 0.0) throw std::invalid_argument("free outflow faces: u_x = 0 must be a vertex");
      const bool outgoing = side < 0 ? b <= 0.0 : a >= 0.0;
      if (outgoing) { layout.cellStart[2][c] = count; count += long(nbJ); }
    }
    if (count == 0) continue;
    boba::Array<host_matrix, 4> factors;
    Sizes traceSizes;
    for (size_t d = 0; d < 4; ++d)
    {
      Eigen::MatrixXd matrix;
      if (d == 0) { matrix = (side < 0 ? -1.0 : 1.0) * (side < 0 ? axes[0].lowerEnd : axes[0].upperEnd); }
      else
      {
        const Eigen::MatrixXd full = axes[d].test.transpose() * axes[d].weights.asDiagonal() * axes[d].trace;
        if (d != 2) matrix = full;
        else
        {
          matrix.resize(full.rows(), count);
          for (size_t c = 0; c < uCells; ++c)
            if (layout.cellStart[2][c] >= 0) matrix.middleCols(layout.cellStart[2][c], long(nbJ)) = full.middleCols(long(c * nbJ), long(nbJ));
        }
      }
      factors[d] = hostMatrix(matrix);
      traceSizes[d] = matrix.cols();
    }
    bilinear.push_back(boba::make_ttm_from_matrices<4, host_space, double>(factors));
    names.push_back(side < 0 ? "flux_x_cathode" : "flux_x_anode");
    sizes.push_back(traceSizes);
    layouts.push_back(layout);
  }
  BlockMatrix matrix(names.size(), names.size());
  for (size_t i = 0; i < names.size(); ++i)
  {
    for (size_t j = 0; j < names.size(); ++j)
    {
      matrix({i, j}) = zero_tt_matrix<4>(sizes[i], sizes[j]);
    }
  }
  matrix({0, 0}) = gram;
  for (size_t j = 1; j < names.size(); ++j)
  {
    matrix({0, j}) = bilinear[j - 1];
    matrix({j, 0}) = bilinear[j - 1].transpose();
  }
  return {matrix, transport, fieldValues, names, sizes, layouts};
}
} // namespace PlanarMITLBoba
