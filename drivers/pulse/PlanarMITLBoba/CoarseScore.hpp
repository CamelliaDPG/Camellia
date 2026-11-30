#pragma once
// Coarse-to-fine scoring of a refinement (11-28, banded-refinement study): the energy of the coarse solution, prolongated
// to a refined mesh, measured with the refined mesh's operator, against the refined solution's own energy:
//   rho = 1 - J_fine(u_fine) / J_fine(P u_coarse),   J(v) = |l - B v|^2 in the fine test norm (the DPG energy)
// (Nate's refinement algorithm: the fraction of the coarse error, measured in the fine norm, that the refinement removes).
//
//   CAMELLIA_SCORE_DUMP=<dir>    a coarse run writes <dir>/slab<k>.bin after every solve of slab k (the last one stays):
//                                the four axes' vertices and every trial block as a full (unscaled) vector
//   CAMELLIA_SCORE_COARSE=<dir>  a refined run reads <dir>/slab<k>.bin before every solve of slab k, prolongates it and
//                                hands it to the explicit Schur solve, which reports the score after its solve
//
// Prolongation, per block and direction (the refined mesh is the coarse one with cells bisected; vertices nested):
//   - unchanged direction: identity;
//   - field (f) and trace blocks in their tangential directions: the 1D L2 projection onto the fine cells, exact (the
//     coarse functions are polynomials on each fine cell): P = (F^T W F)^{-1} F^T W C, F the fine basis and C the coarse
//     basis at the fine quadrature points;
//   - trace blocks in their normal direction: a face that exists on both meshes keeps its value; a new face (a bisection
//     vertex) gets 0 and is marked, and the solve chooses those values to minimize J (the best traces for the
//     prolongated f; DPG traces have no coarse counterpart on new faces).
#include "TensorProductAssembly.hpp"
#include <fstream>
#include <string>
#include <vector>

namespace PlanarMITLBoba
{
namespace CoarseScore
{
struct BlockDump
{
  std::string name;
  int normal = -1, exterior = 0;
  std::array<std::vector<long>, 4> cellStart;
  std::array<size_t, 4> sizes{};
  Eigen::VectorXd values;   // full vector, index i0 + n0 (i1 + n1 (i2 + n2 i3))
};
struct SlabDump
{
  std::array<std::vector<double>, 4> vertices;
  std::vector<BlockDump> blocks;
};

inline int normalOf(const std::string &name)
{
  if (name == "f") return -1;
  if (name == "flux_x_cathode" || name == "flux_x_anode" || name == "flux_x") return 0;
  if (name == "flux_t") return 1;
  if (name == "flux_ux") return 2;
  if (name == "flux_uz") return 3;
  throw std::invalid_argument("CoarseScore: unknown block " + name);
}

template <class T> void put(std::ofstream &o, const T &v) { o.write(reinterpret_cast<const char *>(&v), sizeof(T)); }
template <class T> void get(std::ifstream &i, T &v) { i.read(reinterpret_cast<char *>(&v), sizeof(T)); }
inline void putVec(std::ofstream &o, const std::vector<double> &v) { put(o, size_t(v.size())); o.write(reinterpret_cast<const char *>(v.data()), std::streamsize(v.size() * sizeof(double))); }
inline void getVec(std::ifstream &i, std::vector<double> &v) { size_t n; get(i, n); v.resize(n); i.read(reinterpret_cast<char *>(v.data()), std::streamsize(n * sizeof(double))); }

inline void write(const std::string &path, const SlabDump &s)
{
  std::ofstream o(path, std::ios::binary);
  if (!o) throw std::runtime_error("CoarseScore: cannot write " + path);
  for (size_t d = 0; d < 4; ++d) putVec(o, s.vertices[d]);
  put(o, size_t(s.blocks.size()));
  for (const auto &b : s.blocks)
  {
    put(o, size_t(b.name.size())); o.write(b.name.data(), std::streamsize(b.name.size()));
    put(o, b.normal); put(o, b.exterior);
    for (size_t d = 0; d < 4; ++d)
    {
      put(o, size_t(b.cellStart[d].size()));
      for (long c : b.cellStart[d]) put(o, c);
      put(o, b.sizes[d]);
    }
    std::vector<double> v(b.values.data(), b.values.data() + b.values.size()); putVec(o, v);
  }
}
inline bool read(const std::string &path, SlabDump &s)
{
  std::ifstream i(path, std::ios::binary);
  if (!i) return false;
  for (size_t d = 0; d < 4; ++d) getVec(i, s.vertices[d]);
  size_t nb; get(i, nb); s.blocks.resize(nb);
  for (auto &b : s.blocks)
  {
    size_t len; get(i, len); b.name.resize(len); i.read(&b.name[0], std::streamsize(len));
    get(i, b.normal); get(i, b.exterior);
    for (size_t d = 0; d < 4; ++d)
    {
      size_t n; get(i, n); b.cellStart[d].resize(n);
      for (auto &c : b.cellStart[d]) get(i, c);
      get(i, b.sizes[d]);
    }
    std::vector<double> v; getVec(i, v); b.values = Eigen::Map<Eigen::VectorXd>(v.data(), Eigen::Index(v.size()));
  }
  return bool(i);
}

/// The 1D prolongation of one block in direction d (fine rows, coarse columns) and the fine indices that are new faces.
inline Eigen::MatrixXd prolongation1D(const Axis &coarse, const Axis &fine, int normal, int exterior,
                                      const std::vector<long> &cellStartC, const std::vector<long> &cellStartF,
                                      size_t nCoarse, size_t nFine, size_t d, std::vector<char> &newFace)
{
  newFace.assign(nFine, 0);
  if (coarse.vertices == fine.vertices)
  {
    if (nCoarse != nFine) throw std::runtime_error("CoarseScore: same mesh, different sizes");
    return Eigen::MatrixXd::Identity(Eigen::Index(nFine), Eigen::Index(nCoarse));
  }
  Eigen::MatrixXd P = Eigen::MatrixXd::Zero(Eigen::Index(nFine), Eigen::Index(nCoarse));
  if (normal == int(d))
  {
    if (exterior != 0) { P(0, 0) = 1.0; return P; }   // one exterior face, on both meshes
    const size_t cellsC = coarse.vertices.size() - 1, cellsF = fine.vertices.size() - 1;
    // face j of a mesh: interior vertex j + 1, or (j = cells - 1, if present) the upper exterior face
    auto faceVertexC = [&](size_t j) { return coarse.vertices[j + 1]; };
    for (size_t jf = 0; jf < nFine; ++jf)
    {
      const double x = fine.vertices[jf + 1];
      const bool upperF = jf + 1 == cellsF;
      long jc = -1;
      for (size_t k = 0; k < nCoarse; ++k)
      {
        const bool upperC = k + 1 == cellsC;
        if (upperC != upperF) continue;
        if (std::abs(faceVertexC(k) - x) <= 1e-12 * (1.0 + std::abs(x))) { jc = long(k); break; }
      }
      if (jc >= 0) P(Eigen::Index(jf), Eigen::Index(jc)) = 1.0; else newFace[jf] = 1;
    }
    return P;
  }
  // per-cell basis: field for f, trace otherwise; L2 projection onto the fine cells (exact for nested meshes)
  const bool field = normal < 0;
  const Eigen::MatrixXd &F = field ? fine.field : fine.trace;
  const Eigen::MatrixXd C = field ? coarse.fieldValuesAt(fine.points) : coarse.traceValuesAt(fine.points);
  const Eigen::MatrixXd M = F.transpose() * fine.weights.asDiagonal() * F;
  const Eigen::MatrixXd Pfull = M.ldlt().solve(F.transpose() * fine.weights.asDiagonal() * C);   // (cellsF nb) x (cellsC nb)
  if (cellStartC.empty() && cellStartF.empty()) return Pfull;
  // a cell subset (the free-outflow exterior blocks in u_x): rows / columns of the cells in the subset only
  const size_t nb = size_t(F.cols()) / (fine.vertices.size() - 1);
  for (size_t cf = 0; cf < cellStartF.size(); ++cf)
  {
    if (cellStartF[cf] < 0) continue;
    for (size_t cc = 0; cc < cellStartC.size(); ++cc)
    {
      if (cellStartC[cc] < 0) continue;
      P.block(cellStartF[cf], cellStartC[cc], Eigen::Index(nb), Eigen::Index(nb)) =
        Pfull.block(Eigen::Index(cf * nb), Eigen::Index(cc * nb), Eigen::Index(nb), Eigen::Index(nb));
    }
  }
  return P;
}

/// Apply P along mode d of a four-mode full vector (sizes n, mode d from P.cols() to P.rows()).
inline Eigen::VectorXd applyMode(const Eigen::VectorXd &v, std::array<size_t, 4> &n, size_t d, const Eigen::MatrixXd &P)
{
  size_t pre = 1, post = 1; for (size_t k = 0; k < d; ++k) pre *= n[k]; for (size_t k = d + 1; k < 4; ++k) post *= n[k];
  const size_t nc = n[d], nf = size_t(P.rows());
  Eigen::VectorXd out(Eigen::Index(pre * nf * post));
  for (size_t q = 0; q < post; ++q)
  {
    const Eigen::Map<const Eigen::MatrixXd> in(v.data() + pre * nc * q, Eigen::Index(pre), Eigen::Index(nc));
    Eigen::Map<Eigen::MatrixXd> o(out.data() + pre * nf * q, Eigen::Index(pre), Eigen::Index(nf));
    o.noalias() = in * P.transpose();
  }
  n[d] = nf;
  return out;
}

/// New-face traces defined by the coarse field (Nate, 11-30): on a face that is new on the fine mesh the trace is the
/// flux of the coarse f, t^ = (beta . n) f_coarse (f_coarse is smooth there: the face lies inside a coarse cell), so the
/// new-face term <t^ - (beta . n) f, [v]> of the residual vanishes and J measures the coarse solution itself.  Projected
/// onto the fine trace basis in the tangential directions (exact for t, where beta . n = 1; for x, beta . n =
/// u_x / gamma through the Lorentz-factor SVD, sum_k (u_x l_k(u_x)) r_k(u_z)).  Returns the fine trace block's full
/// vector with values on the new-face dofs only.  Velocity normals (the acceleration, field-dependent): not available.
/// What beta needs beyond the axes: q/m, the field amplitudes (times fieldProfile()'s (x, t) profiles), c (for gamma),
/// and the Lorentz-factor SVD of 1/gamma on the fine (u_x, u_z) quadrature points.
struct Flow { double qOverM = 0, Ex = 0, By = 0, c = 1; const LorentzFactors *h = nullptr; };

/// Velocity-normal new faces (beta . n = the acceleration, as the transport terms of TensorProductAssembly):
///   u_x faces: beta_ux = q/m [Ex E(x, t) - By B(x, t) u_z / gamma],   u_z faces: beta_uz = q/m By B(x, t) u_x / gamma,
/// E, B the (x, t) profiles (fieldProfile(), separable terms r), gamma evaluated at the face's own u coordinate, so each
/// new face gets its own (u_z or u_x) weight.  Projected onto the fine trace basis tangentially.
inline bool fieldDefinedVelocityFaces(const BlockDump &cf, const std::vector<Axis> &coarseAxes, const std::vector<Axis> &fineAxes,
                                      const Flow &flow, int normal, const std::array<std::vector<char>, 4> &newFaces,
                                      const std::array<size_t, 4> &nF, Eigen::VectorXd &out)
{
  if (normal != 2 && normal != 3) return false;
  const size_t nd = size_t(normal), other = nd == 2 ? 3 : 2;
  const auto &profile = fieldProfile();
  auto tangential = [&](size_t d, const Eigen::VectorXd &w) {
    const Axis &F = fineAxes[d];
    const Eigen::MatrixXd C = coarseAxes[d].fieldValuesAt(F.points);
    const Eigen::MatrixXd M = F.trace.transpose() * F.weights.asDiagonal() * F.trace;
    return Eigen::MatrixXd(M.ldlt().solve(F.trace.transpose() * (F.weights.array() * w.array()).matrix().asDiagonal() * C));
  };
  auto prof = [&](int field, size_t axis, int r) -> Eigen::VectorXd {
    if (profile.varying()) return profile.values(fineAxes[axis].points, field, int(axis), r);
    return Eigen::VectorXd::Ones(fineAxes[axis].points.size());
  };
  auto rankOf = [&](int field) { return profile.varying() ? profile.rank(field) : 1; };
  out = Eigen::VectorXd::Zero(Eigen::Index(nF[0] * nF[1] * nF[2] * nF[3]));
  const Eigen::VectorXd &up = fineAxes[other].points;
  for (size_t j = 0; j < nF[nd]; ++j)
  {
    if (!newFaces[nd][j]) continue;
    const double uf = fineAxes[nd].vertices[j + 1];
    Eigen::MatrixXd Pn = Eigen::MatrixXd::Zero(Eigen::Index(nF[nd]), Eigen::Index(cf.sizes[nd]));
    { Eigen::VectorXd pt(1); pt(0) = uf; Pn.row(Eigen::Index(j)) = coarseAxes[nd].fieldValuesAt(pt).row(0); }
    // terms: (coefficient, field, weight over the other velocity direction)
    struct Term { double coef; int field; Eigen::VectorXd w; };
    std::vector<Term> terms;
    Eigen::VectorXd ig(up.size());
    for (Eigen::Index i = 0; i < up.size(); ++i) ig(i) = nd == 2 ? PlanarMITL::inverseGamma(uf, up(i), flow.c) : PlanarMITL::inverseGamma(up(i), uf, flow.c);
    if (nd == 2)
    {
      if (flow.Ex != 0.0) terms.push_back({flow.qOverM * flow.Ex, 0, Eigen::VectorXd::Ones(up.size())});
      if (flow.By != 0.0) terms.push_back({-flow.qOverM * flow.By, 1, Eigen::VectorXd(up.array() * ig.array())});
    }
    else if (flow.By != 0.0) terms.push_back({flow.qOverM * flow.By, 1, Eigen::VectorXd(up.array() * ig.array())});
    for (const auto &T : terms)
      for (int r = 0; r < rankOf(T.field); ++r)
      {
        std::array<size_t, 4> n = cf.sizes;
        Eigen::VectorXd v = cf.values;
        for (size_t d = 0; d < 4; ++d)
        {
          Eigen::MatrixXd P;
          if (d == nd) P = Pn;
          else if (d == other) P = tangential(d, T.w);
          else P = tangential(d, prof(T.field, d, r));
          v = applyMode(v, n, d, P);
        }
        out += T.coef * v;
      }
  }
  return true;
}

inline bool fieldDefinedNewFaces(const BlockDump &cf, const std::vector<Axis> &coarseAxes, const std::vector<Axis> &fineAxes,
                                 const LorentzFactors *h, int normal, const std::array<std::vector<char>, 4> &newFaces,
                                 const std::array<size_t, 4> &nF, Eigen::VectorXd &out)
{
  if (normal != 0 && normal != 1) return false;
  if (normal == 0 && !h) return false;
  const size_t nd = size_t(normal);
  // per-direction factors (fine x coarse-field): normal direction: coarse field values at the new faces' points (rows of
  // the fine faces; old faces zero); tangential: L2 projection of (weight x coarse field) onto the fine trace basis
  auto tangential = [&](size_t d, const Eigen::VectorXd &w) {
    const Axis &F = fineAxes[d];
    const Eigen::MatrixXd C = coarseAxes[d].fieldValuesAt(F.points);
    const Eigen::MatrixXd M = F.trace.transpose() * F.weights.asDiagonal() * F.trace;
    return Eigen::MatrixXd(M.ldlt().solve(F.trace.transpose() * (F.weights.array() * w.array()).matrix().asDiagonal() * C));
  };
  Eigen::MatrixXd Pn = Eigen::MatrixXd::Zero(Eigen::Index(nF[nd]), Eigen::Index(cf.sizes[nd]));
  {
    const Axis &F = fineAxes[nd];
    Eigen::VectorXd pts(static_cast<Eigen::Index>(nF[nd])); std::vector<Eigen::Index> rows;
    for (size_t j = 0; j < nF[nd]; ++j) if (newFaces[nd][j]) { pts(Eigen::Index(rows.size())) = F.vertices[j + 1]; rows.push_back(Eigen::Index(j)); }
    const Eigen::MatrixXd V = coarseAxes[nd].fieldValuesAt(Eigen::VectorXd(pts.head(Eigen::Index(rows.size()))));
    for (size_t r = 0; r < rows.size(); ++r) Pn.row(rows[r]) = V.row(Eigen::Index(r));
  }
  // weight terms over (u_x, u_z): t: one term of ones; x: u_x l_k(u_x), r_k(u_z)
  std::vector<std::pair<Eigen::VectorXd, Eigen::VectorXd>> terms;
  const Eigen::VectorXd onesX = Eigen::VectorXd::Ones(fineAxes[2].points.size()), onesZ = Eigen::VectorXd::Ones(fineAxes[3].points.size());
  if (normal == 1) terms.push_back({onesX, onesZ});
  else for (Eigen::Index k = 0; k < h->left.cols(); ++k) terms.push_back({Eigen::VectorXd(h->left.col(k).array() * fineAxes[2].points.array()), h->right.col(k)});
  const Eigen::VectorXd onesD0 = Eigen::VectorXd::Ones(fineAxes[0].points.size()), onesD1 = Eigen::VectorXd::Ones(fineAxes[1].points.size());
  out = Eigen::VectorXd::Zero(Eigen::Index(nF[0] * nF[1] * nF[2] * nF[3]));
  for (const auto &term : terms)
  {
    std::array<size_t, 4> n = cf.sizes;
    Eigen::VectorXd v = cf.values;
    for (size_t d = 0; d < 4; ++d)
    {
      Eigen::MatrixXd P;
      if (d == nd) P = Pn;
      else if (d == 2) P = tangential(2, term.first);
      else if (d == 3) P = tangential(3, term.second);
      else P = tangential(d, d == 0 ? onesD0 : onesD1);
      v = applyMode(v, n, d, P);
    }
    out += v;
  }
  return true;
}

/// The coarse slab prolongated to the fine axes: per fine block (in `names` order, from index 1), the full unscaled
/// vector and a 0/1 mask of the new-face dofs left free (empty: none).  p, dp, quadrature degree as the fine axes.
/// traces: "field" (default; CAMELLIA_SCORE_TRACES): new-face traces from the coarse f where available (t and x
/// normals), minimized otherwise; "min": all new-face traces minimized.
inline void prolongate(const SlabDump &coarse, const std::vector<Axis> &fineAxes, int p, int dp, int quadratureDegree,
                       const std::vector<std::string> &names, const std::vector<Sizes> &sizes, const std::vector<BlockLayout> &layouts,
                       std::vector<Eigen::VectorXd> &out, std::vector<Eigen::VectorXd> &mask, const LorentzFactors *h = nullptr,
                       const Flow *flow = nullptr)
{
  const char *tr = std::getenv("CAMELLIA_SCORE_TRACES");
  const bool fieldTraces = !(tr && std::string(tr) == "min");
  const BlockDump *coarseF = nullptr;
  for (const auto &x : coarse.blocks) if (x.name == "f") coarseF = &x;
  std::vector<Axis> coarseAxes;
  for (size_t d = 0; d < 4; ++d) coarseAxes.emplace_back(coarse.vertices[d], p, dp, quadratureDegree);
  for (size_t d = 0; d < 4; ++d)
    if (fineAxes[d].upperFaceFree) coarseAxes[d].freeUpperFace();
  out.clear(); mask.clear();
  for (size_t b = 1; b < names.size(); ++b)
  {
    const BlockDump *cb = nullptr;
    for (const auto &x : coarse.blocks) if (x.name == names[b]) cb = &x;
    std::array<size_t, 4> nF; for (size_t d = 0; d < 4; ++d) nF[d] = sizes[b][d];
    size_t total = 1; for (size_t d = 0; d < 4; ++d) total *= nF[d];
    if (!cb) { out.push_back(Eigen::VectorXd::Zero(Eigen::Index(total))); mask.push_back(Eigen::VectorXd::Ones(Eigen::Index(total))); continue; }
    const int normal = normalOf(names[b]);
    const BlockLayout layout = b < layouts.size() ? layouts[b] : BlockLayout{};
    Eigen::VectorXd v = cb->values, m;   // m: new-face indicator, carried along with the same mode products
    std::array<size_t, 4> n = cb->sizes;
    bool anyNew = false;
    std::array<std::vector<char>, 4> newFaces;
    for (size_t d = 0; d < 4; ++d)
    {
      const Eigen::MatrixXd P = prolongation1D(coarseAxes[d], fineAxes[d], normal, layout.exterior, cb->cellStart[d], layout.cellStart[d],
                                               n[d], nF[d], d, newFaces[d]);
      v = applyMode(v, n, d, P);
      for (char c : newFaces[d]) anyNew = anyNew || c;
    }
    if (anyNew && fieldTraces && coarseF && layout.exterior == 0)
    {
      Eigen::VectorXd nf;
      if (fieldDefinedNewFaces(*coarseF, coarseAxes, fineAxes, h, normal, newFaces, nF, nf)
          || (flow && fieldDefinedVelocityFaces(*coarseF, coarseAxes, fineAxes, *flow, normal, newFaces, nF, nf)))
      {
        // CAMELLIA_SCORE_TRACE_SIGN=-1: flip the field-defined traces (audit 3: sign test; J must rise far above J_min)
        if (const char *sg = std::getenv("CAMELLIA_SCORE_TRACE_SIGN")) nf *= std::atof(sg);
        v += nf;
        std::cout << "tt_slab score: " << names[b] << " new-face traces from the coarse f" << std::endl;
        out.push_back(v); mask.push_back(Eigen::VectorXd());
        continue;
      }
    }
    if (anyNew) std::cout << "tt_slab score: " << names[b] << " new-face traces minimized" << std::endl;
    out.push_back(v);
    if (!anyNew) { mask.push_back(Eigen::VectorXd()); continue; }
    // a dof is new if its index in any direction is a new face
    Eigen::VectorXd mk = Eigen::VectorXd::Zero(Eigen::Index(total));
    for (size_t g = 0; g < total; ++g)
    {
      size_t q = g; bool isNew = false;
      for (size_t d = 0; d < 4; ++d) { const size_t i = q % nF[d]; q /= nF[d]; if (!newFaces[d].empty() && newFaces[d][i]) isNew = true; }
      if (isNew) mk(Eigen::Index(g)) = 1.0;
    }
    mask.push_back(mk);
  }
}
/// The opposite of prolongate (Experiment B, audit 3): a solution on a fine mesh restricted to a coarser nested mesh --
/// per-cell bases by L2 projection onto the coarse cells (exact on the coarse space), faces by keeping the faces that
/// exist on both meshes (a fine face on a bisection vertex is dropped).
inline SlabDump restrict(const SlabDump &fine, const std::vector<Axis> &fineAxes, const std::array<std::vector<double>, 4> &coarseVertices,
                         int p, int dp, int quadratureDegree)
{
  std::vector<Axis> coarseAxes;
  for (size_t d = 0; d < 4; ++d) coarseAxes.emplace_back(coarseVertices[d], p, dp, quadratureDegree);
  for (size_t d = 0; d < 4; ++d) if (fineAxes[d].upperFaceFree) coarseAxes[d].freeUpperFace();
  SlabDump out;
  for (size_t d = 0; d < 4; ++d) out.vertices[d] = coarseVertices[d];
  for (const auto &fb : fine.blocks)
  {
    BlockDump cb; cb.name = fb.name; cb.normal = fb.normal; cb.exterior = fb.exterior;
    Eigen::VectorXd v = fb.values;
    std::array<size_t, 4> n = fb.sizes;
    for (size_t d = 0; d < 4; ++d)
    {
      const Axis &F = fineAxes[d], &C = coarseAxes[d];
      // the coarse block's cell subset in d (free-outflow blocks: the u_x cells of one sign), from the fine one
      std::vector<long> csC;
      if (!fb.cellStart[d].empty())
      {
        const size_t cellsC = C.vertices.size() - 1, cellsF = F.vertices.size() - 1, nb = size_t(F.trace.cols()) / cellsF;
        csC.assign(cellsC, -1); long count = 0;
        for (size_t cc = 0; cc < cellsC; ++cc)
        {
          // a coarse cell is in the subset if the fine cell starting at its left vertex is
          size_t cf = 0; while (cf < cellsF && std::abs(F.vertices[cf] - C.vertices[cc]) > 1e-12 * (1 + std::abs(C.vertices[cc]))) ++cf;
          if (cf < cellsF && fb.cellStart[d][cf] >= 0) { csC[cc] = count; count += long(nb); }
        }
      }
      cb.cellStart[d] = csC;
      if (F.vertices == C.vertices) continue;
      Eigen::MatrixXd R;
      if (fb.normal == int(d))
      {
        if (fb.exterior != 0) { R = Eigen::MatrixXd::Identity(1, 1); }
        else
        {
          const size_t cellsC = C.vertices.size() - 1, cellsF = F.vertices.size() - 1;
          const size_t nC = size_t(C.faces.cols()), nFf = n[d];
          R = Eigen::MatrixXd::Zero(Eigen::Index(nC), Eigen::Index(nFf));
          for (size_t k = 0; k < nC; ++k)
          {
            const bool upperC = k + 1 == cellsC; const double x = C.vertices[k + 1];
            for (size_t j = 0; j < nFf; ++j)
            {
              const bool upperF = j + 1 == cellsF;
              if (upperC == upperF && std::abs(F.vertices[j + 1] - x) <= 1e-12 * (1 + std::abs(x))) { R(Eigen::Index(k), Eigen::Index(j)) = 1.0; break; }
            }
          }
        }
      }
      else
      {
        const bool field = fb.normal < 0;
        const Eigen::MatrixXd &Ff = field ? F.field : F.trace;
        const Eigen::MatrixXd Cc = field ? C.fieldValuesAt(F.points) : C.traceValuesAt(F.points);
        const Eigen::MatrixXd M = Cc.transpose() * F.weights.asDiagonal() * Cc;
        const Eigen::MatrixXd Rfull = M.ldlt().solve(Cc.transpose() * F.weights.asDiagonal() * Ff);   // (cellsC nb) x (cellsF nb)
        if (fb.cellStart[d].empty()) R = Rfull;
        else
        {
          const size_t nb = size_t(Ff.cols()) / (F.vertices.size() - 1);
          size_t rowsC = 0; for (long c : csC) if (c >= 0) rowsC += nb;
          R = Eigen::MatrixXd::Zero(Eigen::Index(rowsC), Eigen::Index(n[d]));
          for (size_t cc = 0; cc < csC.size(); ++cc)
          {
            if (csC[cc] < 0) continue;
            for (size_t cf = 0; cf < fb.cellStart[d].size(); ++cf)
            {
              if (fb.cellStart[d][cf] < 0) continue;
              R.block(csC[cc], fb.cellStart[d][cf], Eigen::Index(nb), Eigen::Index(nb)) =
                Rfull.block(Eigen::Index(cc * nb), Eigen::Index(cf * nb), Eigen::Index(nb), Eigen::Index(nb));
            }
          }
        }
      }
      v = applyMode(v, n, d, R);
    }
    cb.sizes = n; cb.values = v;
    out.blocks.push_back(cb);
  }
  return out;
}

/// A dump of a solution (BlockVector, blocks in `names` order from 1) on axes with the given vertices.
inline SlabDump dumpOf(const std::vector<std::vector<double>> &vertices, const std::vector<std::string> &names,
                       const std::vector<BlockLayout> &layouts, const BlockVector &solution)
{
  SlabDump dump;
  for (size_t d = 0; d < 4; ++d) dump.vertices[d] = vertices[d];
  for (size_t b = 1; b < names.size(); ++b)
  {
    BlockDump bd; bd.name = names[b]; bd.normal = normalOf(bd.name);
    if (b < layouts.size()) { bd.exterior = layouts[b].exterior; bd.cellStart = layouts[b].cellStart; }
    const TTVector &v = solution(b);
    for (size_t d = 0; d < 4; ++d) bd.sizes[d] = v.sizes(d);
    auto full = v.decompress(); auto in = full.const_view();
    bd.values.resize(Eigen::Index(bd.sizes[0] * bd.sizes[1] * bd.sizes[2] * bd.sizes[3]));
    for (size_t i3 = 0; i3 < bd.sizes[3]; ++i3) for (size_t i2 = 0; i2 < bd.sizes[2]; ++i2) for (size_t i1 = 0; i1 < bd.sizes[1]; ++i1) for (size_t i0 = 0; i0 < bd.sizes[0]; ++i0)
      bd.values(Eigen::Index(i0 + bd.sizes[0] * (i1 + bd.sizes[1] * (i2 + bd.sizes[2] * i3)))) = in({i0, i1, i2, i3});
    dump.blocks.push_back(bd);
  }
  return dump;
}

} // namespace CoarseScore
} // namespace PlanarMITLBoba
