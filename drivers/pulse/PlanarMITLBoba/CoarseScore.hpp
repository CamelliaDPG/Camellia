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

/// The coarse slab prolongated to the fine axes: per fine block (in `names` order, from index 1), the full unscaled
/// vector and a 0/1 mask of the new-face dofs (empty: none).  p, dp, quadrature degree as the fine axes.
inline void prolongate(const SlabDump &coarse, const std::vector<Axis> &fineAxes, int p, int dp, int quadratureDegree,
                       const std::vector<std::string> &names, const std::vector<Sizes> &sizes, const std::vector<BlockLayout> &layouts,
                       std::vector<Eigen::VectorXd> &out, std::vector<Eigen::VectorXd> &mask)
{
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
} // namespace CoarseScore
} // namespace PlanarMITLBoba
