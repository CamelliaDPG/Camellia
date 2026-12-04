#pragma once
// One space-time slab of the planar MITL Vlasov problem solved by the TT backend (explicit Schur complement + block
// AMEn), with the interfaces the coupled Vlasov-Maxwell fixed-point loop needs:
//   - fields E_x(x, t), B_y(x, t) from values on the slab's (x, t) quadrature grid (low rank by SVD);
//   - the cathode inflow density (the inflow load is linear in it);
//   - t = t_n data: the previous slab's final-time flux trace (t^ = f on the face t = t_n);
//   - solve(): warm-started from the previous substep's iterate; returns the relative L2 change in f;
//   - moments n, int w_x f, int w_z f at arbitrary (x, t) points (w = u / gamma or u);
//   - the final-time trace for the next slab.
//
// Boundary: cathode inflow data at x = x0 for u_x > 0; free traces on t = T and on the x-face outflow parts (cathode
// u_x < 0, anode u_x > 0); zero on the velocity-box faces (f ~ 0 there).
#include "TensorComparison.hpp"
#include "CoarseScore.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>

namespace PlanarMITLBoba
{
namespace SlabDetail
{
using Mat = Eigen::MatrixXd;
// binary I/O for the replay dumps: matrices (rows, cols, column-major data) and TT vectors (per core r0, n, r1, data)
inline void writeMatrix(std::ostream &o, const Mat &M)
{
  const std::int64_t rc[2] = {M.rows(), M.cols()}; o.write(reinterpret_cast<const char *>(rc), sizeof(rc));
  o.write(reinterpret_cast<const char *>(M.data()), std::streamsize(M.size() * sizeof(double)));
}
inline Mat readMatrix(std::istream &in)
{
  std::int64_t rc[2]; in.read(reinterpret_cast<char *>(rc), sizeof(rc));
  Mat M(rc[0], rc[1]); in.read(reinterpret_cast<char *>(M.data()), std::streamsize(M.size() * sizeof(double))); return M;
}
inline void writeTT(std::ostream &o, const TTVector &v)
{
  for (size_t d = 0; d < 4; ++d)
  {
    const auto &c = v.cores[d]; const std::int64_t s[3] = {std::int64_t(c.sizes(0)), std::int64_t(c.sizes(1)), std::int64_t(c.sizes(2))};
    o.write(reinterpret_cast<const char *>(s), sizeof(s));
    o.write(reinterpret_cast<const char *>(c.data()), std::streamsize(s[0] * s[1] * s[2] * sizeof(double)));
  }
}
inline TTVector readTT(std::istream &in)
{
  std::array<std::array<std::int64_t, 3>, 4> s; std::vector<std::vector<double>> data(4);
  for (size_t d = 0; d < 4; ++d)
  {
    in.read(reinterpret_cast<char *>(s[d].data()), sizeof(s[d]));
    data[d].resize(size_t(s[d][0] * s[d][1] * s[d][2]));
    in.read(reinterpret_cast<char *>(data[d].data()), std::streamsize(data[d].size() * sizeof(double)));
  }
  Sizes n; for (size_t d = 0; d < 4; ++d) n[d] = size_t(s[d][1]);
  TTVector v(n);
  for (size_t d = 0; d < 4; ++d)
  {
    v.cores[d].resize({size_t(s[d][0]), size_t(s[d][1]), size_t(s[d][2])});
    std::copy(data[d].begin(), data[d].end(), v.cores[d].data());
  }
  return v;
}
/// core d of a TT vector as the (r0 * n) x r1 matrix (r0 fastest)
inline Mat coreMatrix(const TTVector &v, size_t d)
{
  const auto &c = v.cores[d]; auto view = c.const_view();
  const size_t r0 = c.sizes(0), n = c.sizes(1), r1 = c.sizes(2);
  Mat out(r0 * n, r1);
  for (size_t b = 0; b < r1; ++b) for (size_t i = 0; i < n; ++i) for (size_t a = 0; a < r0; ++a) out(a + r0 * i, b) = view({a, i, b});
  return out;
}
/// a^T (M_0 x M_1 x M_2 x M_3) b for TT vectors a, b and per-mode matrices M_d (n_d x n_d)
inline double weightedInner(const TTVector &a, const TTVector &b, const std::array<Mat, 4> &M)
{
  Mat E = Mat::Ones(1, 1);   // (rank of a) x (rank of b)
  for (size_t d = 0; d < 4; ++d)
  {
    const auto &ca = a.cores[d], &cb = b.cores[d];
    const size_t ra0 = ca.sizes(0), n = ca.sizes(1), ra1 = ca.sizes(2), rb0 = cb.sizes(0), rb1 = cb.sizes(2);
    auto va = ca.const_view(), vb = cb.const_view();
    // T(i, beta0, alpha1) = sum_alpha0 E(alpha0, beta0) a(alpha0, i, alpha1)
    Mat next = Mat::Zero(ra1, rb1);
    for (size_t i = 0; i < n; ++i)
    {
      Mat Ai(ra0, ra1); for (size_t x = 0; x < ra1; ++x) for (size_t y = 0; y < ra0; ++y) Ai(y, x) = va({y, i, x});
      const Mat EA = E.transpose() * Ai;   // rb0 x ra1
      for (size_t j = 0; j < n; ++j)
      {
        const double m = M[d](Eigen::Index(i), Eigen::Index(j));
        if (m == 0.0) continue;
        Mat Bj(rb0, rb1); for (size_t x = 0; x < rb1; ++x) for (size_t y = 0; y < rb0; ++y) Bj(y, x) = vb({y, j, x});
        next.noalias() += m * EA.transpose() * Bj;
      }
    }
    E = next;
  }
  return E(0, 0);
}
} // namespace SlabDetail

class TensorVlasovSlab
{
public:
  using Mat = Eigen::MatrixXd;

  /// problem: the TT settings (p, dp, quadratureDegree, c, qOverM, test norm, solver options, inflow profile);
  /// vertices: the slab's x, t, u_x, u_z mesh vertices.  Ex, By in problem are ignored: the fields are set by setFields.
  TensorVlasovSlab(const PlanarMITL::ComparisonProblem &problem, const std::vector<std::vector<double>> &vertices)
      : _problem(problem)
  {
    if (vertices.size() != 4) throw std::invalid_argument("TensorVlasovSlab: four axes of vertices");
    basisChoice() = BasisChoice{problem.testBasis, problem.fieldBasis, problem.traceBasis};
    for (const auto &mesh : vertices) _axes.emplace_back(mesh, problem.p, problem.dp, problem.quadratureDegree);
    _axes[1].freeUpperFace();   // t = T: the outflow face whose trace is the next slab's initial data
    _h = std::make_unique<LorentzFactors>(_axes[2], _axes[3], problem.c, problem.coefficientTolerance);
    _norm.alpha = problem.alpha; _norm.meshScale = problem.alphaMeshScale; _norm.transportScale = problem.alphaTransportScale;
    _norm.c = problem.c; _norm.accelerationBounds = problem.accelerationBoundValues(); _norm.separable = problem.separableTestNorm; _norm.outflowTheta = problem.outflowTestNormTheta;
    applyWeightBaseFromEnvironment(_norm);
    _problem.Ex = 1.0; _problem.By = 1.0;   // the profile carries the fields
    _fields.x0 = vertices[0].front(); _fields.x1 = vertices[0].back();
    _fields.t0 = vertices[1].front(); _fields.t1 = vertices[1].back();
    setFields(Mat::Zero(xPoints().size(), tPoints().size()), Mat::Zero(xPoints().size(), tPoints().size()));
  }

  const std::vector<Axis> &axes() const { return _axes; }
  void setSlabOrdinal(int k) { _slabOrdinal = k; }
  /// use the inflow data as projected on a coarser nested velocity mesh (u_x, u_z vertices)
  void setInflowDataMesh(const std::vector<double> &ux, const std::vector<double> &uz)
  { _inflowDataVertices = std::make_shared<std::array<std::vector<double>, 2>>(std::array<std::vector<double>, 2>{ux, uz}); }
  /// make this slab's fields the global profile again (after another slab's solve set its own)
  void activateFields() { fieldProfile() = _fields; }
  /// the solution as a CoarseScore dump (axes' vertices, every trial block as a full unscaled vector)
  CoarseScore::SlabDump scoreDump() const
  {
    CoarseScore::SlabDump dump;
    for (size_t d = 0; d < 4; ++d) dump.vertices[d] = _axes[d].vertices;
    for (size_t b = 1; b < _names.size(); ++b)
    {
      CoarseScore::BlockDump bd; bd.name = _names[b]; bd.normal = CoarseScore::normalOf(bd.name);
      if (b < _layouts.size()) { bd.exterior = _layouts[b].exterior; bd.cellStart = _layouts[b].cellStart; }
      const TTVector &v = _solution(b);
      for (size_t d = 0; d < 4; ++d) bd.sizes[d] = v.sizes(d);
      auto full = v.decompress(); auto in = full.const_view();
      bd.values.resize(Eigen::Index(bd.sizes[0] * bd.sizes[1] * bd.sizes[2] * bd.sizes[3]));
      for (size_t i3 = 0; i3 < bd.sizes[3]; ++i3) for (size_t i2 = 0; i2 < bd.sizes[2]; ++i2) for (size_t i1 = 0; i1 < bd.sizes[1]; ++i1) for (size_t i0 = 0; i0 < bd.sizes[0]; ++i0)
        bd.values(Eigen::Index(i0 + bd.sizes[0] * (i1 + bd.sizes[1] * (i2 + bd.sizes[2] * i3)))) = in({i0, i1, i2, i3});
      dump.blocks.push_back(bd);
    }
    return dump;
  }
  /// score this slab's next solve against a coarse solution held in memory (frozen-data scoring)
  void setScoreCoarse(const CoarseScore::SlabDump &d) { _scoreCoarse = std::make_shared<CoarseScore::SlabDump>(d); }
  /// further candidates (label, solution on a coarser nested mesh) scored on this mesh after the next solve
  void addScoreCandidate(const std::string &label, const CoarseScore::SlabDump &d) { _scoreExtra.push_back({label, d}); }
  void clearScoreCandidates() { _scoreExtra.clear(); }
  /// the next solve only scores (the current iterate is the solution); one-shot
  void setScoreOnlyNext() { _scoreOnlyNext = true; }
  /// the t = t_n trace of a previous slab whose (x, u_x, u_z) mesh is coarser (nested): prolongated onto this slab's
  /// trace bases, then as setInitialTrace
  void setInitialTraceProlongated(const TensorVlasovSlab &previous)
  {
    const TTVector &ft = previous.finalTrace();
    std::array<size_t, 4> n; for (size_t d = 0; d < 4; ++d) n[d] = ft.sizes(d);
    auto full = ft.decompress(); auto in = full.const_view();
    Eigen::VectorXd v(Eigen::Index(n[0] * n[1] * n[2] * n[3]));
    for (size_t i3 = 0; i3 < n[3]; ++i3) for (size_t i2 = 0; i2 < n[2]; ++i2) for (size_t i1 = 0; i1 < n[1]; ++i1) for (size_t i0 = 0; i0 < n[0]; ++i0)
      v(Eigen::Index(i0 + n[0] * (i1 + n[1] * (i2 + n[2] * i3)))) = in({i0, i1, i2, i3});
    for (size_t d : {size_t(0), size_t(2), size_t(3)})
    {
      if (previous.axes()[d].vertices == _axes[d].vertices) continue;
      const Axis &C = previous.axes()[d], &F = _axes[d];
      const Eigen::MatrixXd M = F.trace.transpose() * F.weights.asDiagonal() * F.trace;
      const Eigen::MatrixXd P = M.ldlt().solve(F.trace.transpose() * F.weights.asDiagonal() * C.traceValuesAt(F.points));
      v = CoarseScore::applyMode(v, n, d, P);
    }
    Sizes nn; for (size_t d = 0; d < 4; ++d) nn[d] = n[d];
    host_tensor<4> t(nn); auto out = t.view();
    for (size_t i3 = 0; i3 < n[3]; ++i3) for (size_t i2 = 0; i2 < n[2]; ++i2) for (size_t i1 = 0; i1 < n[1]; ++i1) for (size_t i0 = 0; i0 < n[0]; ++i0)
      out({i0, i1, i2, i3}) = v(Eigen::Index(i0 + n[0] * (i1 + n[1] * (i2 + n[2] * i3))));
    TTVector r(nn); r.svd_tolerance_relative = 1e-12; r.svd_tolerance_absolute = 0.0; r.compress(t);
    setInitialTrace(r, previous.finalFace());
  }
  /// the (x, t) quadrature points at which setFields takes the field values
  const Eigen::VectorXd &xPoints() const { return _axes[0].points; }
  const Eigen::VectorXd &tPoints() const { return _axes[1].points; }

  /// E_x and B_y at (xPoints()(i), tPoints()(j)); compressed by an SVD (relative tolerance fieldTolerance)
  void setFields(const Mat &E, const Mat &B, double fieldTolerance = 1e-10)
  {
    _E = E; _B = B;
    _fieldRanks[0] = _fields.fromGrid(0, E, fieldTolerance);
    _fieldRanks[1] = _fields.fromGrid(1, B, fieldTolerance);
    _fields.variation = 0.0;
  }
  std::array<int, 2> fieldRanks() const { return _fieldRanks; }
  /// cathode inflow density n (the Maxwellian's density; its shape is problem.inflowU0, inflowSigma)
  void setInflowDensity(double n) { _inflowDensity = n; }
  /// t = t_n data from the previous slab (same x and velocity meshes): its final-time trace
  void setInitialTrace(const TTVector &previousFluxT, size_t previousFinalFace)
  {
    // load += (test_d^T W trace_d for d != t) x (lowerEnd_t e_last^T) applied to the previous flux_t trace:
    // B's trace term at the lower exterior face is -t^ w with t^ = f(t_n), moved to the right-hand side
    boba::Array<host_matrix, 4> factors;
    for (size_t d = 0; d < 4; ++d)
    {
      Mat m;
      if (d == 1)
      {
        m = Mat::Zero(_axes[1].test.cols(), Eigen::Index(previousFluxT.sizes()[1]));
        m.col(Eigen::Index(previousFinalFace)) = _axes[1].lowerEnd;
      }
      else
      {
        m = _axes[d].test.transpose() * _axes[d].weights.asDiagonal() * _axes[d].trace;
        if (m.cols() != Eigen::Index(previousFluxT.sizes()[d]))
          throw std::invalid_argument("TensorVlasovSlab::setInitialTrace: the previous slab's mesh differs in direction " + std::to_string(d));
      }
      factors[d] = hostMatrix(m);
    }
    _initialLoad = boba::make_ttm_from_matrices<4, host_space, double>(factors) * previousFluxT;
    DpgBoba::round(_initialLoad, _problem.svdTolerance);
    _hasInitial = true;
  }
  void setInitialTrace(const TensorVlasovSlab &previous) { setInitialTrace(previous.finalTrace(), previous.finalFace()); }
  /// replay: the t = t_n load directly (as built by setInitialTrace)
  void setInitialLoad(const TTVector &load) { _initialLoad = load; _hasInitial = true; }
  /// replay: the warm-start iterate
  void setIterate(const BlockVector &y) { _iterate = y; }
  /// write everything the next solve depends on (besides the TT settings): vertices, the fields as set (E, B grids:
  /// pass them), inflow density, the t = t_n load, the warm-start iterate
  void dump(const std::string &dir, const Mat &E, const Mat &B, const std::string &meta) const
  {
    std::ofstream o(dir + "/slab.bin", std::ios::binary);
    for (const auto &a : _axes) { Eigen::VectorXd v = Eigen::Map<const Eigen::VectorXd>(a.vertices.data(), Eigen::Index(a.vertices.size())); SlabDetail::writeMatrix(o, v); }
    SlabDetail::writeMatrix(o, E); SlabDetail::writeMatrix(o, B);
    const double n = _inflowDensity; o.write(reinterpret_cast<const char *>(&n), sizeof(n));
    const std::int64_t hasInitial = _hasInitial ? 1 : 0; o.write(reinterpret_cast<const char *>(&hasInitial), sizeof(hasInitial));
    if (_hasInitial) SlabDetail::writeTT(o, _initialLoad);
    const std::int64_t blocks = std::int64_t(_iterate.block_size); o.write(reinterpret_cast<const char *>(&blocks), sizeof(blocks));
    for (size_t b = 0; b < _iterate.block_size; ++b) SlabDetail::writeTT(o, _iterate(b));
    std::ofstream(dir + "/meta.txt") << meta;
    std::cout << "tt_slab: dumped the next solve's inputs to " << dir << std::endl;
  }
  /// start this slab's first solve from the previous slab's iterate (same mesh: same block sizes)
  /// the previous slab's iterate as the first guess -- only on the same mesh (per-slab t cells may differ, 12-01)
  void warmStartFrom(const TensorVlasovSlab &previous)
  {
    for (size_t d = 0; d < 4; ++d)
      if (previous._axes[d].vertices.size() != _axes[d].vertices.size()) { std::cout << "tt_slab: no warm start (the mesh differs from the previous slab's)" << std::endl; return; }
    _iterate = previous._iterate;
  }
  /// share the field-independent trace-trace blocks of S~ (ExplicitSchurOptions::sCache) with other slabs
  void shareSCache(std::shared_ptr<ExplicitSchurOptions::SCache> cache) { _sCache = std::move(cache); }
  std::shared_ptr<ExplicitSchurOptions::SCache> sCache() const { return _sCache; }
  /// at most this many correction passes in the next solve (< 0: the default, 2 with theta stopping)
  void setMaxPasses(int passes) { _maxPasses = passes; }
  /// retry mode for the next solve, after a failed one: GMRES site solves, S tolerance <= 1e-5, no passes, cold start
  void setRetry(bool retry) { _retry = retry; }
  /// the AMEn and rounding tolerances set for the next solve (0: the problem's)
  std::pair<double, double> solveTolerances() const { return {_amenTolerance, _roundingTolerance}; }
  /// the last solve used S~ f pairs reused from an earlier substep (CAMELLIA_EXPLICIT_S_REUSE_TOL / _FIELD_TOL)
  bool lastSolveReusedS() const { return _reusedS; }
  /// the next solve rebuilds S~'s f pairs (no reuse), with otherwise normal settings
  void forbidReuseOnce() { _noReuse = true; }
  /// undo the last solve (solution, iterate), e.g. before a retry
  void rollback() { _solution = _solutionBefore; _iterate = _iterateBefore; _solved = _solvedBefore; }
  /// the last solve looks sound: residual below that of zero, finite eta
  bool healthy() const
  {
    if (_energy.J0 < 0) return true;   // no energy report (a solver path without it): nothing to judge by
    return (_energy.residual < 0 || _energy.residual < 1.0) && std::isfinite(_energy.eta) && _energy.eta >= 0 && std::isfinite(_energy.J);
  }
  /// AMEn residual and rounding tolerances for the next solve (<= 0: the problem's, --tolerance and --chebTolerance)
  void setSolveTolerances(double amenTolerance, double roundingTolerance)
  {
    _amenTolerance = amenTolerance; _roundingTolerance = roundingTolerance;
  }

  /// solve with the current fields and data; returns |f - f_previous| / |f| in L2 (1 on the first solve)
  double solve()
  {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    fieldProfile() = _fields;
    _problem.inflowDensity = _inflowDensity;
    _problem.mitlInflow = true;
    // the x-face outflow parts are free traces, as production's inflow-only boundary condition (electrons return to the
    // cathode early on; PLANAR_MITL_TT_PRESCRIBED_OUTFLOW=1: zero, as the single-slab comparisons)
    const bool freeOutflow = std::getenv("PLANAR_MITL_TT_PRESCRIBED_OUTFLOW") == nullptr;
    // the explicit-S build forms its element operators itself; only the compress-then-multiply build
    // (CAMELLIA_EXPLICIT_S_BUILD=tt) reads the TT operator blocks
    const char *buildEnv = std::getenv("CAMELLIA_EXPLICIT_S_BUILD");
    const bool needOperators = buildEnv && (std::string(buildEnv) == "tt" || std::string(buildEnv) == "compare");
    // the field block of B directly, without the (points x test) transport operator, unless
    // PLANAR_MITL_TT_TRANSPORT_OPERATOR=1 (the previous path, for comparison)
    const bool transportOperator = std::getenv("PLANAR_MITL_TT_TRANSPORT_OPERATOR") != nullptr;
    const auto ta = clock::now();
    // the test Gram block is field-independent: built on this slab's first solve, reused after (separable norm)
    auto system = assemble(_axes, *_h, _problem.qOverM, _problem.Ex, _problem.By, _norm, _problem.svdTolerance,
                           OutflowFaces{freeOutflow, freeOutflow}, needOperators, transportOperator || !_norm.separable,
                           _haveGram ? &_gram : nullptr);
    if (needOperators && _norm.separable && !_haveGram) { _gram = system.matrix({0, 0}); _haveGram = true; }
    std::cout << "tt_slab assemble " << std::chrono::duration<double>(clock::now() - ta).count() << " s (B_f ranks "
              << system.matrix({0, 1}).ranks_string() << (transportOperator ? ", via T" : ", direct") << ")" << std::endl;
    auto rhs = inflowRHS(system, _axes, *_h, _problem, _inflowDataVertices ? _inflowDataVertices.get() : nullptr);
    if (_hasInitial)
    {
      for (size_t d = 0; d < 4; ++d)
        if (_initialLoad.sizes()[d] != rhs(0).sizes()[d])
          throw std::invalid_argument("TensorVlasovSlab: the t = t_n load's test space differs from this slab's (dp changed?)");
      rhs(0) += _initialLoad; DpgBoba::round(rhs(0), _problem.svdTolerance);
    }
    _names = system.names;
    auto ex = explicitSchurOptions(_problem);
    ex.solver = "amen";
    // the (basis, cell) mode split, as --splitX / --splitAxes (default: none, the measured-fastest choice)
    if (_problem.splitX) ex.split[0] = true;
    if (_problem.splitAxes == "auto") for (size_t d = 0; d < 4; ++d) ex.split[d] = _axes[d].vertices.size() > 2;
    else if (_problem.splitAxes.size() == 4) for (size_t d = 0; d < 4; ++d) ex.split[d] = _problem.splitAxes[d] == '1';
    ex.computeErrorRepresentation = false;
    if (_amenTolerance > 0) ex.amen.tolerance = _amenTolerance;
    if (_roundingTolerance > 0) { ex.tolerance = _roundingTolerance; ex.amen.roundingTolerance = _roundingTolerance; }
    ex.iterate = &_iterate;
    ex.energy = &_energy;
    ex.sCache = _sCache;
    ex.previousChange = _lastChange;   // S~ reuse (CAMELLIA_EXPLICIT_S_REUSE_TOL): how far f, and so the fields, moved
    // ... and how far the sampled fields moved since the cached f pairs were built (also across slabs)
    if (_sCache && _sCache->fieldE.rows() == _E.rows() && _sCache->fieldE.cols() == _E.cols() && _sCache->fieldB.rows() == _B.rows()
        && _sCache->fieldB.cols() == _B.cols() && _sCache->fieldE.norm() > 0 && _sCache->fieldB.norm() > 0)
      ex.fieldChange = std::max((_E - _sCache->fieldE).norm() / _sCache->fieldE.norm(), (_B - _sCache->fieldB).norm() / _sCache->fieldB.norm());
    if (_noReuse) { ex.previousChange = -1; ex.fieldChange = -1; _noReuse = false; }
    // the staged stopping test (e_s <= theta eta) makes the energy report cheap: its CG stops once the bounds decide,
    // instead of running to convergence (25 s per substep at p = 2 on the production mesh); default theta = 0.2 unless
    // --explicitSchurTheta is set; PLANAR_MITL_TT_THETA=<value> overrides (0: off).  Up to two passes if e_s > theta eta.
    if (const char *thetaEnv = std::getenv("PLANAR_MITL_TT_THETA")) ex.theta = std::atof(thetaEnv);
    else if (ex.theta <= 0) ex.theta = 0.2;
    if (ex.theta > 0 && ex.refinements <= 0) ex.refinements = 2;
    if (_maxPasses >= 0) ex.refinements = _maxPasses;
    _solutionBefore = _solution; _iterateBefore = _iterate; _solvedBefore = _solved;
    if (_retry)
    {
      ex.amen.siteCG = false;
      ex.sTolerance = std::min(ex.sTolerance, 1e-5);
      ex.refinements = 0;
      ex.iterate = nullptr;
      ex.previousChange = -1; ex.fieldChange = -1;   // never reuse S~ on a retry
      _iterate = BlockVector();
      std::cout << "tt_slab: retry with GMRES site solves, S tolerance " << ex.sTolerance << ", no passes, cold start" << std::endl;
      _retry = false;
    }
    const char *sc = std::getenv("CAMELLIA_SCORE_COARSE");
    if (sc || _scoreCoarse)
    {
      CoarseScore::SlabDump coarse;
      CoarseScore::Flow scoreFlow{_problem.qOverM, _problem.Ex, _problem.By, _problem.c, _h.get()};
      const std::string path = sc ? std::string(sc) + "/slab" + std::to_string(_slabOrdinal) + ".bin" : std::string("(in memory)");
      if (_scoreCoarse) coarse = *_scoreCoarse;
      if (_scoreCoarse || (_slabOrdinal >= 0 && CoarseScore::read(path, coarse)))
      {
        CoarseScore::prolongate(coarse, _axes, _problem.p, _problem.dp, _problem.quadratureDegree, system.names, system.sizes,
                                system.layouts, ex.scoreY, ex.scoreMask, _h.get(), &scoreFlow);
        // CAMELLIA_SCORE_FSHARE=1: also J*(f) for every candidate and the coarse solution -- J minimized over all traces at
        // fixed f (masked PCG); the f part of a candidate's gain is J*(f_coarse) - J*(f_candidate)
        const bool fShare = std::getenv("CAMELLIA_SCORE_FSHARE") && !_scoreExtra.empty();
        auto traceMask = [&](const std::vector<Eigen::VectorXd> &y) {
          std::vector<Eigen::VectorXd> m(y.size());
          for (size_t a = 0; a < y.size(); ++a) m[a] = Eigen::VectorXd::Constant(y[a].size(), a == 0 ? 0.0 : 1.0);
          return m;
        };
        if (fShare) { ExplicitSchurOptions::ScoreCandidate c; c.label = "f*:coarse"; c.y = ex.scoreY; c.mask = traceMask(c.y); ex.scoreExtra.push_back(c); }
        for (const auto &extra : _scoreExtra)
        {
          ExplicitSchurOptions::ScoreCandidate cand; cand.label = extra.first;
          CoarseScore::prolongate(extra.second, _axes, _problem.p, _problem.dp, _problem.quadratureDegree, system.names, system.sizes,
                                  system.layouts, cand.y, cand.mask, _h.get(), &scoreFlow);
          ex.scoreExtra.push_back(cand);
          if (fShare) { ExplicitSchurOptions::ScoreCandidate f = cand; f.label = "f*:" + extra.first; f.mask = traceMask(f.y); ex.scoreExtra.push_back(f); }
        }
      }
      else std::cout << "tt_slab score: no coarse solution at " << path << std::endl;
    }
    if (_scoreOnlyNext) { ex.scoreOnly = true; _scoreOnlyNext = false; }
    // scale check (12-04 audit, section 2): m_K = max over the slab's (x, t) points of sum_d beta_d^2 / s_d^2 per velocity
    // cell, beta = (v_x, 1, a_ux, a_uz), a_ux = q/m (E - v_z B), a_uz = q/m v_x B, s = (v_x,max (inherited), 1, A_x, A_z).
    // The paper's results assume s_d >= |beta_d|, i.e. m_K <= 4.
    {
      Eigen::MatrixXd vmax2; vxMaxSquaredTerms(_axes, _problem.c, &vmax2, &_norm);
      const double Emax = _E.cwiseAbs().maxCoeff(), Bmax = _B.cwiseAbs().maxCoeff(), qm = std::abs(_problem.qOverM);
      const auto bounds = _problem.accelerationBoundValues();
      const auto &vx = _axes[2].vertices, &vz = _axes[3].vertices;
      std::vector<double> mK;
      for (size_t i = 0; i + 1 < vx.size(); ++i)
        for (size_t j = 0; j + 1 < vz.size(); ++j)
        {
          const double uxMax = std::max(std::abs(vx[i]), std::abs(vx[i + 1])), uzMax = std::max(std::abs(vz[j]), std::abs(vz[j + 1]));
          const double uxMin = (vx[i] <= 0 && vx[i + 1] >= 0) ? 0.0 : std::min(std::abs(vx[i]), std::abs(vx[i + 1]));
          const double uzMin = (vz[j] <= 0 && vz[j + 1] >= 0) ? 0.0 : std::min(std::abs(vz[j]), std::abs(vz[j + 1]));
          const double vxM = uxMax * PlanarMITL::inverseGamma(uxMax, uzMin, _problem.c), vzM = uzMax * PlanarMITL::inverseGamma(uxMin, uzMax, _problem.c);
          // max over points of (|E| + v_z |B|) and v_x |B|: bounded by the slab maxima (E and B maxima need not coincide)
          double mx = 0;
          for (Eigen::Index a = 0; a < _E.rows(); ++a)
            for (Eigen::Index b = 0; b < _E.cols(); ++b)
            {
              const double ax = qm * (std::abs(_E(a, b)) + vzM * std::abs(_B(a, b))), az = qm * vxM * std::abs(_B(a, b));
              mx = std::max(mx, vxM * vxM / std::max(1e-300, vmax2(Eigen::Index(i), Eigen::Index(j))) + 1.0
                                  + std::pow(ax / bounds[0], 2) + std::pow(az / bounds[1], 2));
            }
          mK.push_back(mx);
        }
      std::vector<double> sorted = mK; std::sort(sorted.begin(), sorted.end());
      const double over = double(std::count_if(mK.begin(), mK.end(), [](double v) { return v > 4.0; })) / double(mK.size());
      std::cout << "explicit_S scale check: m_K = max sum beta_d^2/s_d^2 per velocity cell: max " << sorted.back() << " median "
                << sorted[sorted.size() / 2] << ", " << 100.0 * over << "% of velocity cells above 4 (|E| <= " << Emax << ", |B| <= " << Bmax
                << ", acceleration bounds " << bounds[0] << "," << bounds[1] << ")" << std::endl;
    }
    // CAMELLIA_PRECOND_STUDY_AT="slab:solve" (1-based solve count within the slab): preconditioner diagnostics, then exit
    ++_solveCount;
    if (const char *ps = std::getenv("CAMELLIA_PRECOND_STUDY_AT"))
    {
      int s = -1, k = -1; std::sscanf(ps, "%d:%d", &s, &k);
      if (s == _slabOrdinal && k == _solveCount) ex.precondStudy = true;
    }
    // CAMELLIA_INFLOW_OSC=1: report the inflow data oscillation in the energy norm (exact-data load minus this load)
    if (std::getenv("CAMELLIA_INFLOW_OSC") && _problem.inflowTraceProjection)
    {
      auto exactProblem = _problem; exactProblem.inflowTraceProjection = false;
      auto rhsExact = inflowRHS(system, _axes, *_h, exactProblem);
      auto inflowOnly = inflowRHS(system, _axes, *_h, _problem, _inflowDataVertices ? _inflowDataVertices.get() : nullptr);
      TTVector dl = rhsExact(0); dl -= inflowOnly(0); DpgBoba::round(dl, 1e-13);
      ex.oscLoad = std::make_shared<TTVector>(dl);
    }
    const double assembly = std::chrono::duration<double>(clock::now() - t0).count();
    auto solution = solveExplicitSchur(system, rhs, _axes, *_h, _problem.qOverM, _problem.Ex, _problem.By, ex, _norm);
    const double total = std::chrono::duration<double>(clock::now() - t0).count();
    // relative change in f, in L2 (field mass on each axis)
    std::array<Mat, 4> M;
    for (size_t d = 0; d < 4; ++d) M[d] = _axes[d].field.transpose() * _axes[d].weights.asDiagonal() * _axes[d].field;
    const TTVector &f = solution(1);
    const double ff = SlabDetail::weightedInner(f, f, M);
    double change = 1.0;
    if (_solved)
    {
      const double gg = SlabDetail::weightedInner(_solution(1), _solution(1), M), fg = SlabDetail::weightedInner(f, _solution(1), M);
      change = std::sqrt(std::max(0.0, ff - 2 * fg + gg) / ff);
    }
    _solution = solution; _solved = true; _lastChange = change;
    _layouts = system.layouts;
    if (const char *sd = std::getenv("CAMELLIA_SCORE_DUMP"))
      CoarseScore::write(std::string(sd) + "/slab" + std::to_string(_slabOrdinal) + ".bin", scoreDump());
    _reusedS = _sCache && _sCache->fBuild > 0;
    if (_sCache && _sCache->fBuild == 0) { _sCache->fieldE = _E; _sCache->fieldB = _B; }   // the fields the f pairs were built with
    std::cout << "tt_slab solve: fields rank " << _fieldRanks[0] << "," << _fieldRanks[1] << " inflow n " << _inflowDensity
              << " initial " << (_hasInitial ? "trace" : "zero") << " amen_tol " << ex.amen.tolerance << " rounding " << ex.tolerance
              << " |f| " << std::sqrt(ff) << " rel_change " << change
              << " assembly " << assembly << " s total " << total << " s" << std::endl;
    return change;
  }

  bool solved() const { return _solved; }
  /// the last solve's energy brackets: eta (DPG estimate) and e_s (solver error), J0 = J(0)
  const ExplicitSchurOptions::EnergyResult &energy() const { return _energy; }
  /// eta / sqrt(J(0)): the relative DPG residual of the last solve (an estimate of the relative discretization error)
  double relativeEta() const { return _energy.J0 > 0 && _energy.eta >= 0 ? _energy.eta / std::sqrt(_energy.J0) : -1; }
  const BlockVector &solution() const { return _solution; }
  const TTVector &f() const { return _solution(1); }
  /// the flux_t trace block (its t mode: interior faces, then the final face t = T)
  const TTVector &finalTrace() const { return _solution(block("flux_t")); }
  size_t finalFace() const { return size_t(_axes[1].faces.cols()) - 1; }

  /// moments at the points (x(i), t(i)): density int f du, and int w_x f du, int w_z f du with w = u / gamma
  /// (relativistic) or w = u
  struct Moments { Eigen::VectorXd density, x, z; };
  Moments moments(const Eigen::VectorXd &x, const Eigen::VectorXd &t, bool relativistic) const
  {
    if (!_solved) throw std::logic_error("TensorVlasovSlab::moments before solve");
    const auto &ux = _axes[2], &uz = _axes[3];
    // velocity weights as sums of separable terms (u_x factor, u_z factor) at the velocity quadrature points
    using Terms = std::vector<std::pair<Eigen::VectorXd, Eigen::VectorXd>>;
    const Eigen::VectorXd onesX = Eigen::VectorXd::Ones(ux.points.size()), onesZ = Eigen::VectorXd::Ones(uz.points.size());
    Terms density{{onesX, onesZ}}, wx, wz;
    if (relativistic)
      for (Eigen::Index k = 0; k < _h->left.cols(); ++k)
      {
        wx.push_back({ux.points.cwiseProduct(_h->left.col(k)), _h->right.col(k)});
        wz.push_back({_h->left.col(k), uz.points.cwiseProduct(_h->right.col(k))});
      }
    else { wx.push_back({ux.points, onesZ}); wz.push_back({onesX, uz.points}); }
    const TTVector &fv = f();
    const Mat X = SlabDetail::coreMatrix(fv, 0);                       // (nx) x r1
    const Mat Tc = SlabDetail::coreMatrix(fv, 1), Uc = SlabDetail::coreMatrix(fv, 2), Zc = SlabDetail::coreMatrix(fv, 3);
    const size_t r1 = fv.cores[1].sizes(0), nt = fv.cores[1].sizes(1), r2 = fv.cores[1].sizes(2);
    const size_t nu = fv.cores[2].sizes(1), r3 = fv.cores[2].sizes(2), nz = fv.cores[3].sizes(1);
    const Mat Px = _axes[0].fieldValuesAt(x), Pt = _axes[1].fieldValuesAt(t);
    const Mat PX = Px * X;                                              // points x r1
    auto evaluate = [&](const Terms &terms) {
      Eigen::VectorXd v2 = Eigen::VectorXd::Zero(Eigen::Index(r2));
      for (const auto &term : terms)
      {
        const Eigen::VectorXd gx = ux.field.transpose() * ux.weights.cwiseProduct(term.first);
        const Eigen::VectorXd gz = uz.field.transpose() * uz.weights.cwiseProduct(term.second);
        Eigen::VectorXd v3 = Eigen::VectorXd::Zero(Eigen::Index(r3));   // sum_j Z(:, j, 0) gz(j)
        for (size_t j = 0; j < nz; ++j) v3 += Zc.middleRows(Eigen::Index(j * r3), Eigen::Index(r3)) * gz(Eigen::Index(j));
        for (size_t i = 0; i < nu; ++i) v2 += gx(Eigen::Index(i)) * (Uc.middleRows(Eigen::Index(i * r2), Eigen::Index(r2)) * v3);
      }
      Mat Y = Mat::Zero(Eigen::Index(nt), Eigen::Index(r1));                       // Y(j, a) = sum_b T(a, j, b) v2(b)
      const Eigen::VectorXd tv = Tc * v2;                                // (r1 * nt)
      for (size_t j = 0; j < nt; ++j) Y.row(Eigen::Index(j)) = tv.segment(Eigen::Index(j * r1), Eigen::Index(r1)).transpose();
      return Eigen::VectorXd((PX.array() * (Pt * Y).array()).rowwise().sum());
    };
    return {evaluate(density), evaluate(wx), evaluate(wz)};
  }

private:
  size_t block(const std::string &name) const
  {
    for (size_t b = 0; b < _names.size(); ++b) if (_names[b] == name) return b;
    throw std::logic_error("TensorVlasovSlab: no block " + name);
  }
  PlanarMITL::ComparisonProblem _problem;
  std::vector<Axis> _axes;
  std::unique_ptr<LorentzFactors> _h;
  TestNormWeight _norm;
  FieldProfile _fields;
  std::array<int, 2> _fieldRanks{0, 0};
  double _inflowDensity = 0;
  TTVector _initialLoad; bool _hasInitial = false;
  BlockVector _iterate, _solution; bool _solved = false;
  ExplicitSchurOptions::EnergyResult _energy;
  int _maxPasses = -1; bool _retry = false;
  BlockVector _solutionBefore, _iterateBefore; bool _solvedBefore = false;
  std::shared_ptr<ExplicitSchurOptions::SCache> _sCache = std::make_shared<ExplicitSchurOptions::SCache>();
  double _lastChange = -1;   // the last solve's fixed-point change of f (-1: none yet in this slab)
  Mat _E, _B;                // the sampled fields of the current substep
  bool _reusedS = false, _noReuse = false;
  TTMatrix _gram;            // the test Gram block (field-independent), from this slab's first solve
  bool _haveGram = false;
  double _amenTolerance = 0, _roundingTolerance = 0;
  std::vector<std::string> _names;
  int _slabOrdinal = -1;
  std::shared_ptr<std::array<std::vector<double>, 2>> _inflowDataVertices;
  std::vector<BlockLayout> _layouts;
  std::shared_ptr<CoarseScore::SlabDump> _scoreCoarse;
  std::vector<std::pair<std::string, CoarseScore::SlabDump>> _scoreExtra;
  bool _scoreOnlyNext = false;
  int _solveCount = 0;   // solves of this slab (CAMELLIA_PRECOND_STUDY_AT)
};
} // namespace PlanarMITLBoba
