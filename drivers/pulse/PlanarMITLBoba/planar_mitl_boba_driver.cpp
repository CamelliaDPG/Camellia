#include "Camellia.h"
#include "TensorProductAssembly.hpp"
#include "TensorComparison.hpp"
#include "ScoreStudy.hpp"
namespace PlanarMITLBoba { int runScoreStudyEntry(const PlanarMITL::ComparisonProblem &p) { return runScoreStudy(p); } }
#include "TensorVlasovSlab.hpp"
#include <iomanip>

using namespace PlanarMITLBoba;

namespace
{
std::array<size_t, 4> multiindex(size_t ordinal, const Sizes &sizes)
{
  std::array<size_t, 4> result;
  for (size_t d = 0; d < 4; ++d)
  {
    result[d] = ordinal % sizes[d];
    ordinal /= sizes[d];
  }
  return result;
}

size_t product(const Sizes &sizes)
{
  size_t count = 1;
  for (size_t d = 0; d < 4; ++d) { count *= sizes[d]; }
  return count;
}

Eigen::VectorXd denseVector(const BlockVector &vector)
{
  size_t n = 0;
  for (size_t b = 0; b < vector.block_size; ++b) { n += product(vector(b).sizes()); }
  Eigen::VectorXd result(n);
  size_t offset = 0;
  for (size_t b = 0; b < vector.block_size; ++b)
  {
    auto tensor = vector(b).decompress();
    auto values = tensor.const_view();
    const size_t count = product(vector(b).sizes());
    for (size_t i = 0; i < count; ++i) { result(offset + i) = values(i); }
    offset += count;
  }
  return result;
}

/// Independent full quadrature evaluation using Camellia bases, without Lorentz SVD.
Eigen::MatrixXd validate(const System &system, const std::vector<Axis> &axes,
                         double c, double qOverM, double Ex, double By, double alpha,
                         double tolerance, int denseLimit)
{
  size_t total = 0;
  for (const auto &size : system.sizes) { total += product(size); }
  Sizes quadratureSizes;
  for (size_t d = 0; d < 4; ++d) { quadratureSizes[d] = axes[d].points.size(); }
  const size_t nq = product(quadratureSizes), nw = product(system.sizes[0]);
  const size_t nf = product(system.sizes[1]);
  if (total > size_t(denseLimit) || double(nq) * double(nw + nf) > 2e7)
  {
    throw std::invalid_argument("Dense validation size limit exceeded; use a smaller case or --no-validate");
  }
  Eigen::MatrixXd L(nq, nw), W(nq, nw), F(nq, nf);
  for (size_t k = 0; k < nq; ++k)
  {
    const auto q = multiindex(k, quadratureSizes);
    auto beta = PlanarMITL::transport(axes[2].points(q[2]), axes[3].points(q[3]), c, qOverM, Ex, By);
    double weight = 1.0;
    for (size_t d = 0; d < 4; ++d) { weight *= axes[d].weights(q[d]); }
    const double sqrtWeight = std::sqrt(weight);
    for (size_t i = 0; i < nw; ++i)
    {
      const auto index = multiindex(i, system.sizes[0]);
      double value = 1.0, transport = 0.0;
      for (size_t d = 0; d < 4; ++d) { value *= axes[d].test(q[d], index[d]); }
      for (size_t derivative = 0; derivative < 4; ++derivative)
      {
        double term = beta[derivative];
        for (size_t d = 0; d < 4; ++d)
        {
          term *= d == derivative ? axes[d].derivative(q[d], index[d]) : axes[d].test(q[d], index[d]);
        }
        transport += term;
      }
      L(k, i) = sqrtWeight * transport;
      W(k, i) = sqrtWeight * value;
    }
    for (size_t i = 0; i < nf; ++i)
    {
      const auto index = multiindex(i, system.sizes[1]);
      double value = sqrtWeight;
      for (size_t d = 0; d < 4; ++d) { value *= axes[d].field(q[d], index[d]); }
      F(k, i) = value;
    }
  }
  auto check = [&](const std::string &name, const Eigen::MatrixXd &actual, const Eigen::MatrixXd &reference) {
    const double error = (actual - reference).norm() / std::max(reference.norm(), 1e-30);
    std::cout << name << "_relative_error=" << error << '\n';
    if (!std::isfinite(error) || error > tolerance)
    {
      throw std::runtime_error(name + " failed independent quadrature comparison");
    }
  };
  check("transport", denseMatrix(system.transport), L);
  const Eigen::MatrixXd gram = L.transpose() * L + alpha * (W.transpose() * W);
  const Eigen::MatrixXd volume = -L.transpose() * F;
  check("gram", denseMatrix(system.matrix({0, 0})), gram);
  check("volume", denseMatrix(system.matrix({0, 1})), volume);
  Eigen::MatrixXd full = Eigen::MatrixXd::Zero(total, total);
  size_t rowOffset = 0;
  for (size_t i = 0; i < system.sizes.size(); ++i)
  {
    size_t colOffset = 0;
    for (size_t j = 0; j < system.sizes.size(); ++j)
    {
      const auto block = denseMatrix(system.matrix({i, j}));
      full.block(rowOffset, colOffset, block.rows(), block.cols()) = block;
      colOffset += block.cols();
    }
    rowOffset += product(system.sizes[i]);
  }
  const double symmetryError = (full - full.transpose()).norm() / full.norm();
  std::cout << "mixed_symmetry_error=" << symmetryError << '\n';
  if (!std::isfinite(symmetryError) || symmetryError > tolerance)
  {
    throw std::runtime_error("Mixed operator lost symmetry");
  }
  // Residual validation uses the uncompressed coefficients, including G's cross terms.
  full.topLeftCorner(nw, nw) = gram;
  full.block(0, nw, nw, nf) = volume;
  full.block(nw, 0, nf, nw) = volume.transpose();
  size_t traceOffset = nw + nf, traceBlock = 2;
  for (size_t normal = 0; normal < 4; ++normal)
  {
    if (axes[normal].faces.cols() == 0) { continue; }
    const size_t nj = product(system.sizes[traceBlock]);
    Eigen::MatrixXd flux(nw, nj);
    for (size_t j = 0; j < nj; ++j)
    {
      const auto column = multiindex(j, system.sizes[traceBlock]);
      for (size_t i = 0; i < nw; ++i)
      {
        const auto row = multiindex(i, system.sizes[0]);
        double value = axes[normal].faces(row[normal], column[normal]);
        for (size_t d = 0; d < 4; ++d)
        {
          if (d == normal) { continue; }
          double integral = 0.0;
          for (Eigen::Index k = 0; k < axes[d].points.size(); ++k)
          {
            integral += axes[d].weights(k) * axes[d].test(k, row[d]) * axes[d].trace(k, column[d]);
          }
          value *= integral;
        }
        flux(i, j) = value;
      }
    }
    check(system.names[traceBlock], denseMatrix(system.matrix({0, traceBlock})), flux);
    if (axes[normal].faces.colwise().sum().norm() > 1e-12)
    {
      throw std::runtime_error("Interior flux orientations do not cancel for constant tests");
    }
    full.block(0, traceOffset, nw, nj) = flux;
    full.block(traceOffset, 0, nj, nw) = flux.transpose();
    traceOffset += nj;
    ++traceBlock;
  }
  return full;
}

int run(int argc, char **argv)
{
  int nx = 1, nt = 1, nux = 1, nuz = 1, p = 1, dp = 1, quadratureDegree = -1, denseLimit = 2000;
  double beta0 = 0.0, betaMax = 0.5, c = 1.0, qOverM = -1.0, Ex = -1.0, By = 0.5;
  double xWidth = 1.0, tWidth = 1.0, alpha = 1.0, coefficientTolerance = 1e-12;
  bool doSolve = false, doValidate = true, graded = false;
  double coreCenter = 0.198801, sigma = 0.0497003;
  double coreWidthFactor = 4.0, coreHalfWidthFactor = 2.0, growthRatio = 8.0;
  DpgBoba::AmenOptions options;
  Teuchos::CommandLineProcessor cmd(false, true);
  cmd.setDocString("Prescribed-field tensorized planar MITL assembly and algebraic AMEn validation.\n"
                  "Uses homogeneous exterior flux and a manufactured discrete RHS, not cathode injection.\n"
                  "Order p matches the reference: field p-1, trace p, test p+dp.\n");
  cmd.setOption("nx", &nx); cmd.setOption("nt", &nt);
  cmd.setOption("nux", &nux); cmd.setOption("nuz", &nuz);
  cmd.setOption("p", &p); cmd.setOption("dp", &dp);
  cmd.setOption("quadratureDegree", &quadratureDegree);
  cmd.setOption("beta0", &beta0); cmd.setOption("betaMax", &betaMax); cmd.setOption("c", &c);
  cmd.setOption("qOverM", &qOverM); cmd.setOption("Ex", &Ex); cmd.setOption("By", &By);
  cmd.setOption("xWidth", &xWidth); cmd.setOption("tWidth", &tWidth);
  cmd.setOption("alpha", &alpha, "Graph norm mass weight; the reference MITL default is 1e6.");
  cmd.setOption("coefficientTolerance", &coefficientTolerance);
  cmd.setOption("svdTolerance", &options.roundingTolerance);
  cmd.setOption("tolerance", &options.tolerance);
  cmd.setOption("maxSweeps", &options.maxSweeps);
  cmd.setOption("kickrank", &options.kickrank); cmd.setOption("maxRank", &options.maxRank);
  cmd.setOption("localSolver", &options.localSolver, "0=COD, 1=QR, 2=LU, 3=Eigen GMRES, 4=matrix-free BoBa GMRES");
  cmd.setOption("localTolerance", &options.localTolerance);
  cmd.setOption("amenStagnation", &options.stagnationReduction, "AMEn with a matrix-free residual: stop when it falls by less than this fraction over two sweeps (0 off; < 0 path default, 0.1 for explicit S)");
  cmd.setOption("maxLocalIterations", &options.maxLocalIterations);
  cmd.setOption("verbose", "quiet", &options.verbose);
  cmd.setOption("solve", "no-solve", &doSolve);
  cmd.setOption("validate", "no-validate", &doValidate);
  cmd.setOption("denseLimit", &denseLimit);
  cmd.setOption("gradedVelocityMesh", "uniformVelocityMesh", &graded);
  cmd.setOption("coreCenter", &coreCenter); cmd.setOption("sigma", &sigma);
  cmd.setOption("velocityCoreWidthFactor", &coreWidthFactor);
  cmd.setOption("velocityCoreHalfWidthFactor", &coreHalfWidthFactor);
  cmd.setOption("velocityGrowthRatio", &growthRatio);
  const auto parsed = cmd.parse(argc, argv);
  if (parsed == Teuchos::CommandLineProcessor::PARSE_HELP_PRINTED) { return 0; }
  if (parsed != Teuchos::CommandLineProcessor::PARSE_SUCCESSFUL) { return 1; }
  if (nx < 1 || nt < 1 || nux < 1 || nuz < 1 || p < 1 || dp < 0 ||
      !(betaMax > 0.0) || !(xWidth > 0.0) || !(tWidth > 0.0) || !(alpha > 0.0) ||
      !(coefficientTolerance > 0.0 && coefficientTolerance < 1.0) ||
      !(options.roundingTolerance > 0.0 && options.roundingTolerance < 1.0) || denseLimit < 1)
  {
    throw std::invalid_argument("Invalid mesh, order, physical parameters, or tolerances");
  }
  const double uMax = PlanarMITL::properVelocityFromBeta(betaMax, c);
  const double uMin = PlanarMITL::properVelocityFromBeta(beta0, c);
  if (!(uMin < uMax)) { throw std::invalid_argument("Expected beta0 < betaMax"); }
  if (quadratureDegree < 0) { quadratureDegree = 2 * (p + dp) + 4; }
  if (quadratureDegree < 2 * (p + dp)) { throw std::invalid_argument("Quadrature underintegrates the test mass"); }
  std::vector<std::vector<double>> vertices = {
    PlanarMITL::uniformVertices(0, xWidth, nx), PlanarMITL::uniformVertices(0, tWidth, nt),
    PlanarMITL::uniformVertices(uMin, uMax - uMin, nux), PlanarMITL::uniformVertices(-uMax, 2 * uMax, nuz)};
  if (graded)
  {
    if (!(sigma > 0.0) || !(coreHalfWidthFactor > 0.0) || !(coreCenter >= uMin && coreCenter <= uMax))
    {
      throw std::invalid_argument("Invalid velocity core parameters");
    }
    vertices[2] = PlanarMITL::gradedVertices(uMin, uMax, coreCenter, coreWidthFactor * sigma, coreHalfWidthFactor * sigma, growthRatio);
    vertices[3] = PlanarMITL::gradedVertices(-uMax, uMax, 0, coreWidthFactor * sigma, coreHalfWidthFactor * sigma, growthRatio);
  }
  std::cout << std::setprecision(12)
            << "Prescribed-field MITL algebraic validation (no Maxwell coupling or emission)\n"
            << "mode_order=x,t,ux,uz beta0=" << beta0 << " betaMax=" << betaMax << " uMin=" << uMin << " uMax=" << uMax
            << " Ex=" << Ex << " By=" << By << " alpha=" << alpha << '\n';
  std::vector<Axis> axes;
  for (const auto &mesh : vertices) { axes.emplace_back(mesh, p, dp, quadratureDegree); }
  LorentzFactors h(axes[2], axes[3], c, coefficientTolerance);
  TestNormWeight norm;
  norm.alpha = alpha;
  auto system = assemble(axes, h, qOverM, Ex, By, norm, options.roundingTolerance);
  for (size_t b = 0; b < system.names.size(); ++b)
  {
    std::cout << "block=" << b << " name=" << system.names[b] << " sizes=" << system.sizes[b]
              << " test_row_ranks=" << system.matrix({0, b}).ranks_string() << '\n';
  }
  // An algebraic fixture with r=0 gives zero trial RHS blocks as in mixed DPG.
  BlockVector shape(system.sizes.size());
  for (size_t b = 0; b < shape.block_size; ++b) { shape(b) = zero_tt_vector<4>(system.sizes[b]); }
  auto exact = DpgBoba::initialGuess(shape, 19);
  exact(0).fill_with_zeros();
  auto rhs = DpgBoba::apply(system.matrix, exact, options.roundingTolerance);
  Eigen::MatrixXd dense;
  Eigen::VectorXd reference;
  if (doValidate)
  {
    dense = validate(system, axes, c, qOverM, Ex, By, alpha,
                     100 * (coefficientTolerance + options.roundingTolerance), denseLimit);
    auto factorization = dense.completeOrthogonalDecomposition();
    reference = factorization.solve(denseVector(rhs));
    const double residual = (dense * reference - denseVector(rhs)).norm() / denseVector(rhs).norm();
    std::cout << "dense_rank=" << factorization.rank() << '/' << dense.rows()
              << " dense_relative_residual=" << residual << '\n';
    if (!std::isfinite(residual) || residual > 1e-9) { throw std::runtime_error("Dense mixed solve failed"); }
  }
  if (doSolve)
  {
    auto solution = DpgBoba::solveAmen(system.matrix, rhs, options);
    const double residual = DpgBoba::reportResidual(system.matrix, rhs, solution,
                                                   std::min(1e-14, options.roundingTolerance * 0.01));
    if (doValidate)
    {
      const auto vector = denseVector(solution);
      const double denseResidual = (dense * vector - denseVector(rhs)).norm() / denseVector(rhs).norm();
      std::cout << "dense_evaluated_amen_residual=" << denseResidual
                << " amen_dense_solution_difference=" << (vector - reference).norm() / reference.norm() << '\n';
      if (!std::isfinite(denseResidual) || denseResidual > options.tolerance)
      {
        throw std::runtime_error("AMEn failed the independently evaluated residual target");
      }
    }
    if (!std::isfinite(residual) || residual > options.tolerance)
    {
      throw std::runtime_error("AMEn did not reach the mixed residual target");
    }
  }
  return 0;
}

/// PLANAR_MITL_SLAB_TEST: the coupled-loop slab interface (TensorVlasovSlab) on the comparison problem's mesh and fields:
/// slab 1 on [0, T] (fields sampled from the analytic profile), a repeat solve (warm start: no change expected), then
/// slab 2 on [T, 2T] from slab 1's final trace.  Reports int f over each slab (compare runTensorComparison's f_integral).
int runSlabTest(int argc, char **argv)
{
  using namespace PlanarMITL;
  ComparisonProblem problem;
  const int parsed = problem.parse(argc, argv, "tensor");
  if (parsed) return parsed == 2 ? 0 : parsed;
  auto vertices = problem.vertices();
  FieldProfile analytic; analytic.variation = problem.fieldVariation;
  analytic.x0 = vertices[0].front(); analytic.x1 = vertices[0].back(); analytic.t0 = vertices[1].front(); analytic.t1 = vertices[1].back();
  auto sampleFields = [&](TensorVlasovSlab &slab, double tShift) {
    const auto &xp = slab.xPoints(), &tp = slab.tPoints();
    Eigen::MatrixXd E(xp.size(), tp.size()), B(xp.size(), tp.size());
    for (Eigen::Index i = 0; i < xp.size(); ++i)
      for (Eigen::Index j = 0; j < tp.size(); ++j)
      {
        const double t = tp(j) - tShift;   // the profile of slab 1, repeated
        E(i, j) = problem.Ex * analytic.eX(xp(i)) * analytic.eT(t);
        B(i, j) = problem.By * analytic.bX(xp(i)) * analytic.bT(t);
      }
    slab.setFields(E, B);
  };
  // int f over the slab = int int n dx dt at the (x, t) quadrature grid
  auto integral = [&](const TensorVlasovSlab &slab) {
    const auto &ax = slab.axes()[0], &at = slab.axes()[1];
    Eigen::VectorXd x(ax.points.size() * at.points.size()), t(x.size()), w(x.size());
    for (Eigen::Index j = 0; j < at.points.size(); ++j)
      for (Eigen::Index i = 0; i < ax.points.size(); ++i)
      {
        const Eigen::Index k = i + ax.points.size() * j;
        x(k) = ax.points(i); t(k) = at.points(j); w(k) = ax.weights(i) * at.weights(j);
      }
    const auto m = slab.moments(x, t, true);
    return std::array<double, 3>{w.dot(m.density), w.dot(m.x), w.dot(m.z)};
  };
  auto report = [&](const std::string &tag, const TensorVlasovSlab &slab, double change) {
    const auto I = integral(slab);
    std::cout << std::setprecision(12) << "slab_test " << tag << " f_integral=" << I[0] << " int_wx_f=" << I[1]
              << " int_wz_f=" << I[2] << " rel_change=" << change << std::endl;
  };
  TensorVlasovSlab first(problem, vertices);
  sampleFields(first, 0.0);
  first.setInflowDensity(problem.inflowDensity);
  report("slab1", first, first.solve());
  report("slab1_repeat", first, first.solve());
  auto next = vertices;
  const double T = vertices[1].back() - vertices[1].front();
  for (auto &t : next[1]) t += T;
  TensorVlasovSlab second(problem, next);
  second.shareSCache(first.sCache());   // as the coupled backend does: the trace-trace blocks of S~ carry over
  sampleFields(second, T);
  second.setInflowDensity(problem.inflowDensity);
  second.setInitialTrace(first);
  report("slab2", second, second.solve());
  return 0;
}

/// PLANAR_MITL_SLAB_REPLAY=<dir>: solve one coupled-loop slab standalone from a backend dump (PLANAR_MITL_TT_DUMP):
/// the command line gives the TT settings (as --ttVlasovArgs, plus --comparison --mitlInflow --separableTestNorm);
/// c, q/m and the inflow shape come from the dump.  PLANAR_MITL_REPLAY_COLD=1: no warm start;
/// PLANAR_MITL_REPLAY_AMEN_TOL=<tol>: the AMEn (and rounding x0.1) tolerance of the solve.
int runSlabReplay(int argc, char **argv)
{
  using namespace PlanarMITL;
  const std::string dir = std::getenv("PLANAR_MITL_SLAB_REPLAY");
  ComparisonProblem problem;
  const int parsed = problem.parse(argc, argv, "tensor");
  if (parsed) return parsed == 2 ? 0 : parsed;
  double dumpAmenTol = 0, dumpRoundTol = 0;
  std::vector<std::array<size_t, 3>> dumpSketch;   // (block a, block b, sketch size) of the S~ cache at the dump
  {
    std::ifstream meta(dir + "/meta.txt"); std::string key;
    while (meta >> key)
    {
      if (key == "ttArgs") { std::string rest; std::getline(meta, rest); continue; }
      if (key == "sketch") { std::array<size_t, 3> e{}; meta >> e[0] >> e[1] >> e[2]; dumpSketch.push_back(e); continue; }
      double v; meta >> v;
      if (key == "c") problem.c = v; else if (key == "qOverM") problem.qOverM = v;
      else if (key == "inflowU0") problem.inflowU0 = v; else if (key == "inflowSigma") problem.inflowSigma = v;
      else if (key == "amenTol") dumpAmenTol = v; else if (key == "roundTol") dumpRoundTol = v;
    }
  }
  std::ifstream in(dir + "/slab.bin", std::ios::binary);
  if (!in) throw std::runtime_error("replay: cannot read " + dir + "/slab.bin");
  std::vector<std::vector<double>> vertices(4);
  for (auto &v : vertices) { const Eigen::MatrixXd m = SlabDetail::readMatrix(in); v.assign(m.data(), m.data() + m.size()); }
  const Eigen::MatrixXd E = SlabDetail::readMatrix(in), B = SlabDetail::readMatrix(in);
  double n = 0; in.read(reinterpret_cast<char *>(&n), sizeof(n));
  std::int64_t hasInitial = 0; in.read(reinterpret_cast<char *>(&hasInitial), sizeof(hasInitial));
  TTVector load; if (hasInitial) load = SlabDetail::readTT(in);
  std::int64_t blocks = 0; in.read(reinterpret_cast<char *>(&blocks), sizeof(blocks));
  BlockVector iterate(static_cast<size_t>(blocks)); for (std::int64_t b = 0; b < blocks; ++b) iterate(size_t(b)) = SlabDetail::readTT(in);
  if (std::getenv("PLANAR_MITL_ORDER_RANKS"))
  {
    // dimension-order study: TT ranks of each dumped solution block (the warm-start iterate, i.e. the previous
    // substep's solution) under the 12 distinct orderings of (x, t, u_x, u_z) (a TT and its reverse share ranks)
    const char *dirName[4] = {"x", "t", "ux", "uz"};
    std::array<int, 4> perm{0, 1, 2, 3};
    std::vector<std::array<int, 4>> perms;
    do { const std::array<int, 4> rev{perm[3], perm[2], perm[1], perm[0]}; if (perm < rev) perms.push_back(perm); }
    while (std::next_permutation(perm.begin(), perm.end()));
    for (std::int64_t b = 0; b < blocks; ++b)
    {
      const TTVector &v = iterate(size_t(b));
      auto full = v.decompress(); auto src = full.const_view();
      std::array<size_t, 4> n; for (size_t d = 0; d < 4; ++d) n[d] = v.sizes(d);
      std::cout << "order_ranks block " << b << " sizes " << n[0] << "x" << n[1] << "x" << n[2] << "x" << n[3]
                << " stored ranks " << v.ranks_string() << std::endl;
      for (const auto &pm : perms)
      {
        Sizes m; for (size_t k = 0; k < 4; ++k) m[k] = n[size_t(pm[k])];
        host_tensor<4> t(m); auto dst = t.view();
        std::array<size_t, 4> i{};
        for (i[3] = 0; i[3] < n[3]; ++i[3]) for (i[2] = 0; i[2] < n[2]; ++i[2]) for (i[1] = 0; i[1] < n[1]; ++i[1]) for (i[0] = 0; i[0] < n[0]; ++i[0])
          dst({i[size_t(pm[0])], i[size_t(pm[1])], i[size_t(pm[2])], i[size_t(pm[3])]}) = src({i[0], i[1], i[2], i[3]});
        std::cout << "order_ranks block " << b << " order (" << dirName[pm[0]] << "," << dirName[pm[1]] << "," << dirName[pm[2]] << "," << dirName[pm[3]] << ")";
        for (double tol : {1e-3, 1e-4, 1e-6})
        {
          TTVector r(m); r.svd_tolerance_relative = tol; r.svd_tolerance_absolute = 0.0; r.compress(t);
          std::cout << "  " << tol << ": " << r.ranks_string();
        }
        std::cout << std::endl;
      }
    }
    return 0;
  }
  std::cout << "replay: " << vertices[0].size() - 1 << " x " << vertices[1].size() - 1 << " x " << vertices[2].size() - 1 << " x "
            << vertices[3].size() - 1 << " cells, t in [" << vertices[1].front() << ", " << vertices[1].back() << "], |E| max "
            << E.cwiseAbs().maxCoeff() << ", |B| max " << B.cwiseAbs().maxCoeff() << ", n " << n << ", initial load "
            << (hasInitial ? "yes" : "no") << ", iterate blocks " << blocks << std::endl;
  TensorVlasovSlab slab(problem, vertices);
  slab.setFields(E, B);
  std::cout << "replay: field ranks " << slab.fieldRanks()[0] << "," << slab.fieldRanks()[1] << std::endl;
  slab.setInflowDensity(n);
  if (hasInitial)
  {
    const auto &ax = slab.axes();
    bool same = true; for (size_t d = 0; d < 4; ++d) same = same && Eigen::Index(load.sizes()[d]) == ax[d].test.cols();
    if (same) slab.setInitialLoad(load);
    else
    {
      // the load is a test-space vector of the dump's dp: recover the t = t_n trace (each factor of the load map has full
      // column rank) with that dp's 1D factors, then rebuild the load in this run's test space (setInitialTrace)
      int dumpDp = -1;
      {
        std::ifstream meta(dir + "/meta.txt"); std::string line;
        while (std::getline(meta, line))
        {
          const auto at = line.find("--dp=");
          if (line.rfind("ttArgs", 0) == 0 && at != std::string::npos) dumpDp = std::atoi(line.c_str() + at + 5);
        }
      }
      if (dumpDp < 0) throw std::runtime_error("replay: load size differs and meta.txt has no --dp");
      boba::Array<host_matrix, 4> pinv;
      for (size_t d = 0; d < 4; ++d)
      {
        const Axis old(ax[d].vertices, problem.p, dumpDp, problem.quadratureDegree);
        Eigen::MatrixXd m = d == 1 ? Eigen::MatrixXd(old.lowerEnd) : Eigen::MatrixXd(old.test.transpose() * old.weights.asDiagonal() * old.trace);
        if (m.rows() != Eigen::Index(load.sizes()[d])) throw std::runtime_error("replay: dump dp does not match the load size");
        pinv[d] = hostMatrix(m.completeOrthogonalDecomposition().pseudoInverse());
      }
      TTVector flux = boba::make_ttm_from_matrices<4, host_space, double>(pinv) * load;
      slab.setInitialTrace(flux, 0);
      std::cout << "replay: initial load rebuilt from dp=" << dumpDp << " (trace recovered by per-direction pseudo-inverse)" << std::endl;
    }
  }
  if (blocks > 0 && !std::getenv("PLANAR_MITL_REPLAY_COLD")) slab.setIterate(iterate);
  // the coupled run's tolerances and sketch sizes for this solve (dumps from 11-26 on), unless overridden
  if (dumpAmenTol > 0) slab.setSolveTolerances(dumpAmenTol, dumpRoundTol);
  if (const char *t = std::getenv("PLANAR_MITL_REPLAY_AMEN_TOL")) slab.setSolveTolerances(std::atof(t), 0.1 * std::atof(t));
  if (!std::getenv("PLANAR_MITL_REPLAY_FRESH_SKETCH"))
    for (const auto &e : dumpSketch) slab.sCache()->sketch[{e[0], e[1]}] = e[2];
  std::cout << "replay: AMEn tolerance " << slab.solveTolerances().first << ", rounding " << slab.solveTolerances().second
            << ", sketch sizes from the dump " << dumpSketch.size() << std::endl;
  slab.solve();
  const auto &en = slab.energy();
  std::cout << std::setprecision(6) << "replay result: |r~|/|c~| " << en.residual << " eta_rel " << slab.relativeEta() << " e_s/eta "
            << (en.eta > 0 ? en.es / en.eta : -1.0) << " healthy " << slab.healthy()
            << (en.checkPassed ? " check passed" : en.esLowerBound ? " check FAILED (e_s/eta a lower bound)" : " check not passed") << std::endl;
  return 0;
}
} // namespace

int main(int argc, char **argv)
{
  Teuchos::GlobalMPISession mpi(&argc, &argv, nullptr);
  if (mpi.getNProc() != 1)
  {
    if (mpi.getRank() == 0) { std::cerr << "PlanarMITLBobaDriver currently requires one MPI rank\n"; }
    return 1;
  }
  Kokkos::initialize(argc, argv);
  boba::init();
  int status = 0;
  try { status = std::getenv("PLANAR_MITL_SLAB_REPLAY") ? runSlabReplay(argc, argv) : std::getenv("PLANAR_MITL_SLAB_TEST") ? runSlabTest(argc, argv) : PlanarMITL::comparisonRequested(argc, argv) ? runTensorComparison(argc, argv) : run(argc, argv); }
  catch (const std::exception &error) { std::cerr << "PlanarMITLBobaDriver: " << error.what() << '\n'; status = 1; }
  boba::finalize();
  Camellia::finalize(false);
  return status;
}
