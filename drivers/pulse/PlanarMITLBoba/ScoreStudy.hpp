#pragma once
// Validation of the band score on the manufactured problem (audit-addendum-energy-target-2026-11-30, 3.1): the
// comparison problem's exact f (a product of quadratic bubbles, prescribed fields, zero exterior flux) makes the L2
// error of f computable on every mesh.  PLANAR_MITL_SCORE_STUDY=1 with the comparison driver (--comparison, no
// --mitlInflow; p = 2: at p >= 3 the bubble product lies in the field space): solve the coarse mesh, every
// one-direction trial (all cells of x, t, u_x or u_z bisected) and every single-band trial (one cell bisected), each
// scored against the coarse solution (rho in its own norm), then the union mesh (every direction bisected), on which
// the coarse solution and every trial are scored in the union norm; the exact relative L2 error of f for each.
// Prints one STUDY line per trial: label, unknowns, own-norm rho, union-norm rho, L2 error, L2 reduction
// 1 - e^2 / e_coarse^2.
#include "CoarseScore.hpp"
#include "TensorComparison.hpp"

namespace PlanarMITLBoba
{
inline int runScoreStudy(const PlanarMITL::ComparisonProblem &problem)
{
  using Vertices = std::vector<std::vector<double>>;
  struct Result { BlockVector solution; std::vector<std::string> names; std::vector<BlockLayout> layouts; double l2 = 0, unknowns = 0; std::vector<double> scores; };
  // the exact relative L2 error of f (as runTensorComparison)
  auto exactError = [&](const Vertices &v, const BlockVector &solution) {
    std::vector<Axis> samples; boba::Array<host_matrix, 4> evaluation; Sizes ns;
    for (size_t d = 0; d < 4; ++d) { samples.emplace_back(v[d], problem.p, problem.dp, problem.sampleDegree); evaluation[d] = hostMatrix(samples[d].field); ns[d] = samples[d].points.size(); }
    auto sampled = boba::make_ttm_from_matrices<4, host_space, double>(evaluation) * solution(1);
    auto full = sampled.decompress(); auto values = full.const_view();
    size_t count = 1; for (size_t d = 0; d < 4; ++d) count *= ns[d];
    double norm2 = 0, error2 = 0;
    for (size_t k = 0; k < count; ++k)
    {
      size_t o = k; double w = 1, exact = 1;
      for (size_t d = 0; d < 4; ++d) { const size_t i = o % ns[d]; o /= ns[d]; w *= samples[d].weights(i); exact *= problem.bubble(samples[d].points(i), v[d].front(), v[d].back()); }
      norm2 += w * exact * exact; error2 += w * (values(k) - exact) * (values(k) - exact);
    }
    return std::sqrt(error2 / norm2);
  };
  const Vertices *weightBase = nullptr;   // set to the coarse mesh below
  // one solve on vertices v; optional coarse dump to score against and further candidates for the union norm
  auto solveOn = [&](const Vertices &v, const CoarseScore::SlabDump *coarse, const std::vector<std::pair<std::string, CoarseScore::SlabDump>> &extra) {
    std::vector<Axis> axes;
    for (const auto &mesh : v) axes.emplace_back(mesh, problem.p, problem.dp, problem.quadratureDegree);
    LorentzFactors h(axes[2], axes[3], problem.c, problem.coefficientTolerance);
    TestNormWeight norm;
    norm.alpha = problem.alpha; norm.meshScale = problem.alphaMeshScale; norm.transportScale = problem.alphaTransportScale;
    norm.c = problem.c; norm.accelerationBounds = problem.accelerationBoundValues(); norm.separable = problem.separableTestNorm; norm.outflowTheta = problem.outflowTestNormTheta;
    // CAMELLIA_WEIGHT_BASE=coarse: alpha_K inherited from the coarse mesh's cells on every mesh of the study
    if (const char *wb = std::getenv("CAMELLIA_WEIGHT_BASE"); wb && std::string(wb) == "coarse" && weightBase)
      for (size_t d = 0; d < 4; ++d) norm.weightBase[d] = (*weightBase)[d];
    auto system = assemble(axes, h, problem.qOverM, problem.Ex, problem.By, norm, problem.svdTolerance, OutflowFaces{problem.freeOutflowX, problem.freeOutflowX});
    auto rhs = comparisonRHS(system, axes, h, problem);
    ExplicitSchurOptions ex = explicitSchurOptions(problem);
    ex.scoreResults = std::make_shared<std::vector<double>>();
    CoarseScore::Flow flow{problem.qOverM, problem.Ex, problem.By, problem.c, &h};
    if (coarse)
    {
      CoarseScore::prolongate(*coarse, axes, problem.p, problem.dp, problem.quadratureDegree, system.names, system.sizes, system.layouts,
                              ex.scoreY, ex.scoreMask, &h, &flow);
      if (!extra.empty())
      {
        ExplicitSchurOptions::ScoreCandidate cStar; cStar.label = "f*:coarse"; cStar.y = ex.scoreY;
        cStar.mask.assign(cStar.y.size(), Eigen::VectorXd());
        for (size_t a = 1; a < cStar.y.size(); ++a) cStar.mask[a] = Eigen::VectorXd::Ones(cStar.y[a].size());
        cStar.mask[0] = Eigen::VectorXd::Zero(cStar.y[0].size());
        ex.scoreExtra.push_back(cStar);
      }
      for (const auto &e : extra)
      {
        ExplicitSchurOptions::ScoreCandidate cand; cand.label = e.first;
        CoarseScore::prolongate(e.second, axes, problem.p, problem.dp, problem.quadratureDegree, system.names, system.sizes, system.layouts,
                                cand.y, cand.mask, &h, &flow);
        ex.scoreExtra.push_back(cand);
        // the f / trace split (audit addendum 3.4): J*(f) = J minimized over all traces with f fixed (masked PCG); the f
        // part of a trial's gain is J*(f_coarse) - J*(f_trial), the rest is the traces'
        ExplicitSchurOptions::ScoreCandidate fStar = cand;
        fStar.label = "f*:" + e.first;
        fStar.mask.assign(cand.y.size(), Eigen::VectorXd());
        for (size_t a = 1; a < cand.y.size(); ++a) fStar.mask[a] = Eigen::VectorXd::Ones(cand.y[a].size());
        fStar.mask[0] = Eigen::VectorXd::Zero(cand.y[0].size());
        ex.scoreExtra.push_back(fStar);
      }
    }
    Result r;
    r.solution = solveExplicitSchur(system, rhs, axes, h, problem.qOverM, problem.Ex, problem.By, ex, norm);
    r.names = system.names; r.layouts = system.layouts; r.scores = *ex.scoreResults;
    for (size_t b = 1; b < system.sizes.size(); ++b) { double n = 1; for (size_t d = 0; d < 4; ++d) n *= double(system.sizes[b][d]); r.unknowns += n; }
    r.l2 = exactError(v, r.solution);
    return r;
  };
  auto bisectAll = [](const std::vector<double> &a) { std::vector<double> r; for (size_t i = 0; i + 1 < a.size(); ++i) { r.push_back(a[i]); r.push_back(0.5 * (a[i] + a[i + 1])); } r.push_back(a.back()); return r; };
  const Vertices base = problem.vertices();
  weightBase = &base;
  const char *dn[4] = {"x", "t", "u_x", "u_z"};
  const Result coarse = solveOn(base, nullptr, {});
  const auto coarseDump = CoarseScore::dumpOf(base, coarse.names, coarse.layouts, coarse.solution);
  std::cout << "STUDY coarse unknowns " << coarse.unknowns << " l2 " << coarse.l2 << std::endl;
  std::vector<std::pair<std::string, CoarseScore::SlabDump>> trials;
  struct Row { std::string label; double unknowns, ownRho, l2; };
  std::vector<Row> rows;
  auto trial = [&](const std::string &label, const Vertices &v) {
    const Result r = solveOn(v, &coarseDump, {});
    rows.push_back({label, r.unknowns, r.scores.size() >= 2 ? 1.0 - r.scores[1] / r.scores[0] : std::nan(""), r.l2});
    trials.push_back({label, CoarseScore::dumpOf(v, r.names, r.layouts, r.solution)});
  };
  for (size_t d = 0; d < 4; ++d) { Vertices v = base; v[d] = bisectAll(base[d]); trial(dn[d], v); }
  if (!std::getenv("PLANAR_MITL_SCORE_STUDY_NO_BANDS"))
    for (size_t d = 0; d < 4; ++d)
      for (size_t i = 0; i + 1 < base[d].size(); ++i)
      {
        if (base[d].size() == 2 || d == 1) continue;   // one cell: the band is the whole direction; t bands: the solver needs a uniform t mesh
        Vertices v = base; v[d].insert(v[d].begin() + long(i) + 1, 0.5 * (base[d][i] + base[d][i + 1]));
        trial(std::string("band ") + dn[d] + ":" + std::to_string(i), v);
      }
  Vertices u = base; for (auto &a : u) a = bisectAll(a);
  const Result uni = solveOn(u, &coarseDump, trials);
  const double JPc = uni.scores.size() >= 2 ? uni.scores[0] : std::nan("");
  const double e2c = coarse.l2 * coarse.l2;
  std::cout << "STUDY union unknowns " << uni.unknowns << " l2 " << uni.l2 << " rho " << 1.0 - uni.scores[1] / JPc
            << " l2red " << 1.0 - uni.l2 * uni.l2 / e2c << std::endl;
  for (size_t k = 0; k < rows.size(); ++k)
  {
    auto J = [&](size_t i) { return i < uni.scores.size() ? uni.scores[i] : std::nan(""); };
    // scores: [JPc, JU, J*(f_c), then per trial: J(trial), J*(f_trial)]
    const double Jt = J(3 + 2 * k), Jft = J(4 + 2 * k), Jfc = J(2);
    const double uRho = 1.0 - Jt / JPc, drop = JPc - Jt, fDrop = Jfc - Jft;
    std::cout << "STUDY " << rows[k].label << " unknowns " << rows[k].unknowns << " own_rho " << rows[k].ownRho << " union_rho " << uRho
              << " f_share " << fDrop / drop << " (J*(f) drop " << fDrop / JPc << ")"
              << " l2 " << rows[k].l2 << " l2red " << 1.0 - rows[k].l2 * rows[k].l2 / e2c << std::endl;
  }
  return 0;
}
} // namespace PlanarMITLBoba
