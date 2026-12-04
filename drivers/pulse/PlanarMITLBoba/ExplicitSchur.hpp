#pragma once
// Explicit TT Schur complement for the N5 (direction-separable) test norm, and Chebyshev on the trial space only.
//
// With an exact element inverse (fast diagonalization), S = sum_K B_K^T G_K^{-1} B_K is formed once:
//   1. per element, B_K (test x [field, flux_x, flux_t, flux_ux, flux_uz]) from the same 1D factors as the TT assembly,
//      G_K^{-1} B_K by fast diagonalization, S_K = B_K^T G_K^{-1} B_K;
//   2. per trial block pair (a, b), the element tensor T_ab(c, i, j) with one mode per direction holding
//      (cell, row-local, col-local) -- the four-mode (cell x basis per direction) ordering in which S has low rank --
//      compressed by TT-SVD, and its cores expanded to an assembled four-mode TT matrix (traces: (cell, face slot) ->
//      mesh face; exterior faces dropped, as in the TT system);
//   3. the exact Jacobi diagonal from the S_K; a rank-one Kronecker fit P ~ D^{-1/2} per block; S~ = P S P;
//   4. c = B^T G^{-1} l element-locally; Chebyshev on S~ y = P c (bounds from a short TT Lanczos run), x = P y;
//      eps = G^{-1}(l - B x) element-locally.
// Everything is in the four-mode layout of System (trial blocks: field cell*nbF; flux normal: interior faces; flux
// other directions: cell*nbJ), so the result plugs into the existing residual check and output.
#include <ctime>
#include <chrono>
#include <cstdlib>
#include "SchurChebyshev.hpp"
#include <fstream>
#include <iomanip>
#include <atomic>
#include <map>
#include <memory>
#include <sstream>
#include <random>
#include <mutex>
#include <thread>

namespace PlanarMITLBoba
{
struct ExplicitSchurOptions
{
  double sTolerance = 1e-6;       // TT-SVD / rounding tolerance of the S blocks
  double tolerance = 1e-5;        // iterate rounding tolerance
  double rtol = 0.0;
  int iterations = 400, every = 10;
  int boundsSteps = 20; double boundsTolerance = 1e-2, lminSafety = 0.8;
  bool zipUp = true;
  // lambda_max: "power" (Ifpack2-style deterministic power iteration on S~ = P S P, times boostFactor), "bound"
  // (rigorous element bound, O(n^3) per element), or "lanczos" (the Lanczos Ritz max x 1.05)
  std::string lambdaMaxMode = "fullpower";
  // Defaults (11-13): 10 iterations (Ifpack2's default) from a seeded rank-one start, rounded at 1e-4, boost 1.2.  The
  // Ifpack2 pattern start (1 + index mod 97) is high-rank in TT form (~97), which made 20 iterations at 1e-6 cost
  // ~1000-2000 s at production shape; 10 iterations reach ~0.9 x the converged lambda_max, hence the larger boost.
  int powerIterations = 10; double powerTolerance = 1e-4, powerStop = 1e-3, boostFactor = 1.2;
  std::string powerStart = "random";        // "random" (seeded rank one) or "pattern" (1 + index mod 97)
  int lambdaMinDiagnosticIterations = 0;   // > 0: shifted power iteration on (lambda_max I - S~) for lambda_min
  // solver for S~ y = c~: "chebyshev" (above) or "amen" (block AMEn on the SPD trial-space system, optionally with the
  // (basis, cell) mode split of solveSplitAxes)
  std::string solver = "chebyshev";
  DpgBoba::AmenOptions amen;
  // amen: iterative refinement (defect correction).  After the solve, repeat: r = c~ - S~_exact y by the matrix-free
  // element apply on full vectors, r to TT (relative refineRhsTolerance), solve S~_tt d = r by block AMEn (same
  // compressed S~), y += d, round (relative refineRounding; <= 0: 1e-8 -- the AMEn rounding tolerance
  // or 0.1 x it throws the later corrections away: p = 2 level 0 stalled at 1.3e-4 with 1e-5, reached 5.9e-9 with 1e-9).  Removes the floor
  // set by the compression of S~ without a higher-rank S~: each pass reduces |r| by about max(floor, rhs tolerance).
  int refinements = 0;
  double refineRhsTolerance = 3e-2, refineRounding = 0;
  // staged solve (Sands et al. outer/inner structure, targets from the error representation): theta > 0 stops the
  // refinement passes once the solver error e_s <= theta * eta (upper e_s estimate vs lower eta estimate), solves each
  // correction only to a reduction refineInnerReduction (starting from the truncated residual), and rounds y at the
  // absolute tolerance 0.3 theta eta / sqrt(lambda_max) (its energy-norm effect <= 0.3 theta eta).  theta = 0: fixed
  // number of passes with the tolerances above.  energyLanczosSteps: Lanczos steps for the e_s / eta brackets.
  double theta = 0, refineInnerReduction = 0.1;
  // amen: warm start (in/out).  If set and holding one block per trial variable, its contents (the scaled iterate
  // y~ of S~ y~ = c~ from an earlier solve, e.g. the previous fixed-point substep) start AMEn; on return it holds this
  // solve's y~.
  BlockVector *iterate = nullptr;
  // false: skip eps = G^{-1}(l - B x) (an element loop plus a full-vector TT-SVD); the returned block 0 is then zero
  bool computeErrorRepresentation = true;
  // amen (out): the energy brackets of the returned solution, J = eta^2 + e_s^2 (J0 = J(0)): the DPG estimate eta and
  // the solver error e_s (CG estimate esEst, upper estimate esHi), from the last energy report
  // residual: |r~|/|c~|.  esLowerBound: es is only a lower bound (the check failed, or stopped undecided at its step cap);
  // checkPassed: the solver-error check accepted this iterate (11-28 audit 4.3)
  struct EnergyResult { double J0 = -1, J = -1, eta = -1, es = -1, esHi = -1, residual = -1; bool esLowerBound = false, checkPassed = false; };
  EnergyResult *energy = nullptr;
  // assemble-then-compress build: a cache of the trace-trace blocks of S~ = P S P.  With the separable (graph-oplus)
  // test norm, G^{-1} and the trace blocks of B are field-independent, so S~_ab for two trace blocks (and their
  // scaling) depends only on the mesh, the bases and the norm; only the pairs involving f change with the fields.  The
  // key covers those (axes relative to their first vertex, so time slabs of equal shape share it); on a key mismatch
  // the cache is rebuilt.  PLANAR_MITL_TT_NO_S_CACHE=1: always build every pair.
  // amen correction passes as an outer flexible CG (FCG(1)) on full vectors: each pass's AMEn correction is the
  // preconditioned residual z, the direction is z made S-conjugate to the previous one, the step the exact line search;
  // the operator is the exact matrix-free S~.  With a site shift (AmenOptions::siteShift) the AMEn preconditioner is
  // SPD whatever the compression; plain passes are Richardson with step 1 (~sigma / (lambda_min + sigma) per pass).
  bool outerFCG = false;
  struct SCache
  {
    std::string key;
    std::map<std::pair<size_t, size_t>, TTMatrix> blocks;                                   // dense and tt builds
    std::map<std::pair<size_t, size_t>, std::vector<boba::CoreSliceSparsity<double>>> packed; // tt build, packed S
    // the randomized rounding's sketch size per block pair, as grown by the adaptive sketch; reused as the starting
    // size on later builds (substeps, slabs) so a saturating block is not built at every smaller size again.  Not reset
    // with the key: the needed sketch depends on the ranks, which change slowly.
    std::map<std::pair<size_t, size_t>, size_t> sketch;
    // the last correction-pass solution d (S~ d = r), a warm start for the next correction solve
    // (PLANAR_MITL_TT_CORR_WARM): near the fixed point S~'s compression error, and so d, change little between substeps
    std::shared_ptr<BlockVector> lastCorrection;
    // S~ reuse across substeps (CAMELLIA_EXPLICIT_S_REUSE_TOL, tt build + packed only): the packed f-f and f-trace
    // blocks, the f scaling they were built with, and the f block's (unscaled) Jacobi diagonal at that build.  Only B's
    // f block depends on the fields (separable norm, box-wide acceleration bounds), so these are the only pairs that go
    // stale.  fBuild counts the solves since the f pairs were built (0: built in this solve).
    std::map<std::pair<size_t, size_t>, std::vector<boba::CoreSliceSparsity<double>>> fPacked;
    std::array<Eigen::VectorXd, 4> fScaling;
    Eigen::VectorXd fDiag;
    int fBuild = -1;
    int lastPasses = -1;   // correction passes of the last solve (staged), -1 unknown
    double fChange = 0;    // sum of the fixed-point changes of f over the solves since the f pairs were built
    double fSTolerance = -1;   // the S tolerance the f pairs were built at (a retry builds at a tighter one)
    // the sampled fields (E_x, B_y on the slab's (x, t) quadrature grid, in slab-relative coordinates) at that build;
    // kept by the caller (TensorVlasovSlab), compared with the current fields to give fieldChange below
    Eigen::MatrixXd fieldE, fieldB;
    // D (field-independent) in TT form with its rank-one fit w, cached under the key
    std::shared_ptr<TTVector> dTT; std::array<Eigen::VectorXd, 4> dW;
    // the scaling P of every block from the slab's first solve (the exact Jacobi diagonal moves ~0.3-0.5% between
    // substeps, 11-26 audit); later solves of the slab reuse it and skip the dense element loop (fast rhs)
    std::vector<std::array<Eigen::VectorXd, 4>> pfAll;
    // the exact Jacobi diagonal of every block from the slab's first solve (CAMELLIA_EXPLICIT_S_FULL_PCG: the
    // preconditioner of later solves, whose fast rhs skips the diagonal; only a preconditioner, so it may lag)
    std::vector<Eigen::VectorXd> diagAll;
  };
  // S~ reuse (in): the relative fixed-point change of f in the previous solve of this slab (-1: none, e.g. a slab's
  // first substep or a retry).  The fields of this solve come from that f, so it measures how far the f-block of B moved.
  double previousChange = -1;
  // coarse-to-fine score (CoarseScore.hpp): the prolongated coarse solution (full, unscaled, per trial block) and the
  // 0/1 masks of its new-face dofs (empty: none); after the solve, J of it (new faces minimized) against J of the solution
  std::vector<Eigen::VectorXd> scoreY, scoreMask;
  // further candidates scored on this mesh after the solve (common-norm score on a union mesh): label, prolongated
  // solution, new-face mask; each reports J and rho = 1 - J(P u)/J(P u_coarse) against the scoreY candidate
  struct ScoreCandidate { std::string label; std::vector<Eigen::VectorXd> y, mask; };
  std::vector<ScoreCandidate> scoreExtra;
  // score only: no solve -- the warm-start iterate is taken as the solution and only the scores are computed
  bool scoreOnly = false;
  // CAMELLIA_PRECOND_STUDY_AT (TensorVlasovSlab): preconditioner diagnostics at this solve, then exit (12-03)
  bool precondStudy = false;
  // inflow data oscillation (audit 5, 3.2): the exact-data load minus the projected-data load (test space); if set,
  // osc^2 = dl^T G^-1 dl, element-local, is reported beside eta^2 = J, in total and per velocity band
  std::shared_ptr<TTVector> oscLoad;
  // if set: the score's energies, [J(P u_coarse), J(u_fine), J(P u) for each scoreExtra candidate]
  std::shared_ptr<std::vector<double>> scoreResults;
  // S~ reuse (in): max over E_x, B_y of the relative L2 change of the sampled fields since the cached f pairs were built
  // (-1: unknown).  B's f block is linear in the fields, so this measures directly what the cached pairs miss; unlike
  // previousChange it is available at a slab's first substeps (whose f change is 1 by convention).
  double fieldChange = -1;
  std::shared_ptr<SCache> sCache;
  // > 0: a separate Lanczos run (from c~) for lambda_min/max at setup.  0 (default): the Ritz values come from the
  // CG runs of the e_s estimate themselves (no extra applies); the bounds decide only after energyCGMinSteps steps,
  // since early Ritz values overestimate lambda_min.  lambda_min/max are kept over all CG runs (S~ is fixed).
  int energyLanczosSteps = 0;
  int energyCGMinSteps = 8;
  // e_s^2 = r~^T S~^{-1} r~ estimated by CG on S~ d = r~ from d = 0: the partial sums sum_j alpha_j |r_j|^2 are
  // monotone lower bounds (Gauss quadrature), the sum plus |r_k|^2 / lambda_min an upper bound.  With theta > 0 CG runs
  // until the bounds decide the staged test (upper e_s <= theta eta: stop; lower e_s > theta eta: another pass);
  // otherwise (and as a cap) until the last 4 terms add less than energyCGTolerance of the sum, or energyCGSteps.
  // p = 4 L1: 40 steps gave a lower bound 13% low; 151 steps converged to 1e-3.
  int energyCGSteps = 200;
  double energyCGTolerance = 1e-3;
  // the correction solve starts from the residual right-hand side truncated further, to this relative tolerance
  double refineGuessTolerance = 0.3;
  std::array<bool, 4> split{false, false, false, false};
  // threads for the setup (element loops, per-pass TT-SVDs); 0: CAMELLIA_EXPLICIT_S_THREADS, else 1.  std::thread
  // (the build has no OpenMP); each thread works on whole elements, so results are identical to the serial loops.
  int threads = 0;
};

namespace ExplicitSchurDetail
{
using Mat = Eigen::MatrixXd;

/// process CPU time in seconds (all threads), for the cpu column beside the phase wall times
inline double cpuSeconds() { return double(std::clock()) / double(CLOCKS_PER_SEC); }

/// current and peak resident set size (GB) of this process, from /proc/self/status (0 if unavailable)
inline std::pair<double, double> rssGB()
{
  std::ifstream in("/proc/self/status"); std::string key; double now = 0, peak = 0;
  while (in >> key)
  {
    if (key == "VmRSS:") { in >> now; now /= 1048576.0; }
    else if (key == "VmHWM:") { in >> peak; peak /= 1048576.0; }
  }
  return {now, peak};
}
inline void reportMemory(const std::string &stage)
{
  const auto m = rssGB();
  std::cout << "explicit_S memory " << stage << ": rss " << m.first << " GB, peak " << m.second << " GB" << std::endl;
}

inline Mat kron(const Mat &outer, const Mat &inner)
{
  Mat K(outer.rows() * inner.rows(), outer.cols() * inner.cols());
  for (Eigen::Index a = 0; a < outer.rows(); ++a)
    for (Eigen::Index b = 0; b < outer.cols(); ++b)
      K.block(a * inner.rows(), b * inner.cols(), inner.rows(), inner.cols()) = outer(a, b) * inner;
  return K;
}

/// A trial block in the four-mode layout: normal = -1 for the field, else the flux's normal direction.
struct TrialBlock
{
  int normal = -1;
  int exterior = 0;                          // BlockLayout::exterior: one exterior face in the normal mode
  std::array<std::vector<long>, 4> cellStart; // BlockLayout::cellStart: a cell subset in a mode
  std::array<size_t, 4> nLocal{}, global{};
  size_t localSize() const { return nLocal[0] * nLocal[1] * nLocal[2] * nLocal[3]; }
  /// global four-mode index in direction d of local index i in cell c (-1: an exterior face that is not an unknown;
  /// the faces in the normal direction are the interior ones plus, if Axis::upperFaceFree, the upper exterior face)
  long index(size_t d, size_t c, size_t i, size_t cells) const
  {
    if (int(d) == normal)
    {
      if (exterior < 0) return (c == 0 && i == 0) ? 0 : -1;
      if (exterior > 0) return (c + 1 == cells && i == 1) ? 0 : -1;
      const long f = long(c) - 1 + long(i); return (f < 0 || f >= long(global[d])) ? -1 : f;
    }
    if (!cellStart[d].empty()) { const long s = cellStart[d][c]; return s < 0 ? -1 : s + long(i); }
    return long(c * nLocal[d] + i);
  }
};

/// A TT core (r0, n, r1), first index fastest.
struct Core3
{
  size_t r0 = 1, n = 1, r1 = 1; std::vector<double> v;
  Core3() = default;
  Core3(size_t a, size_t b, size_t c) : r0(a), n(b), r1(c), v(a * b * c, 0.0) {}
  double &operator()(size_t a, size_t i, size_t b) { return v[a + r0 * (i + n * b)]; }
  double operator()(size_t a, size_t i, size_t b) const { return v[a + r0 * (i + n * b)]; }
};

/// A TT-matrix core (r0, n, m, r1), first index fastest.
struct Core4
{
  size_t r0 = 1, n = 1, m = 1, r1 = 1; std::vector<double> v;
  Core4() = default;
  Core4(size_t a, size_t b, size_t c, size_t d) : r0(a), n(b), m(c), r1(d), v(a * b * c * d, 0.0) {}
  double &operator()(size_t l, size_t i, size_t j, size_t r) { return v[l + r0 * (i + n * (j + m * r))]; }
  double operator()(size_t l, size_t i, size_t j, size_t r) const { return v[l + r0 * (i + n * (j + m * r))]; }
};

/// S_ab = A^T diag(d) B by zip-up (one pass left to right, truncating each cut through its Gram matrix), with A, B
/// TT matrices (test x trial) whose cores are block-sparse per cell (test dofs of cell c couple only to trial dofs of
/// cell c: field, or its faces) and d a TT vector over the test dofs.  The exact product has rank r_A r_d r_B; the
/// carry has rank r_S r_A r_d r_B and only structurally nonzero (column, column) pairs are stored.
/// cols(T, d, c): the (local slot, global column) pairs of trial block T in direction d, cell c.
inline std::array<Core4, 4> zipUpTripleProduct(const std::array<Core4, 4> &A, const std::array<Core3, 4> &D,
                                               const std::array<Core4, 4> &B, const std::array<size_t, 4> &cells,
                                               const std::array<size_t, 4> &nbT, const TrialBlock &ta, const TrialBlock &tb,
                                               double tol, int threads, std::array<size_t, 4> *ranksOut = nullptr)
{
  std::array<Core4, 4> S;
  size_t rs = 1, ra = 1, rd = 1, rb = 1;
  std::vector<double> R(1, 1.0);                           // carry R[rho + rs (alpha_a + ra (delta + rd alpha_b))]
  for (size_t d = 0; d < 4; ++d)
  {
    const Core4 &Ad = A[d], &Bd = B[d]; const Core3 &Dd = D[d];
    if (Ad.r0 != ra || Bd.r0 != rb || Dd.r0 != rd) throw std::logic_error("zipUpTripleProduct: rank mismatch");
    const size_t ra1 = Ad.r1, rb1 = Bd.r1, rd1 = Dd.r1, Rc = ra1 * rd1 * rb1, nb = nbT[d];
    // Rm(rho + rs (delta + rd alpha_b), alpha_a)
    Mat Rm(rs * rd * rb, ra);
    for (size_t ab = 0; ab < rb; ++ab) for (size_t de = 0; de < rd; ++de) for (size_t aa = 0; aa < ra; ++aa) for (size_t rho = 0; rho < rs; ++rho)
      Rm(rho + rs * (de + rd * ab), aa) = R[rho + rs * (aa + ra * (de + rd * ab))];
    // slots: (global column a, global column b) -> rs x Rc block, columns (beta_a + ra1 (delta' + rd1 beta_b))
    std::map<std::pair<long, long>, size_t> slotOf; std::vector<std::pair<long, long>> slotKey;
    for (size_t c = 0; c < cells[d]; ++c)
      for (size_t ja = 0; ja < ta.nLocal[d]; ++ja) { const long ga = ta.index(d, c, ja, cells[d]); if (ga < 0) continue;
        for (size_t jb = 0; jb < tb.nLocal[d]; ++jb) { const long gb = tb.index(d, c, jb, cells[d]); if (gb < 0) continue;
          if (slotOf.emplace(std::make_pair(ga, gb), slotKey.size()).second) slotKey.push_back({ga, gb}); } }
    std::vector<Mat> M(slotKey.size(), Mat::Zero(rs, Rc));
    std::vector<std::mutex> slotLock(slotKey.size());
    auto cellWork = [&](size_t c) {
      for (size_t ja = 0; ja < ta.nLocal[d]; ++ja)
      {
        const long ga = ta.index(d, c, ja, cells[d]); if (ga < 0) continue;
        // T1 = Rm As, As(alpha_a, k + nb beta_a) = A(alpha_a, c nb + k, ga, beta_a)
        Mat As(ra, nb * ra1);
        for (size_t be = 0; be < ra1; ++be) for (size_t k = 0; k < nb; ++k) for (size_t aa = 0; aa < ra; ++aa)
          As(aa, k + nb * be) = Ad(aa, c * nb + k, size_t(ga), be);
        const Mat T1 = Rm * As;                              // rows (rho, delta, alpha_b), cols (k, beta_a)
        // T2(rho + rs (beta_a + ra1 delta'), alpha_b + rb k) = sum_delta T1(rho, delta, alpha_b; k, beta_a) D(delta, c nb + k, delta')
        Mat T2(rs * ra1 * rd1, rb * nb);
        for (size_t k = 0; k < nb; ++k)
        {
          Mat Dk(rd, rd1); for (size_t e1 = 0; e1 < rd1; ++e1) for (size_t e0 = 0; e0 < rd; ++e0) Dk(e0, e1) = Dd(e0, c * nb + k, e1);
          for (size_t be = 0; be < ra1; ++be)
            for (size_t ab = 0; ab < rb; ++ab)
            {
              const Eigen::Map<const Mat> X(T1.data() + T1.rows() * (k + nb * be) + rs * rd * ab, rs, rd);
              const Mat XD = X * Dk;                         // rs x rd1
              for (size_t e1 = 0; e1 < rd1; ++e1) T2.block(rs * (be + ra1 * e1), ab + rb * k, rs, 1) = XD.col(e1);
            }
        }
        for (size_t jb = 0; jb < tb.nLocal[d]; ++jb)
        {
          const long gb = tb.index(d, c, jb, cells[d]); if (gb < 0) continue;
          Mat Bs(rb * nb, rb1);                              // Bs(alpha_b + rb k, beta_b)
          for (size_t bb = 0; bb < rb1; ++bb) for (size_t k = 0; k < nb; ++k) for (size_t ab = 0; ab < rb; ++ab)
            Bs(ab + rb * k, bb) = Bd(ab, c * nb + k, size_t(gb), bb);
          const Mat P = T2 * Bs;                             // rows (rho, beta_a, delta'), cols beta_b
          const size_t s = slotOf.at({ga, gb});
          std::lock_guard<std::mutex> lock(slotLock[s]);
          for (size_t bb = 0; bb < rb1; ++bb) for (size_t e1 = 0; e1 < rd1; ++e1) for (size_t be = 0; be < ra1; ++be)
            M[s].col(be + ra1 * (e1 + rd1 * bb)) += P.block(rs * (be + ra1 * e1), bb, rs, 1);
        }
      }
    };
    {
      std::atomic<size_t> next{0}; const int nth = std::max(1, std::min<int>(threads, int(cells[d])));
      std::vector<std::exception_ptr> err(nth);
      auto work = [&](int t) { try { for (size_t c; (c = next.fetch_add(1)) < cells[d];) cellWork(c); } catch (...) { err[t] = std::current_exception(); next = cells[d]; } };
      std::vector<std::thread> pool; for (int t = 1; t < nth; ++t) pool.emplace_back(work, t);
      work(0); for (auto &th : pool) th.join();
      for (auto &e : err) if (e) std::rethrow_exception(e);
    }
    const size_t rows = ta.global[d], colsB = tb.global[d];
    if (d == 3)
    {
      if (Rc != 1) throw std::logic_error("zipUpTripleProduct: last ranks must be one");
      S[d] = Core4(rs, rows, colsB, 1);
      for (size_t s = 0; s < slotKey.size(); ++s) for (size_t rho = 0; rho < rs; ++rho)
        S[d](rho, size_t(slotKey[s].first), size_t(slotKey[s].second), 0) = M[s](rho, 0);
      if (ranksOut) (*ranksOut)[d] = rs;
      break;
    }
    // truncate the cut: M_all (rows: slots x rs, cols: Rc) ~ (M_all V_r) V_r^T, V_r the dominant right singular vectors,
    // from the Gram matrix of whichever side is smaller
    const size_t nRows = slotKey.size() * rs;
    Mat Vr; size_t r = 0;
    auto keep = [&](const Eigen::VectorXd &lam) { const double total = lam.sum(); size_t k = 0; double tail = total;
      while (k < size_t(lam.size()) && tail > tol * tol * total) { tail -= lam(Eigen::Index(k)); ++k; } return std::max<size_t>(k, 1); };
    if (Rc <= nRows)
    {
      Mat G = Mat::Zero(Rc, Rc);
      for (const auto &Ms : M) G.selfadjointView<Eigen::Lower>().rankUpdate(Ms.transpose());
      G.triangularView<Eigen::StrictlyUpper>() = G.transpose();
      Eigen::SelfAdjointEigenSolver<Mat> eig(G);
      const Eigen::VectorXd lam = eig.eigenvalues().reverse().cwiseMax(0.0);
      r = keep(lam); Vr = eig.eigenvectors().rowwise().reverse().leftCols(Eigen::Index(r));
    }
    else
    {
      // K = M_all M_all^T (nRows^2); M_all = U Sigma V^T  =>  V_r = M_all^T U_r Sigma_r^{-1}
      Mat K(nRows, nRows);
      for (size_t s1 = 0; s1 < slotKey.size(); ++s1) for (size_t s2 = 0; s2 <= s1; ++s2)
      {
        const Mat blk = M[s1] * M[s2].transpose();
        K.block(rs * s1, rs * s2, rs, rs) = blk; if (s1 != s2) K.block(rs * s2, rs * s1, rs, rs) = blk.transpose();
      }
      Eigen::SelfAdjointEigenSolver<Mat> eig(K);
      const Eigen::VectorXd lam = eig.eigenvalues().reverse().cwiseMax(0.0);
      r = keep(lam);
      const Mat U = eig.eigenvectors().rowwise().reverse().leftCols(Eigen::Index(r));
      Vr = Mat::Zero(Rc, Eigen::Index(r));
      for (size_t s1 = 0; s1 < slotKey.size(); ++s1) Vr.noalias() += M[s1].transpose() * U.middleRows(rs * s1, rs);
      for (size_t q = 0; q < r; ++q) { const double sv = std::sqrt(lam(Eigen::Index(q))); Vr.col(Eigen::Index(q)) /= (sv > 0 ? sv : 1.0); }
    }
    S[d] = Core4(rs, rows, colsB, r);
    for (size_t s = 0; s < slotKey.size(); ++s)
    {
      const Mat MV = M[s] * Vr;                              // rs x r
      for (size_t q = 0; q < r; ++q) for (size_t rho = 0; rho < rs; ++rho)
        S[d](rho, size_t(slotKey[s].first), size_t(slotKey[s].second), q) = MV(rho, q);
    }
    if (ranksOut) (*ranksOut)[d] = rs;
    // new carry R'(q, beta_a, delta', beta_b) = V_r(beta_a + ra1 (delta' + rd1 beta_b), q)
    R.assign(r * Rc, 0.0);
    for (size_t col = 0; col < Rc; ++col) for (size_t q = 0; q < r; ++q) R[q + r * col] = Vr(Eigen::Index(col), Eigen::Index(q));
    rs = r; ra = ra1; rd = rd1; rb = rb1;
  }
  return S;
}

/// Randomized rounding of the implicit triple product S = A^T diag(d) B (as zipUpTripleProduct; Al Daas, Ballard,
/// Cazeaux, Hallman, Miedlar, Pasha, Reid, Saibaba, "Randomized algorithms for rounding in the tensor-train format",
/// randomize-then-orthogonalize): a right-to-left pass contracts the product with a Gaussian TT of rank ell, giving
/// right sketches Phi_d (cut after core d); the left-to-right pass forms M_d = carry x core_d (as the zip-up), takes the
/// range of Y_d = M_d Phi_d (orthonormal U, rank by tol on Y's singular values), stores U as the core and carries the
/// exact projection U^T M_d.  Unlike the plain zip-up, the truncation sees the right part of the product.
#ifdef BOBA_EXTERNAL_GEMM
} // namespace ExplicitSchurDetail
} // namespace PlanarMITLBoba
namespace boba
{
void external_gemm(bool transA, bool transB, long m, long n, long k, double alpha, const double *A, long lda,
                   const double *B, long ldb, double beta, double *C, long ldc);
}
namespace PlanarMITLBoba
{
namespace ExplicitSchurDetail
{
#endif
/// column-major C(m x n) = alpha op(A) op(B) + beta C on raw buffers: the CBLAS hook (Accelerate on macOS) with
/// BOBA_EXTERNAL_GEMM, Eigen's kernel otherwise
inline void gemmCM(bool tA, bool tB, Eigen::Index m, Eigen::Index n, Eigen::Index k, double alpha, const double *A, Eigen::Index lda,
                   const double *B, Eigen::Index ldb, double beta, double *C, Eigen::Index ldc)
{
  if (m == 0 || n == 0) return;
#ifdef BOBA_EXTERNAL_GEMM
  boba::external_gemm(tA, tB, long(m), long(n), long(k), alpha, A, long(lda), B, long(ldb), beta, C, long(ldc));
#else
  using St = Eigen::OuterStride<>;
  const Eigen::Map<const Mat, 0, St> Am(A, tA ? k : m, tA ? m : k, St(lda)), Bm(B, tB ? n : k, tB ? k : n, St(ldb));
  Eigen::Map<Mat, 0, St> Cm(C, m, n, St(ldc));
  if (beta == 0) Cm.setZero(); else if (beta != 1) Cm *= beta;
  if (k == 0) return;
  if (!tA && !tB) Cm.noalias() += alpha * Am * Bm;
  else if (tA && !tB) Cm.noalias() += alpha * Am.transpose() * Bm;
  else if (!tA && tB) Cm.noalias() += alpha * Am * Bm.transpose();
  else Cm.noalias() += alpha * Am.transpose() * Bm.transpose();
#endif
}
inline void gemmCM(bool tA, bool tB, const Mat &A, const Mat &B, double beta, Mat &C)
{
  gemmCM(tA, tB, C.rows(), C.cols(), tA ? A.rows() : A.cols(), 1.0, A.data(), A.rows(), B.data(), B.rows(), beta, C.data(), C.rows());
}

inline std::array<Core4, 4> randomizedTripleProduct(const std::array<Core4, 4> &A, const std::array<Core3, 4> &D,
                                                    const std::array<Core4, 4> &B, const std::array<size_t, 4> &cells,
                                                    const std::array<size_t, 4> &nbT, const TrialBlock &ta, const TrialBlock &tb,
                                                    double tol, size_t ell, int threads, unsigned seed,
                                                    std::array<size_t, 4> *ranksOut = nullptr,
                                                    std::array<boba::CoreSliceSparsity<double>, 4> *packedOut = nullptr)
{
  // CAMELLIA_EXPLICIT_S_TP_TIMING=1: thread-seconds per phase (diagnostic, 11-27)
  static const bool tpTiming = [] { const char *v = std::getenv("CAMELLIA_EXPLICIT_S_TP_TIMING"); return v && std::atoi(v) != 0; }();
  enum TpPhase { rlT, rlT1, rlT2, rlLocal, lrT1, lrT2, lrP, lrConsume, lrYWall, lrRangeWall, lrCarryWall, rlWall, nTp };
  static const char *tpName[nTp] = {"rl:T=Phi*Om^T", "rl:T1(B)", "rl:T2(D)", "rl:local(A)", "lr:T1=Rm*As", "lr:T2(D)", "lr:P(B)+Mc",
                                    "lr:consume", "lr:Y wall", "lr:range wall", "lr:carry wall", "rl wall"};
  std::array<std::atomic<long long>, nTp> tpNs{};
  using tpClock = std::chrono::steady_clock;
  auto tpAdd = [&](int ph, tpClock::time_point t0) { if (tpTiming) tpNs[size_t(ph)] += std::chrono::duration_cast<std::chrono::nanoseconds>(tpClock::now() - t0).count(); };
  auto tpNow = [&] { return tpTiming ? tpClock::now() : tpClock::time_point(); };
  struct TpReport { std::function<void()> f; ~TpReport() { f(); } } tpReport{[&] {
    if (!tpTiming) return;
    std::cout << "explicit_S tripleProduct timing (thread-s; walls in s):";
    for (int q = 0; q < nTp; ++q) std::cout << " " << tpName[q] << " " << 1e-9 * double(tpNs[size_t(q)]);
    std::cout << std::endl; }};
  // packedOut: write each core as its nonzero (row, column) slices, column-major (column outer, row inner), each
  // rs x r block contiguous -- the layout BoBa's packed operator kernels read sequentially; the dense cores in the
  // return value are then left empty.
  auto emitPacked = [&](size_t d, size_t r0, size_t r1, size_t rowsD, size_t colsD, const std::vector<std::pair<long, long>> &keys,
                        const std::function<void(size_t, double *)> &fill) {
    auto &P = (*packedOut)[d];
    P.ra1 = boba::index_t(r0); P.n = boba::index_t(rowsD); P.m = boba::index_t(colsD); P.ra2 = boba::index_t(r1);
    std::vector<size_t> order(keys.size()); for (size_t q = 0; q < order.size(); ++q) order[q] = q;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return keys[a].second != keys[b].second ? keys[a].second < keys[b].second : keys[a].first < keys[b].first; });
    P.pairs.clear(); P.pairs.reserve(keys.size()); P.blocks.assign(keys.size() * r0 * r1, 0.0);
    for (size_t k = 0; k < order.size(); ++k)
    {
      P.pairs.push_back({boba::index_t(keys[order[k]].first), boba::index_t(keys[order[k]].second)});
      fill(order[k], P.blocks.data() + k * r0 * r1);
    }
  };
  // structural (column a, column b) slots per direction, and the cells that touch each
  std::array<std::vector<std::pair<long, long>>, 4> slotKey; std::array<std::map<std::pair<long, long>, size_t>, 4> slotOf;
  for (size_t d = 0; d < 4; ++d)
    for (size_t c = 0; c < cells[d]; ++c)
      for (size_t ja = 0; ja < ta.nLocal[d]; ++ja) { const long ga = ta.index(d, c, ja, cells[d]); if (ga < 0) continue;
        for (size_t jb = 0; jb < tb.nLocal[d]; ++jb) { const long gb = tb.index(d, c, jb, cells[d]); if (gb < 0) continue;
          if (slotOf[d].emplace(std::make_pair(ga, gb), slotKey[d].size()).second) slotKey[d].push_back({ga, gb}); } }
  auto nThreadsFor = [&](size_t d) { return std::max(1, std::min<int>(threads, int(cells[d]))); };
  auto forCellsT = [&](size_t d, const std::function<void(size_t, int)> &f) {
    std::atomic<size_t> next{0}; const int nth = nThreadsFor(d);
    std::vector<std::exception_ptr> err(nth);
    auto work = [&](int t) { try { for (size_t c; (c = next.fetch_add(1)) < cells[d];) f(c, t); } catch (...) { err[t] = std::current_exception(); next = cells[d]; } };
    std::vector<std::thread> pool; for (int t = 1; t < nth; ++t) pool.emplace_back(work, t);
    work(0); for (auto &th : pool) th.join();
    for (auto &e : err) if (e) std::rethrow_exception(e);
  };
  auto forCells = [&](size_t d, const std::function<void(size_t)> &f) { forCellsT(d, [&](size_t c, int) { f(c); }); };
  // Gaussian sketch cores Omega_e(l_{e-1}, slot, l_e), e = 1..3; ell_3 = 1
  std::array<size_t, 4> lr{ell, ell, ell, 1};              // lr[d]: sketch rank at the cut after core d (lr[3] = 1)
  std::mt19937 gen(seed); std::normal_distribution<double> nd;
  std::array<std::vector<Mat>, 4> Omega;                     // Omega[e][slot]: lr[e-1] x lr[e]
  for (size_t e = 1; e < 4; ++e)
  { Omega[e].resize(slotKey[e].size()); for (auto &O : Omega[e]) { O.resize(Eigen::Index(lr[e - 1]), Eigen::Index(lr[e])); for (Eigen::Index q = 0; q < O.size(); ++q) O.data()[q] = nd(gen); } }
  // right sketches Phi[d] (Rc_d x lr[d]), rows beta_a + ra1 (delta' + rd1 beta_b) with the ranks of the cut after core d.
  // Per core e (11-27 rewrite): contract B, D, A against Phi[e] with the sketch index m of the cut after e still open,
  // sharing the B and D stages across the a-functions of a cell, and apply the slot's Omega once per slot after the sum
  // over quadrature points:
  //   U(delta', beta_a, m; alpha_b)    = sum_beta_b Phi(beta_a, delta', beta_b; m) B_i(alpha_b, gb, beta_b)   (per jb, k)
  //   V(beta_a, m, alpha_b; delta)     = sum_delta' U(delta'; beta_a, m, alpha_b) D_i(delta, delta')           (per jb, k)
  //   Q_ja(alpha_a; m, alpha_b, delta) += sum_beta_a A_i(alpha_a, ga, beta_a) V(beta_a; m, alpha_b, delta)    (per ja, jb, k)
  //   Pd(alpha_a, delta, alpha_b; l)   += sum_m Q_ja(alpha_a, delta, alpha_b; m) Omega_s(l, m)                 (per slot)
  // all as GEMMs on per-thread buffers.  CAMELLIA_EXPLICIT_S_TP_REFERENCE=1: the previous loop (per slot and quadrature
  // point, scalar-weighted block updates).
  static const bool tpReference = [] { const char *v = std::getenv("CAMELLIA_EXPLICIT_S_TP_REFERENCE"); return v && std::atoi(v) != 0; }();
  // CAMELLIA_EXPLICIT_S_TP_CHECK=1: run both, report the relative difference of each right sketch, continue with the new one
  static const bool tpCheck = [] { const char *v = std::getenv("CAMELLIA_EXPLICIT_S_TP_CHECK"); return v && std::atoi(v) != 0; }();
  std::array<Mat, 4> Phi; Phi[3] = Mat::Ones(1, 1);
  const auto rlStart = tpNow();
  for (size_t e = 3; e >= 1; --e)
  {
    const Core4 &Ae = A[e], &Be = B[e]; const Core3 &De = D[e]; const size_t nb = nbT[e];
    const size_t ra0 = Ae.r0, rd0 = De.r0, rb0 = Be.r0, ra1 = Ae.r1, rd1 = De.r1, rb1 = Be.r1, L = lr[e - 1];
    Mat Pd = Mat::Zero(Eigen::Index(ra0 * rd0 * rb0), Eigen::Index(L)); std::mutex lock;
    Mat PdNew;
    if (!tpReference)
    {
      const size_t Mk = lr[e], NU = ra1 * Mk * rb0;
      // Phi'(delta' + rd1 (beta_a + ra1 m), beta_b)
      Mat Phip(Eigen::Index(rd1 * ra1 * Mk), Eigen::Index(rb1));
      for (size_t bb = 0; bb < rb1; ++bb) for (size_t m = 0; m < Mk; ++m) for (size_t ba = 0; ba < ra1; ++ba) for (size_t e1 = 0; e1 < rd1; ++e1)
        Phip(Eigen::Index(e1 + rd1 * (ba + ra1 * m)), Eigen::Index(bb)) = Phi[e](Eigen::Index(ba + ra1 * (e1 + rd1 * bb)), Eigen::Index(m));
      // work items (cell, b-function): direction 1 (t) has 2 cells, too few to keep the threads busy
      const size_t nItems = cells[e] * tb.nLocal[e];
      const int nth = std::max(1, std::min<int>(threads, int(nItems)));
      std::vector<Mat> localT(static_cast<size_t>(nth));
      std::atomic<size_t> nextItem{0}; std::vector<std::exception_ptr> err(static_cast<size_t>(nth));
      auto itemWork = [&](int th) { try { for (size_t it; (it = nextItem.fetch_add(1)) < nItems;) {
        const size_t c = it / tb.nLocal[e], jb = it % tb.nLocal[e];
        Mat &local = localT[size_t(th)];
        if (local.size() == 0) local = Mat::Zero(Pd.rows(), Pd.cols());
        thread_local Mat U, Vt, Qp, Bt, Di, Ai; thread_local std::vector<Mat> Q;
        U.resize(Eigen::Index(rd1 * ra1 * Mk), Eigen::Index(rb0)); Vt.resize(Eigen::Index(NU), Eigen::Index(rd0));
        Qp.resize(Eigen::Index(ra0 * rd0 * rb0), Eigen::Index(Mk));
        Bt.resize(Eigen::Index(rb1), Eigen::Index(rb0)); Di.resize(Eigen::Index(rd0), Eigen::Index(rd1)); Ai.resize(Eigen::Index(ra0), Eigen::Index(ra1));
        if (Q.size() < ta.nLocal[e]) Q.resize(ta.nLocal[e]);
        {
          const long gb = tb.index(e, c, jb, cells[e]); if (gb < 0) continue;
          for (size_t ja = 0; ja < ta.nLocal[e]; ++ja)
            if (ta.index(e, c, ja, cells[e]) >= 0) Q[ja].setZero(Eigen::Index(ra0), Eigen::Index(Mk * rb0 * rd0));
          for (size_t k = 0; k < nb; ++k)
          {
            const size_t i = c * nb + k;
            auto t0 = tpNow();
            bool any = false;
            for (size_t ab = 0; ab < rb0; ++ab) for (size_t bb = 0; bb < rb1; ++bb)
            { const double w = Be(ab, i, size_t(gb), bb); Bt(Eigen::Index(bb), Eigen::Index(ab)) = w; any = any || w != 0; }
            if (!any) continue;
            gemmCM(false, false, Phip, Bt, 0.0, U);                    // (delta', beta_a, m) x alpha_b
            tpAdd(rlT1, t0); t0 = tpNow();
            for (size_t e1 = 0; e1 < rd1; ++e1) for (size_t e0 = 0; e0 < rd0; ++e0) Di(Eigen::Index(e0), Eigen::Index(e1)) = De(e0, i, e1);
            gemmCM(true, true, Eigen::Index(NU), Eigen::Index(rd0), Eigen::Index(rd1), 1.0, U.data(), Eigen::Index(rd1),
                   Di.data(), Eigen::Index(rd0), 0.0, Vt.data(), Eigen::Index(NU)); // (beta_a, m, alpha_b) x delta
            tpAdd(rlT2, t0); t0 = tpNow();
            for (size_t ja = 0; ja < ta.nLocal[e]; ++ja)
            {
              const long ga = ta.index(e, c, ja, cells[e]); if (ga < 0) continue;
              for (size_t be = 0; be < ra1; ++be) for (size_t aa = 0; aa < ra0; ++aa) Ai(Eigen::Index(aa), Eigen::Index(be)) = Ae(aa, i, size_t(ga), be);
              gemmCM(false, false, Eigen::Index(ra0), Eigen::Index(Mk * rb0 * rd0), Eigen::Index(ra1), 1.0, Ai.data(), Eigen::Index(ra0),
                     Vt.data(), Eigen::Index(ra1), 1.0, Q[ja].data(), Eigen::Index(ra0)); // alpha_a x (m, alpha_b, delta)
            }
            tpAdd(rlLocal, t0);
          }
          auto t0 = tpNow();
          for (size_t ja = 0; ja < ta.nLocal[e]; ++ja)
          {
            const long ga = ta.index(e, c, ja, cells[e]); if (ga < 0) continue;
            const size_t s = slotOf[e].at({ga, gb});
            const double *q = Q[ja].data();
            for (size_t de = 0; de < rd0; ++de) for (size_t ab = 0; ab < rb0; ++ab) for (size_t m = 0; m < Mk; ++m) for (size_t aa = 0; aa < ra0; ++aa)
              Qp(Eigen::Index(aa + ra0 * (de + rd0 * ab)), Eigen::Index(m)) = q[aa + ra0 * (m + Mk * (ab + rb0 * de))];
            gemmCM(false, true, Qp, Omega[e][s], 1.0, local);
          }
          tpAdd(rlT, t0);
        }
      } } catch (...) { err[size_t(th)] = std::current_exception(); nextItem = nItems; } };
      { std::vector<std::thread> pool; for (int t = 1; t < nth; ++t) pool.emplace_back(itemWork, t);
        itemWork(0); for (auto &t : pool) t.join(); }
      for (auto &x : err) if (x) std::rethrow_exception(x);
      for (auto &l : localT) if (l.size()) Pd += l;
      if (!tpCheck) { Phi[e - 1] = Pd; continue; }
      PdNew = Pd; Pd.setZero();
    }
    forCells(e, [&](size_t c) {
      Mat local = Mat::Zero(Pd.rows(), Pd.cols());
      for (size_t ja = 0; ja < ta.nLocal[e]; ++ja) { const long ga = ta.index(e, c, ja, cells[e]); if (ga < 0) continue;
        for (size_t jb = 0; jb < tb.nLocal[e]; ++jb) { const long gb = tb.index(e, c, jb, cells[e]); if (gb < 0) continue;
          const size_t s = slotOf[e].at({ga, gb});
          auto t0 = tpNow();
          const Mat T = Phi[e] * Omega[e][s].transpose();  // (ra1 rd1 rb1) x L, rows beta_a + ra1 (delta' + rd1 beta_b)
          tpAdd(rlT, t0);
          for (size_t k = 0; k < nb; ++k)
          {
            const size_t i = c * nb + k;
            t0 = tpNow();
            // T1(beta_a, delta', alpha_b; l) = sum_beta_b B(alpha_b, i, gb, beta_b) T(beta_a, delta', beta_b; l)
            Mat T1 = Mat::Zero(Eigen::Index(ra1 * rd1 * rb0), Eigen::Index(L));
            for (size_t bb = 0; bb < rb1; ++bb) for (size_t ab = 0; ab < rb0; ++ab)
            { const double w = Be(ab, i, size_t(gb), bb); if (w == 0) continue;
              T1.middleRows(Eigen::Index(ra1 * rd1 * ab), Eigen::Index(ra1 * rd1)) += w * T.middleRows(Eigen::Index(ra1 * rd1 * bb), Eigen::Index(ra1 * rd1)); }
            tpAdd(rlT1, t0); t0 = tpNow();
            // T2(beta_a, delta, alpha_b; l) = sum_delta' D(delta, i, delta') T1(beta_a, delta', alpha_b; l)
            Mat T2 = Mat::Zero(Eigen::Index(ra1 * rd0 * rb0), Eigen::Index(L));
            for (size_t ab = 0; ab < rb0; ++ab) for (size_t e1 = 0; e1 < rd1; ++e1) for (size_t e0 = 0; e0 < rd0; ++e0)
            { const double w = De(e0, i, e1); if (w == 0) continue;
              T2.middleRows(Eigen::Index(ra1 * (e0 + rd0 * ab)), Eigen::Index(ra1)) += w * T1.middleRows(Eigen::Index(ra1 * (e1 + rd1 * ab)), Eigen::Index(ra1)); }
            tpAdd(rlT2, t0); t0 = tpNow();
            // local(alpha_a + ra0 (delta + rd0 alpha_b); l) += sum_beta_a A(alpha_a, i, ga, beta_a) T2(beta_a, delta, alpha_b; l)
            Mat Ai = Mat(Eigen::Index(ra0), Eigen::Index(ra1));
            for (size_t be = 0; be < ra1; ++be) for (size_t aa = 0; aa < ra0; ++aa) Ai(Eigen::Index(aa), Eigen::Index(be)) = Ae(aa, i, size_t(ga), be);
            for (size_t ab = 0; ab < rb0; ++ab) for (size_t e0 = 0; e0 < rd0; ++e0)
              local.middleRows(Eigen::Index(ra0 * (e0 + rd0 * ab)), Eigen::Index(ra0)).noalias() += Ai * T2.middleRows(Eigen::Index(ra1 * (e0 + rd0 * ab)), Eigen::Index(ra1));
            tpAdd(rlLocal, t0);
          }
        } }
      std::lock_guard<std::mutex> g(lock); Pd += local;
    });
    if (PdNew.size())
    {
      std::cout << "explicit_S tripleProduct check: core " << e << " |Phi_new - Phi_ref| / |Phi_ref| = "
                << (PdNew - Pd).norm() / std::max(Pd.norm(), 1e-300) << std::endl;
      Pd = PdNew;
    }
    Phi[e - 1] = Pd;
  }
  tpAdd(rlWall, rlStart);
  // left to right
  std::array<Core4, 4> S;
  size_t rs = 1, ra = 1, rd = 1, rb = 1;
  Mat C = Mat::Ones(1, 1);                                   // carry: rs x (alpha_a + ra (delta + rd alpha_b))
  for (size_t d = 0; d < 4; ++d)
  {
    const Core4 &Ad = A[d], &Bd = B[d]; const Core3 &Dd = D[d];
    const size_t ra1 = Ad.r1, rb1 = Bd.r1, rd1 = Dd.r1, Rc = ra1 * rd1 * rb1, nb = nbT[d];
    Mat Rm(Eigen::Index(rs * rd * rb), Eigen::Index(ra));     // Rm(rho + rs (delta + rd alpha_b), alpha_a)
    for (size_t ab = 0; ab < rb; ++ab) for (size_t de = 0; de < rd; ++de) for (size_t aa = 0; aa < ra; ++aa) for (size_t rho = 0; rho < rs; ++rho)
      Rm(Eigen::Index(rho + rs * (de + rd * ab)), Eigen::Index(aa)) = C(Eigen::Index(rho), Eigen::Index(aa + ra * (de + rd * ab)));
    const size_t ns = slotKey[d].size();
    // per-cell contributions to M_s (rs x Rc, columns beta_a + ra1 (delta' + rd1 beta_b)), handed to consume(s, Mc, thread);
    // M itself is never stored (it is rs x Rc per slot: ~5 GB at p = 4, level 1)
    // per-(cell, a-function) contributions to M_s (rs x Rc, columns beta_a + ra1 (delta' + rd1 beta_b)), handed to
    // consume(s, Mc, thread) as a pointer to rs x Rc column-major data; M itself is never stored (it is rs x Rc per slot:
    // ~5 GB at p = 4, level 1).  Work items are (cell, a-function) pairs: direction 1 (t) has only 2 cells.
    const size_t nItemsLR = cells[d] * ta.nLocal[d];
    const int nthLR = std::max(1, std::min<int>(threads, int(nItemsLR)));
    // the previous version (per cell, allocating; CAMELLIA_EXPLICIT_S_TP_REFERENCE=1)
    auto contributionsRef = [&](const std::function<void(size_t, const double *, int)> &consume) {
      forCellsT(d, [&](size_t c, int th) {
        for (size_t ja = 0; ja < ta.nLocal[d]; ++ja)
        {
          const long ga = ta.index(d, c, ja, cells[d]); if (ga < 0) continue;
          Mat As(Eigen::Index(ra), Eigen::Index(nb * ra1));
          for (size_t be = 0; be < ra1; ++be) for (size_t k = 0; k < nb; ++k) for (size_t aa = 0; aa < ra; ++aa)
            As(Eigen::Index(aa), Eigen::Index(k + nb * be)) = Ad(aa, c * nb + k, size_t(ga), be);
          const Mat T1 = Rm * As;
          Mat T2(Eigen::Index(rs * ra1 * rd1), Eigen::Index(rb * nb));
          for (size_t k = 0; k < nb; ++k)
          {
            Mat Dk = Mat(Eigen::Index(rd), Eigen::Index(rd1)); for (size_t e1 = 0; e1 < rd1; ++e1) for (size_t e0 = 0; e0 < rd; ++e0) Dk(Eigen::Index(e0), Eigen::Index(e1)) = Dd(e0, c * nb + k, e1);
            for (size_t be = 0; be < ra1; ++be) for (size_t ab = 0; ab < rb; ++ab)
            {
              const Eigen::Map<const Mat> X(T1.data() + T1.rows() * Eigen::Index(k + nb * be) + Eigen::Index(rs * rd * ab), Eigen::Index(rs), Eigen::Index(rd));
              const Mat XD = X * Dk;
              for (size_t e1 = 0; e1 < rd1; ++e1) T2.block(Eigen::Index(rs * (be + ra1 * e1)), Eigen::Index(ab + rb * k), Eigen::Index(rs), 1) = XD.col(Eigen::Index(e1));
            }
          }
          for (size_t jb = 0; jb < tb.nLocal[d]; ++jb)
          {
            const long gb = tb.index(d, c, jb, cells[d]); if (gb < 0) continue;
            Mat Bs(Eigen::Index(rb * nb), Eigen::Index(rb1));
            for (size_t bb = 0; bb < rb1; ++bb) for (size_t k = 0; k < nb; ++k) for (size_t ab = 0; ab < rb; ++ab)
              Bs(Eigen::Index(ab + rb * k), Eigen::Index(bb)) = Bd(ab, c * nb + k, size_t(gb), bb);
            const Mat P = T2 * Bs;
            Mat Mc = Mat(Eigen::Index(rs), Eigen::Index(Rc));
            for (size_t bb = 0; bb < rb1; ++bb) for (size_t e1 = 0; e1 < rd1; ++e1) for (size_t be = 0; be < ra1; ++be)
              Mc.col(Eigen::Index(be + ra1 * (e1 + rd1 * bb))) = P.block(Eigen::Index(rs * (be + ra1 * e1)), Eigen::Index(bb), Eigen::Index(rs), 1);
            consume(slotOf[d].at({ga, gb}), Mc.data(), th);
          }
        }
      });
    };
    auto contributions = [&](const std::function<void(size_t, const double *, int)> &consume) {
      if (tpReference) { contributionsRef(consume); return; }
      std::atomic<size_t> nextItem{0}; std::vector<std::exception_ptr> err(static_cast<size_t>(nthLR));
      auto work = [&](int th) { try { for (size_t it; (it = nextItem.fetch_add(1)) < nItemsLR;) {
        const size_t c = it / ta.nLocal[d], ja = it % ta.nLocal[d];
        const long ga = ta.index(d, c, ja, cells[d]); if (ga < 0) continue;
        thread_local Mat As, T1, T2, Dk, XD, Bs, P;
        auto t0 = tpNow();
        As.resize(Eigen::Index(ra), Eigen::Index(nb * ra1));
        for (size_t be = 0; be < ra1; ++be) for (size_t k = 0; k < nb; ++k) for (size_t aa = 0; aa < ra; ++aa)
          As(Eigen::Index(aa), Eigen::Index(k + nb * be)) = Ad(aa, c * nb + k, size_t(ga), be);
        T1.resize(Rm.rows(), As.cols()); gemmCM(false, false, Rm, As, 0.0, T1);
        tpAdd(lrT1, t0); t0 = tpNow();
        T2.resize(Eigen::Index(rs * ra1 * rd1), Eigen::Index(rb * nb));
        Dk.resize(Eigen::Index(rd), Eigen::Index(rd1)); XD.resize(Eigen::Index(rs), Eigen::Index(rd1));
        for (size_t k = 0; k < nb; ++k)
        {
          for (size_t e1 = 0; e1 < rd1; ++e1) for (size_t e0 = 0; e0 < rd; ++e0) Dk(Eigen::Index(e0), Eigen::Index(e1)) = Dd(e0, c * nb + k, e1);
          for (size_t be = 0; be < ra1; ++be) for (size_t ab = 0; ab < rb; ++ab)
          {
            gemmCM(false, false, Eigen::Index(rs), Eigen::Index(rd1), Eigen::Index(rd), 1.0,
                   T1.data() + T1.rows() * Eigen::Index(k + nb * be) + Eigen::Index(rs * rd * ab), Eigen::Index(rs), Dk.data(), Eigen::Index(rd),
                   0.0, XD.data(), Eigen::Index(rs));
            for (size_t e1 = 0; e1 < rd1; ++e1) T2.block(Eigen::Index(rs * (be + ra1 * e1)), Eigen::Index(ab + rb * k), Eigen::Index(rs), 1) = XD.col(Eigen::Index(e1));
          }
        }
        tpAdd(lrT2, t0);
        for (size_t jb = 0; jb < tb.nLocal[d]; ++jb)
        {
          const long gb = tb.index(d, c, jb, cells[d]); if (gb < 0) continue;
          t0 = tpNow();
          Bs.resize(Eigen::Index(rb * nb), Eigen::Index(rb1));
          for (size_t bb = 0; bb < rb1; ++bb) for (size_t k = 0; k < nb; ++k) for (size_t ab = 0; ab < rb; ++ab)
            Bs(Eigen::Index(ab + rb * k), Eigen::Index(bb)) = Bd(ab, c * nb + k, size_t(gb), bb);
          // P(rho + rs (beta_a + ra1 delta'), beta_b) is M_s's contribution in M_s's own column-major layout
          P.resize(T2.rows(), Bs.cols()); gemmCM(false, false, T2, Bs, 0.0, P);
          tpAdd(lrP, t0); t0 = tpNow();
          consume(slotOf[d].at({ga, gb}), P.data(), th);
          tpAdd(lrConsume, t0);
        }
      } } catch (...) { err[size_t(th)] = std::current_exception(); nextItem = nItemsLR; } };
      { std::vector<std::thread> pool; for (int t = 1; t < nthLR; ++t) pool.emplace_back(work, t);
        work(0); for (auto &t : pool) t.join(); }
      for (auto &x : err) if (x) std::rethrow_exception(x);
    };
    std::vector<std::mutex> slotLock(ns);
    const size_t rows = ta.global[d], colsB = tb.global[d];
    if (ranksOut) (*ranksOut)[d] = rs;
    if (d == 3)
    {
      std::vector<Mat> M(ns, Mat::Zero(Eigen::Index(rs), 1));
      contributions([&](size_t s, const double *Mc, int) { std::lock_guard<std::mutex> g(slotLock[s]); M[s] += Eigen::Map<const Mat>(Mc, Eigen::Index(rs), 1); });
      if (packedOut)
        emitPacked(d, rs, 1, rows, colsB, slotKey[d], [&](size_t s, double *b) { for (size_t rho = 0; rho < rs; ++rho) b[rho] = M[s](Eigen::Index(rho), 0); });
      else
      {
        S[d] = Core4(rs, rows, colsB, 1);
        for (size_t s = 0; s < ns; ++s) for (size_t rho = 0; rho < rs; ++rho)
          S[d](rho, size_t(slotKey[d][s].first), size_t(slotKey[d][s].second), 0) = M[s](Eigen::Index(rho), 0);
      }
      break;
    }
    // Y = M Phi (rows: slot, rho), range by the Gram matrix of the (small) sketch side
    const size_t L = lr[d];
    std::vector<Mat> Y(ns, Mat::Zero(Eigen::Index(rs), Eigen::Index(L)));
    auto tw = tpNow();
    contributions([&](size_t s, const double *Mc, int) {
      std::lock_guard<std::mutex> g(slotLock[s]);
      gemmCM(false, false, Eigen::Index(rs), Eigen::Index(L), Eigen::Index(Rc), 1.0, Mc, Eigen::Index(rs), Phi[d].data(), Phi[d].rows(), 1.0, Y[s].data(), Eigen::Index(rs)); });
    tpAdd(lrYWall, tw); tw = tpNow();
    Mat Yg = Mat::Zero(Eigen::Index(L), Eigen::Index(L));
    for (size_t s = 0; s < ns; ++s) Yg.selfadjointView<Eigen::Lower>().rankUpdate(Y[s].transpose());
    Yg.triangularView<Eigen::StrictlyUpper>() = Yg.transpose();
    Eigen::SelfAdjointEigenSolver<Mat> eig(Yg);
    const Eigen::VectorXd lam = eig.eigenvalues().reverse().cwiseMax(0.0);
    const double total = lam.sum(); size_t r = 0; double tail = total;
    while (r < size_t(lam.size()) && tail > tol * tol * total) { tail -= lam(Eigen::Index(r)); ++r; }
    r = std::max<size_t>(r, 1);
    if (r + 4 > L) std::cout << "explicit_S randomized rounding: sketch rank " << L << " saturated at cut " << d << " (rank " << r << ")" << std::endl;
    const Mat W = eig.eigenvectors().rowwise().reverse().leftCols(Eigen::Index(r));
    // U = Y W Lambda^{-1/2}, orthonormalized again (Gram-based range is not exactly orthonormal in floating point)
    Mat U(Eigen::Index(ns * rs), Eigen::Index(r));
    for (size_t s = 0; s < ns; ++s) U.middleRows(Eigen::Index(rs * s), Eigen::Index(rs)) = Y[s] * W;
    { Eigen::HouseholderQR<Mat> qr(U); U = qr.householderQ() * Mat::Identity(U.rows(), U.cols()); }
    if (packedOut)
      emitPacked(d, rs, r, rows, colsB, slotKey[d], [&](size_t s, double *b) {
        Eigen::Map<Mat>(b, Eigen::Index(rs), Eigen::Index(r)) = U.middleRows(Eigen::Index(rs * s), Eigen::Index(rs)); });
    else
    {
      S[d] = Core4(rs, rows, colsB, r);
      for (size_t s = 0; s < ns; ++s)
      {
        const auto Us = U.middleRows(Eigen::Index(rs * s), Eigen::Index(rs));
        for (size_t q = 0; q < r; ++q) for (size_t rho = 0; rho < rs; ++rho)
          S[d](rho, size_t(slotKey[d][s].first), size_t(slotKey[d][s].second), q) = Us(Eigen::Index(rho), Eigen::Index(q));
      }
    }
    tpAdd(lrRangeWall, tw); tw = tpNow();
    // carry U^T M, from the contributions again (per-thread accumulators, summed in thread order)
    std::vector<Mat> Ct(static_cast<size_t>(nthLR), Mat::Zero(Eigen::Index(r), Eigen::Index(Rc)));
    contributions([&](size_t s, const double *Mc, int th) {
      gemmCM(true, false, Eigen::Index(r), Eigen::Index(Rc), Eigen::Index(rs), 1.0, U.data() + Eigen::Index(rs * s), U.rows(), Mc, Eigen::Index(rs),
             1.0, Ct[size_t(th)].data(), Eigen::Index(r)); });
    Mat Cn = Ct[0]; for (size_t t = 1; t < Ct.size(); ++t) Cn += Ct[t];
    tpAdd(lrCarryWall, tw);
    C = Cn; rs = r; ra = ra1; rd = rd1; rb = rb1;
  }
  if (tpTiming && packedOut)
  {
    std::cout << "explicit_S tripleProduct packed core norms:" << std::setprecision(15);
    for (size_t d = 0; d < 4; ++d) { double q = 0; for (double v : (*packedOut)[d].blocks) q += v * v; std::cout << " " << std::sqrt(q); }
    std::cout << std::setprecision(6) << std::endl;
  }
  return S;
}

/// Run f(begin, end, part) on `parts` contiguous ranges of [0, n), one std::thread each (part 0 on the caller).
inline void splitRange(Eigen::Index n, int parts, const std::function<void(Eigen::Index, Eigen::Index, int)> &f)
{
  parts = int(std::max<Eigen::Index>(1, std::min<Eigen::Index>(parts, n)));
  if (parts == 1) { f(0, n, 0); return; }
  std::vector<std::thread> pool; std::vector<std::exception_ptr> err(parts);
  auto run = [&](int t) { try { f(n * t / parts, n * (t + 1) / parts, t); } catch (...) { err[t] = std::current_exception(); } };
  for (int t = 1; t < parts; ++t) pool.emplace_back(run, t);
  run(0); for (auto &th : pool) th.join();
  for (auto &e : err) if (e) std::rethrow_exception(e);
}

/// Threaded products for the TT-SVD unfoldings M (m x k, column-major): M M^T (split over columns), M^T M (split over
/// rows), M V (split over rows) and W^T M (split over columns).  Partial Grams are summed in a fixed order.
inline Mat gramRows(const Eigen::Map<const Mat> &M, int threads)
{
  std::vector<Mat> part(std::max(1, threads));
  splitRange(M.cols(), threads, [&](Eigen::Index b, Eigen::Index e, int t) {
    part[t] = Mat::Zero(M.rows(), M.rows()); part[t].selfadjointView<Eigen::Lower>().rankUpdate(M.middleCols(b, e - b)); });
  Mat G = Mat::Zero(M.rows(), M.rows()); for (const auto &P : part) if (P.size()) G += P;
  G.triangularView<Eigen::StrictlyUpper>() = G.transpose(); return G;
}
inline Mat gramCols(const Eigen::Map<const Mat> &M, int threads)
{
  std::vector<Mat> part(std::max(1, threads));
  splitRange(M.rows(), threads, [&](Eigen::Index b, Eigen::Index e, int t) {
    part[t] = Mat::Zero(M.cols(), M.cols()); part[t].selfadjointView<Eigen::Lower>().rankUpdate(M.middleRows(b, e - b).transpose()); });
  Mat G = Mat::Zero(M.cols(), M.cols()); for (const auto &P : part) if (P.size()) G += P;
  G.triangularView<Eigen::StrictlyUpper>() = G.transpose(); return G;
}

/// TT-SVD of a full tensor T (mode 0 fastest) with sizes n, relative tolerance tol (T is consumed).  Each unfolding is
/// truncated through the smaller of its two Gram matrices.  threads > 1: the large products are split over threads.
inline std::vector<Core3> ttSvd(std::vector<double> &T, const std::array<size_t, 4> &n, double tol, int threads = 1)
{
  double norm2 = 0; for (double v : T) norm2 += v * v;
  const double delta2 = tol * tol * norm2 / 3.0;
  std::vector<Core3> cores;
  size_t r = 1, rest = T.size();
  // the unfoldings are mapped in place (no copies of the element tensor): T for the first, then C
  std::vector<double> buffer; buffer.swap(T);
  Mat C; const double *data = buffer.data();
  for (size_t d = 0; d < 3; ++d)
  {
    rest /= n[d];
    const Eigen::Map<const Mat> M(data, Eigen::Index(r * n[d]), Eigen::Index(rest));
    Mat U; Eigen::VectorXd w; Mat nextC;
    if (M.rows() <= M.cols())
    {
      Eigen::SelfAdjointEigenSolver<Mat> es(gramRows(M, threads));
      w = es.eigenvalues().reverse().cwiseMax(0.0); U = es.eigenvectors().rowwise().reverse();
    }
    else
    {
      Eigen::SelfAdjointEigenSolver<Mat> es(gramCols(M, threads));
      w = es.eigenvalues().reverse().cwiseMax(0.0); const Mat V = es.eigenvectors().rowwise().reverse();
      U.resize(M.rows(), V.cols());
      splitRange(M.rows(), threads, [&](Eigen::Index b, Eigen::Index e, int) { U.middleRows(b, e - b).noalias() = M.middleRows(b, e - b) * V; });   // columns scaled by sigma; normalized below for the kept ones
      for (Eigen::Index q = 0; q < U.cols(); ++q) if (w(q) > 0) U.col(q) /= std::sqrt(w(q));
      nextC = w.cwiseSqrt().asDiagonal() * V.transpose();
    }
    double tail = w.sum(); Eigen::Index k = 0;
    while (k < w.size() && tail > delta2) { tail -= w(k); ++k; }
    k = std::max<Eigen::Index>(k, 1);
    Core3 core(r, n[d], size_t(k));
    for (Eigen::Index q = 0; q < k; ++q) for (size_t i = 0; i < n[d]; ++i) for (size_t a = 0; a < r; ++a)
      core(a, i, size_t(q)) = U(Eigen::Index(a + r * i), q);
    cores.push_back(core);
    Mat Cnew;    // k x rest
    if (nextC.size()) Cnew = nextC.topRows(k);
    else
    {
      Cnew.resize(k, M.cols()); const Mat Wt = U.leftCols(k).transpose();
      splitRange(M.cols(), threads, [&](Eigen::Index b, Eigen::Index e, int) { Cnew.middleCols(b, e - b).noalias() = Wt * M.middleCols(b, e - b); });
    }
    C.swap(Cnew); data = C.data();
    if (d == 0) std::vector<double>().swap(buffer);
    r = size_t(k);
  }
  Core3 last(r, n[3], 1);
  for (size_t i = 0; i < n[3]; ++i) for (size_t a = 0; a < r; ++a) last(a, i, 0) = C(Eigen::Index(a), Eigen::Index(i));
  cores.push_back(last);
  return cores;
}
} // namespace ExplicitSchurDetail

/// The symmetric part 1/2 (S + S^T) of a packed TT matrix (4 cores), exactly: bond ranks double (first core [A T]/2,
/// last core [A; T], middle cores blockdiag(A, T)).  Diagnostic for the randomized rounding, which is not transpose-
/// equivariant (CAMELLIA_EXPLICIT_S_SYMMETRIZE).
using PackedCore = boba::CoreSliceSparsity<double>;
inline std::array<PackedCore, 4> symmetrizePacked(const std::array<PackedCore, 4> &A)
{
  std::array<PackedCore, 4> out;
  for (size_t d = 0; d < 4; ++d)
  {
    const PackedCore T = boba::transpose_core_slices(A[d]);
    const auto r1 = A[d].ra1, r2 = A[d].ra2;
    const boba::index_t R1 = d == 0 ? r1 : 2 * r1, R2 = d == 3 ? r2 : 2 * r2;
    // offsets of the T block
    const boba::index_t o1 = d == 0 ? 0 : r1, o2 = d == 3 ? 0 : r2;
    std::map<std::pair<boba::index_t, boba::index_t>, std::vector<double>> acc;   // key (m, n): column-major pair order
    auto add = [&](const PackedCore &C, boba::index_t off1, boba::index_t off2, double w) {
      const size_t blk = size_t(C.ra1 * C.ra2);
      for (size_t q = 0; q < C.pairs.size(); ++q)
      {
        auto &b = acc[{C.pairs[q].second, C.pairs[q].first}];
        if (b.empty()) b.assign(size_t(R1 * R2), 0.0);
        for (boba::index_t j = 0; j < C.ra2; ++j)
          for (boba::index_t i = 0; i < C.ra1; ++i)
            b[size_t((i + off1) + R1 * (j + off2))] += w * C.blocks[q * blk + size_t(i + C.ra1 * j)];
      }
    };
    const double w = d == 0 ? 0.5 : 1.0;
    add(A[d], 0, 0, w); add(T, o1, o2, w);
    out[d].ra1 = R1; out[d].ra2 = R2; out[d].n = A[d].n; out[d].m = A[d].m;
    for (const auto &kv : acc) { out[d].pairs.push_back({kv.first.second, kv.first.first}); out[d].blocks.insert(out[d].blocks.end(), kv.second.begin(), kv.second.end()); }
  }
  return out;
}

/// y^T A x for a packed TT matrix and rank-one x, y (per-mode vectors): product over cores of sum_pairs y(n) x(m) A(:, n, m, :).
inline double packedBilinear(const std::array<PackedCore, 4> &A, const std::array<Eigen::VectorXd, 4> &y, const std::array<Eigen::VectorXd, 4> &x)
{
  Eigen::MatrixXd acc = Eigen::MatrixXd::Ones(1, 1);
  for (size_t d = 0; d < 4; ++d)
  {
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(A[d].ra1, A[d].ra2);
    const size_t blk = size_t(A[d].ra1 * A[d].ra2);
    for (size_t q = 0; q < A[d].pairs.size(); ++q)
      M += (y[d](A[d].pairs[q].first) * x[d](A[d].pairs[q].second)) * Eigen::Map<const Eigen::MatrixXd>(A[d].blocks.data() + q * blk, A[d].ra1, A[d].ra2);
    acc = acc * M;
  }
  return acc(0, 0);
}

inline BlockVector solveExplicitSchur(const System &system, const BlockVector &rhs, const std::vector<Axis> &axes,
                                      const LorentzFactors &h, double qOverM, double Ex, double By,
                                      const ExplicitSchurOptions &opt, const TestNormWeight &norm)
{
  using namespace ExplicitSchurDetail;
  using clock = std::chrono::steady_clock;
  auto seconds = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
  const auto t0 = clock::now(); const double cpu0 = ExplicitSchurDetail::cpuSeconds();
  if (!norm.separable) throw std::invalid_argument("explicit Schur complement: requires the separable (N5) test norm");
  std::array<size_t, 4> cells, nbT, nbF, nbJ, nq;
  for (size_t d = 0; d < 4; ++d)
  {
    cells[d] = axes[d].vertices.size() - 1; nq[d] = axes[d].points.size() / cells[d];
    nbT[d] = axes[d].test.cols() / cells[d]; nbF[d] = axes[d].field.cols() / cells[d]; nbJ[d] = axes[d].trace.cols() / cells[d];
  }
  const size_t nlocT = nbT[0] * nbT[1] * nbT[2] * nbT[3];
  const ElementClasses ec(axes, &norm);
  auto sep = separableGramInverseData(axes, cells, ec, nbT, norm);
  reportMemory("after N5 inverse data");
  if (norm.marching())
  {
    std::cout << "explicit_S marching test norm (variant A), theta " << norm.outflowTheta << std::endl;
    const TTMatrix &G4 = system.matrix({0, 0});
    if (G4.cores[0].sizes(3) > 0 && G4.ranks_string() != "( 1, 1, 1, 1, 1 )")   // assembled Gram present: check the inverse
      std::cout << "explicit_S marching norm: max |G_K X - I| / |I| = " << checkSeparableGramInverse(*sep, G4, cells, ec, nbT) << std::endl;
  }
  // trial blocks, in the order of system.names[1..]
  const std::array<std::string, 4> dirs = {"x", "t", "ux", "uz"};
  std::vector<TrialBlock> blocks;
  for (size_t b = 1; b < system.names.size(); ++b)
  {
    TrialBlock tb;
    if (system.names[b] == "f") tb.normal = -1;
    else if (system.names[b] == "flux_x_cathode" || system.names[b] == "flux_x_anode") tb.normal = 0;
    else { for (size_t d = 0; d < 4; ++d) if (system.names[b] == "flux_" + dirs[d]) tb.normal = int(d); }
    if (b < system.layouts.size()) { tb.exterior = system.layouts[b].exterior; tb.cellStart = system.layouts[b].cellStart; }
    for (size_t d = 0; d < 4; ++d)
    {
      if (tb.normal < 0) { tb.nLocal[d] = nbF[d]; tb.global[d] = cells[d] * nbF[d]; }
      else if (int(d) == tb.normal) { tb.nLocal[d] = 2; tb.global[d] = tb.exterior != 0 ? 1 : size_t(axes[d].faces.cols()); }
      else
      {
        tb.nLocal[d] = nbJ[d]; tb.global[d] = cells[d] * nbJ[d];
        if (!tb.cellStart[d].empty())
        { tb.global[d] = 0; for (long s : tb.cellStart[d]) if (s >= 0) tb.global[d] += nbJ[d]; }
      }
      if (tb.global[d] != system.sizes[b][d]) throw std::runtime_error("explicit Schur: trial layout mismatch for " + system.names[b]);
    }
    blocks.push_back(tb);
  }
  const size_t nt = blocks.size();
  std::vector<size_t> off(nt + 1, 0); for (size_t a = 0; a < nt; ++a) off[a + 1] = off[a] + blocks[a].localSize();
  const size_t nlocTrial = off[nt];

  // --- element B_K: field from the grouped transport factors (as structuredVaryingFieldBlock), traces from faces/mass
  const auto &profile = fieldProfile();
  auto factor = [&](size_t d, bool derivative, const Eigen::VectorXd &w) {
    const Mat &A = derivative ? axes[d].derivative : axes[d].test;
    return Mat(A.transpose() * (axes[d].weights.array() * w.array()).matrix().asDiagonal() * axes[d].field);
  };
  auto cellBlock = [&](const Mat &Q, size_t d, size_t c, size_t nr, size_t nc) { return Mat(Q.block(c * nr, c * nc, nr, nc)); };
  struct VTerm { double coefficient; Mat Q2, Q3; };
  struct Group { Mat Q0, Q1; std::vector<VTerm> terms; };
  std::vector<Group> groups(4);
  {
    const Eigen::VectorXd oX = Eigen::VectorXd::Ones(axes[0].points.size()), oT = Eigen::VectorXd::Ones(axes[1].points.size());
    const Eigen::VectorXd oUx = Eigen::VectorXd::Ones(axes[2].points.size()), oUz = Eigen::VectorXd::Ones(axes[3].points.size());
    auto prof = [&](size_t d, int field, int r) { return profile.varying() ? profile.values(axes[d].points, field, int(d), r) : Eigen::VectorXd(d == 0 ? oX : oT); };
    groups[0] = {factor(0, false, oX), factor(1, true, oT), {{1.0, factor(2, false, oUx), factor(3, false, oUz)}}};
    groups[1].Q0 = factor(0, true, oX); groups[1].Q1 = factor(1, false, oT);
    // field groups: one per (x, t) term of the field profile (rank one unless the profile is low rank)
    std::vector<VTerm> eTerms, bTerms;
    if (Ex != 0.0) eTerms.push_back({qOverM * Ex, factor(2, true, oUx), factor(3, false, oUz)});
    for (Eigen::Index k = 0; k < h.left.cols(); ++k)
    {
      const Eigen::VectorXd vx = h.left.col(k).array() * axes[2].points.array(), vz = h.right.col(k).array() * axes[3].points.array();
      groups[1].terms.push_back({1.0, factor(2, false, vx), factor(3, false, h.right.col(k))});
      if (By != 0.0)
      {
        bTerms.push_back({-qOverM * By, factor(2, true, h.left.col(k)), factor(3, false, vz)});
        bTerms.push_back({qOverM * By, factor(2, false, vx), factor(3, true, h.right.col(k))});
      }
    }
    groups.resize(2);
    for (int r = 0; r < profile.rank(0); ++r) groups.push_back({factor(0, false, prof(0, 0, r)), factor(1, false, prof(1, 0, r)), eTerms});
    for (int r = 0; r < profile.rank(1); ++r) groups.push_back({factor(0, false, prof(0, 1, r)), factor(1, false, prof(1, 1, r)), bTerms});
  }
  std::array<Mat, 4> traceMass;
  for (size_t d = 0; d < 4; ++d) traceMass[d] = axes[d].test.transpose() * axes[d].weights.asDiagonal() * axes[d].trace;
  // a flux block's element factor in its normal direction d on cell c: slot 0 the left face (vertex c), slot 1 the
  // right face (vertex c + 1), values as in Axis::faces (exterior-face blocks: -lowerEnd on cell 0, +upperEnd on the last)
  auto normalFaceFactor = [&](const TrialBlock &tb, size_t d, size_t c) {
    Mat f = Mat::Zero(nbT[d], 2);
    if (tb.exterior < 0) { if (c == 0) f.col(0) = -axes[d].lowerEnd.head(nbT[d]); return f; }
    if (tb.exterior > 0) { if (c + 1 == cells[d]) f.col(1) = axes[d].upperEnd.segment(c * nbT[d], nbT[d]); return f; }
    const Mat &F = axes[d].faces;
    if (c >= 1) f.col(0) = F.block(c * nbT[d], c - 1, nbT[d], 1);
    if (long(c) < long(F.cols())) f.col(1) = F.block(c * nbT[d], c, nbT[d], 1);
    return f;
  };
  // columns of the selected trial blocks (all if sel is empty), concatenated in block order
  // half: V^T B in factored form (V the fast-diagonalization basis shared by all elements, V^T applied to each 1D factor)
  auto elementBsel = [&](const std::array<size_t, 4> &c, const std::vector<bool> &sel, bool half = false) {
    const auto &VTc = sep->VTof(ec.xClass[c[0]] + ec.nClass * (c[2] + cells[2] * c[3]));   // per class (marching norm: reflected x)
    auto T1 = [&](size_t d, Mat M) { return half ? Mat(VTc[d] * M) : M; };
    std::vector<size_t> soff(nt + 1, 0);
    for (size_t a = 0; a < nt; ++a) soff[a + 1] = soff[a] + (sel[a] ? blocks[a].localSize() : 0);
    Mat B = Mat::Zero(nlocT, soff[nt]);
    // field: B_f = -T^T F
    Mat Bf = Mat::Zero(nlocT, nbF[0] * nbF[1] * nbF[2] * nbF[3]);
    bool needField = false; for (size_t a = 0; a < nt; ++a) if (sel[a] && blocks[a].normal < 0) needField = true;
    if (needField)
    for (const auto &g : groups)
    {
      if (g.terms.empty()) continue;
      Mat V;
      for (const auto &t : g.terms)
      {
        Mat term = (-t.coefficient) * kron(T1(3, cellBlock(t.Q3, 3, c[3], nbT[3], nbF[3])), T1(2, cellBlock(t.Q2, 2, c[2], nbT[2], nbF[2])));
        if (V.size() == 0) V = term; else V += term;
      }
      Bf += kron(V, kron(T1(1, cellBlock(g.Q1, 1, c[1], nbT[1], nbF[1])), T1(0, cellBlock(g.Q0, 0, c[0], nbT[0], nbF[0]))));
    }
    for (size_t a = 0; a < nt; ++a)
    {
      if (!sel[a]) continue;
      if (blocks[a].normal < 0) { B.middleCols(soff[a], blocks[a].localSize()) = Bf; continue; }
      const size_t nd = size_t(blocks[a].normal);
      std::array<Mat, 4> f;
      for (size_t d = 0; d < 4; ++d)
      {
        if (d == nd) f[d] = normalFaceFactor(blocks[a], d, c[d]);
        else f[d] = cellBlock(traceMass[d], d, c[d], nbT[d], nbJ[d]);
        f[d] = T1(d, f[d]);
      }
      B.middleCols(soff[a], blocks[a].localSize()) = kron(f[3], kron(f[2], kron(f[1], f[0])));
    }
    return B;
  };
  const std::vector<bool> allBlocks(nt, true);
  auto elementB = [&](const std::array<size_t, 4> &c) { return elementBsel(c, allBlocks); };
  auto classOf = [&](const std::array<size_t, 4> &c) { return ec.xClass[c[0]] + ec.nClass * (c[2] + cells[2] * c[3]); };
  auto forEachElement = [&](const std::function<void(const std::array<size_t, 4> &)> &f) {
    for (size_t c3 = 0; c3 < cells[3]; ++c3) for (size_t c2 = 0; c2 < cells[2]; ++c2)
      for (size_t c1 = 0; c1 < cells[1]; ++c1) for (size_t c0 = 0; c0 < cells[0]; ++c0) f({c0, c1, c2, c3});
  };
  const int nThreads = std::max(1, opt.threads > 0 ? opt.threads
                                   : (std::getenv("CAMELLIA_EXPLICIT_S_THREADS") ? std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_THREADS")) : 1));
  std::cout << "explicit_S setup threads " << nThreads << std::endl;
  // run f(i, thread) for i in [0, n) on nThreads threads (dynamic chunks of `chunk`); exceptions rethrown
  auto parallelFor = [&](size_t n, size_t chunk, const std::function<void(size_t, int)> &f) {
    if (nThreads == 1 || n <= 1) { for (size_t i = 0; i < n; ++i) f(i, 0); return; }
    std::atomic<size_t> next{0}; std::vector<std::exception_ptr> err(nThreads);
    auto work = [&](int t) {
      try { for (size_t i0; (i0 = next.fetch_add(chunk)) < n;) for (size_t i = i0; i < std::min(n, i0 + chunk); ++i) f(i, t); }
      catch (...) { err[t] = std::current_exception(); next = n; }
    };
    std::vector<std::thread> pool; for (int t = 1; t < nThreads; ++t) pool.emplace_back(work, t);
    work(0); for (auto &th : pool) th.join();
    for (auto &e : err) if (e) std::rethrow_exception(e);
  };
  auto elementOf = [&](size_t lin) { std::array<size_t, 4> c; for (size_t d = 0; d < 4; ++d) { c[d] = lin % cells[d]; lin /= cells[d]; } return c; };
  auto parallelForEachElement = [&](const std::function<void(const std::array<size_t, 4> &, int)> &f) {
    parallelFor(cells[0] * cells[1] * cells[2] * cells[3], 8, [&](size_t lin, int t) { f(elementOf(lin), t); });
  };
  auto localIndex = [](const std::array<size_t, 4> &n, size_t lin) { std::array<size_t, 4> i; for (size_t d = 0; d < 4; ++d) { i[d] = lin % n[d]; lin /= n[d]; } return i; };
  const size_t nel = cells[0] * cells[1] * cells[2] * cells[3];

  // --- S blocks, in passes over block pairs (memory), with the exact diagonal on the way
  std::vector<std::vector<TTMatrix>> S(nt, std::vector<TTMatrix>(nt));
  std::vector<Eigen::VectorXd> diag(nt);
  std::vector<size_t> fullSize(nt);
  for (size_t a = 0; a < nt; ++a) { fullSize[a] = 1; for (size_t d = 0; d < 4; ++d) fullSize[a] *= blocks[a].global[d]; diag[a] = Eigen::VectorXd::Zero(fullSize[a]); }
  auto globalLinear = [&](size_t a, const std::array<size_t, 4> &c, const std::array<size_t, 4> &i) -> long {
    long g = 0, stride = 1;
    for (size_t d = 0; d < 4; ++d) { const long k = blocks[a].index(d, c[d], i[d], cells[d]); if (k < 0) return -1; g += k * stride; stride *= long(blocks[a].global[d]); }
    return g;
  };

  // --- full vectors <-> four-mode TT
  auto toFull = [&](const TTVector &v) {
    auto full = v.decompress(); auto in = full.const_view();
    const size_t n0 = v.sizes(0), n1 = v.sizes(1), n2 = v.sizes(2), n3 = v.sizes(3);
    Eigen::VectorXd out(n0 * n1 * n2 * n3);
    for (size_t i3 = 0; i3 < n3; ++i3) for (size_t i2 = 0; i2 < n2; ++i2) for (size_t i1 = 0; i1 < n1; ++i1) for (size_t i0 = 0; i0 < n0; ++i0)
      out(i0 + n0 * (i1 + n1 * (i2 + n2 * i3))) = in({i0, i1, i2, i3});
    return out;
  };
  auto toTT = [&](const Eigen::VectorXd &x, const Sizes &n, double tol) {
    host_tensor<4> t(n); auto out = t.view();
    for (size_t i3 = 0; i3 < n[3]; ++i3) for (size_t i2 = 0; i2 < n[2]; ++i2) for (size_t i1 = 0; i1 < n[1]; ++i1) for (size_t i0 = 0; i0 < n[0]; ++i0)
      out({i0, i1, i2, i3}) = x(i0 + n[0] * (i1 + n[1] * (i2 + n[2] * i3)));
    TTVector r(n); r.svd_tolerance_relative = tol; r.svd_tolerance_absolute = 0.0; r.compress(t); return r;
  };
  // element-local gather / scatter of test and trial vectors (four-mode linear index, mode 0 fastest)
  auto testIndex = [&](const std::array<size_t, 4> &c, size_t il) {
    const auto i = localIndex(nbT, il); size_t g = 0, stride = 1;
    for (size_t d = 0; d < 4; ++d) { g += (c[d] * nbT[d] + i[d]) * stride; stride *= cells[d] * nbT[d]; }
    return g;
  };
  const Eigen::VectorXd lFull = toFull(rhs(0));
  // c = B^T G^{-1} l and the exact Jacobi diagonal of S, element-locally
  std::vector<Eigen::VectorXd> cFull(nt);
  const auto tRhs = clock::now(); const double cpuRhs = cpuSeconds();
  std::cout << "explicit_S setup before the element loops " << seconds(t0) << " s" << std::endl;
  for (size_t a = 0; a < nt; ++a) cFull[a] = Eigen::VectorXd::Zero(fullSize[a]);
  // Fast rhs (11-26 audit B.1): after a slab's first solve, keep that solve's scaling P and form c = B^T G^{-1} l with
  // the sum-factorized element apply (G^{-1} by fast diagonalization, B^T in factored form) instead of the dense
  // element matrices Z = D^1/2 V^T B, which are needed only for the exact Jacobi diagonal.  The diagonal is still
  // computed on a slab's first solve, on a retry, and for the options that read it.  CAMELLIA_EXPLICIT_S_FAST_RHS=0: off.
  const bool fastRhs = opt.sCache && opt.previousChange >= 0 && opt.sCache->pfAll.size() == nt
                       && !(std::getenv("CAMELLIA_EXPLICIT_S_FAST_RHS") && std::string(std::getenv("CAMELLIA_EXPLICIT_S_FAST_RHS")) == "0")
                       && !std::getenv("CAMELLIA_EXPLICIT_S_SCALING_RATIO_TOL") && !std::getenv("CAMELLIA_EXPLICIT_S_SCALING_LANCZOS");
  bool diagValid = !fastRhs;
  if (fastRhs)
  {
    std::vector<std::vector<Mat>> Vg0(groups.size());
    for (size_t g = 0; g < groups.size(); ++g)
    {
      if (groups[g].terms.empty()) continue;
      Vg0[g].resize(cells[2] * cells[3]);
      for (size_t j = 0; j < cells[3]; ++j)
        for (size_t i = 0; i < cells[2]; ++i)
        {
          Mat V;
          for (const auto &t : groups[g].terms)
          {
            Mat term = (-t.coefficient) * kron(cellBlock(t.Q3, 3, j, nbT[3], nbF[3]), cellBlock(t.Q2, 2, i, nbT[2], nbF[2]));
            if (V.size() == 0) V = term; else V += term;
          }
          Vg0[g][i + cells[2] * j] = V;
        }
    }
    const Eigen::Index nT01 = Eigen::Index(nbT[0] * nbT[1]), nT23 = Eigen::Index(nbT[2] * nbT[3]);
    const Eigen::Index nF01 = Eigen::Index(nbF[0] * nbF[1]), nF23 = Eigen::Index(nbF[2] * nbF[3]);
    std::vector<std::vector<Eigen::VectorXd>> cT(nThreads);
    for (int t = 1; t < nThreads; ++t) for (size_t a = 0; a < nt; ++a) cT[t].push_back(Eigen::VectorXd::Zero(fullSize[a]));
    parallelForEachElement([&](const std::array<size_t, 4> &c, int t) {
      auto &cAcc = t == 0 ? cFull : cT[t];
      Eigen::VectorXd lK(nlocT); for (size_t il = 0; il < nlocT; ++il) lK(il) = lFull(testIndex(c, il));
      const Eigen::VectorXd w = separableGramSolve(*sep, classOf(c), Mat(lK));
      for (size_t a = 0; a < nt; ++a)
      {
        Eigen::VectorXd y;
        if (blocks[a].normal < 0)
        {
          Eigen::Map<const Mat> W(w.data(), nT01, nT23); Mat Y = Mat::Zero(nF01, nF23);
          for (size_t g = 0; g < groups.size(); ++g)
          {
            if (groups[g].terms.empty()) continue;
            const Mat XT = kron(cellBlock(groups[g].Q1, 1, c[1], nbT[1], nbF[1]), cellBlock(groups[g].Q0, 0, c[0], nbT[0], nbF[0]));
            Y.noalias() += XT.transpose() * W * Vg0[g][c[2] + cells[2] * c[3]];
          }
          y = Eigen::Map<const Eigen::VectorXd>(Y.data(), Y.size());
        }
        else
        {
          const size_t nd = size_t(blocks[a].normal); std::array<Mat, 4> f;
          for (size_t d = 0; d < 4; ++d)
            f[d] = d == nd ? Mat(normalFaceFactor(blocks[a], d, c[d]).transpose()) : Mat(cellBlock(traceMass[d], d, c[d], nbT[d], nbJ[d]).transpose());
          y = kroneckerApply(f, Mat(w));
        }
        for (size_t il = 0; il < blocks[a].localSize(); ++il)
        {
          const long g = globalLinear(a, c, localIndex(blocks[a].nLocal, il));
          if (g >= 0) cAcc[a](g) += y(Eigen::Index(il));
        }
      }
    });
    for (int t = 1; t < nThreads; ++t) for (size_t a = 0; a < nt; ++a) cFull[a] += cT[t][a];
  }
  // CAMELLIA_EXPLICIT_S_FAST_RHS_CHECK=1: also run the dense loop and report the difference of the two c's
  const bool checkFast = fastRhs && std::getenv("CAMELLIA_EXPLICIT_S_FAST_RHS_CHECK") != nullptr;
  std::vector<Eigen::VectorXd> cFast;
  if (checkFast) { cFast = cFull; for (size_t a = 0; a < nt; ++a) cFull[a].setZero(); }
  if (!fastRhs || checkFast)
  {
  // trace dofs are shared by neighbouring elements: per-thread accumulators (thread 0 writes cFull, diag directly)
  std::vector<std::vector<Eigen::VectorXd>> cT(nThreads), dT(nThreads);
  for (int t = 1; t < nThreads; ++t)
    for (size_t a = 0; a < nt; ++a) { cT[t].push_back(Eigen::VectorXd::Zero(fullSize[a])); dT[t].push_back(Eigen::VectorXd::Zero(fullSize[a])); }
  parallelForEachElement([&](const std::array<size_t, 4> &c, int t) {
    auto &cAcc = t == 0 ? cFull : cT[t]; auto &dAcc = t == 0 ? diag : dT[t];
    Eigen::VectorXd lK(nlocT); for (size_t il = 0; il < nlocT; ++il) lK(il) = lFull(testIndex(c, il));
    // G_K^-1 = V D V^T: with Z = D^1/2 V^T B and z = D^1/2 V^T l, c_K = Z^T z and diag(S_K) = |Z e_j|^2
    const Eigen::ArrayXd sqrtD = sep->diagonal[classOf(c)].array().sqrt();
    const Mat Z = sqrtD.matrix().asDiagonal() * elementBsel(c, allBlocks, true);
    const Eigen::VectorXd z = sqrtD.matrix().asDiagonal() * kroneckerApply(sep->VTof(classOf(c)), Mat(lK));
    const Eigen::VectorXd cK = Z.transpose() * z;
    const Eigen::VectorXd dK = Z.colwise().squaredNorm().transpose();
    for (size_t a = 0; a < nt; ++a)
      for (size_t il = 0; il < blocks[a].localSize(); ++il)
      {
        const long g = globalLinear(a, c, localIndex(blocks[a].nLocal, il));
        if (g >= 0) { cAcc[a](g) += cK(off[a] + il); dAcc[a](g) += dK(off[a] + il); }
      }
  });
  for (int t = 1; t < nThreads; ++t) for (size_t a = 0; a < nt; ++a) { cFull[a] += cT[t][a]; diag[a] += dT[t][a]; }
  std::vector<std::vector<Eigen::VectorXd>>().swap(cT); std::vector<std::vector<Eigen::VectorXd>>().swap(dT);
  }
  if (checkFast)
  {
    double num = 0, den = 0;
    for (size_t a = 0; a < nt; ++a) { num += (cFast[a] - cFull[a]).squaredNorm(); den += cFull[a].squaredNorm(); }
    std::cout << "explicit_S fast rhs check: |c_fast - c_dense| / |c_dense| = " << std::sqrt(num / std::max(1e-300, den)) << std::endl;
  }
  std::cout << "explicit_S " << (fastRhs ? "rhs (sum-factorized, cached scaling)" : "rhs + jacobi element loop") << " " << seconds(tRhs)
            << " s cpu " << cpuSeconds() - cpuRhs << " s" << std::endl;
  reportMemory("after rhs + jacobi");
  // --- scaling P ~ D^{-1/2} (rank-one Kronecker fit of log d over the four modes), S~ = P S P
  std::vector<std::array<Eigen::VectorXd, 4>> pf(nt);
  if (fastRhs) pf = opt.sCache->pfAll;
  else
  for (size_t a = 0; a < nt; ++a)
  {
    std::array<size_t, 4> n = blocks[a].global; std::array<size_t, 4> stride{1, n[0], n[0] * n[1], n[0] * n[1] * n[2]};
    const Eigen::ArrayXd L = diag[a].array().max(1e-300).log(); const double mean = L.mean();
    for (size_t d = 0; d < 4; ++d)
    {
      Eigen::VectorXd e = Eigen::VectorXd::Zero(n[d]);
      for (Eigen::Index g = 0; g < L.size(); ++g) e((size_t(g) / stride[d]) % n[d]) += L(g);
      e = e / double(L.size() / n[d]) - Eigen::VectorXd::Constant(n[d], mean);
      pf[a][d] = (-0.5 * (e.array() + mean / 4.0)).exp().matrix();
    }
  }
  if (opt.sCache && !fastRhs) opt.sCache->pfAll = pf;
  // --- S~ reuse (CAMELLIA_EXPLICIT_S_REUSE_TOL=<tol>, default 0.15; 0: off): reuse the f-f and f-trace pairs and their
  // scaling from an earlier substep if the fixed-point changes of f since they were built (previousChange, summed) stay
  // below tol, the last solve on a reused S~ needed no correction pass, and the S tolerance is the same (not a retry).
  // Safe: the residual, the staged test and the correction passes use the exact matrix-free S~ with the current fields,
  // so a stale S~ costs at most correction passes (and the next substep rebuilds).  The f scaling must be the one the
  // cached pairs were built with (the rhs, the exact apply and the unscaling all use pf).
  // Not the change of f's Jacobi diagonal: it is dominated by the field-independent transport and mass parts and moved
  // 0.2% when the fields went from rank 1 to rank 8 (11-23: the reused S~ then gave |r~|/|c~| = 2.7, a failed solve and a
  // retry costing ~1000 s).  Mac p = 4 L1: reuse after rel_change <= 0.13 needed no pass; after 0.33, two passes.
  // With tol 0.15 (11-23, 16 threads, 2 slabs): 37 min vs 47 without, substeps 4/5-7 of each slab reused, 0 passes.
  size_t fBlock = nt;
  for (size_t a = 0; a < nt; ++a) if (blocks[a].normal < 0) fBlock = a;
  const double reuseTol = std::getenv("CAMELLIA_EXPLICIT_S_REUSE_TOL") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_REUSE_TOL")) : 0.15;
  bool reuseF = false;
  if (reuseTol > 0 && opt.sCache && fBlock < nt)
  {
    auto &C = *opt.sCache;
    const bool shapeOK = C.fDiag.size() == diag[fBlock].size() && C.fBuild >= 0 && !C.fPacked.empty() && C.fSTolerance == opt.sTolerance;
    const double change = opt.previousChange >= 0 ? C.fChange + opt.previousChange : -1.0;
    const bool lastReuseClean = C.fBuild == 0 || C.lastPasses == 0;
    // CAMELLIA_EXPLICIT_S_REUSE_FIELD_TOL (default 0.01; 0: off): also reuse when the fields moved less than this since
    // the build, which covers a slab's first substeps (from the previous slab's last build)
    const double fieldTol = std::getenv("CAMELLIA_EXPLICIT_S_REUSE_FIELD_TOL") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_REUSE_FIELD_TOL")) : 0.01;
    const bool byChange = change >= 0 && change < reuseTol;
    const bool byField = fieldTol > 0 && opt.fieldChange >= 0 && opt.fieldChange < fieldTol;
    reuseF = shapeOK && lastReuseClean && (byChange || byField);
    const double diagChange = diagValid && C.fDiag.size() == diag[fBlock].size() ? (diag[fBlock] - C.fDiag).norm() / std::max(1e-300, C.fDiag.norm()) : -1.0;
    std::cout << "explicit_S reuse: f change since build " << change << " (tol " << reuseTol << "), field change " << opt.fieldChange
              << " (tol " << fieldTol << "; diagonal change " << diagChange
              << "), last solve " << (C.fBuild < 0 ? std::string("none") : (C.fBuild == 0 ? std::string("built") : "reused " + std::to_string(C.fBuild) + "x"))
              << ", passes " << C.lastPasses << (shapeOK ? "" : ", no matching cache") << " -> " << (reuseF ? "REUSE f pairs" : "rebuild f pairs") << std::endl;
    if (reuseF) { pf[fBlock] = C.fScaling; if (change >= 0) C.fChange = change; }
  }
  // CAMELLIA_EXPLICIT_S_SCALING_RATIO_TOL=<tol>: refine the rank-one scaling by a TT fit R_a of the O(1) ratio
  // d^-1/2 / (rank-one scaling) at relative tolerance tol, so P_a = (rank-one) o R_a ~ d^-1/2 entrywise (11-21: at
  // tol 0.1, ranks <= 6, ~95% of exact Jacobi's kappa reduction).  Off (R = 1) by default.
  const double ratioTol = std::getenv("CAMELLIA_EXPLICIT_S_SCALING_RATIO_TOL") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_SCALING_RATIO_TOL")) : 0.0;
  if (ratioTol > 0 && reuseF) { std::cout << "explicit_S reuse: off with the ratio scaling" << std::endl; reuseF = false; }
  std::vector<Eigen::VectorXd> rFull(nt);
  std::vector<TTVector> rTT(nt);
  if (ratioTol > 0)
  {
    const auto tr = clock::now(); std::ostringstream rk;
    for (size_t a = 0; a < nt; ++a)
    {
      const auto &n = blocks[a].global;
      Eigen::VectorXd q(static_cast<Eigen::Index>(fullSize[a]));
      for (size_t g = 0; g < fullSize[a]; ++g)
      {
        size_t h = g; double pv = 1; for (size_t d = 0; d < 4; ++d) { pv *= pf[a][d](h % n[d]); h /= n[d]; }
        const double dg = diag[a](Eigen::Index(g));
        q(Eigen::Index(g)) = (dg > 0 && pv > 0) ? 1.0 / (pv * std::sqrt(dg)) : 1.0;
      }
      Sizes nn; for (size_t d = 0; d < 4; ++d) nn[d] = n[d];
      rTT[a] = toTT(q, nn, ratioTol);
      rFull[a] = toFull(rTT[a]);
      rk << (a ? " " : "") << rTT[a].ranks_string() << " min|R| " << rFull[a].cwiseAbs().minCoeff();
    }
    std::cout << "explicit_S scaling ratio fit at " << ratioTol << ": " << rk.str() << " (" << seconds(tr) << " s)" << std::endl;
  }
  // the scaling's ratio factor at global (block-linear) index g of block a
  auto rAt = [&](size_t a, long g) { return ratioTol > 0 && g >= 0 ? rFull[a](Eigen::Index(g)) : 1.0; };
  auto scaleMatrix = [&](const TTMatrix &M, size_t a, size_t b) {
    TTMatrix R = M;
    for (size_t d = 0; d < 4; ++d)
    {
      auto v = R.cores[d].view(); const size_t r0 = R.cores[d].sizes(0), nr = R.cores[d].sizes(1), nc = R.cores[d].sizes(2), r1 = R.cores[d].sizes(3);
      for (size_t r = 0; r < r1; ++r) for (size_t j = 0; j < nc; ++j) for (size_t i = 0; i < nr; ++i) for (size_t l = 0; l < r0; ++l)
        v({l, i, j, r}) *= pf[a][d](i) * pf[b][d](j);
    }
    return R;
  };
  auto scaleVector = [&](const TTVector &x, size_t a) {
    TTVector y = x;
    for (size_t d = 0; d < 4; ++d)
    {
      auto v = y.cores[d].view(); const size_t r0 = y.cores[d].sizes(0), n = y.cores[d].sizes(1), r1 = y.cores[d].sizes(2);
      for (size_t r = 0; r < r1; ++r) for (size_t i = 0; i < n; ++i) for (size_t l = 0; l < r0; ++l) v({l, i, r}) *= pf[a][d](i);
    }
    if (ratioTol > 0)
    {
      Sizes nn; for (size_t d = 0; d < 4; ++d) nn[d] = y.sizes(d);
      y = toTT(Eigen::VectorXd(toFull(y).cwiseProduct(rFull[a])), nn, 1e-12);
    }
    return y;
  };
  std::vector<std::pair<size_t, size_t>> pairs;
  for (size_t a = 0; a < nt; ++a) for (size_t b = a; b < nt; ++b) pairs.push_back({a, b});
  // --- S~ by TT arithmetic (CAMELLIA_EXPLICIT_S_BUILD=tt; =compare builds both and reports the difference):
  //   S~_ab = P_a B_a^T V D V^T B_b P_b = (V^T B_a P_a)^T diag(D) (V^T B_b P_b),
  // B_a the System's exact TT blocks, V^T applied per cell to the test index, D (G^-1 = V D V^T per element class) a TT
  // vector over the test dofs, one zip-up per block pair.  No element blocks.
  const char *buildEnv = std::getenv("CAMELLIA_EXPLICIT_S_BUILD");
  const std::string buildMode = buildEnv ? buildEnv : "dense";
  std::vector<std::vector<TTMatrix>> Stt(nt, std::vector<TTMatrix>(nt));
  // CAMELLIA_EXPLICIT_S_PACKED (with the tt build and the amen solver): S~ stored as its cores' nonzero slices only
  // (boba::CoreSliceSparsity, column-major, contiguous blocks), handed to BoBa's block AMEn as its packed operator;
  // the TT matrices in the system are rank-one zero placeholders that carry the mode sizes.
  const bool packedMode = std::getenv("CAMELLIA_EXPLICIT_S_PACKED") != nullptr && buildMode == "tt";
  if (packedMode && opt.solver != "amen") throw std::invalid_argument("CAMELLIA_EXPLICIT_S_PACKED needs the amen solver");
  std::vector<std::vector<std::vector<boba::CoreSliceSparsity<double>>>> packedS(nt, std::vector<std::vector<boba::CoreSliceSparsity<double>>>(nt));
  double packedBytes = 0;
  auto placeholderTT = [&](const Sizes &rows, const Sizes &cols) {
    TTMatrix M(rows, cols);
    for (size_t d = 0; d < 4; ++d) { M.cores[d].resize({1, rows[d], cols[d], 1}); M.cores[d].fill_with_zeros(); }
    return M;
  };
  // the trace-trace S~ cache (ExplicitSchurOptions::sCache): key on what those blocks depend on
  const bool useSCache = opt.sCache && (buildMode == "dense" || buildMode == "tt") && norm.separable
                         && std::getenv("PLANAR_MITL_TT_NO_S_CACHE") == nullptr;
  if (useSCache)
  {
    std::ostringstream k; k << std::setprecision(17) << buildMode << (packedMode ? "+packed" : "") << '|' << opt.sTolerance << '|' << norm.alpha
                            << ',' << norm.meshScale << ',' << norm.transportScale << ',' << norm.c << ',' << norm.accelerationBounds[0]
                            << ',' << norm.accelerationBounds[1] << ",theta=" << norm.outflowTheta;
    for (const char *e : {"CAMELLIA_EXPLICIT_S_DTOL", "CAMELLIA_EXPLICIT_S_BTOL", "CAMELLIA_EXPLICIT_S_ZTOL", "CAMELLIA_EXPLICIT_S_SKETCH", "CAMELLIA_EXPLICIT_S_SKETCH_OVERSAMPLE", "CAMELLIA_EXPLICIT_S_ZIPUP", "CAMELLIA_EXPLICIT_S_SYMMETRIZE", "CAMELLIA_EXPLICIT_S_SCALING_RATIO_TOL"})
      k << '|' << e << '=' << (std::getenv(e) ? std::getenv(e) : "");
    for (size_t b = 0; b < system.names.size(); ++b) { k << '|' << system.names[b]; for (size_t d = 0; d < 4; ++d) k << ',' << system.sizes[b][d]; }
    for (size_t d = 0; d < 4; ++d)
    {
      k << "|a" << d << ':' << axes[d].points.size() << ',' << nbT[d] << ',' << nbF[d] << ',' << nbJ[d];
      // vertices relative to the first, as fractions of the axis span rounded to 1e-9, and the span to 12 digits:
      // t0 + dt differs from slab to slab in the last bits, and the raw differences at 17 digits changed the key at
      // the start of 20 of 25 slabs (clearing the trace-trace blocks and the reusable f pairs; 11-26 audit B.2)
      const double span = axes[d].vertices.back() - axes[d].vertices.front();
      k << std::setprecision(12) << ",span" << span << std::setprecision(17);
      for (double v : axes[d].vertices) k << ',' << std::llround(1e9 * (v - axes[d].vertices.front()) / span);
    }
    if (opt.sCache->key != k.str())
    { opt.sCache->blocks.clear(); opt.sCache->packed.clear(); opt.sCache->fPacked.clear(); opt.sCache->fBuild = -1; opt.sCache->dTT.reset(); opt.sCache->key = k.str(); }
  }
  auto cachedTracePair = [&](size_t a, size_t b) {
    return useSCache && blocks[a].normal >= 0 && blocks[b].normal >= 0;
  };
  // CAMELLIA_EXPLICIT_S_FULL_PCG=1: the solve is full-vector PCG with the exact matrix-free operator (see the solve
  // below); no S~ is built
  const bool fullPCG = std::getenv("CAMELLIA_EXPLICIT_S_FULL_PCG") && std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_FULL_PCG")) != 0;
  if (fullPCG && opt.solver != "amen") throw std::invalid_argument("CAMELLIA_EXPLICIT_S_FULL_PCG runs in the amen solver's place (--explicitSchurSolver=amen)");
  if (fullPCG) std::cout << "explicit_S full-vector PCG: no S~ build" << std::endl;
  if (opt.sCache && diagValid) opt.sCache->diagAll = diag;
  if (!fullPCG && (buildMode == "tt" || buildMode == "compare"))
  {
    const auto tb0 = clock::now(); const double cpuB = ExplicitSchurDetail::cpuSeconds();
    const Sizes tsz = system.sizes[0];
    const double dTol = std::getenv("CAMELLIA_EXPLICIT_S_DTOL") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_DTOL")) : 1e-2 * opt.sTolerance;
    TTVector dTT; std::array<Eigen::VectorXd, 4> wf;
    if (useSCache && opt.sCache->dTT) { dTT = *opt.sCache->dTT; wf = opt.sCache->dW; std::cout << "explicit_S tt-build D from the S cache" << std::endl; }
    else
    {
    Eigen::VectorXd dFull(tsz[0] * tsz[1] * tsz[2] * tsz[3]);
    forEachElement([&](const std::array<size_t, 4> &c) {
      const Eigen::VectorXd &dK = sep->diagonal[classOf(c)];
      for (size_t il = 0; il < nlocT; ++il) dFull(testIndex(c, il)) = dK(il);
    });
    // D spans orders of magnitude over a graded mesh: compress D w, w a rank-one Kronecker fit of 1/D (log-mean per
    // mode index), so the truncation sees O(1) entries everywhere; fold 1/w back into the cores (exact, rank one)
    {
      const Eigen::ArrayXd L = dFull.array().max(1e-300).log(); const double mean = L.mean();
      std::array<size_t, 4> stride{1, tsz[0], tsz[0] * tsz[1], tsz[0] * tsz[1] * tsz[2]};
      for (size_t d = 0; d < 4; ++d)
      {
        Eigen::VectorXd e = Eigen::VectorXd::Zero(tsz[d]);
        for (Eigen::Index g = 0; g < L.size(); ++g) e((size_t(g) / stride[d]) % tsz[d]) += L(g);
        e = e / double(L.size() / tsz[d]) - Eigen::VectorXd::Constant(tsz[d], mean);
        wf[d] = (-(e.array() + mean / 4.0)).exp().matrix();
      }
      for (Eigen::Index g = 0; g < dFull.size(); ++g)
      { double w = 1; size_t q = size_t(g); for (size_t d = 0; d < 4; ++d) { w *= wf[d](q % tsz[d]); q /= tsz[d]; } dFull(g) *= w; }
    }
    dTT = toTT(dFull, tsz, dTol);
    Eigen::VectorXd().swap(dFull);
    std::cout << "explicit_S tt-build D ranks (" << dTol << ")=" << dTT.ranks_string() << " (" << seconds(tb0) << " s)" << std::endl;
      if (useSCache) { opt.sCache->dTT = std::make_shared<TTVector>(dTT); opt.sCache->dW = wf; }
    }
    std::array<Core3, 4> Dc;
    for (size_t d = 0; d < 4; ++d)
    {
      const size_t r0 = dTT.cores[d].sizes(0), n = dTT.cores[d].sizes(1), r1 = dTT.cores[d].sizes(2);
      Dc[d] = Core3(r0, n, r1); auto v = dTT.cores[d].const_view();
      for (size_t r = 0; r < r1; ++r) for (size_t i = 0; i < n; ++i) for (size_t l = 0; l < r0; ++l) Dc[d](l, i, r) = v({l, i, r}) / wf[d](i);
    }
    // VB_a = (I (x) V^T) B_a P_a, core by core
    std::vector<std::array<Core4, 4>> VB(nt);
    for (size_t a = 0; a < nt; ++a)
    {
      TTMatrix Bm = system.matrix({0, a + 1});
      const double bTol = std::getenv("CAMELLIA_EXPLICIT_S_BTOL") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_BTOL")) : dTol;
      if (norm.marching())
      {
        // u_x < 0 cells use the reflected x basis, V_-^T = V^T R: apply (R_x (x) I (x) Pi_- (x) I + I (x) I (x) Pi_+ (x) I)
        // to B's test side (TT rank 2), then the shared V^T below
        const auto sgn = uxCellSigns(axes[2].vertices);
        std::array<Mat, 4> fm, fp;
        for (size_t d = 0; d < 4; ++d) { fm[d] = Mat::Identity(cells[d] * nbT[d], cells[d] * nbT[d]); fp[d] = fm[d]; }
        for (size_t cx = 0; cx < cells[0]; ++cx) fm[0].block(cx * nbT[0], cx * nbT[0], nbT[0], nbT[0]) = sep->Rx;
        for (size_t i = 0; i < cells[2]; ++i)
        {
          (sgn[i] < 0 ? fp : fm)[2].block(i * nbT[2], i * nbT[2], nbT[2], nbT[2]).setZero();
        }
        auto ttm = [&](const std::array<Mat, 4> &f) {
          boba::Array<host_matrix, 4> g; for (size_t d = 0; d < 4; ++d) g[d] = hostMatrix(f[d]);
          return boba::make_ttm_from_matrices<4, host_space, double>(g);
        };
        TTMatrix Rop = ttm(fm); Rop += ttm(fp);
        Bm = Rop * Bm;
      }
      if (ratioTol > 0)
      {
        // the ratio factor of the scaling as a diagonal TT matrix on B's trial side (rank of R_a)
        const auto &rv = rTT[a];
        Sizes nn; for (size_t d = 0; d < 4; ++d) nn[d] = rv.sizes(d);
        TTMatrix Rd(nn, nn);
        for (size_t d = 0; d < 4; ++d)
        {
          const auto &c = rv.cores[d]; const size_t r0 = c.sizes(0), n = c.sizes(1), r1 = c.sizes(2);
          Rd.cores[d].resize({r0, n, n, r1}); Rd.cores[d].fill_with_zeros(); auto v = Rd.cores[d].view(); auto w = c.const_view();
          for (size_t r = 0; r < r1; ++r) for (size_t i = 0; i < n; ++i) for (size_t l = 0; l < r0; ++l) v({l, i, i, r}) = w({l, i, r});
        }
        Bm = Bm * Rd;
      }
      DpgBoba::round(Bm, bTol);  // B enters S linearly
      for (size_t d = 0; d < 4; ++d)
      {
        const size_t r0 = Bm.cores[d].sizes(0), n = Bm.cores[d].sizes(1), m = Bm.cores[d].sizes(2), r1 = Bm.cores[d].sizes(3), nb = nbT[d];
        if (n != cells[d] * nb || m != blocks[a].global[d]) throw std::runtime_error("explicit Schur tt-build: B layout mismatch");
        Core4 C(r0, n, m, r1); auto v = Bm.cores[d].const_view(); const Mat &VT = sep->VT[d];
        for (size_t r = 0; r < r1; ++r) for (size_t j = 0; j < m; ++j)
        {
          const double pj = pf[a][d](j);
          for (size_t c = 0; c < cells[d]; ++c) for (size_t k = 0; k < nb; ++k) for (size_t l = 0; l < r0; ++l)
          {
            double acc = 0; for (size_t il = 0; il < nb; ++il) acc += VT(k, il) * v({l, c * nb + il, j, r});
            C(l, c * nb + k, j, r) = acc * pj;
          }
        }
        VB[a][d] = std::move(C);
      }
      std::cout << "explicit_S tt-build B block " << system.names[a + 1] << " ranks=" << Bm.ranks_string() << std::endl;
    }
    // CAMELLIA_EXPLICIT_S_Z_RANKS (diagnostic): TT ranks of the factor Z_a = D^{1/2} V^T B_a P_a (S~_ab = Z_a^T Z_b,
    // positive semidefinite for any truncation of Z), at a few rounding tolerances
    if (std::getenv("CAMELLIA_EXPLICIT_S_Z_RANKS"))
    {
      const auto tz = clock::now();
      Eigen::VectorXd dh(tsz[0] * tsz[1] * tsz[2] * tsz[3]);
      forEachElement([&](const std::array<size_t, 4> &c) {
        const Eigen::VectorXd &dK = sep->diagonal[classOf(c)];
        for (size_t il = 0; il < nlocT; ++il) dh(testIndex(c, il)) = std::sqrt(std::max(0.0, dK(il)));
      });
      const TTVector dhTT = toTT(dh, tsz, 1e-8);
      Eigen::VectorXd().swap(dh);
      TTMatrix Dh(tsz, tsz);
      for (size_t d = 0; d < 4; ++d)
      {
        const auto &c = dhTT.cores[d]; const size_t r0 = c.sizes(0), n = c.sizes(1), r1 = c.sizes(2);
        Dh.cores[d].resize({r0, n, n, r1}); Dh.cores[d].fill_with_zeros(); auto v = Dh.cores[d].view(); auto w = c.const_view();
        for (size_t r = 0; r < r1; ++r) for (size_t i = 0; i < n; ++i) for (size_t l = 0; l < r0; ++l) v({l, i, i, r}) = w({l, i, r});
      }
      std::cout << "explicit_S Z ranks: D^1/2 ranks (1e-8)=" << dhTT.ranks_string() << std::endl;
      for (size_t a = 0; a < nt; ++a)
      {
        Sizes cols; for (size_t d = 0; d < 4; ++d) cols[d] = blocks[a].global[d];
        TTMatrix VBm(tsz, cols);
        for (size_t d = 0; d < 4; ++d)
        {
          const Core4 &C = VB[a][d];
          VBm.cores[d].resize({C.r0, C.n, C.m, C.r1}); auto v = VBm.cores[d].view();
          for (size_t r = 0; r < C.r1; ++r) for (size_t j = 0; j < C.m; ++j) for (size_t i = 0; i < C.n; ++i) for (size_t l = 0; l < C.r0; ++l)
            v({l, i, j, r}) = C(l, i, j, r);
        }
        TTMatrix Z = Dh * VBm;
        std::cout << "explicit_S Z ranks: block " << system.names[a + 1] << " unrounded " << Z.ranks_string();
        for (double tol : {1e-3, 1e-4, 1e-5, 1e-6}) { TTMatrix Zc = Z; DpgBoba::round(Zc, tol); std::cout << " | " << tol << ": " << Zc.ranks_string(); }
        std::cout << std::endl;
      }
      std::cout << "explicit_S Z ranks: " << seconds(tz) << " s" << std::endl;
    }
    size_t ttReused = 0, fReused = 0;
    for (const auto &pr : pairs)
    {
      const size_t a = pr.first, b = pr.second; const auto tq = clock::now();
      if (cachedTracePair(a, b))
      {
        Sizes rows, cols; for (size_t d = 0; d < 4; ++d) { rows[d] = blocks[a].global[d]; cols[d] = blocks[b].global[d]; }
        if (packedMode)
        {
          const auto it = opt.sCache->packed.find(pr);
          if (it != opt.sCache->packed.end())
          {
            packedS[a][b] = it->second; Stt[a][b] = placeholderTT(rows, cols);
            for (const auto &c : it->second) packedBytes += double(c.blocks.size()) * sizeof(double);
            if (a != b)
            {
              packedS[b][a].clear();
              for (const auto &c : it->second) { packedS[b][a].push_back(boba::transpose_core_slices(c)); packedBytes += double(c.blocks.size()) * sizeof(double); }
              Stt[b][a] = placeholderTT(cols, rows);
            }
            ++ttReused; continue;
          }
        }
        else
        {
          const auto it = opt.sCache->blocks.find(pr);
          if (it != opt.sCache->blocks.end())
          {
            Stt[a][b] = it->second; if (a != b) Stt[b][a] = it->second.transpose();
            ++ttReused; continue;
          }
        }
      }
      if (packedMode && reuseF && (a == fBlock || b == fBlock))
      {
        const auto it = opt.sCache->fPacked.find(pr);
        if (it != opt.sCache->fPacked.end())
        {
          Sizes rows, cols; for (size_t d = 0; d < 4; ++d) { rows[d] = blocks[a].global[d]; cols[d] = blocks[b].global[d]; }
          packedS[a][b] = it->second; Stt[a][b] = placeholderTT(rows, cols);
          for (const auto &c : it->second) packedBytes += double(c.blocks.size()) * sizeof(double);
          if (a != b)
          {
            packedS[b][a].clear();
            for (const auto &c : it->second) { packedS[b][a].push_back(boba::transpose_core_slices(c)); packedBytes += double(c.blocks.size()) * sizeof(double); }
            Stt[b][a] = placeholderTT(cols, rows);
          }
          ++fReused; continue;
        }
      }
      std::array<size_t, 4> zr{};
      const double zTol = std::getenv("CAMELLIA_EXPLICIT_S_ZTOL") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_ZTOL")) : 0.3 * opt.sTolerance;
      // sketch size of the randomized rounding: it caps every bond rank, so a rank close to it means the truncation may
      // have been cut short (silently: the p = 4 f-f block reached 157 of 160 and missed its tolerance by 3x).  Adaptive:
      // redo the block with a 1.5x larger sketch until every bond rank r satisfies oversample * r <= ell.  A 10% margin
      // was not enough: at sketch 240 the f-f block stopped at rank 213-215 while its rank at 360 is ~250, and whether it
      // regrew depended on round-off (216 vs 215, 11-23); the under-resolved S cost a correction pass in every substep.
      // CAMELLIA_EXPLICIT_S_SKETCH_OVERSAMPLE (default 1.3; Mac 16 threads, p = 4 L1, 2 slabs, 11-23: 1.5 put f-f at sketch
      // 540, rank ~264, 106 s per build, 61 min; 1.3 kept it at 360, rank ~247, 66 s, 47 min; both 0 correction passes,
      // integrals within 0.05%).
      size_t ell = std::getenv("CAMELLIA_EXPLICIT_S_SKETCH") ? size_t(std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_SKETCH"))) : 160;
      const size_t ellMax = std::getenv("CAMELLIA_EXPLICIT_S_SKETCH_MAX") ? size_t(std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_SKETCH_MAX"))) : 2048;
      if (opt.sCache) { const auto it = opt.sCache->sketch.find(pr); if (it != opt.sCache->sketch.end()) ell = std::max(ell, it->second); }
      const double oversample = std::getenv("CAMELLIA_EXPLICIT_S_SKETCH_OVERSAMPLE") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_SKETCH_OVERSAMPLE")) : 1.3;
      auto sketchSaturated = [&](const std::array<size_t, 4> &r) {
        for (size_t d = 1; d < 4; ++d) if (oversample * double(r[d]) > double(ell)) return true;   // r[d]: the bond entering core d
        return false;
      };
      auto growSketch = [&](const std::array<size_t, 4> &r) {
        if (!sketchSaturated(r)) return false;
        std::ostringstream rs; rs << r[1] << "," << r[2] << "," << r[3];
        if (ell >= ellMax)
        {
          std::cout << "explicit_S WARNING: block " << system.names[a + 1] << "," << system.names[b + 1] << " bond ranks " << rs.str()
                    << " reach the sketch size " << ell << " (max " << ellMax << "); the compression may miss its tolerance" << std::endl;
          return false;
        }
        const size_t next = std::min(ellMax, (3 * ell + 1) / 2);
        std::cout << "explicit_S sketch: block " << system.names[a + 1] << "," << system.names[b + 1] << " bond ranks " << rs.str()
                  << " above the sketch size " << ell << " / " << oversample << "; redoing with " << next << std::endl;
        ell = next; return true;
      };
      Sizes rows, cols; for (size_t d = 0; d < 4; ++d) { rows[d] = blocks[a].global[d]; cols[d] = blocks[b].global[d]; }
      if (packedMode)
      {
        std::array<boba::CoreSliceSparsity<double>, 4> pc;
        do { pc = {}; randomizedTripleProduct(VB[a], Dc, VB[b], cells, nbT, blocks[a], blocks[b], 0.5 * opt.sTolerance, ell, nThreads, 7919u + unsigned(a * 31 + b), &zr, &pc); }
        while (growSketch(zr));
        if (opt.sCache) opt.sCache->sketch[pr] = ell;
        double bytes = 0; std::ostringstream rk; rk << "( 1";
        for (size_t d = 0; d < 4; ++d) { bytes += double(pc[d].blocks.size()) * sizeof(double); rk << ", " << pc[d].ra2; }
        rk << " )";
        if (a == b && std::getenv("CAMELLIA_EXPLICIT_S_SYMMETRIZE")) pc = symmetrizePacked(pc);
        packedS[a][b].assign(pc.begin(), pc.end());
        if (cachedTracePair(a, b)) opt.sCache->packed[pr] = packedS[a][b];
        if (reuseTol > 0 && opt.sCache && (a == fBlock || b == fBlock)) opt.sCache->fPacked[pr] = packedS[a][b];
        // opt-in dump for structure studies: <dir>/S_<row>_<col>_core<d>.bin, header int64 ra1 n m ra2 nblocks, then
        // nblocks (n, m) pairs as int64, then the blocks as doubles (ra1 x ra2 each, column-major), in pair order
        if (const char *dumpDir = std::getenv("CAMELLIA_EXPLICIT_S_DUMP_DIR"))
          for (size_t d = 0; d < 4; ++d)
          {
            const auto &c = pc[d];
            std::ofstream out(std::string(dumpDir) + "/S_" + system.names[a + 1] + "_" + system.names[b + 1] + "_core" + std::to_string(d) + ".bin", std::ios::binary);
            const std::int64_t hdr[5] = {std::int64_t(c.ra1), std::int64_t(c.n), std::int64_t(c.m), std::int64_t(c.ra2), std::int64_t(c.pairs.size())};
            out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            for (const auto &q : c.pairs) { const std::int64_t nm[2] = {std::int64_t(q.first), std::int64_t(q.second)}; out.write(reinterpret_cast<const char *>(nm), sizeof(nm)); }
            out.write(reinterpret_cast<const char *>(c.blocks.data()), std::streamsize(c.blocks.size() * sizeof(double)));
          }
        Stt[a][b] = placeholderTT(rows, cols);
        packedBytes += bytes;
        if (a != b)
        {
          for (size_t d = 0; d < 4; ++d) packedS[b][a].push_back(boba::transpose_core_slices(pc[d]));
          Stt[b][a] = placeholderTT(cols, rows);
          packedBytes += bytes;
        }
        std::cout << "explicit_S tt-build block " << system.names[a + 1] << "," << system.names[b + 1] << " ranks=" << rk.str()
                  << " packed " << bytes / 1e6 << " MB (" << seconds(tq) << " s)" << std::endl;
        continue;
      }
      std::array<Core4, 4> cores;
      if (std::getenv("CAMELLIA_EXPLICIT_S_ZIPUP")) cores = zipUpTripleProduct(VB[a], Dc, VB[b], cells, nbT, blocks[a], blocks[b], zTol, nThreads, &zr);
      else do { cores = randomizedTripleProduct(VB[a], Dc, VB[b], cells, nbT, blocks[a], blocks[b], 0.5 * opt.sTolerance, ell, nThreads, 7919u + unsigned(a * 31 + b), &zr); }
           while (growSketch(zr));
      if (opt.sCache) opt.sCache->sketch[pr] = ell;
      TTMatrix M(rows, cols);
      for (size_t d = 0; d < 4; ++d)
      {
        const Core4 &C = cores[d];
        M.cores[d].resize({C.r0, C.n, C.m, C.r1}); auto v = M.cores[d].view();
        for (size_t r = 0; r < C.r1; ++r) for (size_t j = 0; j < C.m; ++j) for (size_t i = 0; i < C.n; ++i) for (size_t l = 0; l < C.r0; ++l)
          v({l, i, j, r}) = C(l, i, j, r);
      }
      DpgBoba::round(M, opt.sTolerance);
      std::cout << "explicit_S tt-build block " << system.names[a + 1] << "," << system.names[b + 1] << " ranks=" << M.ranks_string()
                << " (zip-up " << zr[1] << "," << zr[2] << "," << zr[3] << "; " << seconds(tq) << " s)" << std::endl;
      Stt[a][b] = M;
      if (a != b) Stt[b][a] = M.transpose();
      if (cachedTracePair(a, b)) opt.sCache->blocks[pr] = M;
    }
    if (useSCache) std::cout << "explicit_S S cache (tt build): " << ttReused << " trace-trace blocks reused" << std::endl;
    if (reuseTol > 0 && opt.sCache && fBlock < nt)
    {
      auto &C = *opt.sCache;
      if (reuseF && fReused > 0) { ++C.fBuild; std::cout << "explicit_S reuse: " << fReused << " f pairs reused (built " << C.fBuild << " solves ago)" << std::endl; }
      else if (packedMode) { C.fBuild = 0; C.fScaling = pf[fBlock]; if (diagValid) C.fDiag = diag[fBlock]; C.fChange = 0; C.fSTolerance = opt.sTolerance; }
      else { C.fBuild = -1; C.fPacked.clear(); }   // reuse needs the packed build
    }
    std::cout << "explicit_S tt-build total " << seconds(tb0) << " s cpu " << ExplicitSchurDetail::cpuSeconds() - cpuB << " s" << (packedMode ? " (packed S: " + std::to_string(packedBytes / 1e9) + " GB)" : std::string()) << std::endl;
    reportMemory("after tt-build");
  }
  const double passBytes = 4.0e9;
  size_t pi = 0; int pass = 0;
  double tElements = 0, tSvd = 0, tB = 0, tG = 0, tS = 0, tScatter = 0, tTtSvd = 0;
  if (packedMode && std::getenv("CAMELLIA_EXPLICIT_S_SYM_CHECK"))
  {
    // asymmetry of the packed diagonal blocks: |y^T S x - x^T S y| / sqrt(|x^T S x| |y^T S y|), rank-one random x, y
    std::mt19937 gen(4242); std::normal_distribution<double> nd;
    for (size_t a = 0; a < nt; ++a)
    {
      std::array<PackedCore, 4> A; for (size_t d = 0; d < 4; ++d) A[d] = packedS[a][a][d];
      double worst = 0, mean = 0; const int trials = 8;
      for (int t = 0; t < trials; ++t)
      {
        std::array<Eigen::VectorXd, 4> x, y;
        for (size_t d = 0; d < 4; ++d)
        {
          x[d].resize(Eigen::Index(A[d].m)); y[d].resize(Eigen::Index(A[d].m));
          for (Eigen::Index i = 0; i < x[d].size(); ++i) { x[d](i) = nd(gen); y[d](i) = nd(gen); }
        }
        const double ysx = packedBilinear(A, y, x), xsy = packedBilinear(A, x, y);
        const double xsx = packedBilinear(A, x, x), ysy = packedBilinear(A, y, y);
        const double r = std::abs(ysx - xsy) / std::sqrt(std::abs(xsx * ysy));
        worst = std::max(worst, r); mean += r / trials;
      }
      std::cout << "explicit_S sym check block " << system.names[a + 1] << ": asymmetry mean " << mean << " max " << worst << std::endl;
    }
  }
  if (buildMode == "tt" || fullPCG) { S.swap(Stt); std::vector<std::vector<TTMatrix>>().swap(Stt); pi = pairs.size(); }
  // trace-trace blocks from the cache (see ExplicitSchurOptions::sCache); the rest are built below
  std::vector<std::pair<size_t, size_t>> buildPairs = pairs;
  if (useSCache && buildMode == "dense" && !fullPCG)
  {
    buildPairs.clear();
    size_t reused = 0;
    for (const auto &pr : pairs)
    {
      const auto it = opt.sCache->blocks.find(pr);
      if (blocks[pr.first].normal >= 0 && blocks[pr.second].normal >= 0 && it != opt.sCache->blocks.end())
      {
        S[pr.first][pr.second] = it->second;
        if (pr.first != pr.second) S[pr.second][pr.first] = it->second.transpose();
        ++reused;
      }
      else buildPairs.push_back(pr);
    }
    std::cout << "explicit_S S cache: " << reused << " trace-trace blocks reused, " << buildPairs.size() << " built" << std::endl;
  }
  while (pi < buildPairs.size())
  {
    std::vector<std::pair<size_t, size_t>> ps; double bytes = 0;
    while (pi < buildPairs.size())
    {
      const double bb = double(nel) * blocks[buildPairs[pi].first].localSize() * blocks[buildPairs[pi].second].localSize() * 8.0;
      if (!ps.empty() && bytes + bb > passBytes) break;
      ps.push_back(buildPairs[pi]); bytes += bb; ++pi;
    }
    // element tensors T_ab: mode d index m_d = c_d + cells_d (i_d + nA_d j_d), mode 0 fastest
    std::vector<std::vector<double>> T(ps.size());
    std::vector<std::array<size_t, 4>> tn(ps.size());
    for (size_t q = 0; q < ps.size(); ++q)
    {
      size_t total = 1;
      for (size_t d = 0; d < 4; ++d) { tn[q][d] = cells[d] * blocks[ps[q].first].nLocal[d] * blocks[ps[q].second].nLocal[d]; total *= tn[q][d]; }
      T[q].assign(total, 0.0);
    }
    const auto te = clock::now();
    reportMemory("pass " + std::to_string(pass) + " element tensors allocated (" + std::to_string(bytes / 1e9) + " GB)");
    // only the columns of the blocks in this pass
    std::vector<bool> sel(nt, false); for (const auto &pr : ps) { sel[pr.first] = true; sel[pr.second] = true; }
    std::vector<size_t> soff(nt + 1, 0); for (size_t a = 0; a < nt; ++a) soff[a + 1] = soff[a] + (sel[a] ? blocks[a].localSize() : 0);
    // per pair: the local part of the element-tensor index of entry (il, jl); the cell part is added per element
    std::vector<std::vector<size_t>> locIdx(ps.size());
    for (size_t q = 0; q < ps.size(); ++q)
    {
      const auto &A = blocks[ps[q].first], &Bb = blocks[ps[q].second];
      locIdx[q].resize(A.localSize() * Bb.localSize());
      for (size_t jl = 0; jl < Bb.localSize(); ++jl)
      {
        const auto j = localIndex(Bb.nLocal, jl);
        for (size_t il = 0; il < A.localSize(); ++il)
        {
          const auto i = localIndex(A.nLocal, il);
          size_t lin = 0, stride = 1;
          for (size_t d = 0; d < 4; ++d) { lin += cells[d] * (i[d] + A.nLocal[d] * j[d]) * stride; stride *= tn[q][d]; }
          locIdx[q][il + A.localSize() * jl] = lin;
        }
      }
    }
    // each element writes disjoint entries of the T[q]; per-thread timers (summed: thread-seconds)
    std::vector<std::array<double, 4>> tt(nThreads, std::array<double, 4>{0, 0, 0, 0});
    parallelForEachElement([&](const std::array<size_t, 4> &c, int th) {
      double &tB = tt[th][0], &tG = tt[th][1], &tS = tt[th][2], &tScatter = tt[th][3];
      auto tq = clock::now();
      const Mat VtB = elementBsel(c, sel, true);
      tB += seconds(tq); tq = clock::now();
      // P_K S_K P_K = Z^T Z with Z = D^{1/2} V^T B P_K (fast diagonalization G_K^-1 = V D V^T; V^T B formed factor by
      // factor in elementBsel); only the blocks of this
      // pass's pairs are formed.  The scaling lets the TT-SVD see O(1) entries on every cell (graded meshes: unscaled
      // entries span orders of magnitude, and truncation relative to the largest makes the scaled operator indefinite).
      Eigen::VectorXd pK(soff[nt]);
      for (size_t a = 0; a < nt; ++a)
        if (sel[a])
          for (size_t il = 0; il < blocks[a].localSize(); ++il)
          {
            const auto i = localIndex(blocks[a].nLocal, il); double v = 1.0; long g = 0, stride = 1;
            for (size_t d = 0; d < 4; ++d) { const long k = blocks[a].index(d, c[d], i[d], cells[d]); v = k < 0 ? 0.0 : v * pf[a][d](size_t(k)); g = k < 0 ? -1 : (g < 0 ? -1 : g + k * stride); stride *= long(blocks[a].global[d]); }
            pK(soff[a] + il) = v != 0.0 ? v * rAt(a, g) : 0.0;
          }
      const Mat Z = sep->diagonal[classOf(c)].array().sqrt().matrix().asDiagonal() * VtB * pK.asDiagonal();
      tG += seconds(tq);
      for (size_t q = 0; q < ps.size(); ++q)
      {
        tq = clock::now();
        const size_t a = ps[q].first, b = ps[q].second, na = blocks[a].localSize(), nb = blocks[b].localSize();
        Mat SKq;
        if (a == b)
        {
          SKq = Mat::Zero(na, na);
          SKq.selfadjointView<Eigen::Lower>().rankUpdate(Z.middleCols(soff[a], na).transpose());
          SKq.triangularView<Eigen::StrictlyUpper>() = SKq.transpose();
        }
        else SKq.noalias() = Z.middleCols(soff[a], na).transpose() * Z.middleCols(soff[b], nb);
        tS += seconds(tq); tq = clock::now();
        size_t base = 0, stride = 1;
        for (size_t d = 0; d < 4; ++d) { base += c[d] * stride; stride *= tn[q][d]; }
        const size_t *loc = locIdx[q].data(); const double *sk = SKq.data(); double *Tq = T[q].data();
        for (size_t k = 0; k < na * nb; ++k) Tq[base + loc[k]] = sk[k];
        tScatter += seconds(tq);
      }
    });
    for (const auto &x : tt) { tB += x[0]; tG += x[1]; tS += x[2]; tScatter += x[3]; }
    tElements += seconds(te);
    const auto ts = clock::now();
    // the TT-SVDs of the pass's pairs are independent (each consumes its own T[q])
    std::vector<std::vector<Core3>> passCores(ps.size());
    {
      auto tq = clock::now();
      if (ps.size() == 1) passCores[0] = ttSvd(T[0], tn[0], opt.sTolerance, nThreads);
      else parallelFor(ps.size(), 1, [&](size_t q, int) { passCores[q] = ttSvd(T[q], tn[q], opt.sTolerance); });
      tTtSvd += seconds(tq);
    }
    for (size_t q = 0; q < ps.size(); ++q)
    {
      const size_t a = ps[q].first, b = ps[q].second;
      const auto &A = blocks[a], &Bb = blocks[b];
      std::vector<Core3> cores; cores.swap(passCores[q]);
      Sizes rows, cols; for (size_t d = 0; d < 4; ++d) { rows[d] = A.global[d]; cols[d] = Bb.global[d]; }
      TTMatrix M(rows, cols);
      for (size_t d = 0; d < 4; ++d)
      {
        const auto &G = cores[d]; const size_t r0 = G.r0, r1 = G.r1;
        M.cores[d].resize({r0, rows[d], cols[d], r1}); M.cores[d].fill_with_zeros(); auto v = M.cores[d].view();
        for (size_t c = 0; c < cells[d]; ++c)
          for (size_t i = 0; i < A.nLocal[d]; ++i)
          {
            const long row = A.index(d, c, i, cells[d]); if (row < 0) continue;
            for (size_t j = 0; j < Bb.nLocal[d]; ++j)
            {
              const long col = Bb.index(d, c, j, cells[d]); if (col < 0) continue;
              const size_t m = c + cells[d] * (i + A.nLocal[d] * j);
              for (size_t r = 0; r < r1; ++r) for (size_t l = 0; l < r0; ++l)
                v({l, size_t(row), size_t(col), r}) += G(l, m, r);
            }
          }
      }
      DpgBoba::round(M, opt.sTolerance);
      std::cout << "explicit_S block " << system.names[a + 1] << "," << system.names[b + 1] << " ranks=" << M.ranks_string() << std::endl;
      S[a][b] = M;
      if (a != b) S[b][a] = M.transpose();
      if (cachedTracePair(a, b)) opt.sCache->blocks[{a, b}] = M;
    }
    tSvd += seconds(ts);
    reportMemory("after S pass " + std::to_string(pass));
    ++pass;
  }
  std::cout << "explicit_S assembled: " << pass << " passes, element blocks " << tElements << " s (thread-seconds: V^T B_K " << tB << ", Z = D^1/2 V^T B P " << tG << ", S_K blocks " << tS
            << ", scatter " << tScatter << "), TT-SVD + expansion " << tSvd << " s (TT-SVD " << tTtSvd << ")" << std::endl;
  if (buildMode == "compare")
  {
    // ||(S_tt - S_exact) x|| and ||(S_dense - S_exact) x||, relative to ||S_exact x||, for a few rank-one random x per
    // block pair; S_exact applied element by element (S~_K = Z_K^T Z_K, Z_K = D^1/2 V^T B_K P_K)
    auto exactApply = [&](size_t a, size_t b, const Eigen::VectorXd &xb) {
      Eigen::VectorXd y = Eigen::VectorXd::Zero(fullSize[a]);
      forEachElement([&](const std::array<size_t, 4> &c) {
        Eigen::VectorXd pK(nlocTrial);
        for (size_t q = 0; q < nt; ++q)
          for (size_t il = 0; il < blocks[q].localSize(); ++il)
          {
            const auto i = localIndex(blocks[q].nLocal, il); double v = 1.0; long g = 0, stride = 1;
            for (size_t d = 0; d < 4; ++d) { const long k = blocks[q].index(d, c[d], i[d], cells[d]); v = k < 0 ? 0.0 : v * pf[q][d](size_t(k)); g = k < 0 ? -1 : (g < 0 ? -1 : g + k * stride); stride *= long(blocks[q].global[d]); }
            pK(off[q] + il) = v != 0.0 ? v * rAt(q, g) : 0.0;
          }
        const Mat Z = sep->diagonal[classOf(c)].array().sqrt().matrix().asDiagonal() * elementBsel(c, allBlocks, true) * pK.asDiagonal();
        const size_t na = blocks[a].localSize(), nbl = blocks[b].localSize();
        Eigen::VectorXd xK(nbl);
        for (size_t il = 0; il < nbl; ++il) { const long g = globalLinear(b, c, localIndex(blocks[b].nLocal, il)); xK(il) = g < 0 ? 0.0 : xb(g); }
        const Eigen::VectorXd yK = Z.middleCols(off[a], na).transpose() * (Z.middleCols(off[b], nbl) * xK);
        for (size_t il = 0; il < na; ++il) { const long g = globalLinear(a, c, localIndex(blocks[a].nLocal, il)); if (g >= 0) y(g) += yK(il); }
      });
      return y;
    };
    std::mt19937 gen(12345); std::normal_distribution<double> nd;
    for (const auto &pr : pairs)
    {
      const size_t a = pr.first, b = pr.second; double num = 0, den = 0, numTT = 0, numDense = 0, denEx = 0;
      for (int trial = 0; trial < 3; ++trial)
      {
        boba::Array<host_vector, 4> f;
        for (size_t d = 0; d < 4; ++d)
        { f[d] = host_vector({blocks[b].global[d]}); auto v = f[d].view(); for (size_t i = 0; i < blocks[b].global[d]; ++i) v(i) = nd(gen); }
        const TTVector xr = boba::make_tt_from_vectors<4, host_space, double>(f);
        const Eigen::VectorXd y1 = toFull(TTVector(Stt[a][b] * xr)), y2 = toFull(TTVector(S[a][b] * xr));
        const Eigen::VectorXd ye = exactApply(a, b, toFull(xr));
        num += (y1 - y2).squaredNorm(); den += y2.squaredNorm();
        numTT += (y1 - ye).squaredNorm(); numDense += (y2 - ye).squaredNorm(); denEx += ye.squaredNorm();
      }
      std::cout << "explicit_S compare block " << system.names[a + 1] << "," << system.names[b + 1] << ": vs exact: tt "
                << std::sqrt(numTT / denEx) << ", dense " << std::sqrt(numDense / denEx) << "; tt vs dense " << std::sqrt(num / den)
                << " (ranks tt " << Stt[a][b].ranks_string() << ", dense " << S[a][b].ranks_string() << ")" << std::endl;
    }
  }
  // S holds S~ = P S P already
  std::vector<std::vector<TTMatrix>> &St = S;
  // rigorous upper bound: S~ = sum_K R_K^T (P_K S_K P_K) R_K and a trial dof lies in at most m elements (m = 1 for the
  // field, 2 for a trace), so lambda_max(S~) <= m_max max_K lambda_max(P_K S_K P_K) (exterior trace dofs: P_K = 0)
  double lmaxBound = 0;
  if (opt.lambdaMaxMode == "bound")
  {
    const auto tbnd = clock::now();
    forEachElement([&](const std::array<size_t, 4> &c) {
      const Mat B = elementB(c);
      const Mat X = separableGramSolve(*sep, classOf(c), B);
      Eigen::VectorXd pK = Eigen::VectorXd::Zero(nlocTrial);
      for (size_t a = 0; a < nt; ++a)
        for (size_t il = 0; il < blocks[a].localSize(); ++il)
        {
          const auto i = localIndex(blocks[a].nLocal, il);
          double pv = 1.0; bool interior = true; long g = 0, stride = 1;
          for (size_t d = 0; d < 4; ++d) { const long k = blocks[a].index(d, c[d], i[d], cells[d]); if (k < 0) { interior = false; break; } pv *= pf[a][d](size_t(k)); g += k * stride; stride *= long(blocks[a].global[d]); }
          pK(off[a] + il) = interior ? pv * rAt(a, g) : 0.0;
        }
      const Mat SK = pK.asDiagonal() * (B.transpose() * X) * pK.asDiagonal();
      const double lK = Eigen::SelfAdjointEigenSolver<Mat>(0.5 * (SK + SK.transpose()), Eigen::EigenvaluesOnly).eigenvalues().maxCoeff();
      lmaxBound = std::max(lmaxBound, lK);
    });
    size_t mMax = 1; for (size_t a = 0; a < nt; ++a) if (blocks[a].normal >= 0) mMax = 2;
    lmaxBound *= double(mMax);
    std::cout << "explicit_S lambda_max bound " << lmaxBound << " (" << seconds(tbnd) << " s)" << std::endl;
  }

  std::vector<TTVector> ct(nt), x(nt), r(nt), dlt(nt);
  double cNorm2 = 0;
  const auto tCt = clock::now();
  for (size_t a = 0; a < nt; ++a)
  {
    ct[a] = scaleVector(toTT(cFull[a], system.sizes[a + 1], 1e-12), a);
    std::cout << "explicit_S rhs block " << system.names[a + 1] << " ranks (1e-12)=" << ct[a].ranks_string();
    { TTVector cr = ct[a]; DpgBoba::round(cr, 1e-6); std::cout << " (1e-6)=" << cr.ranks_string(); }
    { TTVector cr = ct[a]; DpgBoba::round(cr, 1e-4); std::cout << " (1e-4)=" << cr.ranks_string() << std::endl; }
    cNorm2 += std::pow(boba::norm_frobenius(ct[a]), 2);
    x[a] = zero_tt_vector<4>(system.sizes[a + 1]);
  }
  const double cNorm = std::sqrt(cNorm2);
  std::cout << "explicit_S rhs to TT " << seconds(tCt) << " s" << std::endl;
  reportMemory("end of setup");
  std::cout << "explicit_S setup_seconds=" << seconds(t0) << " cpu=" << cpuSeconds() - cpu0 << std::endl;

  // --- S~ applied to a block vector
  auto applyS = [&](const std::vector<TTVector> &v, double t) {
    std::vector<TTVector> out(nt);
    for (size_t a = 0; a < nt; ++a)
    {
      bool first = true;
      for (size_t b = 0; b < nt; ++b)
      {
        TTVector y = opt.zipUp ? zipUpApply(St[a][b], v[b], 0.1 * t) : St[a][b] * v[b];
        DpgBoba::round(y, t);
        if (first) { out[a] = y; first = false; } else { out[a] += y; DpgBoba::round(out[a], t); }
      }
    }
    return out;
  };
  auto dot = [&](const std::vector<TTVector> &u, const std::vector<TTVector> &v) { double s = 0; for (size_t a = 0; a < nt; ++a) s += u[a].inner_product(v[a]); return s; };
  auto maxRank4 = [](const TTVector &v) { size_t m = 0; for (size_t d = 1; d < 4; ++d) m = std::max(m, v.ranks(d)); return m; };

  // Matrix-free S~ on FULL trial vectors (Ifpack2-style power iteration, 11-13): S~ v = sum_K R_K^T P_K B_K^T G_K^-1 B_K
  // P_K R_K v, element by element, with B_K applied in factored form (field: per group the x/t cell factor and the
  // pre-summed velocity matrix of the velocity cell, two small GEMMs; traces: Kronecker products of the 1D face and
  // trace-mass factors) and G_K^-1 by fast diagonalization.  Nothing per element is stored; memory is a few full
  // vectors plus the per-(group, velocity cell) velocity matrices.
    // velocity matrices V_g(i, j) = sum_tau -c_tau Q3_tau(j) (x) Q2_tau(i), per group and velocity cell
    std::vector<std::vector<Mat>> Vg(groups.size());
    for (size_t g = 0; g < groups.size(); ++g)
    {
      if (groups[g].terms.empty()) continue;
      Vg[g].resize(cells[2] * cells[3]);
      for (size_t j = 0; j < cells[3]; ++j)
        for (size_t i = 0; i < cells[2]; ++i)
        {
          Mat V;
          for (const auto &t : groups[g].terms)
          {
            Mat term = (-t.coefficient) * kron(cellBlock(t.Q3, 3, j, nbT[3], nbF[3]), cellBlock(t.Q2, 2, i, nbT[2], nbF[2]));
            if (V.size() == 0) V = term; else V += term;
          }
          Vg[g][i + cells[2] * j] = V;
        }
    }
    const Eigen::Index nT01 = Eigen::Index(nbT[0] * nbT[1]), nT23 = Eigen::Index(nbT[2] * nbT[3]);
    const Eigen::Index nF01 = Eigen::Index(nbF[0] * nbF[1]), nF23 = Eigen::Index(nbF[2] * nbF[3]);
    auto traceFactors = [&](size_t a, const std::array<size_t, 4> &c) {
      const size_t nd = size_t(blocks[a].normal); std::array<Mat, 4> f;
      for (size_t d = 0; d < 4; ++d)
      {
        if (d == nd) f[d] = normalFaceFactor(blocks[a], d, c[d]);
        else f[d] = cellBlock(traceMass[d], d, c[d], nbT[d], nbJ[d]);
      }
      return f;
    };
    auto applyFull = [&](const std::vector<Eigen::VectorXd> &v) {
      std::vector<Eigen::VectorXd> out(nt);
      for (size_t a = 0; a < nt; ++a) out[a] = Eigen::VectorXd::Zero(fullSize[a]);
      // field dofs are element-local (written directly); trace dofs are shared: per-thread accumulators, summed in order
      std::vector<std::vector<Eigen::VectorXd>> acc(nThreads);
      for (int th = 1; th < nThreads; ++th)
      {
        acc[th].resize(nt);
        for (size_t a = 0; a < nt; ++a) if (blocks[a].normal >= 0) acc[th][a] = Eigen::VectorXd::Zero(fullSize[a]);
      }
      std::vector<std::vector<std::vector<long>>> gidxT(nThreads, std::vector<std::vector<long>>(nt));
      std::vector<std::vector<Eigen::VectorXd>> pKT(nThreads, std::vector<Eigen::VectorXd>(nt)), vKT(nThreads, std::vector<Eigen::VectorXd>(nt));
      parallelForEachElement([&](const std::array<size_t, 4> &c, int th) {
        auto &gidx = gidxT[th]; auto &pK = pKT[th]; auto &vK = vKT[th];
        Eigen::VectorXd t = Eigen::VectorXd::Zero(Eigen::Index(nlocT));
        std::array<Mat, 4> fx;   // per-group x/t factors are formed per element below
        for (size_t a = 0; a < nt; ++a)
        {
          const size_t n = blocks[a].localSize(); gidx[a].resize(n); pK[a].resize(Eigen::Index(n)); vK[a].resize(Eigen::Index(n));
          for (size_t il = 0; il < n; ++il)
          {
            const auto i = localIndex(blocks[a].nLocal, il); double pv = 1.0; long g = 0, stride = 1; bool ok = true;
            for (size_t d = 0; d < 4; ++d)
            {
              const long k = blocks[a].index(d, c[d], i[d], cells[d]);
              if (k < 0) { ok = false; break; }
              pv *= pf[a][d](size_t(k)); g += k * stride; stride *= long(blocks[a].global[d]);
            }
            if (ok) pv *= rAt(a, g);
            gidx[a][il] = ok ? g : -1; pK[a](Eigen::Index(il)) = ok ? pv : 0.0; vK[a](Eigen::Index(il)) = ok ? pv * v[a](g) : 0.0;
          }
          if (blocks[a].normal < 0)
          {
            Eigen::Map<const Mat> U(vK[a].data(), nF01, nF23);
            for (size_t g = 0; g < groups.size(); ++g)
            {
              if (groups[g].terms.empty()) continue;
              const Mat XT = kron(cellBlock(groups[g].Q1, 1, c[1], nbT[1], nbF[1]), cellBlock(groups[g].Q0, 0, c[0], nbT[0], nbF[0]));
              Eigen::Map<Mat> T(t.data(), nT01, nT23);
              T.noalias() += XT * U * Vg[g][c[2] + cells[2] * c[3]].transpose();
            }
          }
          else t += kroneckerApply(traceFactors(a, c), Mat(vK[a]));
        }
        const Eigen::VectorXd w = separableGramSolve(*sep, classOf(c), Mat(t));
        for (size_t a = 0; a < nt; ++a)
        {
          Eigen::VectorXd y;
          if (blocks[a].normal < 0)
          {
            Eigen::Map<const Mat> W(w.data(), nT01, nT23); Mat Y = Mat::Zero(nF01, nF23);
            for (size_t g = 0; g < groups.size(); ++g)
            {
              if (groups[g].terms.empty()) continue;
              const Mat XT = kron(cellBlock(groups[g].Q1, 1, c[1], nbT[1], nbF[1]), cellBlock(groups[g].Q0, 0, c[0], nbT[0], nbF[0]));
              Y.noalias() += XT.transpose() * W * Vg[g][c[2] + cells[2] * c[3]];
            }
            y = Eigen::Map<const Eigen::VectorXd>(Y.data(), Y.size());
          }
          else
          {
            auto f = traceFactors(a, c); for (auto &m : f) m.transposeInPlace();
            y = kroneckerApply(f, Mat(w));
          }
          Eigen::VectorXd &o = (th == 0 || blocks[a].normal < 0) ? out[a] : acc[th][a];
          for (size_t il = 0; il < blocks[a].localSize(); ++il)
            if (gidx[a][il] >= 0) o(gidx[a][il]) += pK[a](Eigen::Index(il)) * y(Eigen::Index(il));
        }
      });
      for (int th = 1; th < nThreads; ++th) for (size_t a = 0; a < nt; ++a) if (blocks[a].normal >= 0) out[a] += acc[th][a];
      return out;
    };
  // --- DPG energy functional and error brackets.  With x = P y, J(y) = (l - B x)^T G^{-1} (l - B x) = |eps(x)|_V^2,
  // and J(y) = eta^2 + e_s^2 with eta^2 = J(y_h) (the discretization error, DPG's estimator) and
  // e_s^2 = |y - y_h|^2_{S~} = r~^T S~^{-1} r~ (the solver error in the energy norm), so
  //   |r~|^2 / lambda_max <= e_s^2 <= |r~|^2 / lambda_min,   J - |r~|^2/lambda_min <= eta^2 <= J - |r~|^2/lambda_max.
  // lambda_min, lambda_max: Ritz values of a short matrix-free Lanczos run from c~ (estimates, not rigorous bounds:
  // Ritz lambda_min >= lambda_min, so the e_s upper end can be low).  J by the same element loop as eps, element-local.
  // bands (optional): the element energies J_K summed per cell index in each direction, bands[d][c_d] (J = sum_K J_K:
  // the DPG error representation is element-local)
  auto energyJ = [&](const std::vector<TTVector> &y, std::array<std::vector<double>, 4> *bands = nullptr) {
    if (bands) for (size_t d = 0; d < 4; ++d) (*bands)[d].assign(cells[d], 0.0);
    std::vector<Eigen::VectorXd> xF(nt);
    for (size_t a = 0; a < nt; ++a) xF[a] = y.empty() ? Eigen::VectorXd() : toFull(scaleVector(y[a], a));
    std::mutex jLock; double J = 0;
    parallelForEachElement([&](const std::array<size_t, 4> &c, int) {
      Eigen::VectorXd lK(nlocT); for (size_t il = 0; il < nlocT; ++il) lK(il) = lFull(testIndex(c, il));
      Eigen::VectorXd res = lK;
      if (!y.empty())
      {
        Eigen::VectorXd xK = Eigen::VectorXd::Zero(nlocTrial);
        for (size_t a = 0; a < nt; ++a)
          for (size_t il = 0; il < blocks[a].localSize(); ++il)
          {
            const long g = globalLinear(a, c, localIndex(blocks[a].nLocal, il));
            if (g >= 0) xK(off[a] + il) = xF[a](g);
          }
        res -= elementB(c) * xK;
      }
      const Eigen::VectorXd eK = separableGramSolve(*sep, classOf(c), res);
      const double jK = res.dot(eK);
      std::lock_guard<std::mutex> g(jLock); J += jK;
      if (bands) for (size_t d = 0; d < 4; ++d) (*bands)[d][c[d]] += jK;
    });
    return J;
  };
  double ritzLmin = 0, ritzLmax = 0, J0 = 0;
  auto energySetup = [&]() {
    const auto tl = clock::now();
    std::vector<Eigen::VectorXd> rr(nt), pp(nt);
    for (size_t a = 0; a < nt; ++a) { rr[a] = toFull(ct[a]); pp[a] = rr[a]; }
    auto fdot = [&](const std::vector<Eigen::VectorXd> &u, const std::vector<Eigen::VectorXd> &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
    double rz = fdot(rr, rr), alphaPrev = 0, betaPrev = 0; std::vector<double> dd, ee;
    for (int k = 0; k < opt.energyLanczosSteps; ++k)
    {
      const auto q = applyFull(pp); const double alpha = rz / fdot(pp, q);
      for (size_t a = 0; a < nt; ++a) rr[a] -= alpha * q[a];
      const double rzNew = fdot(rr, rr), beta = rzNew / rz;
      dd.push_back(1.0 / alpha + (k > 0 ? betaPrev / alphaPrev : 0.0)); ee.push_back(std::sqrt(std::abs(beta)) / alpha);
      for (size_t a = 0; a < nt; ++a) pp[a] = rr[a] + beta * pp[a];
      rz = rzNew; alphaPrev = alpha; betaPrev = beta;
    }
    const size_t m = dd.size();
    if (m > 0)
    {
      Mat Tm = Mat::Zero(m, m);
      for (size_t i = 0; i < m; ++i) { Tm(i, i) = dd[i]; if (i + 1 < m) Tm(i, i + 1) = Tm(i + 1, i) = ee[i]; }
      const Eigen::VectorXd ritz = Eigen::SelfAdjointEigenSolver<Mat>(Tm).eigenvalues();
      ritzLmin = ritz(0); ritzLmax = ritz(m - 1);
    }
    J0 = energyJ({});
    std::cout << "explicit_S energy setup: Lanczos Ritz [" << ritzLmin << ", " << ritzLmax << "] (" << m << " steps), J(0)="
              << J0 << " (" << seconds(tl) << " s)" << std::endl;
  };
  // rn: the absolute |r~| = |c~ - S~ y| (matrix-free, exact S~)
  struct EnergyBrackets { double J, esLo, esHi, etaLo, etaHi, esEst, etaEst; int status; };   // status: see cgEnergy
  // The inverse of S~'s exact Jacobi diagonal (S~ = P S P: diag = (pv)^2 diag(S)); from this solve's element loop, else
  // the slab's first solve (S cache), else none (ones).  Computed once per call.
  std::vector<Eigen::VectorXd> jacobiInvS; double jacobiMaxDiag = 0; bool jacobiExact = false;
  auto jacobiInv = [&]() -> const std::vector<Eigen::VectorXd> & {
    if (!jacobiInvS.empty()) return jacobiInvS;
    jacobiInvS.resize(nt);
    const std::vector<Eigen::VectorXd> *dsrc = diagValid ? &diag : (opt.sCache && opt.sCache->diagAll.size() == nt ? &opt.sCache->diagAll : nullptr);
    jacobiExact = dsrc != nullptr;
    for (size_t a = 0; a < nt; ++a)
    {
      jacobiInvS[a] = Eigen::VectorXd::Ones(Eigen::Index(fullSize[a]));
      if (!dsrc || (*dsrc)[a].size() != Eigen::Index(fullSize[a])) { jacobiMaxDiag = std::max(jacobiMaxDiag, 1.0); continue; }
      const auto &n = blocks[a].global;
      for (size_t g = 0; g < fullSize[a]; ++g)
      {
        size_t q = g; double pv = 1;
        for (size_t d = 0; d < 4; ++d) { pv *= pf[a][d](q % n[d]); q /= n[d]; }
        pv *= rAt(a, long(g));
        const double dg = pv * pv * (*dsrc)[a](Eigen::Index(g));
        if (dg > 0) { jacobiInvS[a](Eigen::Index(g)) = 1.0 / dg; jacobiMaxDiag = std::max(jacobiMaxDiag, dg); }
      }
    }
    return jacobiInvS;
  };
  // e_s^2 = r^T S~^{-1} r by Jacobi-preconditioned CG from zero (11-28 audit 3, 4.3).  The partial sums
  // sum_j alpha_j r_j^T z_j are monotone lower bounds.  No upper bound is claimed: the earlier one used the smallest
  // Ritz value as lambda_min, which overestimates lambda_min, so it was not a bound.  Status:
  //   1 failed:    the lower bound exceeds theta eta (eta^2 <= J - sum): rigorous; CG stops at once
  //   0 converged: the last 8 terms add less than energyCGTolerance of the sum; the estimate sqrt(sum) is then judged
  //                with a safety factor (CAMELLIA_EXPLICIT_S_ES_SAFETY, default 1.25) by the staged test
  //   2 cap:       energyCGSteps reached, undecided (treated as failed)
  // Ritz values of the preconditioned operator give lambda_max(S~) <= lambda_max(D^-1 S~) max(D) for the rounding rules.
  // Correcting mode (dOut != nullptr; 12-03 audit, 5.1): the check's iterate d (S~ d ~ r) is accumulated, so y + d is a
  // better iterate with J(y + d) = J(y) - sum; the check does not stop at the rigorous failure (a failed check simply
  // continues as the correction), and it stops once the corrected iterate's estimated error -- the last 8 terms, as in
  // the solve -- is below (theta / (2 safety))^2 (J - sum): status 0 then means "y + d passes", *tailOut its e_s^2.
  auto cgEnergy = [&](const std::vector<Eigen::VectorXd> &r0, double J, std::vector<Eigen::VectorXd> *dOut = nullptr,
                      double *tailOut = nullptr, double safety = 1.25) {
    auto fdot = [&](const std::vector<Eigen::VectorXd> &u, const std::vector<Eigen::VectorXd> &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
    const auto &dinv = jacobiInv();
    std::vector<Eigen::VectorXd> r = r0, z(nt), p(nt);
    for (size_t a = 0; a < nt; ++a) { z[a] = dinv[a].cwiseProduct(r[a]); p[a] = z[a]; }
    if (dOut) { dOut->assign(nt, Eigen::VectorXd()); for (size_t a = 0; a < nt; ++a) (*dOut)[a] = Eigen::VectorXd::Zero(r[a].size()); }
    const int maxSteps = dOut ? std::max(opt.energyCGSteps, 2000) : opt.energyCGSteps;
    double rz = fdot(r, z), sum = 0, alphaPrev = 0, betaPrev = 0;
    std::vector<double> terms, dd, ee;
    int k = 0, status = 2;
    while (k < maxSteps && rz > 0)
    {
      const auto q = applyFull(p);
      const double alpha = rz / fdot(p, q);
      terms.push_back(alpha * rz); sum += alpha * rz;
      if (dOut) for (size_t a = 0; a < nt; ++a) (*dOut)[a] += alpha * p[a];
      for (size_t a = 0; a < nt; ++a) { r[a] -= alpha * q[a]; z[a] = dinv[a].cwiseProduct(r[a]); }
      const double rzNew = fdot(r, z), beta = rzNew / rz;
      dd.push_back(1.0 / alpha + (k > 0 ? betaPrev / alphaPrev : 0.0)); ee.push_back(std::sqrt(std::abs(beta)) / alpha);
      alphaPrev = alpha; betaPrev = beta;
      for (size_t a = 0; a < nt; ++a) p[a] = z[a] + beta * p[a];
      rz = rzNew; ++k;
      if (!dOut && opt.theta > 0 && std::sqrt(sum) > opt.theta * std::sqrt(std::max(0.0, J - sum))) { status = 1; break; }
      if (k >= 8)
      {
        double tail = 0;
        for (size_t j = terms.size() - 8; j < terms.size(); ++j) tail += terms[j];
        if (dOut)
        {
          const double bound = opt.theta / (2.0 * safety);
          if (opt.theta > 0 && tail <= bound * bound * std::max(0.0, J - sum)) { status = 0; if (tailOut) *tailOut = tail; break; }
          if (tailOut) *tailOut = tail;
        }
        else if (tail < opt.energyCGTolerance * sum) { status = 0; break; }
      }
    }
    if (!dd.empty())
    {
      const size_t m = dd.size(); Mat Tm = Mat::Zero(Eigen::Index(m), Eigen::Index(m));
      for (size_t i = 0; i < m; ++i) { Tm(Eigen::Index(i), Eigen::Index(i)) = dd[i]; if (i + 1 < m) Tm(Eigen::Index(i), Eigen::Index(i + 1)) = Tm(Eigen::Index(i + 1), Eigen::Index(i)) = ee[i]; }
      const double lmaxPrec = Eigen::SelfAdjointEigenSolver<Mat>(Tm, Eigen::EigenvaluesOnly).eigenvalues().maxCoeff();
      ritzLmax = std::max(ritzLmax, lmaxPrec * jacobiMaxDiag);
    }
    return std::array<double, 3>{sum, double(status), double(k)};
  };
  // r: the residual c~ - S~ y on full vectors (matrix-free, exact S~)
  // J(y) = J(0) - 2 c~^T y + y^T S~ y (exact: S~ y is the exact matrix-free apply the residual already needs), with
  // J(0) = l^T G^{-1} l from one element loop per run.  CAMELLIA_EXPLICIT_S_J_CHECK: also the element loop, for comparison.
  auto reportEnergy = [&](const std::string &tag, const std::vector<TTVector> &y, const std::vector<Eigen::VectorXd> &yFull,
                          const std::vector<Eigen::VectorXd> &cFull, const std::vector<Eigen::VectorXd> &Sy,
                          const std::vector<Eigen::VectorXd> &r, std::vector<Eigen::VectorXd> *dOut = nullptr, double safety = 1.25) {
    const auto te = clock::now();
    double rn2 = 0, cy = 0, ySy = 0;
    for (size_t a = 0; a < nt; ++a) { rn2 += r[a].squaredNorm(); cy += cFull[a].dot(yFull[a]); ySy += yFull[a].dot(Sy[a]); }
    const double J = J0 - 2 * cy + ySy, s0 = std::sqrt(J0);
    if (std::getenv("CAMELLIA_EXPLICIT_S_J_CHECK"))
    {
      const double Jloop = energyJ(y);
      std::cout << "explicit_S energy J check: identity " << std::setprecision(12) << J << " element loop " << Jloop
                << std::setprecision(6) << " (relative difference " << std::abs(J - Jloop) / Jloop << ")" << std::endl;
    }
    if (dOut)
    {
      // correcting check: the result describes the corrected iterate y + d (J - sum; e_s^2 ~ the last 8 terms)
      double tail = -1;
      const auto cg = cgEnergy(r, J, dOut, &tail, safety);
      const int status = int(cg[1]);
      const double Jc = J - cg[0], esC = std::sqrt(std::max(0.0, tail)), etaC = std::sqrt(std::max(0.0, Jc - std::max(0.0, tail)));
      std::cout << "explicit_S energy " << tag << " (correcting check): J " << std::setprecision(12) << J << " -> " << Jc << std::setprecision(6)
                << " sqrt(J/J0)=" << std::sqrt(Jc) / s0 << " PCG (" << int(cg[2]) << " steps, " << (jacobiExact ? "exact Jacobi" : "no Jacobi")
                << "): e_s(y)/sqrt(J0) >= " << std::sqrt(cg[0]) / s0 << "; corrected e_s/sqrt(J0) ~ " << esC / s0 << " eta/sqrt(J0) ~ " << etaC / s0
                << " e_s/eta ~ " << (etaC > 0 ? esC / etaC : std::numeric_limits<double>::infinity()) << " ("
                << (status == 0 ? "converged estimate" : "step cap") << ") (" << seconds(te) << " s)" << std::endl;
      return EnergyBrackets{Jc, esC, esC, etaC, etaC, esC, etaC, status == 0 ? 0 : 2};
    }
    const auto cg = cgEnergy(r, J);
    const int status = int(cg[1]);
    const double esEst = std::sqrt(cg[0]), etaEst = std::sqrt(std::max(0.0, J - cg[0]));
    const char *what = status == 0 ? "converged estimate" : status == 1 ? "FAILED: lower bound above theta eta" : "undecided at the step cap: lower bound";
    std::cout << "explicit_S energy " << tag << ": J=" << std::setprecision(12) << J << std::setprecision(6) << " sqrt(J/J0)=" << std::sqrt(J) / s0
              << " PCG (" << int(cg[2]) << " steps, " << (jacobiExact ? "exact Jacobi" : "no Jacobi") << "): e_s/sqrt(J0) "
              << (status == 0 ? "~ " : ">= ") << esEst / s0 << " eta/sqrt(J0) " << (status == 0 ? "~ " : "<= ") << etaEst / s0
              << " e_s/eta " << (status == 0 ? "~ " : ">= ") << (etaEst > 0 ? esEst / etaEst : std::numeric_limits<double>::infinity())
              << " (" << what << ") (" << seconds(te) << " s)" << std::endl;
    (void)rn2;
    return EnergyBrackets{J, esEst, esEst, etaEst, etaEst, esEst, etaEst, status};
  };
  if (opt.solver == "amen")
  {
    // block AMEn on S~ y = c~ (SPD, trial blocks only)
    const auto ta = clock::now(); const double cpuA = ExplicitSchurDetail::cpuSeconds();
    System sysS;
    sysS.matrix = BlockMatrix(nt, nt);
    if (!fullPCG) for (size_t a = 0; a < nt; ++a) for (size_t b = 0; b < nt; ++b) sysS.matrix({a, b}) = St[a][b];
    for (size_t a = 0; a < nt; ++a) { sysS.names.push_back(system.names[a + 1]); sysS.sizes.push_back(system.sizes[a + 1]); }
    BlockVector rhsS(nt); for (size_t a = 0; a < nt; ++a) { rhsS(a) = ct[a]; DpgBoba::round(rhsS(a), 0.1 * opt.amen.roundingTolerance); }
    // AMEn's convergence certificate by the matrix-free apply on full vectors (the TT product S~ y has ranks
    // rank(S~) * rank(y) and took ~34 s of a 45 s level-1 solve)
    const auto residualS = [&](const BlockVector &y) {
      std::vector<Eigen::VectorXd> yFull(nt); double num = 0, den = 0;
      for (size_t a = 0; a < nt; ++a) yFull[a] = toFull(y(a));
      const auto Sy = applyFull(yFull);
      for (size_t a = 0; a < nt; ++a) { const Eigen::VectorXd ca = toFull(rhsS(a)); num += (ca - Sy[a]).squaredNorm(); den += ca.squaredNorm(); }
      return std::sqrt(num / den);
    };
    DpgBoba::AmenOptions amenOpt = opt.amen;   // the site apply uses the setup's thread count unless set
    if (amenOpt.siteThreads <= 0 && !std::getenv("BOBA_AMEN_THREADS")) amenOpt.siteThreads = nThreads;
    const bool anySplit = opt.split[0] || opt.split[1] || opt.split[2] || opt.split[3];
    for (const auto &tb : blocks)
      if (anySplit && (tb.exterior != 0 || std::any_of(tb.cellStart.begin(), tb.cellStart.end(), [](const auto &v) { return !v.empty(); })))
        throw std::invalid_argument("explicit Schur: the mode split does not support exterior-face (free outflow) blocks");
    // CAMELLIA_EXPLICIT_S_SCALING_LANCZOS=<steps> (diagnostic, then exit): Ritz bounds of the exact operator under the
    // current rank-one Kronecker scaling (P S P) and under the exact Jacobi diagonal (d^-1/2 S d^-1/2), CG-form Lanczos
    // from c~ with the exact matrix-free apply
    if (const char *lzEnv = std::getenv("CAMELLIA_EXPLICIT_S_SCALING_LANCZOS"))
    {
      const int steps = std::atoi(lzEnv);
      std::vector<Eigen::VectorXd> sc(nt);
      for (size_t a = 0; a < nt; ++a)
      {
        sc[a].resize(Eigen::Index(fullSize[a]));
        const auto &n = blocks[a].global;
        for (size_t g = 0; g < fullSize[a]; ++g)
        {
          size_t q = g; double pv = 1;
          for (size_t d = 0; d < 4; ++d) { pv *= pf[a][d](q % n[d]); q /= n[d]; }
          pv *= rAt(a, long(g));
          const double dg = diag[a](Eigen::Index(g));
          sc[a](Eigen::Index(g)) = (dg > 0 && pv != 0) ? 1.0 / (pv * std::sqrt(dg)) : 0.0;
        }
      }
      auto ritz = [&](const std::function<std::vector<Eigen::VectorXd>(const std::vector<Eigen::VectorXd> &)> &op, const std::string &tag,
                      const std::vector<bool> &mask = {}) {
        const auto t1 = clock::now();
        std::vector<Eigen::VectorXd> rr(nt), pp(nt);
        // CAMELLIA_EXPLICIT_S_LANCZOS_RANDOM: start from a random vector instead of c~ (a start vector with little weight on
        // some low mode underestimates lambda_min's Ritz bound)
        std::mt19937 lzGen(2026); std::normal_distribution<double> lzNd;
        const bool lzRandom = std::getenv("CAMELLIA_EXPLICIT_S_LANCZOS_RANDOM") != nullptr;
        for (size_t a = 0; a < nt; ++a)
        {
          rr[a] = toFull(ct[a]);
          if (lzRandom) for (Eigen::Index i = 0; i < rr[a].size(); ++i) rr[a](i) = sc[a](i) > 0 ? lzNd(lzGen) : 0.0;
          if (!mask.empty() && !mask[a]) rr[a].setZero();
          pp[a] = rr[a];
        }
        auto fdot = [&](const std::vector<Eigen::VectorXd> &u, const std::vector<Eigen::VectorXd> &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
        double rz = fdot(rr, rr), alphaPrev = 0, betaPrev = 0; std::vector<double> dd, ee;
        for (int k = 0; k < steps; ++k)
        {
          const auto q = op(pp); const double pq = fdot(pp, q);
          if (!(pq > 0)) { std::cout << "explicit_S scaling lanczos " << tag << ": breakdown at step " << k << std::endl; break; }
          const double alpha = rz / pq;
          for (size_t a = 0; a < nt; ++a) rr[a] -= alpha * q[a];
          const double rzNew = fdot(rr, rr), beta = rzNew / rz;
          dd.push_back(1.0 / alpha + (k > 0 ? betaPrev / alphaPrev : 0.0)); ee.push_back(std::sqrt(std::abs(beta)) / alpha);
          for (size_t a = 0; a < nt; ++a) pp[a] = rr[a] + beta * pp[a];
          rz = rzNew; alphaPrev = alpha; betaPrev = beta;
        }
        const size_t m = dd.size(); if (m == 0) return;
        Mat Tm = Mat::Zero(Eigen::Index(m), Eigen::Index(m));
        for (size_t i = 0; i < m; ++i) { Tm(Eigen::Index(i), Eigen::Index(i)) = dd[i]; if (i + 1 < m) Tm(Eigen::Index(i), Eigen::Index(i + 1)) = Tm(Eigen::Index(i + 1), Eigen::Index(i)) = ee[i]; }
        const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Mat>(Tm).eigenvalues();
        std::cout << "explicit_S scaling lanczos " << tag << ": Ritz [" << ev(0) << ", " << ev(Eigen::Index(m) - 1) << "] kappa >= "
                  << ev(Eigen::Index(m) - 1) / ev(0) << " (" << m << " steps, " << seconds(t1) << " s)" << std::endl;
      };
      // CAMELLIA_EXPLICIT_S_BLOCK_LANCZOS: also the diagonal sub-operators under exact Jacobi -- the field block, all trace
      // blocks together, and each trace block alone -- to separate element-level conditioning from field-trace coupling
      if (std::getenv("CAMELLIA_EXPLICIT_S_BLOCK_LANCZOS"))
      {
        auto masked = [&](const std::vector<bool> &mask) {
          return [&, mask](const std::vector<Eigen::VectorXd> &v) {
            std::vector<Eigen::VectorXd> w(nt);
            for (size_t a = 0; a < nt; ++a) { w[a] = sc[a].cwiseProduct(v[a]); if (!mask[a]) w[a].setZero(); }
            auto q = applyFull(w);
            for (size_t a = 0; a < nt; ++a) { q[a] = sc[a].cwiseProduct(q[a]); if (!mask[a]) q[a].setZero(); }
            return q; };
        };
        std::vector<bool> fieldOnly(nt, false), tracesOnly(nt, true);
        for (size_t a = 0; a < nt; ++a) if (blocks[a].normal < 0) { fieldOnly[a] = true; tracesOnly[a] = false; }
        ritz(masked(fieldOnly), "exact-jacobi, field block only", fieldOnly);
        ritz(masked(tracesOnly), "exact-jacobi, trace blocks only", tracesOnly);
        for (size_t a = 0; a < nt; ++a)
        {
          if (blocks[a].normal < 0) continue;
          std::vector<bool> one(nt, false); one[a] = true;
          ritz(masked(one), "exact-jacobi, block " + system.names[a + 1] + " only", one);
        }
      }
      ritz(applyFull, "kronecker-jacobi (current)");
      ritz([&](const std::vector<Eigen::VectorXd> &v) {
        std::vector<Eigen::VectorXd> w(nt); for (size_t a = 0; a < nt; ++a) w[a] = sc[a].cwiseProduct(v[a]);
        auto q = applyFull(w); for (size_t a = 0; a < nt; ++a) q[a] = sc[a].cwiseProduct(q[a]); return q; }, "exact-jacobi");
      // low-rank TT fits of the exact Jacobi scaling: per block, d^-1/2 compressed at a relative tolerance; the scaling
      // relative to the current P is (fit of d^-1/2) / pFull
      if (const char *fits = std::getenv("CAMELLIA_EXPLICIT_S_SCALING_FITS"))
      {
        std::stringstream ss(fits); std::string item;
        while (std::getline(ss, item, ','))
        {
          const double tol = std::atof(item.c_str());
          std::vector<Eigen::VectorXd> sf(nt); std::ostringstream rk;
          for (size_t a = 0; a < nt; ++a)
          {
            const auto &n = blocks[a].global;
            Eigen::VectorXd dinv(static_cast<Eigen::Index>(fullSize[a])), pFull(static_cast<Eigen::Index>(fullSize[a]));
            for (size_t g = 0; g < fullSize[a]; ++g)
            {
              size_t q = g; double pv = 1;
              for (size_t d = 0; d < 4; ++d) { pv *= pf[a][d](q % n[d]); q /= n[d]; }
              pv *= rAt(a, long(g));
              const double dg = diag[a](Eigen::Index(g));
              pFull(Eigen::Index(g)) = pv;
              dinv(Eigen::Index(g)) = dg > 0 ? 1.0 / std::sqrt(dg) : 0.0;
            }
            Sizes nn; for (size_t d = 0; d < 4; ++d) nn[d] = n[d];
            // CAMELLIA_EXPLICIT_S_SCALING_FITS_RATIO: fit the O(1) ratio d^-1/2 / pFull (relative accuracy per entry) instead
            // of d^-1/2 itself (a Frobenius fit that favours the large entries); the scaling is then pFull (x) fit(ratio)
            const bool ratioFit = std::getenv("CAMELLIA_EXPLICIT_S_SCALING_FITS_RATIO") != nullptr;
            Eigen::VectorXd target = dinv;
            if (ratioFit) for (size_t g = 0; g < fullSize[a]; ++g) target(Eigen::Index(g)) = pFull(Eigen::Index(g)) > 0 ? dinv(Eigen::Index(g)) / pFull(Eigen::Index(g)) : 0.0;
            const TTVector t = toTT(target, nn, tol);
            rk << (a ? " " : "") << maxRank4(t);
            const Eigen::VectorXd fit = toFull(t);
            sf[a] = Eigen::VectorXd::Zero(Eigen::Index(fullSize[a]));
            for (size_t g = 0; g < fullSize[a]; ++g)
              if (pFull(Eigen::Index(g)) > 0 && fit(Eigen::Index(g)) > 0)
                sf[a](Eigen::Index(g)) = ratioFit ? fit(Eigen::Index(g)) : fit(Eigen::Index(g)) / pFull(Eigen::Index(g));
          }
          ritz([&](const std::vector<Eigen::VectorXd> &v) {
            std::vector<Eigen::VectorXd> w(nt); for (size_t a = 0; a < nt; ++a) w[a] = sf[a].cwiseProduct(v[a]);
            auto q = applyFull(w); for (size_t a = 0; a < nt; ++a) q[a] = sf[a].cwiseProduct(q[a]); return q; },
            std::string(std::getenv("CAMELLIA_EXPLICIT_S_SCALING_FITS_RATIO") ? "TT ratio fit (d^-1/2 / Kronecker) at " : "TT fit of d^-1/2 at ") + item + " (max ranks per block " + rk.str() + ")");
        }
      }
      std::exit(0);
    }
    // CAMELLIA_EXPLICIT_S_FULL_PCG=1 (baseline, 11-28 audit D.2): solve S~ y = c~ by PCG on full vectors with the exact
    // matrix-free S~ (applyFull) instead of AMEn on the compressed S~; preconditioner: the exact Jacobi diagonal when this
    // solve computed it (a slab's first solve; else the Kronecker scaling alone).  Warm start from the previous iterate.
    // Stops when the Hestenes-Stiefel estimate of the energy error, delayed by d steps, is below 0.7 theta eta (eta^2 =
    // J - e_s^2, J tracked by the energy decrease); the staged test below then checks the TT-rounded result as for AMEn.
    // _PCG_DELAY (10), _PCG_MAXITS (5000), _PCG_ROUND (relative TT rounding of the result, 1e-6), _PCG_COLD (zero start).
    // start: a full-vector iterate (a later pass), else the previous TT iterate (warm), else zero; thetaScale tightens
    // the stopping target (later passes)
    // roundRel > 0: the relative TT rounding of the result (else CAMELLIA_EXPLICIT_S_PCG_ROUND or 1e-6)
    auto solveFullPCG = [&](const std::vector<Eigen::VectorXd> *start, double thetaScale, double roundRel = -1) {
      const auto tp = clock::now();
      const int delay = std::getenv("CAMELLIA_EXPLICIT_S_PCG_DELAY") ? std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_PCG_DELAY")) : 10;
      const int maxIts = std::getenv("CAMELLIA_EXPLICIT_S_PCG_MAXITS") ? std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_PCG_MAXITS")) : 5000;
      const double roundTol = roundRel > 0 ? roundRel
                            : std::getenv("CAMELLIA_EXPLICIT_S_PCG_ROUND") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_PCG_ROUND")) : 1e-6;
      energySetup();
      std::vector<Eigen::VectorXd> y(nt), c(nt), dinv(nt);
      // CAMELLIA_EXPLICIT_S_PCG_COLD=1: start from zero even when a previous iterate is available
      const bool warm = start == nullptr && opt.iterate && opt.iterate->block_size == nt && !std::getenv("CAMELLIA_EXPLICIT_S_PCG_COLD");
      const std::vector<Eigen::VectorXd> *dsrc = diagValid ? &diag : (opt.sCache && opt.sCache->diagAll.size() == nt ? &opt.sCache->diagAll : nullptr);
      for (size_t a = 0; a < nt; ++a)
      {
        c[a] = toFull(ct[a]);
        y[a] = start ? (*start)[a] : warm ? toFull((*opt.iterate)(a)) : Eigen::VectorXd::Zero(c[a].size());
        dinv[a] = Eigen::VectorXd::Ones(c[a].size());
        if (dsrc && (*dsrc)[a].size() == c[a].size())
        {
          const auto &n = blocks[a].global;
          for (size_t g = 0; g < fullSize[a]; ++g)
          {
            size_t q = g; double pv = 1;
            for (size_t d = 0; d < 4; ++d) { pv *= pf[a][d](q % n[d]); q /= n[d]; }
            pv *= rAt(a, long(g));
            const double dg = pv * pv * (*dsrc)[a](Eigen::Index(g));
            if (dg > 0) dinv[a](Eigen::Index(g)) = 1.0 / dg;
          }
        }
      }
      auto fdot = [&](const std::vector<Eigen::VectorXd> &u, const std::vector<Eigen::VectorXd> &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
      double tApply = 0;
      auto apply = [&](const std::vector<Eigen::VectorXd> &v) { const auto t1 = clock::now(); auto q = applyFull(v); tApply += seconds(t1); return q; };
      std::vector<Eigen::VectorXd> r(nt), z(nt), p(nt);
      { const auto Sy = apply(y); for (size_t a = 0; a < nt; ++a) r[a] = c[a] - Sy[a]; }
      double J = J0 - fdot(c, y) - fdot(y, r);   // J(y) = J0 - 2 c^T y + y^T S y, with S y = c - r
      for (size_t a = 0; a < nt; ++a) { z[a] = dinv[a].cwiseProduct(r[a]); p[a] = z[a]; }
      double rz = fdot(r, z);
      std::vector<double> dec;
      int k = 0; double es2 = -1, eta2 = -1; bool stop = false;
      const double s0 = std::sqrt(J0);
      while (k < maxIts && rz > 0)
      {
        const auto q = apply(p);
        const double pq = fdot(p, q);
        if (!(pq > 0)) { std::cout << "explicit_S pcg: non-positive curvature at step " << k << std::endl; break; }
        const double alpha = rz / pq;
        for (size_t a = 0; a < nt; ++a) { y[a] += alpha * p[a]; r[a] -= alpha * q[a]; }
        dec.push_back(alpha * rz); J -= alpha * rz; ++k;
        // the delay grows with the iteration count (a plateau of slow convergence looks like convergence over a short
        // window; 11-28 audit 6)
        const int delayK = std::max(delay, k / 4);
        if (k >= delayK)
        {
          es2 = 0; for (int j = k - delayK; j < k; ++j) es2 += dec[size_t(j)];   // >= e_s^2 at step k - delay - lower bound
          eta2 = std::max(0.0, J - es2);
          if (opt.theta > 0 && std::sqrt(es2) <= 0.7 * thetaScale * opt.theta * std::sqrt(eta2)) stop = true;
        }
        if (k % 50 == 0 || stop)
          std::cout << "explicit_S pcg: step " << k << " J/J0 " << J / J0 << " e_s/sqrt(J0) ~ " << (es2 >= 0 ? std::sqrt(es2) / s0 : -1.0)
                    << " eta/sqrt(J0) ~ " << (eta2 >= 0 ? std::sqrt(eta2) / s0 : -1.0) << " (" << seconds(tp) << " s)" << std::endl;
        if (stop) break;
        for (size_t a = 0; a < nt; ++a) z[a] = dinv[a].cwiseProduct(r[a]);
        const double rzNew = fdot(r, z), beta = rzNew / rz; rz = rzNew;
        for (size_t a = 0; a < nt; ++a) p[a] = z[a] + beta * p[a];
      }
      const double tSolve = seconds(tp);
      const auto tt = clock::now();
      BlockVector out(nt);
      for (size_t a = 0; a < nt; ++a) out(a) = toTT(y[a], system.sizes[a + 1], roundTol);
      std::cout << "explicit_S pcg: " << k << " steps (" << (stop ? "energy stop" : "limit") << ", " << (start ? "pass" : warm ? "warm" : "cold") << " start, "
                << (diagValid ? "exact Jacobi" : dsrc ? "exact Jacobi of the slab's first solve" : "Kronecker scaling only") << ") " << tSolve << " s (apply " << tApply << " s, "
                << tApply / std::max(1, k + 1) << " s each), to TT " << seconds(tt) << " s, ranks(y)=";
      for (size_t a = 0; a < nt; ++a) std::cout << (a ? "," : "") << maxRank4(out(a));
      std::cout << std::endl;
      return out;
    };
    // ---- CAMELLIA_PRECOND_STUDY_AT (12-03 preconditioner audit, measurements 2, 3, 5): diagnostics at one solve, then exit.
    // All in the scaled variables of S~ = P S P (x = P y).  Prints PRECOND lines; writes the low modes' cell means.
    if (opt.precondStudy)
    {
      using V = std::vector<Eigen::VectorXd>;
      const auto tStudy = clock::now();
      auto fdot = [&](const V &u, const V &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
      size_t fB = nt; for (size_t a = 0; a < nt; ++a) if (blocks[a].normal < 0) fB = a;
      if (fB == nt) throw std::runtime_error("precond study: no field block");
      const auto &Dinv = jacobiInv();
      auto pvOf = [&](size_t a, size_t g) {
        size_t q = g; double pv = 1; const auto &n = blocks[a].global;
        for (size_t d = 0; d < 4; ++d) { pv *= pf[a][d](q % n[d]); q /= n[d]; }
        return pv * rAt(a, long(g));
      };
      const size_t nF = nbF[0] * nbF[1] * nbF[2] * nbF[3], nCells = cells[0] * cells[1] * cells[2] * cells[3];
      auto cellLin = [&](const std::array<size_t, 4> &c) { return c[0] + cells[0] * (c[1] + cells[1] * (c[2] + cells[2] * c[3])); };
      std::vector<Mat> SffInv(nCells), Mcell(nCells); std::vector<std::vector<long>> fIdx(nCells); std::vector<Eigen::VectorXd> pCell(nCells);
      std::vector<double> genMin(nCells), genMax(nCells);
      std::vector<bool> selF(nt, false); selF[fB] = true;
      parallelForEachElement([&](const std::array<size_t, 4> &c, int) {
        const size_t k = cellLin(c);
        const Eigen::ArrayXd sqrtD = sep->diagonal[classOf(c)].array().sqrt();
        const Mat Z = sqrtD.matrix().asDiagonal() * elementBsel(c, selF, true);
        std::vector<long> idx(nF); Eigen::VectorXd p(nF);
        for (size_t il = 0; il < nF; ++il) { idx[il] = globalLinear(fB, c, localIndex(blocks[fB].nLocal, il)); p(Eigen::Index(il)) = pvOf(fB, size_t(idx[il])); }
        const Mat S = p.asDiagonal() * (Z.transpose() * Z) * p.asDiagonal();
        std::array<Mat, 4> m1;
        for (size_t d = 0; d < 4; ++d)
        {
          const Mat Fd = axes[d].field.block(Eigen::Index(c[d] * nq[d]), Eigen::Index(c[d] * nbF[d]), Eigen::Index(nq[d]), Eigen::Index(nbF[d]));
          const Eigen::VectorXd w = axes[d].weights.segment(Eigen::Index(c[d] * nq[d]), Eigen::Index(nq[d]));
          m1[d] = Fd.transpose() * w.asDiagonal() * Fd;
        }
        const Mat Mu = kron(m1[3], kron(m1[2], kron(m1[1], m1[0])));   // unscaled field mass
        const Mat M = p.asDiagonal() * Mu * p.asDiagonal();
        Eigen::GeneralizedSelfAdjointEigenSolver<Mat> ges(S, M, Eigen::EigenvaluesOnly);
        genMin[k] = ges.eigenvalues().minCoeff(); genMax[k] = ges.eigenvalues().maxCoeff();
        SffInv[k] = S.inverse(); fIdx[k] = idx; Mcell[k] = Mu; pCell[k] = p;
      });
      {
        std::vector<double> lo = genMin, hi = genMax; std::sort(lo.begin(), lo.end()); std::sort(hi.begin(), hi.end());
        std::cout << "PRECOND field cell blocks: eig(S~_ff^K, M~_f^K) min over cells " << lo.front() << " (5%: " << lo[lo.size() / 20] << ", median "
                  << lo[lo.size() / 2] << "), max over cells " << hi.back() << " (median " << hi[hi.size() / 2] << "); "
                  << nCells << " cells, " << nF << " field dofs per cell" << std::endl;
      }
      auto zeroLike = [&]() { V z(nt); for (size_t a = 0; a < nt; ++a) z[a] = Eigen::VectorXd::Zero(Eigen::Index(fullSize[a])); return z; };
      auto applyFieldBlocks = [&](const Eigen::VectorXd &rf) {
        Eigen::VectorXd zf = Eigen::VectorXd::Zero(rf.size());
        for (size_t k = 0; k < nCells; ++k)
        {
          Eigen::VectorXd v(static_cast<Eigen::Index>(nF)); for (size_t i = 0; i < nF; ++i) v(Eigen::Index(i)) = rf(fIdx[k][i]);
          const Eigen::VectorXd w = SffInv[k] * v; for (size_t i = 0; i < nF; ++i) zf(fIdx[k][i]) = w(Eigen::Index(i));
        }
        return zf;
      };
      using Op = std::function<V(const V &)>;
      Op opS = [&](const V &v) { return applyFull(v); };
      Op opTT = [&](const V &v) { V w = v; w[fB].setZero(); V q = applyFull(w); q[fB].setZero(); return q; };
      Op precJ = [&](const V &r) { V z(nt); for (size_t a = 0; a < nt; ++a) z[a] = Dinv[a].cwiseProduct(r[a]); return z; };
      Op precJtt = [&](const V &r) { V z = precJ(r); z[fB].setZero(); return z; };
      Op precB = [&](const V &r) { V z = precJ(r); z[fB] = applyFieldBlocks(r[fB]); return z; };
      long innerTotal = 0, innerCalls = 0;
      const double innerTol = std::getenv("CAMELLIA_PRECOND_INNER_TOL") ? std::atof(std::getenv("CAMELLIA_PRECOND_INNER_TOL")) : 1e-8;
      Op solveTT = [&](const V &r0) {
        V x = zeroLike(), r = r0; r[fB].setZero(); V z = precJtt(r), p = z; double rz = fdot(r, z); const double n0 = std::sqrt(fdot(r, r));
        int k = 0;
        for (; k < 5000 && std::sqrt(fdot(r, r)) > innerTol * n0 && rz > 0; ++k)
        {
          const V q = opTT(p); const double alpha = rz / fdot(p, q);
          for (size_t a = 0; a < nt; ++a) { x[a] += alpha * p[a]; r[a] -= alpha * q[a]; }
          z = precJtt(r); const double rzn = fdot(r, z), beta = rzn / rz; rz = rzn;
          for (size_t a = 0; a < nt; ++a) p[a] = z[a] + beta * p[a];
        }
        innerTotal += k; ++innerCalls;
        return x;
      };
      Op precE = [&](const V &r) { V z = solveTT(r); z[fB] = applyFieldBlocks(r[fB]); return z; };
      // preconditioned CG from a random rhs; Ritz values of M^-1 S from the CG coefficients (as cgEnergy); steps to 1e-8
      std::mt19937 gen(2026); std::normal_distribution<double> nd;
      auto randomV = [&](bool fieldToo, bool tracesToo) {
        V b = zeroLike();
        for (size_t a = 0; a < nt; ++a) if ((a == fB && fieldToo) || (a != fB && tracesToo)) for (Eigen::Index i = 0; i < b[a].size(); ++i) b[a](i) = nd(gen);
        return b;
      };
      auto pcgRitz = [&](const Op &op, const Op &prec, int steps, const V &b, const std::string &tag) {
        const auto t1 = clock::now();
        V x = zeroLike(), r = b, z = prec(r), p = z; double rz = fdot(r, z); const double n0 = std::sqrt(fdot(r, r));
        std::vector<double> dd, ee; double alphaPrev = 0, betaPrev = 0; int to8 = -1;
        for (int k = 0; k < steps && rz > 0; ++k)
        {
          const V q = op(p); const double pq = fdot(p, q);
          if (!(pq > 0)) { std::cout << "PRECOND " << tag << ": non-positive curvature at " << k << std::endl; break; }
          const double alpha = rz / pq;
          for (size_t a = 0; a < nt; ++a) r[a] -= alpha * q[a];
          if (to8 < 0 && std::sqrt(fdot(r, r)) < 1e-8 * n0) to8 = k + 1;
          z = prec(r); const double rzn = fdot(r, z), beta = rzn / rz;
          dd.push_back(1.0 / alpha + (k > 0 ? betaPrev / alphaPrev : 0.0)); ee.push_back(std::sqrt(std::abs(beta)) / alpha);
          alphaPrev = alpha; betaPrev = beta; rz = rzn;
          for (size_t a = 0; a < nt; ++a) p[a] = z[a] + beta * p[a];
        }
        const size_t m = dd.size(); Mat T = Mat::Zero(Eigen::Index(m), Eigen::Index(m));
        for (size_t i = 0; i < m; ++i) { T(Eigen::Index(i), Eigen::Index(i)) = dd[i]; if (i + 1 < m) T(Eigen::Index(i), Eigen::Index(i + 1)) = T(Eigen::Index(i + 1), Eigen::Index(i)) = ee[i]; }
        const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Mat>(T, Eigen::EigenvaluesOnly).eigenvalues();
        std::cout << "PRECOND " << tag << " (" << m << " steps): Ritz [" << ev(0) << ", " << ev(Eigen::Index(m) - 1) << "] kappa >= " << ev(Eigen::Index(m) - 1) / ev(0)
                  << "; steps to |r| < 1e-8 |r0|: " << (to8 < 0 ? std::string("not reached") : std::to_string(to8)) << " (" << seconds(t1) << " s)" << std::endl;
        return std::pair<double, double>{ev(0), ev(Eigen::Index(m) - 1)};
      };
      const int N = std::getenv("CAMELLIA_PRECOND_STEPS") ? std::atoi(std::getenv("CAMELLIA_PRECOND_STEPS")) : 400;
      const V bAll = randomV(true, true), bTT = randomV(false, true);
      for (int s : {N, 2 * N}) pcgRitz(opS, precJ, s, bAll, "Jacobi D^-1 S~");
      for (int s : {N, 2 * N}) pcgRitz(opTT, precJtt, s, bTT, "Jacobi on the trace block D_tt^-1 S~_tt");
      for (int s : {N, 2 * N}) pcgRitz(opS, precB, s, bAll, "cheap block (exact field cell blocks + trace Jacobi)");
      const int NE = std::getenv("CAMELLIA_PRECOND_EXACT_STEPS") ? std::atoi(std::getenv("CAMELLIA_PRECOND_EXACT_STEPS")) : 60;
      if (NE > 0)
        for (int s : {NE, 2 * NE})
        {
          innerTotal = 0; innerCalls = 0;
          const auto ev = pcgRitz(opS, precE, s, bAll, "exact block diag(S~_ff, S~_tt)");
          const double c = std::max(0.0, 1.0 - ev.first);   // lambda_min(B^-1 S) = 1 - sqrt(c), c = 1 - lambda_min(S_ff^-1 S_f)
          std::cout << "PRECOND coupling: lambda_min(S_ff^-1 S_f) = 1 - (1 - lambda_min)^2 = " << 1.0 - c * c << " (inner trace PCG: "
                    << double(innerTotal) / std::max(1L, innerCalls) << " steps per call, tolerance " << innerTol << ")" << std::endl;
        }
      // low modes of D^-1/2 S~ D^-1/2: Lanczos with full reorthogonalization, Ritz vectors
      const int NL = std::getenv("CAMELLIA_PRECOND_MODE_STEPS") ? std::atoi(std::getenv("CAMELLIA_PRECOND_MODE_STEPS")) : 250;
      const int nModes = 8;
      if (NL > 0)
      {
        const auto t1 = clock::now();
        V dh(nt); for (size_t a = 0; a < nt; ++a) dh[a] = Dinv[a].cwiseSqrt();
        Op opA = [&](const V &v) { V w(nt); for (size_t a = 0; a < nt; ++a) w[a] = dh[a].cwiseProduct(v[a]); V q = applyFull(w); for (size_t a = 0; a < nt; ++a) q[a] = dh[a].cwiseProduct(q[a]); return q; };
        std::vector<V> Qb; std::vector<double> al, be;
        V q = bAll; { const double n = std::sqrt(fdot(q, q)); for (auto &e : q) e /= n; }
        for (int k = 0; k < NL; ++k)
        {
          Qb.push_back(q);
          V w = opA(q);
          const double a = fdot(w, q); al.push_back(a);
          for (const auto &qq : Qb) { const double h = fdot(w, qq); for (size_t b = 0; b < nt; ++b) w[b] -= h * qq[b]; }   // full reorthogonalization
          for (const auto &qq : Qb) { const double h = fdot(w, qq); for (size_t b = 0; b < nt; ++b) w[b] -= h * qq[b]; }
          const double bn = std::sqrt(fdot(w, w)); be.push_back(bn);
          if (!(bn > 0)) break;
          for (auto &e : w) e /= bn; q = w;
        }
        const size_t m = al.size(); Mat T = Mat::Zero(Eigen::Index(m), Eigen::Index(m));
        for (size_t i = 0; i < m; ++i) { T(Eigen::Index(i), Eigen::Index(i)) = al[i]; if (i + 1 < m) T(Eigen::Index(i), Eigen::Index(i + 1)) = T(Eigen::Index(i + 1), Eigen::Index(i)) = be[i]; }
        Eigen::SelfAdjointEigenSolver<Mat> es(T);
        // base (coarse) field space: per axis, the base interval of each fine cell (weight inheritance), Legendre degree < nbF
        std::array<std::vector<std::pair<double, double>>, 4> base;
        std::array<std::vector<size_t>, 4> baseIdx; std::array<size_t, 4> nBase{};
        for (size_t d = 0; d < 4; ++d)
        {
          base[d] = weightCells(axes[d].vertices, norm, d);
          std::vector<std::pair<double, double>> uniq;
          for (const auto &ab : base[d])
          {
            size_t j = 0; while (j < uniq.size() && !(std::abs(uniq[j].first - ab.first) < 1e-12 && std::abs(uniq[j].second - ab.second) < 1e-12)) ++j;
            if (j == uniq.size()) uniq.push_back(ab);
            baseIdx[d].push_back(j);
          }
          nBase[d] = uniq.size();
        }
        auto legendreP = [](int k, double z) { double p0 = 1, p1 = z; if (k == 0) return 1.0; for (int j = 2; j <= k; ++j) { const double p2 = ((2 * j - 1) * z * p1 - (j - 1) * p0) / j; p0 = p1; p1 = p2; } return p1; };
        // per axis and fine cell: A (nbF x nbF): coarse Legendre coefficient (2k+1)/H int v L_k from the fine field coefficients;
        // mean factor m (1 x nbF): (1/h) int phi
        std::array<std::vector<Mat>, 4> Aproj, meanF;
        for (size_t d = 0; d < 4; ++d)
          for (size_t c = 0; c < cells[d]; ++c)
          {
            const Mat Fd = axes[d].field.block(Eigen::Index(c * nq[d]), Eigen::Index(c * nbF[d]), Eigen::Index(nq[d]), Eigen::Index(nbF[d]));
            const Eigen::VectorXd w = axes[d].weights.segment(Eigen::Index(c * nq[d]), Eigen::Index(nq[d]));
            const Eigen::VectorXd x = axes[d].points.segment(Eigen::Index(c * nq[d]), Eigen::Index(nq[d]));
            const double A0 = base[d][c].first, H = base[d][c].second - base[d][c].first, h = axes[d].vertices[c + 1] - axes[d].vertices[c];
            Mat L(Eigen::Index(nq[d]), Eigen::Index(nbF[d]));
            for (size_t i = 0; i < nq[d]; ++i) for (size_t k = 0; k < nbF[d]; ++k) L(Eigen::Index(i), Eigen::Index(k)) = legendreP(int(k), 2.0 * (x(Eigen::Index(i)) - A0) / H - 1.0);
            Mat A = L.transpose() * w.asDiagonal() * Fd;
            for (size_t k = 0; k < nbF[d]; ++k) A.row(Eigen::Index(k)) *= double(2 * k + 1) / H;
            Aproj[d].push_back(A);
            meanF[d].push_back(Mat((w.transpose() * Fd) / h));
          }
        const char *outPath = std::getenv("CAMELLIA_PRECOND_STUDY_OUT");
        std::ofstream csv(outPath ? outPath : "precond_modes.csv");
        csv << "mode,lambda,cx,ct,cux,cuz,x,t,ux,uz,mean\n";
        for (int j = 0; j < std::min<int>(nModes, int(m)); ++j)
        {
          const Eigen::VectorXd s = es.eigenvectors().col(j);
          V y = zeroLike(); for (size_t i = 0; i < m; ++i) for (size_t a = 0; a < nt; ++a) y[a] += s(Eigen::Index(i)) * Qb[i][a];
          const V Ay = opA(y); double res = 0; for (size_t a = 0; a < nt; ++a) res += (Ay[a] - es.eigenvalues()(j) * y[a]).squaredNorm();
          double nf = y[fB].squaredNorm(), nAll = fdot(y, y);
          // unscaled field part x_f = P (D^-1/2 y)_f; its L2 norm, the base-mesh projection's, cell means
          const Eigen::VectorXd uf = dh[fB].cwiseProduct(y[fB]);
          std::map<std::array<size_t, 4>, Eigen::VectorXd> coarse;
          double v2 = 0;
          for (size_t c3 = 0; c3 < cells[3]; ++c3) for (size_t c2 = 0; c2 < cells[2]; ++c2) for (size_t c1 = 0; c1 < cells[1]; ++c1) for (size_t c0 = 0; c0 < cells[0]; ++c0)
          {
            const std::array<size_t, 4> c{c0, c1, c2, c3}; const size_t k = cellLin(c);
            Eigen::VectorXd xk(static_cast<Eigen::Index>(nF)); for (size_t i = 0; i < nF; ++i) xk(Eigen::Index(i)) = pCell[k](Eigen::Index(i)) * uf(fIdx[k][i]);
            v2 += xk.dot(Mcell[k] * xk);
            const Eigen::VectorXd ck = kron(Aproj[3][c3], kron(Aproj[2][c2], kron(Aproj[1][c1], Aproj[0][c0]))) * xk;
            const std::array<size_t, 4> bc{baseIdx[0][c0], baseIdx[1][c1], baseIdx[2][c2], baseIdx[3][c3]};
            auto it = coarse.find(bc); if (it == coarse.end()) coarse[bc] = ck; else it->second += ck;
            const double mean = (kron(meanF[3][c3], kron(meanF[2][c2], kron(meanF[1][c1], meanF[0][c0]))) * xk)(0);
            csv << j << ',' << es.eigenvalues()(j) << ',' << c0 << ',' << c1 << ',' << c2 << ',' << c3 << ','
                << 0.5 * (axes[0].vertices[c0] + axes[0].vertices[c0 + 1]) << ',' << 0.5 * (axes[1].vertices[c1] + axes[1].vertices[c1 + 1]) << ','
                << 0.5 * (axes[2].vertices[c2] + axes[2].vertices[c2 + 1]) << ',' << 0.5 * (axes[3].vertices[c3] + axes[3].vertices[c3 + 1]) << ',' << mean << '\n';
          }
          double p2 = 0;
          for (const auto &kv : coarse)
          {
            std::array<double, 4> H; for (size_t d = 0; d < 4; ++d) { size_t c = 0; while (baseIdx[d][c] != kv.first[d]) ++c; H[d] = base[d][c].second - base[d][c].first; }
            for (Eigen::Index i = 0; i < kv.second.size(); ++i)
            {
              size_t q = size_t(i); double wnorm = 1;
              for (size_t d = 0; d < 4; ++d) { const size_t kk = q % nbF[d]; q /= nbF[d]; wnorm *= H[d] / double(2 * kk + 1); }
              p2 += kv.second(i) * kv.second(i) * wnorm;
            }
          }
          std::cout << "PRECOND mode " << j << ": lambda(D^-1/2 S~ D^-1/2) " << es.eigenvalues()(j) << " residual " << std::sqrt(res)
                    << "; field share of |y|^2 " << nf / nAll << "; base-mesh field projection captures " << (v2 > 0 ? std::sqrt(p2 / v2) : 0.0)
                    << " of the field part's L2 norm" << std::endl;
        }
        std::cout << "PRECOND Lanczos (" << m << " steps, full reorthogonalization): lambda_max " << es.eigenvalues()(Eigen::Index(m) - 1)
                  << ", base mesh " << nBase[0] << " x " << nBase[1] << " x " << nBase[2] << " x " << nBase[3] << " (" << seconds(t1) << " s)" << std::endl;
      }
      std::cout << "PRECOND study done (" << seconds(tStudy) << " s)" << std::endl;
      std::exit(0);
    }
    // scoreOnly without an iterate (the loop's union mesh, CAMELLIA_SCORE_FAST): no solve; a zero placeholder solution,
    // since only the candidates' J values are wanted
    auto zeroSolution = [&]() {
      BlockVector z(nt);
      for (size_t a = 0; a < nt; ++a)
      {
        const auto &n = system.sizes[a + 1];
        z(a) = toTT(Eigen::VectorXd::Zero(Eigen::Index(n[0] * n[1] * n[2] * n[3])), n, 1e-12);
      }
      return z;
    };
    BlockVector yS = (opt.scoreOnly && opt.iterate && opt.iterate->block_size == nt) ? *opt.iterate
                   : opt.scoreOnly ? zeroSolution()
                   : fullPCG ? solveFullPCG(nullptr, 1.0)
                   : anySplit ? solveSplitAxes(sysS, rhsS, axes, opt.split, 1e-14, opt.amen, false)
                              : DpgBoba::solveAmen(sysS.matrix, rhsS, amenOpt, std::function<double(const BlockVector &)>(residualS),
                                                   packedMode ? &packedS : nullptr,
                                                   (opt.iterate && opt.iterate->block_size == nt) ? opt.iterate : nullptr);
    if (opt.iterate && opt.iterate->block_size == nt) std::cout << "explicit_S amen: warm start from the previous iterate" << std::endl;
    auto yVec = [&](const BlockVector &y) { std::vector<TTVector> v(nt); for (size_t a = 0; a < nt; ++a) v[a] = y(a); return v; };
    energySetup();
    double Jprev = -1, rnPrev = -1;
    bool lastPassPCG = false;
    const bool pcgPasses = std::getenv("CAMELLIA_EXPLICIT_S_PCG_PASSES") && std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_PCG_PASSES")) != 0;
    BlockVector yPrev;
    std::vector<Eigen::VectorXd> pPrev, qPrev;   // outer FCG: the previous direction and S~ times it
    ExplicitSchurOptions::EnergyResult Eprev;
    const double s0 = std::sqrt(J0);
    for (int it = 0; !opt.scoreOnly; ++it)
    {
      const auto ti = clock::now();
      std::vector<Eigen::VectorXd> yFull(nt), target(nt);
      for (size_t a = 0; a < nt; ++a) yFull[a] = toFull(yS(a));
      const auto Sy = applyFull(yFull);
      double rn = 0, cn = 0;
      std::vector<Eigen::VectorXd> cF(nt);
      for (size_t a = 0; a < nt; ++a) { cF[a] = toFull(ct[a]); target[a] = cF[a] - Sy[a]; rn += target[a].squaredNorm(); cn += cF[a].squaredNorm(); }
      rn = std::sqrt(rn);
      const double esSafety = std::getenv("CAMELLIA_EXPLICIT_S_ES_SAFETY") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_ES_SAFETY")) : 1.25;
      // full-vector PCG: the check's own PCG iterate corrects y (CAMELLIA_EXPLICIT_S_CHECK_CORRECT=0: the old check)
      const bool correctCheck = fullPCG && opt.theta > 0
                                && !(std::getenv("CAMELLIA_EXPLICIT_S_CHECK_CORRECT") && std::atoi(std::getenv("CAMELLIA_EXPLICIT_S_CHECK_CORRECT")) == 0);
      std::vector<Eigen::VectorXd> dCorr;
      const auto E = reportEnergy(it == 0 ? "solve" : "pass " + std::to_string(it), yVec(yS), yFull, cF, Sy, target,
                                  correctCheck ? &dCorr : nullptr, esSafety);
      // CAMELLIA_CHECK_CALIBRATE=1 (12-04 audit 4.1): converge the corrected iterate's remaining error by Jacobi-PCG (tail
      // < 1e-8 of the sum, up to 5000 steps) and compare: e_s(y) true = sqrt(sum_check + e_s(y + d)^2) against the check's
      // lower bound sqrt(sum_check); e_s(y + d) true against the check's estimate (E.esEst)
      if (correctCheck && dCorr.size() == nt && std::getenv("CAMELLIA_CHECK_CALIBRATE"))
      {
        const auto Sd = applyFull(dCorr);
        std::vector<Eigen::VectorXd> r2(nt), z(nt), p(nt);
        const auto &dinv = jacobiInv();
        auto fd = [&](const std::vector<Eigen::VectorXd> &u, const std::vector<Eigen::VectorXd> &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
        for (size_t a = 0; a < nt; ++a) { r2[a] = target[a] - Sd[a]; z[a] = dinv[a].cwiseProduct(r2[a]); p[a] = z[a]; }
        double rz = fd(r2, z), sum2 = 0; std::vector<double> terms; int k = 0;
        for (; k < 5000 && rz > 0; ++k)
        {
          const auto q = applyFull(p); const double alpha = rz / fd(p, q);
          terms.push_back(alpha * rz); sum2 += alpha * rz;
          for (size_t a = 0; a < nt; ++a) { r2[a] -= alpha * q[a]; z[a] = dinv[a].cwiseProduct(r2[a]); }
          const double rzn = fd(r2, z), beta = rzn / rz; rz = rzn;
          for (size_t a = 0; a < nt; ++a) p[a] = z[a] + beta * p[a];
          if (k >= 8) { double tail = 0; for (size_t j = terms.size() - 8; j < terms.size(); ++j) tail += terms[j]; if (tail < 1e-8 * sum2) break; }
        }
        // the check's sum: J(y) - J(y + d) (E.J is the corrected J; Jy from the uncorrected iterate)
        double cy = 0, ySy = 0; for (size_t a = 0; a < nt; ++a) { cy += cF[a].dot(yFull[a]); ySy += yFull[a].dot(Sy[a]); }
        const double Jy = J0 - 2 * cy + ySy, sumCheck = Jy - E.J;
        const double esTrueY = std::sqrt(std::max(0.0, sumCheck + sum2)), esLowY = std::sqrt(std::max(0.0, sumCheck));
        const double esTrueC = std::sqrt(std::max(0.0, sum2));
        std::cout << "explicit_S check calibration: e_s(y)/sqrt(J0) lower bound " << esLowY / s0 << " converged " << esTrueY / s0
                  << " (ratio " << (esLowY > 0 ? esTrueY / esLowY : 0.0) << "); corrected e_s(y+d)/sqrt(J0) estimate " << E.esEst / s0
                  << " converged " << esTrueC / s0 << " (ratio " << (E.esEst > 0 ? esTrueC / E.esEst : 0.0) << "); theta eta/sqrt(J0) "
                  << opt.theta * E.etaEst / s0 << " (" << k << " steps)" << std::endl;
      }
      if (correctCheck && dCorr.size() == nt)
      {
        const double roundTol = std::getenv("CAMELLIA_EXPLICIT_S_PCG_ROUND") ? std::atof(std::getenv("CAMELLIA_EXPLICIT_S_PCG_ROUND")) : 1e-6;
        for (size_t a = 0; a < nt; ++a) { yFull[a] += dCorr[a]; yS(a) = toTT(yFull[a], system.sizes[a + 1], roundTol); }
      }
      // accepted: a converged estimate, with the safety factor, below theta eta (eta from J - (safety e_s)^2)
      const bool checkPassed = opt.theta > 0 && E.status == 0
                               && esSafety * E.esEst <= opt.theta * std::sqrt(std::max(0.0, E.J - esSafety * esSafety * E.esEst * E.esEst));
      ExplicitSchurOptions::EnergyResult Enow{J0, E.J, E.etaEst, E.esEst, esSafety * E.esEst, rn / std::sqrt(cn)};
      Enow.esLowerBound = E.status != 0; Enow.checkPassed = checkPassed || opt.theta <= 0;
      // a correction pass that makes the residual grow (an operator that is not numerically SPD, or a failed inner
      // solve) is undone, and the passes stop: corrections must not amplify the error
      // (outer FCG minimizes the energy, not the residual: there the test is that J = eta^2 + e_s^2 decreases)
      // Every pass is judged by J (11-28 audit 5): J = eta^2 + e_s^2 with the exact operator, so a pass that lowers J has
      // lowered the energy error; |r~| can fall while J rises (level 2, slab 1 substep 4: |r~| 0.0060 -> 0.0058, J +7%).
      (void)lastPassPCG;
      const bool worse = Jprev >= 0 && !(E.J < Jprev);
      if (worse)
      {
        std::cout << "explicit_S staged: pass " << it << " raised J (" << std::setprecision(10) << Jprev << " -> " << E.J << std::setprecision(6)
                  << "; |r~|/|c~| " << rnPrev / std::sqrt(cn) << " -> " << rn / std::sqrt(cn) << "); keeping the previous iterate and stopping the passes" << std::endl;
        yS = yPrev;
        if (opt.energy) *opt.energy = Eprev;
        if (opt.sCache) opt.sCache->lastPasses = std::max(1, it);
        break;
      }
      if (opt.energy) *opt.energy = Enow;
      rnPrev = rn; Eprev = Enow;
      // a posteriori: J_prev - J = e_s(prev)^2 - e_s^2 <= e_s(prev)^2 (a lower bound, sharp once e_s << e_s(prev))
      if (Jprev >= 0)
        std::cout << "explicit_S energy pass " << it << ": a posteriori e_s(previous)/sqrt(J0) >= "
                  << std::sqrt(std::max(0.0, Jprev - E.J)) / s0 << std::endl;
      Jprev = E.J;
      if (opt.sCache) opt.sCache->lastPasses = it;   // overwritten below if another pass runs
      if (it >= opt.refinements)
      {
        if (!Enow.checkPassed)
          std::cout << "explicit_S staged: pass limit reached; keeping an iterate whose check did not pass (e_s/eta >= "
                    << (E.etaEst > 0 ? E.esEst / E.etaEst : -1.0) << ")" << std::endl;
        break;
      }
      yPrev = yS;
      if (checkPassed)
      {
        std::cout << "explicit_S staged: stop after " << it << " passes, e_s ~ " << E.esEst / s0 << " (x" << esSafety << " = "
                  << esSafety * E.esEst / s0 << ") <= theta eta = " << opt.theta * E.etaEst / s0 << " (relative to sqrt(J0))" << std::endl;
        break;
      }
      // CAMELLIA_EXPLICIT_S_PCG_PASSES=1 (with AMEn): the correction passes by full-vector PCG with the exact operator,
      // from the current iterate, instead of AMEn on the compressed S~ (11-28: at level 2 the AMEn correction solves
      // stalled at 40-100% of their rhs, consistent with S~'s compression error dominating small residuals).  The result
      // is rounded to TT at the energy-aware tolerance of the AMEn passes (0.3 theta eta / sqrt(lambda_max) relative).
      if (pcgPasses && !fullPCG)
      {
        double yn2 = 0; for (size_t a = 0; a < nt; ++a) yn2 += yFull[a].squaredNorm();
        const double rrP = ritzLmax > 0 && yn2 > 0 ? std::max(1e-12, 0.3 * opt.theta * E.etaEst / std::sqrt(ritzLmax) / std::sqrt(yn2)) : 1e-6;
        std::cout << "explicit_S pass " << it + 1 << ": full-vector PCG with the exact operator from the current iterate (target x"
                  << std::pow(0.5, it + 1) << ", TT rounding " << rrP << ")" << std::endl;
        yS = solveFullPCG(&yFull, std::pow(0.5, it + 1), rrP);
        lastPassPCG = true;
        continue;
      }
      if (fullPCG)
      {
        lastPassPCG = true;
        std::cout << "explicit_S pass " << it + 1 << ": full-vector PCG continued from the current iterate (target x" << std::pow(0.5, it + 1) << ")" << std::endl;
        yS = solveFullPCG(&yFull, std::pow(0.5, it + 1));
        continue;
      }
      BlockVector rhsR(nt);
      for (size_t a = 0; a < nt; ++a) rhsR(a) = toTT(target[a], system.sizes[a + 1], opt.refineRhsTolerance);
      std::cout << "explicit_S pass " << it + 1 << ": |r~|/|c~|=" << rn / std::sqrt(cn) << " residual ranks";
      for (size_t a = 0; a < nt; ++a) std::cout << " " << maxRank4(rhsR(a));
      std::cout << " (rhs tolerance " << opt.refineRhsTolerance << ", " << seconds(ti) << " s)" << std::endl;
      // the correction's own certificate: |r - S~ d| / |r|, matrix-free
      const auto residualD = [&](const BlockVector &d) {
        std::vector<Eigen::VectorXd> dFull(nt); double num = 0;
        for (size_t a = 0; a < nt; ++a) dFull[a] = toFull(d(a));
        const auto Sd = applyFull(dFull);
        for (size_t a = 0; a < nt; ++a) num += (target[a] - Sd[a]).squaredNorm();
        return std::sqrt(num) / rn;
      };
      DpgBoba::AmenOptions corrOpt = amenOpt;
      if (opt.theta > 0) corrOpt.tolerance = opt.refineInnerReduction;
      // the correction solve starts at low rank and is rank-growth limited (kickrank per sweep); a larger kick for it
      // alone: PLANAR_MITL_TT_CORR_KICKRANK
      if (const char *k = std::getenv("PLANAR_MITL_TT_CORR_KICKRANK")) corrOpt.kickrank = std::atoi(k);
      const auto ts = clock::now();
      // start from the truncated residual (S~ is Jacobi-scaled: a Richardson step), not from rank one
      BlockVector guess = rhsR;
      const double guessTol = std::getenv("PLANAR_MITL_TT_CORR_GUESS_TOL") ? std::atof(std::getenv("PLANAR_MITL_TT_CORR_GUESS_TOL")) : opt.refineGuessTolerance;
      for (size_t a = 0; a < nt; ++a) DpgBoba::round(guess(a), guessTol);
      bool warmCorrection = false;
      if (std::getenv("PLANAR_MITL_TT_CORR_WARM") && opt.sCache && opt.sCache->lastCorrection && opt.sCache->lastCorrection->block_size == nt)
      {
        bool same = true;
        for (size_t a = 0; a < nt && same; ++a)
          for (size_t d = 0; d < 4; ++d) same = same && (*opt.sCache->lastCorrection)(a).sizes()[d] == rhsR(a).sizes()[d];
        if (same) { guess = *opt.sCache->lastCorrection; warmCorrection = true; }
      }
      if (warmCorrection) std::cout << "explicit_S pass " << it + 1 << ": correction warm start from the previous correction" << std::endl;
      BlockVector dS = DpgBoba::solveAmen(sysS.matrix, rhsR, corrOpt, std::function<double(const BlockVector &)>(residualD),
                                          packedMode ? &packedS : nullptr, (opt.theta > 0 || warmCorrection) ? &guess : nullptr);
      if (opt.sCache) opt.sCache->lastCorrection = std::make_shared<BlockVector>(dS);
      double ynorm2 = 0;
      double rr = opt.refineRounding > 0 ? opt.refineRounding : 1e-8;
      if (opt.outerFCG)
      {
        // FCG(1): p = z - beta p_prev (S~-conjugate to p_prev), alpha = p^T r / p^T S~ p, y += alpha p (full vectors)
        std::vector<Eigen::VectorXd> p(nt);
        for (size_t a = 0; a < nt; ++a) p[a] = toFull(dS(a));
        double beta = 0;
        if (!pPrev.empty())
        {
          double zq = 0, pq = 0;
          for (size_t a = 0; a < nt; ++a) { zq += p[a].dot(qPrev[a]); pq += pPrev[a].dot(qPrev[a]); }
          beta = pq > 0 ? zq / pq : 0.0;
          for (size_t a = 0; a < nt; ++a) p[a] -= beta * pPrev[a];
        }
        const auto q = applyFull(p);
        double pr = 0, pSp = 0;
        for (size_t a = 0; a < nt; ++a) { pr += p[a].dot(target[a]); pSp += p[a].dot(q[a]); }
        const double alpha = pSp > 0 ? pr / pSp : 1.0;
        for (size_t a = 0; a < nt; ++a) { yFull[a] += alpha * p[a]; ynorm2 += yFull[a].squaredNorm(); }
        if (opt.theta > 0) rr = std::max(1e-12, 0.3 * opt.theta * E.etaEst / std::sqrt(ritzLmax) / std::sqrt(ynorm2));
        for (size_t a = 0; a < nt; ++a) yS(a) = toTT(yFull[a], system.sizes[a + 1], rr);
        pPrev = std::move(p); qPrev = q;
        std::cout << "explicit_S pass " << it + 1 << ": outer FCG alpha " << alpha << " beta " << beta << std::endl;
      }
      else
      {
        for (size_t a = 0; a < nt; ++a) { yS(a) += dS(a); ynorm2 += std::pow(boba::norm_frobenius(yS(a)), 2); }
        if (opt.theta > 0) rr = std::max(1e-12, 0.3 * opt.theta * E.etaEst / std::sqrt(ritzLmax) / std::sqrt(ynorm2));
        for (size_t a = 0; a < nt; ++a) DpgBoba::round(yS(a), rr);
      }
      std::cout << "explicit_S pass " << it + 1 << ": correction solve " << seconds(ts) << " s (to " << corrOpt.tolerance
                << "), ranks(y)=";
      for (size_t a = 0; a < nt; ++a) std::cout << (a ? "," : "") << maxRank4(yS(a));
      std::cout << " (rounding " << rr << ")" << std::endl;
    }
    if (opt.iterate) *opt.iterate = yS;
    if (opt.scoreY.size() == nt)
    {
      // coarse-to-fine score: J (exact operator, this solve's fields) of the prolongated coarse solution (and of any
      // further candidates), new-face traces chosen to minimize J where masked, against J of this solve's solution
      const auto tsc = clock::now();
      auto fdot = [&](const std::vector<Eigen::VectorXd> &u, const std::vector<Eigen::VectorXd> &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
      std::vector<Eigen::VectorXd> c(nt), yF(nt);
      for (size_t a = 0; a < nt; ++a) { c[a] = toFull(ct[a]); yF[a] = toFull(yS(a)); }
      auto Jof = [&](const std::vector<Eigen::VectorXd> &y, std::vector<Eigen::VectorXd> *rOut) {
        const auto Sy = applyFull(y); std::vector<Eigen::VectorXd> r(nt);
        for (size_t a = 0; a < nt; ++a) r[a] = c[a] - Sy[a];
        const double J = J0 - fdot(c, y) - fdot(y, r);
        if (rOut) *rOut = std::move(r);
        return J;
      };
      const double JF = Jof(yF, nullptr);
      // J of one candidate (unscaled full vectors, optional new-face mask): returns {J before, J after the masked
      // minimization, new dofs, steps}
      auto scoreOne = [&](const std::vector<Eigen::VectorXd> &Y, const std::vector<Eigen::VectorXd> &M) {
        std::vector<Eigen::VectorXd> yP(nt), mk(nt);
        for (size_t a = 0; a < nt; ++a)
        {
          if (Y[a].size() != c[a].size()) throw std::runtime_error("explicit_S score: block size mismatch");
          yP[a].resize(c[a].size()); mk[a] = Eigen::VectorXd::Zero(c[a].size());
          const auto &n = blocks[a].global;
          for (size_t g = 0; g < fullSize[a]; ++g)
          {
            size_t q = g; double pv = 1;
            for (size_t d = 0; d < 4; ++d) { pv *= pf[a][d](q % n[d]); q /= n[d]; }
            pv *= rAt(a, long(g));
            yP[a](Eigen::Index(g)) = pv != 0 ? Y[a](Eigen::Index(g)) / pv : 0.0;   // scaled = unscaled / P
          }
          if (M.size() == nt && M[a].size() == c[a].size()) mk[a] = M[a];
        }
        std::vector<Eigen::VectorXd> r;
        const double JP0 = Jof(yP, &r);
        double JP = JP0; int steps = 0; double nNew = 0;
        for (size_t a = 0; a < nt; ++a) nNew += mk[a].sum();
        if (nNew > 0)
        {
          const auto &dinv = jacobiInv();
          std::vector<Eigen::VectorXd> z(nt), pp(nt);
          for (size_t a = 0; a < nt; ++a) { z[a] = mk[a].cwiseProduct(dinv[a].cwiseProduct(r[a])); pp[a] = z[a]; }
          double rz = fdot(r, z), sum = 0; std::vector<double> dec;
          while (steps < 2000 && rz > 0)
          {
            auto q = applyFull(pp); for (size_t a = 0; a < nt; ++a) q[a] = mk[a].cwiseProduct(q[a]);
            const double pq = fdot(pp, q); if (!(pq > 0)) break;
            const double alpha = rz / pq;
            for (size_t a = 0; a < nt; ++a) { yP[a] += alpha * pp[a]; r[a] -= alpha * q[a]; z[a] = mk[a].cwiseProduct(dinv[a].cwiseProduct(r[a])); }
            dec.push_back(alpha * rz); sum += alpha * rz; ++steps;
            static const int minSteps = std::getenv("CAMELLIA_SCORE_MIN_STEPS") ? std::atoi(std::getenv("CAMELLIA_SCORE_MIN_STEPS")) : 8;
            if (steps >= std::max(8, minSteps)) { double tail = 0; for (size_t j = dec.size() - 8; j < dec.size(); ++j) tail += dec[j]; if (tail < 1e-8 * sum) break; }
            const double rzNew = fdot(r, z), beta = rzNew / rz; rz = rzNew;
            for (size_t a = 0; a < nt; ++a) pp[a] = z[a] + beta * pp[a];
          }
          JP = Jof(yP, nullptr);   // exact, not the recurrence
        }
        return std::array<double, 4>{JP0, JP, nNew, double(steps)};
      };
      const auto sc = scoreOne(opt.scoreY, opt.scoreMask);
      const double JP0 = sc[0], JP = sc[1];
      if (opt.scoreResults) { opt.scoreResults->clear(); opt.scoreResults->push_back(JP); opt.scoreResults->push_back(JF); }
      std::cout << std::setprecision(10) << "explicit_S score: J(P u_coarse) " << JP0 << " -> " << JP << " with " << sc[2]
                << " new-face dofs chosen (" << int(sc[3]) << " PCG steps); J(u_fine) " << JF << "; J0 " << J0 << std::setprecision(6)
                << "; sqrt(J/J0) coarse " << std::sqrt(std::max(0.0, JP) / J0) << " fine " << std::sqrt(std::max(0.0, JF) / J0)
                << "; rho = 1 - J_fine/J_coarse = " << 1.0 - JF / JP << " (" << seconds(tsc) << " s)" << std::endl;
      for (const auto &cand : opt.scoreExtra)
      {
        const auto e = scoreOne(cand.y, cand.mask);
        if (opt.scoreResults) opt.scoreResults->push_back(e[1]);
        std::cout << std::setprecision(10) << "explicit_S score[" << cand.label << "]: J(P u) " << e[0] << " -> " << e[1] << " with " << e[2]
                  << " new-face dofs chosen (" << int(e[3]) << " PCG steps); J(P u_coarse) " << JP << std::setprecision(6)
                  << "; common-norm rho = 1 - J(P u)/J(P u_coarse) = " << 1.0 - e[1] / JP << " (this mesh's own solution: "
                  << 1.0 - JF / JP << ")" << std::endl;
      }
    }
    if (opt.oscLoad)
    {
      const Eigen::VectorXd dl = toFull(*opt.oscLoad);
      std::array<std::vector<double>, 4> ob; for (size_t d = 0; d < 4; ++d) ob[d].assign(cells[d], 0.0);
      std::mutex oLock; double osc2 = 0;
      parallelForEachElement([&](const std::array<size_t, 4> &c, int) {
        Eigen::VectorXd dK(nlocT); bool any = false;
        for (size_t il = 0; il < nlocT; ++il) { dK(il) = dl(testIndex(c, il)); any = any || dK(il) != 0.0; }
        if (!any) return;
        const Eigen::VectorXd eK = separableGramSolve(*sep, classOf(c), dK); const double o = dK.dot(eK);
        std::lock_guard<std::mutex> g(oLock); osc2 += o; for (size_t d = 0; d < 4; ++d) ob[d][c[d]] += o;
      });
      const double Jnow = energyJ(yVec(yS));
      std::cout << "explicit_S inflow oscillation: osc/sqrt(J0) " << std::sqrt(osc2 / J0) << " eta/sqrt(J0) " << std::sqrt(std::max(0.0, Jnow) / J0)
                << " osc/eta " << std::sqrt(osc2 / std::max(1e-300, Jnow)) << std::endl;
      const char *dn[4] = {"x", "t", "u_x", "u_z"};
      for (size_t d = 2; d < 4; ++d)
      {
        std::cout << "explicit_S inflow oscillation band " << dn[d] << ":" << std::setprecision(4);
        for (double v : ob[d]) std::cout << " " << (osc2 > 0 ? v / osc2 : 0.0);
        std::cout << std::setprecision(6) << std::endl;
      }
    }
    // CAMELLIA_SCORE_BAND_ENERGY=1: this solution's element energies summed per band (cell index) in each direction --
    // the free localization of the error (audit 4, 2); one element loop
    if (std::getenv("CAMELLIA_SCORE_BAND_ENERGY"))
    {
      std::array<std::vector<double>, 4> bands;
      const double Jtot = energyJ(yVec(yS), &bands);
      const char *dn[4] = {"x", "t", "u_x", "u_z"};
      for (size_t d = 0; d < 4; ++d)
      {
        std::cout << "explicit_S band energy " << dn[d] << " (J " << Jtot << "):" << std::setprecision(5);
        for (double v : bands[d]) std::cout << " " << v / Jtot;
        std::cout << std::setprecision(6) << std::endl;
      }
    }
    const double amenSeconds = seconds(ta);
    const auto tr = clock::now();
    double rn2 = 0;
    {
      // residual by the matrix-free full-vector apply (exact; the TT St*y product was ~40 s at level 1)
      std::vector<Eigen::VectorXd> yFull(nt), cFullS(nt);
      for (size_t a = 0; a < nt; ++a) { x[a] = yS(a); yFull[a] = toFull(yS(a)); cFullS[a] = toFull(ct[a]); }
      const auto Sy = applyFull(yFull);
      for (size_t a = 0; a < nt; ++a) rn2 += (cFullS[a] - Sy[a]).squaredNorm();
    }
    std::cout << "explicit_S amen |r~|/|c~|=" << std::sqrt(rn2) / cNorm << " rank(y)=";
    for (size_t a = 0; a < nt; ++a) std::cout << (a ? "," : "") << maxRank4(x[a]);
    std::cout << " split=" << opt.split[0] << opt.split[1] << opt.split[2] << opt.split[3] << " seconds=" << seconds(ta) << " cpu=" << ExplicitSchurDetail::cpuSeconds() - cpuA << " (solve " << amenSeconds << ", residual " << seconds(tr) << ")" << std::endl;
  }
  else
  {
  auto fullBounds = [&]() {
    const auto tf = clock::now();
    // Lanczos (CG coefficients) on full vectors from c~, for the Ritz values (lambda_min); exact arithmetic
    std::array<double, 3> result{0, 0, 0};
    {
      const auto tl = clock::now();
      std::vector<Eigen::VectorXd> rr(nt), pp(nt);
      for (size_t a = 0; a < nt; ++a) { rr[a] = toFull(ct[a]); pp[a] = rr[a]; }
      auto fdot = [&](const std::vector<Eigen::VectorXd> &u, const std::vector<Eigen::VectorXd> &w) { double d = 0; for (size_t a = 0; a < nt; ++a) d += u[a].dot(w[a]); return d; };
      double rz = fdot(rr, rr), alphaPrev = 0, betaPrev = 0; std::vector<double> dd, ee;
      for (int k = 0; k < opt.boundsSteps; ++k)
      {
        const auto q = applyFull(pp); const double alpha = rz / fdot(pp, q);
        for (size_t a = 0; a < nt; ++a) rr[a] -= alpha * q[a];
        const double rzNew = fdot(rr, rr), beta = rzNew / rz;
        dd.push_back(1.0 / alpha + (k > 0 ? betaPrev / alphaPrev : 0.0)); ee.push_back(std::sqrt(std::abs(beta)) / alpha);
        for (size_t a = 0; a < nt; ++a) pp[a] = rr[a] + beta * pp[a];
        rz = rzNew; alphaPrev = alpha; betaPrev = beta;
      }
      const size_t m = dd.size(); Mat Tm = Mat::Zero(m, m);
      for (size_t i = 0; i < m; ++i) { Tm(i, i) = dd[i]; if (i + 1 < m) Tm(i, i + 1) = Tm(i + 1, i) = ee[i]; }
      const Eigen::VectorXd ritz = Eigen::SelfAdjointEigenSolver<Mat>(Tm).eigenvalues();
      result[0] = ritz(0); result[1] = ritz(m - 1);
      std::cout << "explicit_S matrix-free Lanczos Ritz [" << ritz(0) << ", " << ritz(m - 1) << "] from " << m << " steps ("
                << seconds(tl) << " s)" << std::endl;
    }
    // Ifpack2-style deterministic power iteration on full vectors
    std::vector<Eigen::VectorXd> v(nt); size_t g0 = 0; double nrm2 = 0;
    for (size_t a = 0; a < nt; ++a)
    {
      v[a].resize(Eigen::Index(fullSize[a]));
      for (size_t g = 0; g < fullSize[a]; ++g) v[a](Eigen::Index(g)) = 1.0 + double((g0 + g) % 97);
      g0 += fullSize[a]; nrm2 += v[a].squaredNorm();
    }
    for (auto &b : v) b /= std::sqrt(nrm2);
    double est = 0, old = 0; int its = 0; double tApply = 0;
    for (its = 1; its <= opt.powerIterations; ++its)
    {
      const auto ta = clock::now(); v = applyFull(v); tApply += seconds(ta);
      double n2 = 0; for (const auto &b : v) n2 += b.squaredNorm();
      old = est; est = std::sqrt(n2); for (auto &b : v) b /= est;
      if (its > 1 && std::abs(est - old) < opt.powerStop * est) break;
    }
    its = std::min(its, opt.powerIterations);
    std::cout << "explicit_S matrix-free power iteration lambda_max ~ " << est << " after " << its << " its ("
              << tApply / its << " s per full-vector apply, " << seconds(tf) << " s in all)" << std::endl;
    reportMemory("after matrix-free bounds");
    result[2] = est;
    return result;
  };
  // --- spectrum bounds by TT Lanczos (CG coefficients)
  double lmin, lmax, ritzMax = 0;
  std::array<double, 3> fullBoundValues{0, 0, 0};
  if (opt.lambdaMaxMode == "fullpower")
  {
    // all bounds matrix-free on full vectors: Lanczos for lambda_min, power iteration for lambda_max (no TT work)
    fullBoundValues = fullBounds();
    lmin = fullBoundValues[0] * opt.lminSafety; ritzMax = fullBoundValues[1]; lmax = ritzMax * 1.05;
  }
  else
  {
    const auto tb = clock::now(); const double bt = opt.boundsTolerance;
    std::vector<TTVector> rr = ct, pp = ct; double rz = dot(rr, rr), alphaPrev = 0, betaPrev = 0;
    std::vector<double> dd, ee;
    for (int k = 0; k < opt.boundsSteps; ++k)
    {
      auto q = applyS(pp, bt); const double alpha = rz / dot(pp, q);
      for (size_t a = 0; a < nt; ++a) { auto aq = q[a]; aq *= -alpha; rr[a] += aq; DpgBoba::round(rr[a], bt); }
      const double rzNew = dot(rr, rr), beta = rzNew / rz;
      dd.push_back(1.0 / alpha + (k > 0 ? betaPrev / alphaPrev : 0.0)); ee.push_back(std::sqrt(std::abs(beta)) / alpha);
      for (size_t a = 0; a < nt; ++a) { pp[a] *= beta; pp[a] += rr[a]; DpgBoba::round(pp[a], bt); }
      rz = rzNew; alphaPrev = alpha; betaPrev = beta;
    }
    const size_t m = dd.size(); Mat Tm = Mat::Zero(m, m);
    for (size_t i = 0; i < m; ++i) { Tm(i, i) = dd[i]; if (i + 1 < m) Tm(i, i + 1) = Tm(i + 1, i) = ee[i]; }
    const Eigen::VectorXd ritz = Eigen::SelfAdjointEigenSolver<Mat>(Tm).eigenvalues();
    lmin = ritz(0) * opt.lminSafety;
    lmax = opt.lambdaMaxMode == "bound" ? lmaxBound : ritz(m - 1) * 1.05;
    ritzMax = ritz(m - 1);
    std::cout << "explicit_S spectrum Ritz [" << ritz(0) << ", " << ritz(m - 1) << "] (" << seconds(tb) << " s); using ["
              << lmin << ", " << lmax << "] (upper: " << (opt.lambdaMaxMode == "bound" ? "element bound" : (opt.lambdaMaxMode == "power" || opt.lambdaMaxMode == "fullpower") ? "power iteration, below" : "Ritz max x 1.05")
              << ") kappa "
              << lmax / lmin << std::endl;
  }

  // Ifpack2-style deterministic power iteration (TensorTpetraRowMatrixDiagnostics.hpp): start 1 + (global index mod 97),
  // normalize every step, stop when the estimate changes by less than powerStop; lambda_max = boostFactor x estimate.
  // Rounded at powerTolerance (tight: the top eigenvectors are high-rank).
  auto patternStart = [&]() {
    std::vector<TTVector> v(nt); size_t g0 = 0;
    for (size_t a = 0; a < nt; ++a)
    {
      Eigen::VectorXd full(fullSize[a]);
      for (size_t g = 0; g < fullSize[a]; ++g) full(g) = 1.0 + double((g0 + g) % 97);
      g0 += fullSize[a]; v[a] = toTT(full, system.sizes[a + 1], 1e-12);
    }
    return v;
  };
  auto normOf = [&](const std::vector<TTVector> &v) { return std::sqrt(dot(v, v)); };
  auto powerStartVector = [&]() {
    if (opt.powerStart == "pattern") return patternStart();
    BlockVector shape(nt); for (size_t a = 0; a < nt; ++a) shape(a) = ct[a];
    const auto guess = DpgBoba::initialGuess(shape, 11);   // seeded rank-one TT per block
    std::vector<TTVector> v(nt); for (size_t a = 0; a < nt; ++a) v[a] = guess(a);
    return v;
  };
  if (opt.lambdaMaxMode == "fullpower")
  {
    const double est = fullBoundValues[2];
    // the exact Lanczos Ritz max is also a lower bound on lambda_max, and after 20 steps usually the better one
    lmax = std::max(opt.boostFactor * est, 1.05 * ritzMax);
    std::cout << "explicit_S using lambda_max = max(" << opt.boostFactor << " x " << est << ", 1.05 x Ritz max " << ritzMax << ") = "
              << lmax << ", lambda_min = " << opt.lminSafety << " x Ritz min = " << lmin << ", kappa " << lmax / lmin << std::endl;
  }
  if (opt.lambdaMaxMode == "power")
  {
    const auto tp = clock::now(); const double pt = opt.powerTolerance;
    auto v = powerStartVector(); double nv = normOf(v); for (auto &b : v) b *= 1.0 / nv;
    double est = 0, old = 0; int it = 0;
    for (it = 1; it <= opt.powerIterations; ++it)
    {
      v = applyS(v, pt); nv = normOf(v); old = est; est = nv;
      for (auto &b : v) b *= 1.0 / nv;
      if (it > 1 && std::abs(est - old) < opt.powerStop * est) break;
    }
    size_t rk = 0; for (const auto &b : v) rk = std::max(rk, maxRank4(b));
    lmax = opt.boostFactor * est;
    std::cout << "explicit_S power iteration lambda_max ~ " << est << " after " << std::min(it, opt.powerIterations)
              << " its (tol " << pt << ", rank " << rk << ", " << seconds(tp) << " s); Lanczos Ritz max " << ritzMax
              << "; using lambda_max = " << opt.boostFactor << " x " << est << " = " << lmax << ", kappa " << lmax / lmin << std::endl;
  }
  if (opt.lambdaMinDiagnosticIterations > 0)
  {
    // shifted power iteration: the top eigenvalue of (sigma I - S~), sigma = lmax, is sigma - lambda_min(S~)
    const auto tm = clock::now(); const double pt = opt.powerTolerance, shift = lmax;
    auto v = patternStart(); double nv = normOf(v); for (auto &b : v) b *= 1.0 / nv;
    double est = 0;
    for (int it = 1; it <= opt.lambdaMinDiagnosticIterations; ++it)
    {
      auto Sv = applyS(v, pt);
      for (size_t a = 0; a < nt; ++a) { auto w = v[a]; w *= shift; Sv[a] *= -1.0; Sv[a] += w; DpgBoba::round(Sv[a], pt); }
      const double rq = dot(v, Sv);            // Rayleigh quotient of (shift I - S~)
      est = shift - rq;
      nv = normOf(Sv); for (size_t a = 0; a < nt; ++a) { v[a] = Sv[a]; v[a] *= 1.0 / nv; }
      if (it % 10 == 0 || it == opt.lambdaMinDiagnosticIterations)
        std::cout << "explicit_S lambda_min diagnostic it=" << it << " Rayleigh estimate " << est << " (Lanczos Ritz min "
                  << lmin / opt.lminSafety << ")" << std::endl;
    }
    std::cout << "explicit_S lambda_min diagnostic: " << est << (est < 0 ? "  NEGATIVE: S~ (as rounded) is indefinite" : "")
              << " (" << seconds(tm) << " s)" << std::endl;
  }

  // --- Chebyshev on S~ y = c~
  const double tol = opt.tolerance, theta = 0.5 * (lmax + lmin), delta = 0.5 * (lmax - lmin), sigma = theta / delta;
  double rho = 1.0 / sigma;
  for (size_t a = 0; a < nt; ++a) { r[a] = ct[a]; dlt[a] = r[a]; dlt[a] *= 1.0 / theta; DpgBoba::round(dlt[a], tol); }
  std::vector<double> history; const auto loop = clock::now(); double tS = 0;
  std::vector<TTVector> xBest = x; double best = 1e300; int bestIt = 0; bool diverged = false;
  for (int k = 1; k <= opt.iterations; ++k)
  {
    for (size_t a = 0; a < nt; ++a) { x[a] += dlt[a]; DpgBoba::round(x[a], tol); }
    const auto ta = clock::now(); auto Sx = applyS(x, tol); tS += seconds(ta);
    double rn2 = 0;
    for (size_t a = 0; a < nt; ++a) { r[a] = ct[a]; r[a] -= Sx[a]; DpgBoba::round(r[a], tol); rn2 += std::pow(boba::norm_frobenius(r[a]), 2); }
    const double rhoNew = 1.0 / (2.0 * sigma - rho);
    for (size_t a = 0; a < nt; ++a) { dlt[a] *= rhoNew * rho; auto mr = r[a]; mr *= 2.0 * rhoNew / delta; dlt[a] += mr; DpgBoba::round(dlt[a], tol); }
    rho = rhoNew;
    history.push_back(std::sqrt(rn2) / cNorm);
    // x_k's residual is r_k (computed from the iterate just updated)
    if (history.back() < best) { best = history.back(); bestIt = k; xBest = x; }
    diverged = history.back() > 10.0 * best;
    bool stagnated = false;
    if (k >= 50) { const auto split = history.end() - 25; stagnated = *std::min_element(split, history.end()) > 0.9 * *std::min_element(history.begin(), split); }
    const bool converged = history.back() < opt.rtol || stagnated || diverged;
    if (k % opt.every == 0 || k == 1 || converged || k == opt.iterations)
    {
      std::cout << "explicit_S chebyshev it=" << k << " |r|/|c|=" << history.back() << " rank(x)=";
      for (size_t a = 0; a < nt; ++a) std::cout << (a ? "," : "") << maxRank4(x[a]);
      std::cout << " rank(Sx)=" << maxRank4(Sx[0]) << " seconds=" << seconds(loop) << " [S " << tS << "]" << std::endl;
    }
    if (converged)
    {
      std::cout << "explicit_S chebyshev " << (diverged ? "diverging" : stagnated ? "stagnated" : "converged") << " it=" << k
                << " (best |r|/|c|=" << best << " at it " << bestIt << ")" << std::endl;
      break;
    }
  }
  x = xBest;   // the best iterate (a stagnating or diverging tail does not improve it)

  }

  reportMemory("after solve");
  // --- solution: x = P y; eps = G^{-1}(l - B x) element-locally
  BlockVector solution(system.names.size());
  std::vector<Eigen::VectorXd> xFull(nt);
  for (size_t a = 0; a < nt; ++a) { solution(a + 1) = scaleVector(x[a], a); DpgBoba::round(solution(a + 1), 1e-12); xFull[a] = toFull(solution(a + 1)); }
  if (!opt.computeErrorRepresentation)
  {
    solution(0) = zero_tt_vector<4>(system.sizes[0]);
    std::cout << "explicit_S total_seconds=" << seconds(t0) << " (eps skipped)" << std::endl;
    return solution;
  }
  const auto tEps = clock::now();
  Eigen::VectorXd eps = Eigen::VectorXd::Zero(lFull.size());
  // test dofs are element-local (discontinuous test space): disjoint writes
  parallelForEachElement([&](const std::array<size_t, 4> &c, int) {
    Eigen::VectorXd xK = Eigen::VectorXd::Zero(nlocTrial);
    for (size_t a = 0; a < nt; ++a)
      for (size_t il = 0; il < blocks[a].localSize(); ++il)
      {
        const long g = globalLinear(a, c, localIndex(blocks[a].nLocal, il));
        if (g >= 0) xK(off[a] + il) = xFull[a](g);
      }
    Eigen::VectorXd lK(nlocT); for (size_t il = 0; il < nlocT; ++il) lK(il) = lFull(testIndex(c, il));
    const Mat B = elementB(c);
    const Eigen::VectorXd eK = separableGramSolve(*sep, classOf(c), Eigen::VectorXd(lK - B * xK));
    for (size_t il = 0; il < nlocT; ++il) eps(testIndex(c, il)) = eK(il);
  });
  std::cout << "explicit_S eps = G^-1 (l - B x) element loop " << seconds(tEps) << " s" << std::endl;
  const auto tEpsTT = clock::now();
  {
    // threaded TT-SVD (same truncation rule as toTT: relative Frobenius tolerance)
    const Sizes &n = system.sizes[0];
    std::vector<double> T(eps.data(), eps.data() + eps.size()); Eigen::VectorXd().swap(eps);
    auto cores = ttSvd(T, {n[0], n[1], n[2], n[3]}, 1e-10, nThreads);
    TTVector r(n);
    for (size_t d = 0; d < 4; ++d)
    {
      const auto &G = cores[d]; r.cores[d].resize({G.r0, G.n, G.r1}); auto v = r.cores[d].view();
      for (size_t q = 0; q < G.r1; ++q) for (size_t i = 0; i < G.n; ++i) for (size_t l = 0; l < G.r0; ++l) v({l, i, q}) = G(l, i, q);
    }
    solution(0) = r;
  }
  std::cout << "explicit_S eps to TT " << seconds(tEpsTT) << " s" << std::endl;
  std::cout << "explicit_S total_seconds=" << seconds(t0) << std::endl;
  return solution;
}
} // namespace PlanarMITLBoba
