// boba::external_gemm (BOBA_EXTERNAL_GEMM): BoBa's GEMM hook backed by CBLAS -- Accelerate on macOS, the system CBLAS
// elsewhere.  Kept in its own translation unit so that no BLAS header meets the Fortran BLAS declarations of Teuchos or
// SuperLU_DIST (11-23: Accelerate.h and Eigen's blas.h both clashed with those).  Built with PLANAR_MITL_TT_CBLAS=ON.
// 11-27 microbenchmark (M3 Ultra, 16 concurrent threads, site-2 shapes): Accelerate dgemm 1.4-2.2x Eigen's kernel.
#ifdef __APPLE__
#include <vecLib/cblas.h>
#else
#include <cblas.h>
#endif

namespace boba
{
void external_gemm(bool transA, bool transB, long m, long n, long k, double alpha, const double *A, long lda,
                   const double *B, long ldb, double beta, double *C, long ldc)
{
  cblas_dgemm(CblasColMajor, transA ? CblasTrans : CblasNoTrans, transB ? CblasTrans : CblasNoTrans, int(m), int(n), int(k),
              alpha, A, int(lda), B, int(ldb), beta, C, int(ldc));
}
void external_gemm(bool transA, bool transB, long m, long n, long k, float alpha, const float *A, long lda,
                   const float *B, long ldb, float beta, float *C, long ldc)
{
  cblas_sgemm(CblasColMajor, transA ? CblasTrans : CblasNoTrans, transB ? CblasTrans : CblasNoTrans, int(m), int(n), int(k),
              alpha, A, int(lda), B, int(ldb), beta, C, int(ldc));
}
} // namespace boba
