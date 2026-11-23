// Force-included (-include) first in PlanarMITLRelativisticSpaceTimeTT when PLANAR_MITL_TT_EIGEN_BLAS is ON, which also
// defines EIGEN_USE_BLAS: Eigen's dense matrix products then call the Fortran BLAS (Accelerate on the Mac).
//
// The clash it resolves: with EIGEN_USE_BLAS, Eigen's misc/blas.h declares `void daxpy_(...)`, `void dgemm_(...)`,
// `void dtrsm_(...)`.  Camellia's Solver.h includes Amesos2.hpp, which brings in SuperLU_DIST's headers; those declare
// the same three functions returning int (superlu_ddefs.h without USE_VENDOR_BLAS), through macros from superlu_FCnames.h (`#define daxpy_ FC_GLOBAL(daxpy,DAXPY)`).
// C++ rejects the pair ("functions that differ only in their return type").
//
// The fix, in order:
//   1. parse Eigen/Core now, so its BLAS declarations and calls use the real names;
//   2. include superlu_FCnames.h now, so its include guard (__SUPERLU_FCNAMES) stops it from running again later;
//   3. redefine the three names, so SuperLU_DIST's later declarations get harmless shadow names.
// Nothing in this translation unit calls SuperLU_DIST's Fortran BLAS by those names (Amesos2 calls SuperLU_DIST's C API,
// pdgssvx etc.), so renaming the declarations changes nothing at link time.  Eigen's own calls were expanded in step 1.
#pragma once

#ifndef EIGEN_USE_BLAS
#error "EigenBlasSuperLUShim.hpp is for builds with EIGEN_USE_BLAS"
#endif

#include <Eigen/Core>

#if __has_include(<superlu_FCnames.h>)
#include <superlu_FCnames.h>
#undef daxpy_
#undef dgemm_
#undef dtrsm_
#define daxpy_ camellia_superlu_shadow_daxpy_
#define dgemm_ camellia_superlu_shadow_dgemm_
#define dtrsm_ camellia_superlu_shadow_dtrsm_
#else
#warning "superlu_FCnames.h not on the include path: shim inactive (expect the daxpy_/dgemm_/dtrsm_ clash if SuperLU_DIST headers are included)"
#endif
