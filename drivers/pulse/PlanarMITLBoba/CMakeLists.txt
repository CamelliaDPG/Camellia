if(NOT TARGET BOBA::BOBA)
  find_package(BOBA CONFIG REQUIRED)
endif()

add_executable(PlanarMITLBobaDriver planar_mitl_boba_driver.cpp)
target_compile_features(PlanarMITLBobaDriver PRIVATE cxx_std_20)
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  target_compile_options(PlanarMITLBobaDriver PRIVATE -fp-model=precise)
endif()
target_link_libraries(PlanarMITLBobaDriver PRIVATE Camellia BOBA::BOBA)

add_test(NAME PlanarMITLBobaVolume
  COMMAND PlanarMITLBobaDriver --validate --solve --betaMax=0.5)
add_test(NAME PlanarMITLBobaInteriorFlux
  COMMAND PlanarMITLBobaDriver --validate --solve --nx=2 --nux=2 --betaMax=0.5)
add_test(NAME PlanarMITLBobaZeroField
  COMMAND PlanarMITLBobaDriver --validate --Ex=0 --By=0 --nt=2 --nuz=2 --beta0=-0.3)
add_test(NAME PlanarMITLBobaGraded
  COMMAND PlanarMITLBobaDriver --validate --gradedVelocityMesh --alpha=1e6)
set_tests_properties(PlanarMITLBobaVolume PlanarMITLBobaInteriorFlux
  PlanarMITLBobaZeroField PlanarMITLBobaGraded PROPERTIES
  ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OMP_PROC_BIND=false" TIMEOUT 180)

# The production planar MITL driver with the TT Vlasov backend (--ttVlasov; TensorVlasovBackend.hpp)
add_executable(PlanarMITLRelativisticSpaceTimeTT
  ${CMAKE_CURRENT_SOURCE_DIR}/../../papers/RelativisticVlasovSpaceTime/PlanarMITLRelativisticSpaceTime.cpp)
target_compile_features(PlanarMITLRelativisticSpaceTimeTT PRIVATE cxx_std_20)
target_compile_definitions(PlanarMITLRelativisticSpaceTimeTT PRIVATE CAMELLIA_TT_VLASOV)
target_link_libraries(PlanarMITLRelativisticSpaceTimeTT PRIVATE Camellia BOBA::BOBA)

# Opt-in: Eigen's dense matrix products in the TT driver through the Fortran BLAS (Accelerate on the Mac), for timing
# against Eigen's own kernels.  EigenBlasSuperLUShim.hpp resolves the clash between Eigen's BLAS declarations and
# SuperLU_DIST's (reached through Camellia's Solver.h -> Amesos2.hpp).
option(PLANAR_MITL_TT_EIGEN_BLAS "PlanarMITLRelativisticSpaceTimeTT: EIGEN_USE_BLAS (Eigen products via BLAS)" OFF)
if(PLANAR_MITL_TT_EIGEN_BLAS)
  target_compile_definitions(PlanarMITLRelativisticSpaceTimeTT PRIVATE EIGEN_USE_BLAS)
  target_compile_options(PlanarMITLRelativisticSpaceTimeTT PRIVATE
    "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/EigenBlasSuperLUShim.hpp")
endif()

# Opt-in: BoBa's GEMM hook (BOBA_EXTERNAL_GEMM) backed by CBLAS (Accelerate on macOS), for bfun3_sparse's GEMM stages
# in the AMEn site applies.  BobaExternalGemm.cpp is the only translation unit that includes a BLAS header.
# default ON on macOS: replay set 11-27, M3 Ultra 16 threads: AMEn 854 -> 431 s (1.98x), identical results
if(APPLE)
  set(PLANAR_MITL_TT_CBLAS_DEFAULT ON)
else()
  set(PLANAR_MITL_TT_CBLAS_DEFAULT OFF)
endif()
option(PLANAR_MITL_TT_CBLAS "TT drivers: BoBa GEMMs through CBLAS (Accelerate on macOS)" ${PLANAR_MITL_TT_CBLAS_DEFAULT})
if(PLANAR_MITL_TT_CBLAS)
  foreach(target PlanarMITLRelativisticSpaceTimeTT PlanarMITLBobaDriver)
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/BobaExternalGemm.cpp)
    target_compile_definitions(${target} PRIVATE BOBA_EXTERNAL_GEMM)
    if(APPLE)
      target_link_libraries(${target} PRIVATE "-framework Accelerate")
    else()
      find_library(PLANAR_MITL_CBLAS_LIBRARY NAMES openblas cblas blas REQUIRED)
      target_link_libraries(${target} PRIVATE ${PLANAR_MITL_CBLAS_LIBRARY})
    endif()
  endforeach()
endif()
