#!/bin/bash
# CPU-only variant of build/elcap/camellia-do-configure, for compile/test checks in this container
cmake -G Ninja \
    -D BUILD_SHARED_LIBS=ON \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_CXX_FLAGS="-O1" \
    -D CMAKE_C_COMPILER=mpicc \
    -D CMAKE_CXX_COMPILER=mpicxx \
    -D CMAKE_CXX_EXTENSIONS=OFF \
    -D CMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -D TRILINOS_PATH=/workspace/deps/trilinos \
    -D HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/openmpi \
    -D HDF5_INCLUDE_DIRS=/usr/include/hdf5/openmpi \
    -B /workspace/deps/camellia-build \
    -S /workspace/camellia
