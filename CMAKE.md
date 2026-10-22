# HPCG for Arm, reference 3.1 with library acceleration

This branch starts from `origin/upstream/master` and imports the official HPCG
3.1 reference source at `hpcg-benchmark/hpcg` commit
`114602d458d1034faa52b71e4c15aba9b3a17698`. Builds require either
ArmPL for sparse and dense operations, or perf-libs-sparse and
perf-libs-linalg. There is no library-free colouring configuration.

CMake 3.18 and a C++11 compiler are required. MPI is OFF and OpenMP is ON by
default. Build in a separate directory for each backend and MPI setting.

## ArmPL

```sh
cmake -S . -B build/armpl -DHPCG_LIBRARY_BACKEND=armpl \
  -DARMPL_ROOT=/path/to/armpl -DHPCG_ENABLE_MPI=ON
cmake --build build/armpl --parallel
```

## perf-libs-sparse and perf-libs-linalg

Build and install LP64 OpenMP variants of both libraries first.

```sh
cmake -S . -B build/perflibs -DHPCG_LIBRARY_BACKEND=perflibs \
  -DPERFLIBS_SPARSE_ROOT=/path/to/sparse/install \
  -DPERFLIBS_LINALG_ROOT=/path/to/linalg/install \
  -DHPCG_ENABLE_MPI=ON
cmake --build build/perflibs --parallel
```

CMake selects the serial or OpenMP sparse library to match
`HPCG_ENABLE_OPENMP`. The library backend uses sparse SpMV and SpSV, BLAS
DDOT and DWAXPBY, and the strict-lower SpMV presmoother shortcut by default.
`HPCG_USE_MG_LOWER_SPMV=OFF` disables that shortcut.

The HPCG executable selects one dense provider and one sparse provider as
a pair. If perf-libs-sparse was itself linked against ArmPL, ArmPL may
still be loaded transitively.

For a 4-rank, 4-thread 256³ tuning run:

```sh
OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores \
  mpirun --map-by slot:PE=4 --bind-to core -np 4 \
  build/perflibs/bin/xhpcg --nx=128 --ny=128 --nz=256 \
  --rt=60 --npx=2 --npy=2 --npz=1
```

Official HPCG results require at least 1800 seconds of measured execution.
