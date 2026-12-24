// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#ifndef RAPTOR_CORE_GPU_ERROR_HPP
#define RAPTOR_CORE_GPU_ERROR_HPP

#include "gpu_backend.hpp"
#include <cstdio>
#include <cstdlib>

#ifdef USING_MPI
#include <mpi.h>
#define RAPTOR_GPU_ABORT() MPI_Abort(MPI_COMM_WORLD, -1)
#else
#define RAPTOR_GPU_ABORT() std::abort()
#endif

#define RAPTOR_GPU_CHECK(call)                                                 \
    do {                                                                       \
        const auto status = (call);                                             \
        if (status != ::raptor::gpu_success) {                                   \
            std::fprintf(stderr, "GPU runtime error '%s' at %s:%d\n",            \
                    ::raptor::gpu_get_error_string(status), __FILE__, __LINE__); \
            RAPTOR_GPU_ABORT();                                                 \
        }                                                                      \
    } while (0)

#define RAPTOR_GPU_LIBRARY_CHECK(call, library)                                 \
    do {                                                                       \
        const auto status = static_cast<int>(call);                            \
        if (status != 0) {                                                     \
            std::fprintf(stderr, "%s error %d at %s:%d\n",                     \
                    library, status, __FILE__, __LINE__);                      \
            RAPTOR_GPU_ABORT();                                                 \
        }                                                                      \
    } while (0)

#ifdef RAPTOR_GPU_BACKEND_CUDA
#define RAPTOR_GPU_SPARSE_CHECK(call) RAPTOR_GPU_LIBRARY_CHECK(call, "cuSPARSE")
#define RAPTOR_GPU_BLAS_CHECK(call) RAPTOR_GPU_LIBRARY_CHECK(call, "cuBLAS")
#else
#define RAPTOR_GPU_SPARSE_CHECK(call) RAPTOR_GPU_LIBRARY_CHECK(call, "rocSPARSE")
#define RAPTOR_GPU_BLAS_CHECK(call) RAPTOR_GPU_LIBRARY_CHECK(call, "rocBLAS")
#define HIP_CHECK(call) RAPTOR_GPU_CHECK(call)
#define ROCSPARSE_CHECK(call) RAPTOR_GPU_SPARSE_CHECK(call)
#define ROCBLAS_CHECK(call) RAPTOR_GPU_BLAS_CHECK(call)
#endif

#endif // RAPTOR_CORE_GPU_ERROR_HPP
