// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#ifndef RAPTOR_UTIL_PAR_GPU_SPMV_HPP
#define RAPTOR_UTIL_PAR_GPU_SPMV_HPP

#include "gpu_spmv.hpp"
#include "raptor/core/hip/par_gpu_matrix.hpp"

namespace raptor
{
// Parallel b = alpha*A*x + beta*b
void par_gpu_spmv(double alpha, ParGpuCSRMatrix& A, const double* x,
        double beta, double* b, GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle);

// Parallel r = b - A*x
void par_gpu_residual(ParGpuCSRMatrix& A, const double* x, const double* b,
        double* r, GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle);
} // namespace raptor
#endif
