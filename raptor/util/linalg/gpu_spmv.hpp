// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#ifndef RAPTOR_UTIL_GPU_SPMV_HPP
#define RAPTOR_UTIL_GPU_SPMV_HPP

#include "raptor/core/hip/gpu_matrix.hpp"

namespace raptor
{
// b = alpha*A*x + beta*b
void gpu_spmv(double alpha, GpuCSRMatrix& A, const double* x,
        double beta, double* b, GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle);

// r = b - A*x
void gpu_residual(GpuCSRMatrix& A, const double* x, const double* b,
        double* r, GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle);
} // namespace raptor
#endif
