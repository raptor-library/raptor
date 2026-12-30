// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_UTIL_GPU_SPMM_HPP
#define RAPTOR_UTIL_GPU_SPMM_HPP

#include "raptor/core/hip/gpu_matrix.hpp"
#include "raptor/core/hip/gpu_multivector.hpp"

namespace raptor
{
// B = alpha*A*X + beta*B for nrhs packed column-major vectors
void gpu_spmm(double alpha, GpuCSRMatrix& A, const GpuMultiVectorView& X,
        double beta, const GpuMultiVectorView& B, GpuSparseHandle sparse_handle,
        GpuBlasHandle blas_handle);

// R = B - A*X for nrhs packed column-major vectors
void gpu_spmm_residual(GpuCSRMatrix& A, const GpuMultiVectorView& X,
        const GpuMultiVectorView& B, const GpuMultiVectorView& R,
        GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle);
} // namespace raptor
#endif
