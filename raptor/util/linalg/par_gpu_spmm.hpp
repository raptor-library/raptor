// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_UTIL_PAR_GPU_SPMM_HPP
#define RAPTOR_UTIL_PAR_GPU_SPMM_HPP

#include "raptor/core/hip/par_gpu_matrix.hpp"
#include "raptor/core/hip/par_gpu_multivector.hpp"

namespace raptor
{
// Updates B's column-major device buffer in place with B = alpha*A*X + beta*B.
void par_gpu_spmm(double alpha, ParGpuCSRMatrix& A, const ParGpuMultiVectorView& X,
        double beta, ParGpuMultiVectorView B, GpuSparseHandle sparse_handle,
        GpuBlasHandle blas_handle);

// Parallel R = B - A*X for nrhs packed column-major vectors
void par_gpu_spmm_residual(ParGpuCSRMatrix& A, const ParGpuMultiVectorView& X,
        const ParGpuMultiVectorView& B, const ParGpuMultiVectorView& R,
        GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle);
} // namespace raptor
#endif
