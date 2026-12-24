// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#include "gpu_spmv.hpp"
#include "gpu_vector.hpp"
#include "raptor/core/hip/gpu_error.hpp"

namespace raptor
{
void gpu_residual(GpuCSRMatrix& A, const double* x, const double* b,
        double* r, GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle)
{
    if (A.n_rows == 0) return;

    GpuStream stream;
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_get_stream(sparse_handle, &stream));
    gpu_copy(r, b, A.n_rows, stream);
    gpu_spmv(-1.0, A, x, 1.0, r, sparse_handle, blas_handle);
}

void gpu_spmv(double alpha, GpuCSRMatrix& A, const double* x,
        double beta, double* b, GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle)
{
    if (A.n_rows == 0) return;

    if (A.nnz == 0)
    {
        if (beta == 1.0) return;

        if (beta == 0.0)
        {
            GpuStream stream;
            RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_get_stream(sparse_handle, &stream));
            const std::size_t bytes = static_cast<std::size_t>(A.n_rows) * sizeof(double);
            RAPTOR_GPU_CHECK(gpu_memset_async(b, 0, bytes, stream));
            return;
        }

        gpu_scale(beta, b, A.n_rows, blas_handle);
        return;
    }

    gpu_spmv_backend(A, alpha, x, beta, b, sparse_handle);
}

} // namespace raptor
