// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "gpu_spmm.hpp"
#include "gpu_vector.hpp"
#include "raptor/core/hip/gpu_error.hpp"
#include <cstdint>
#include <stdexcept>

namespace raptor
{
namespace
{
bool matches_shape(const GpuMultiVectorView& v, int rows, int cols)
{
    return v.rows == rows && v.cols == cols && cols >= 0 &&
            (rows == 0 || cols == 0 || v.data != nullptr);
}
}

void gpu_spmm(double alpha, GpuCSRMatrix& A, const GpuMultiVectorView& X,
        double beta, const GpuMultiVectorView& B, GpuSparseHandle sparse_handle,
        GpuBlasHandle blas_handle)
{
    const int nrhs = X.cols;
    if (!matches_shape(X, A.n_cols, nrhs) || !matches_shape(B, A.n_rows, nrhs))
        throw std::invalid_argument("GPU SpMM requires valid views matching the matrix dimensions");
    if (nrhs == 0 || B.rows == 0) return;

    if (A.nnz == 0)
    {
        if (beta == 1.0) return;

        const std::int64_t count = static_cast<std::int64_t>(B.rows) * nrhs;
        GpuStream sparse_stream;
        RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_get_stream(sparse_handle, &sparse_stream));
        if (beta == 0.0)
        {
            RAPTOR_GPU_CHECK(gpu_memset_async(B.data, 0, count * sizeof(double), sparse_stream));
            return;
        }

        GpuStream blas_stream;
        RAPTOR_GPU_BLAS_CHECK(gpu_blas_get_stream(blas_handle, &blas_stream));
        if (blas_stream != sparse_stream) RAPTOR_GPU_CHECK(gpu_stream_synchronize(sparse_stream));

        RAPTOR_GPU_BLAS_CHECK(gpu_blas_scale(blas_handle, count, &beta, B.data, 1));
        if (blas_stream != sparse_stream) RAPTOR_GPU_CHECK(gpu_stream_synchronize(blas_stream));
        return;
    }

    GpuDnMatDescr mat_b;
    GpuConstDnMatDescr mat_x;
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_create_const_dnmat(&mat_x,
            X.rows, nrhs, X.rows, X.data,
            gpu_sparse_double, gpu_sparse_order_column));
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_create_dnmat(&mat_b,
            B.rows, nrhs, B.rows, B.data,
            gpu_sparse_double, gpu_sparse_order_column));

    prepare_gpu_spmm(A, mat_x, mat_b, nrhs, sparse_handle);
    std::size_t buffer_size = A.spmm_buf_size;
    gpu_spmm_backend(sparse_handle, alpha, A.descr, mat_x, beta, mat_b,
            GpuSpMMStage::compute, buffer_size, A.d_spmm_buf);

    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_destroy_dnmat(mat_x));
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_destroy_dnmat(mat_b));
}

void gpu_spmm_residual(GpuCSRMatrix& A, const GpuMultiVectorView& X,
        const GpuMultiVectorView& B, const GpuMultiVectorView& R,
        GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle)
{
    const int nrhs = X.cols;
    if (!matches_shape(X, A.n_cols, nrhs) || !matches_shape(B, A.n_rows, nrhs) ||
        !matches_shape(R, A.n_rows, nrhs))
        throw std::invalid_argument("GPU SpMM residual requires valid views matching the matrix dimensions");
    if (nrhs == 0 || R.rows == 0) return;

    GpuStream stream;
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_get_stream(sparse_handle, &stream));
    gpu_copy(R, B, stream);
    gpu_spmm(-1.0, A, X, 1.0, R, sparse_handle, blas_handle);
}
} // namespace raptor
