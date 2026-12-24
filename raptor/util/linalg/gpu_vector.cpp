// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#include "gpu_vector.hpp"
#include "raptor/core/hip/gpu_error.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace raptor
{
void gpu_copy(double* dst, const double* src, std::size_t n, GpuStream stream)
{
    if (n == 0 || dst == src) return;

    RAPTOR_GPU_CHECK(gpu_memcpy_async(dst, src, n * sizeof(double),
            gpu_memcpy_device_to_device, stream));
}

void gpu_copy(const GpuMultiVectorView& dst, const GpuMultiVectorView& src, GpuStream stream)
{
    if (dst.rows < 0 || dst.cols < 0 || dst.rows != src.rows || dst.cols != src.cols)
        throw std::invalid_argument("GPU multivector copy requires matching dimensions");

    gpu_copy(dst.data, src.data, static_cast<std::size_t>(dst.rows) * dst.cols, stream);
}

void gpu_mult(double alpha, const GpuMultiVectorView& P, const GpuMultiVectorView& Q, double beta,
              GpuMultiVectorView Y, GpuBlasHandle handle)
{
    if (P.rows < 0 || P.cols < 0 || Q.cols < 0 ||
        Q.rows != P.cols || Y.rows != P.rows || Y.cols != Q.cols)
        throw std::invalid_argument("Incompatible GPU multivector shapes");

    if (Y.rows == 0 || Y.cols == 0) return;

    if (Y.data && (Y.data == P.data || Y.data == Q.data))
        throw std::invalid_argument("GPU GEMM output must use separate storage");

    // Stride needs to be > 0
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_gemm(handle,
            gpu_blas_no_transpose, gpu_blas_no_transpose,
            P.rows, Q.cols, P.cols,
            &alpha, P.data, P.rows,
            Q.data, std::max(1, Q.rows),
            &beta, Y.data, Y.rows));
}

void gpu_mult_T(double alpha, const GpuMultiVectorView& P, const GpuMultiVectorView& Q,
        double beta, GpuMultiVectorView Y, GpuBlasHandle handle)
{
    if (P.rows < 0 || P.cols < 0 || Q.cols < 0 ||
        Q.rows != P.rows || Y.rows != P.cols || Y.cols != Q.cols)
        throw std::invalid_argument("Incompatible GPU multivector shapes");

    if (Y.rows == 0 || Y.cols == 0) return;

    if (Y.data && (Y.data == P.data || Y.data == Q.data))
        throw std::invalid_argument("GPU GEMM output must use separate storage");

    // Stride needs to be > 0
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_gemm(handle,
            gpu_blas_transpose, gpu_blas_no_transpose,
            P.cols, Q.cols, P.rows,
            &alpha, P.data, std::max(1, Q.rows),
            Q.data, std::max(1, Q.rows),
            &beta, Y.data, Y.rows));
}

double gpu_norm(const double* x, int n, GpuBlasHandle handle)
{
    return std::sqrt(gpu_inner_product(x, x, n, handle));
}

double gpu_inner_product(const double* x, const double* y, int n,
        GpuBlasHandle handle)
{
    if (n == 0) return 0.0;
    double inner_prod;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_dot(handle, n, x, 1, y, 1, &inner_prod));
    RAPTOR_GPU_CHECK(gpu_device_synchronize());
    return inner_prod;
}

void gpu_axpy(double alpha, double* x, const double* y, int n,
        GpuBlasHandle handle)
{
    if (n == 0) return;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_axpy(handle, n, &alpha, y, 1, x, 1));
}

void gpu_scale(double alpha, double* x, int n, GpuBlasHandle handle)
{
    if (n == 0) return;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_scale(handle, n, &alpha, x, 1));
}
} // namespace raptor
