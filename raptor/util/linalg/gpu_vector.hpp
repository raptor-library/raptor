// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#ifndef RAPTOR_UTIL_GPU_VECTOR_HPP
#define RAPTOR_UTIL_GPU_VECTOR_HPP

#include "raptor/core/hip/gpu_multivector.hpp"
#include <cstddef>
#include "raptor/core/hip/gpu_backend.hpp"

namespace raptor
{

// Enqueue a device-to-device copy on stream
void gpu_copy(double* dst, const double* src, std::size_t n, GpuStream stream);

// Copy packed multivectors with matching dimensions
void gpu_copy(const GpuMultiVectorView& dst, const GpuMultiVectorView& src, GpuStream stream);

// Y = alpha*P*Q + beta*Y for packed column-major multivectors P, Q, Y
void gpu_mult(double alpha, const GpuMultiVectorView& P, const GpuMultiVectorView& Q, double beta,
              GpuMultiVectorView Y, GpuBlasHandle handle);

// Y = alpha*P^T*Q + beta*Y for packed column-major multivectors P, Q, Y
void gpu_mult_T(double alpha, const GpuMultiVectorView& P, const GpuMultiVectorView& Q,
        double beta, GpuMultiVectorView Y, GpuBlasHandle handle);

// Local 2-norm
double gpu_norm(const double* x, int n, GpuBlasHandle handle);

// Local dot product
double gpu_inner_product(const double* x, const double* y, int n,
        GpuBlasHandle handle);

// x += alpha*y
void gpu_axpy(double alpha, double* x, const double* y, int n,
        GpuBlasHandle handle);

// x *= alpha
void gpu_scale(double alpha, double* x, int n, GpuBlasHandle handle);
} // namespace raptor
#endif
