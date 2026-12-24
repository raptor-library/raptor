// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#ifndef RAPTOR_UTIL_PAR_GPU_VECTOR_HPP
#define RAPTOR_UTIL_PAR_GPU_VECTOR_HPP

#include "gpu_vector.hpp"
#include "raptor/core/hip/par_gpu_multivector.hpp"

namespace raptor
{

// parallel Y = alpha*P*Q + beta*Y for packed column-major multivectors P, Q, Y; Q is owned locally
void par_gpu_mult(double alpha, const ParGpuMultiVectorView& P,
        const GpuMultiVectorView& Q, double beta, ParGpuMultiVectorView Y,
        GpuBlasHandle handle);

// parallel Y = alpha*P^T*Q + beta*Y for column-major multivectors P, Q, Y; Y is owned locally
void par_gpu_mult_T(double alpha, const ParGpuMultiVectorView& P,
        const ParGpuMultiVectorView& Q, double beta, GpuMultiVectorView Y,
        double* host_buffer, GpuBlasHandle handle);

// global 2-norm
double par_gpu_norm(const double* x, int n, GpuBlasHandle handle);

// global dot product
double par_gpu_inner_product(const double* x, const double* y, int n,
        GpuBlasHandle handle);

// Split the local r across columns evenly to fill W
// If #rank = #cols, then rank ownership doesnt change
void par_gpu_split(const double* r, ParGpuMultiVectorView W, GpuStream stream);

} // namespace raptor
#endif
