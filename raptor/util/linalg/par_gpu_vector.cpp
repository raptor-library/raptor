// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#include "par_gpu_vector.hpp"
#include "raptor/core/hip/gpu_error.hpp"
#include "raptor/core/mpi_types.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace raptor
{
void par_gpu_mult(double alpha, const ParGpuMultiVectorView& P,
        const GpuMultiVectorView& Q, double beta, ParGpuMultiVectorView Y,
        GpuBlasHandle handle)
{
    if (P.global_rows != Y.global_rows)
        throw std::invalid_argument("Parallel GPU multivector multiply requires compatible global row counts");

    gpu_mult(alpha, P.local, Q, beta, Y.local, handle);
}

void par_gpu_mult_T(double alpha, const ParGpuMultiVectorView& P,
        const ParGpuMultiVectorView& Q, double beta, GpuMultiVectorView Y,
        double* host_buffer, GpuBlasHandle handle)
{
    if (P.global_rows != Q.global_rows || P.local.rows != Q.local.rows ||
        Y.rows < 0 || Y.cols < 0 || Y.rows != P.local.cols || Y.cols != Q.local.cols)
    {
        std::fprintf(stderr, "Incompatible parallel GPU transpose multiply shapes\n");
        RAPTOR_GPU_ABORT();
        return;
    }
    if (Y.rows == 0 || Y.cols == 0) return;

    // TODO: we can probably simplify these guards to incorporate into the multivector struct
    if (!host_buffer || !Y.data || Y.data == P.local.data || Y.data == Q.local.data ||
        Y.rows > std::numeric_limits<int>::max() / Y.cols)
    {
        std::fprintf(stderr, "Invalid buffers or MPI count for parallel GPU transpose multiply\n");
        RAPTOR_GPU_ABORT();
        return;
    }

    int rank;
    RAPtor_MPI_Comm_rank(RAPtor_MPI_COMM_WORLD, &rank);
    // Only rank 0 contributes the existing Y to the sum
    gpu_mult_T(alpha, P.local, Q.local, rank == 0 ? beta : 0.0, Y, handle);

    GpuStream stream;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_get_stream(handle, &stream));
    const int count = Y.rows * Y.cols;
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(double);
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(host_buffer, Y.data, bytes, gpu_memcpy_device_to_host, stream));
    RAPtor_MPI_Allreduce(RAPtor_MPI_IN_PLACE, host_buffer, count,
            RAPtor_MPI_DOUBLE, RAPtor_MPI_SUM, RAPtor_MPI_COMM_WORLD);
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(Y.data, host_buffer, bytes, gpu_memcpy_host_to_device, stream));
}

double par_gpu_norm(const double* x, int n, GpuBlasHandle handle)
{
    return std::sqrt(par_gpu_inner_product(x, x, n, handle));
}

double par_gpu_inner_product(const double* x, const double* y, int n,
        GpuBlasHandle handle)
{
    double inner_prod = gpu_inner_product(x, y, n, handle);
    RAPtor_MPI_Allreduce(RAPtor_MPI_IN_PLACE, &inner_prod, 1,
            RAPtor_MPI_DOUBLE, RAPtor_MPI_SUM, RAPtor_MPI_COMM_WORLD);
    return inner_prod;
}

void par_gpu_split(const double* r, ParGpuMultiVectorView W, GpuStream stream)
{
    const int rows = W.local.rows;
    const int t = W.local.cols;
    if (t <= 0 || t > W.global_rows)
        throw std::invalid_argument("Parallel GPU split requires 1 <= cols <= global_rows");
    if (rows == 0) return;

    if (t == 1)
    {
        gpu_copy(W.local.data, r, rows, stream);
        return;
    }

    RAPTOR_GPU_CHECK(gpu_memset_async(W.local.data, 0, static_cast<std::size_t>(rows) * t * sizeof(double), stream));

    const int base = W.global_rows / t;
    const int extra = W.global_rows % t;
    const int first_global_row = W.first_global_row;
    const int last_global_row = first_global_row + rows;

    int group_begin = 0;
    for (int col = 0; col < t; ++col)
    {
        const int group_end = group_begin + base + (col < extra ? 1 : 0);
        const int begin = std::max(group_begin, first_global_row);
        const int end = std::min(group_end, last_global_row);

        if (begin < end)
        {
            const int offset = begin - first_global_row; // local row start
            double* column = W.local.data + static_cast<std::size_t>(col) * rows;
            gpu_copy(column + offset, r + offset, end - begin, stream);
        }
        group_begin = group_end;
    }
}
} // namespace raptor
