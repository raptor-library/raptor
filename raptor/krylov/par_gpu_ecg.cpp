// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_gpu_ecg.hpp"
#include "raptor/core/hip/gpu_memory.hpp"
#include "raptor/util/linalg/par_gpu_a_orthonormalize.hpp"
#include "raptor/util/linalg/par_gpu_spmm.hpp"
#include "raptor/util/linalg/par_gpu_spmv.hpp"
#include "raptor/util/linalg/par_gpu_vector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace raptor
{
bool par_ECG(ParGpuCSRMatrix* A, double* x, const double* b, std::vector<double>& res,
        GpuSparseHandle sparse_handle, GpuBlasHandle blas_handle, int block_size,
        int max_iter, double tol, RAPtor_MPI_Comm comm)
{
    const int rows = A->on_proc.n_rows;
    const int global_rows = A->global_num_rows;
    const int first_row = A->first_global_row;
    const int max_count = std::numeric_limits<int>::max();
    int width = std::min(block_size, global_rows);
    int invalid = !sparse_handle || !blas_handle || block_size <= 0 ||
            !std::isfinite(tol) || tol < 0.0 || rows < 0 || global_rows < rows ||
            global_rows != A->global_num_cols || rows != A->on_proc.n_cols ||
            first_row < 0 || first_row > global_rows - rows ||
            (rows > 0 && (!x || !b || x == b)) || max_iter <= 0 ||
            (width > 0 && width > max_count / width);
    RAPtor_MPI_Allreduce(RAPtor_MPI_IN_PLACE, &invalid, 1, RAPtor_MPI_INT, RAPtor_MPI_MAX, comm);
    if (invalid)
        throw std::invalid_argument("Invalid matrix, vectors, handles or parameters for GPU ECG");

    GpuStream sparse_stream, blas_stream;
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_get_stream(sparse_handle, &sparse_stream));
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_get_stream(blas_handle, &blas_stream));
    const bool same_stream = (sparse_stream == blas_stream);

    int rank;
    RAPtor_MPI_Comm_rank(comm, &rank);

    const double b_norm = par_gpu_norm(b, rows, blas_handle);
    if (!std::isfinite(b_norm))
    {
        if (rank == 0)
            std::fprintf(stderr, "GPU ECG: RHS norm is nonfinite (%g).\n", b_norm);
        return false;
    }

    const auto residual = allocate_device<double>(rows);

    const double residual_scale = b_norm == 0.0 ? 1.0 : b_norm; // fall back to abs res when ||b|| = 0
    const auto relative_residual = [&]()
    {
        return par_gpu_norm(residual.get(), rows, blas_handle) / residual_scale;
    };

    const auto true_residual = [&]()
    {
        // guard against race for x
        if (!same_stream) RAPTOR_GPU_CHECK(gpu_stream_synchronize(blas_stream));
        par_gpu_residual(*A, x, b, residual.get(), sparse_handle, blas_handle);
        // guard against race for residual
        if (!same_stream) RAPTOR_GPU_CHECK(gpu_stream_synchronize(sparse_stream));
        return relative_residual();
    };

    res.push_back(true_residual());
    if (!std::isfinite(res.back()))
    {
        if (rank == 0)
            std::fprintf(stderr, "GPU ECG: initial residual is nonfinite (%g).\n",
                        res.back());
        return false;
    }

    // three-term recurrence
    constexpr int num_blocks = 3;
    std::array<GpuDevicePtr<double>, num_blocks> search, images;
    const std::size_t block_entries = static_cast<std::size_t>(rows) * width;
    for (int i = 0; i < num_blocks; ++i)
    {
        search[i] = allocate_device<double>(block_entries);
        images[i] = allocate_device<double>(block_entries);
    }

    const std::size_t gram_entries = static_cast<std::size_t>(width) * width;
    std::vector<double> host_dense(gram_entries);
    const auto dense = allocate_device<double>(gram_entries);
    const GpuMultiVectorView gram{dense.get(), width, width};
    GpuCholeskyWorkspace solver(blas_handle, gram);

    const ParGpuMultiVectorView solution({x, rows, 1}, global_rows, first_row);
    const ParGpuMultiVectorView r({residual.get(), rows, 1}, global_rows, first_row);
    const auto block = [&](double* data)
    {
        return ParGpuMultiVectorView({data, rows, width}, global_rows, first_row);
    };

    int current = 0;
    int previous_blocks = 0;
    for (int iter = 0; iter < max_iter;)
    {
        const auto P = block(search[current].get());
        const auto AP = block(images[current].get());

        if (previous_blocks == 0)
        {
            // W_k = split(r_k)
            par_gpu_split(residual.get(), P, blas_stream);
        }
        else
        {
            const int previous = (current + num_blocks - 1) % num_blocks;
            // W_k = A P_{k-1}
            gpu_copy(P.local, block(images[previous].get()).local, blas_stream);
            for (int offset = 1; offset <= previous_blocks; ++offset)
            {
                const int index = (current + num_blocks - offset) % num_blocks;
                // C_{j,k} = (A P_j)^T W_k with j = k - offset
                par_gpu_mult_T(1.0, block(images[index].get()), P, 0.0, gram,
                        host_dense.data(), blas_handle);
                // W_k <- W_k - P_j C_{j,k}
                par_gpu_mult(-1.0, block(search[index].get()), gram, 1.0, P, blas_handle);
            }
        }

        if (!same_stream) RAPTOR_GPU_CHECK(gpu_stream_synchronize(blas_stream));
        // Z_k = A W_k
        par_gpu_spmm(1.0, *A, P, 0.0, AP, sparse_handle, blas_handle);
        if (!same_stream) RAPTOR_GPU_CHECK(gpu_stream_synchronize(sparse_stream));
        // G_k = W_k^T Z_k
        par_gpu_mult_T(1.0, P, AP, 0.0, gram, host_dense.data(), blas_handle);

        // P_k = W_k R_k^{-1} and A P_k = Z_k R_k^{-1}, with R_k^T R_k = G_k
        const int info = par_gpu_a_orthonormalize(solver, P, P, AP, comm);
        if (info == 0)
        {
            const GpuMultiVectorView alpha{dense.get(), width, 1};
            // alpha_k = P_k^T r_k
            par_gpu_mult_T(1.0, P, r, 0.0, alpha, host_dense.data(), blas_handle);
            // x_{k+1} = x_k + P_k alpha_k
            par_gpu_mult(1.0, P, alpha, 1.0, solution, blas_handle);
            // r_{k+1} = r_k - (A P_k) alpha_k
            par_gpu_mult(-1.0, AP, alpha, 1.0, r, blas_handle);
            res.push_back(relative_residual());
            ++iter;

            if (std::isfinite(res.back()) && res.back() > tol && iter < max_iter)
            {
                current = (current + 1) % num_blocks;
                previous_blocks = std::min(previous_blocks + 1, num_blocks - 1);
                continue;
            }
        }

        res.back() = true_residual();
        if (res.back() <= tol) return true;
        if (!std::isfinite(res.back()) || iter == max_iter) return false;

        if (info != 0)
        {
            if (rank == 0)
                std::fprintf(stderr, "Warning: GPU ECG block split may contain all-zero columns.\n");
            return false;
        }
        previous_blocks = 0;
    }
    return false;
}
} // namespace raptor
