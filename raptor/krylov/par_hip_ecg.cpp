// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_hip_ecg.hpp"
#include "raptor/core/hip/hip_memory.hpp"
#include "raptor/util/linalg/par_hip_a_orthonormalize.hpp"
#include "raptor/util/linalg/par_hip_spmm.hpp"
#include "raptor/util/linalg/par_hip_spmv.hpp"
#include "raptor/util/linalg/par_hip_vector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace raptor
{
bool par_ECG(ParHipCSRMatrix* A, double* x, const double* b, std::vector<double>& res,
        rocsparse_handle sparse_handle, rocblas_handle blas_handle, int block_size,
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
        throw std::invalid_argument("Invalid matrix, vectors, handles or parameters for HIP ECG");

    hipStream_t sparse_stream, blas_stream;
    ROCSPARSE_CHECK(rocsparse_get_stream(sparse_handle, &sparse_stream));
    ROCBLAS_CHECK(rocblas_get_stream(blas_handle, &blas_stream));
    const bool same_stream = (sparse_stream == blas_stream);

    int rank;
    RAPtor_MPI_Comm_rank(comm, &rank);

    const double b_norm = par_hip_norm(b, rows, blas_handle);
    if (!std::isfinite(b_norm))
    {
        if (rank == 0)
            std::fprintf(stderr, "HIP ECG: RHS norm is nonfinite (%g).\n", b_norm);
        return false;
    }

    double* residual = nullptr;
    if (rows > 0)
        HIP_CHECK(hipMalloc(&residual, static_cast<std::size_t>(rows) * sizeof(double)));
    const HipDevicePtr<double> residual_buffer(residual);

    const double residual_scale = b_norm == 0.0 ? 1.0 : b_norm; // fall back to abs res when ||b|| = 0
    const auto relative_residual = [&]()
    {
        return par_hip_norm(residual, rows, blas_handle) / residual_scale;
    };

    const auto true_residual = [&]()
    {
        // guard against race for x
        if (!same_stream) HIP_CHECK(hipStreamSynchronize(blas_stream));
        par_hip_residual(*A, x, b, residual, sparse_handle, blas_handle);
        // guard against race for residual
        if (!same_stream) HIP_CHECK(hipStreamSynchronize(sparse_stream));
        return relative_residual();
    };

    res.push_back(true_residual());
    if (!std::isfinite(res.back()))
    {
        if (rank == 0)
            std::fprintf(stderr, "HIP ECG: initial residual is nonfinite (%g).\n",
                        res.back());
        return false;
    }

    // three-term recurrence 
    constexpr int num_blocks = 3;
    std::array<HipDevicePtr<double>, num_blocks> search, images;
    if (rows > 0)
    {
        const std::size_t block_bytes = static_cast<std::size_t>(rows) * width * sizeof(double);
        for (int i = 0; i < num_blocks; ++i)
        {
            double* search_data;
            HIP_CHECK(hipMalloc(&search_data, block_bytes));
            search[i].reset(search_data);

            double* image_data;
            HIP_CHECK(hipMalloc(&image_data, block_bytes));
            images[i].reset(image_data);
        }
    }

    const std::size_t gram_entries = static_cast<std::size_t>(width) * width;
    std::vector<double> host_dense(gram_entries);
    double* dense;
    HIP_CHECK(hipMalloc(&dense, gram_entries * sizeof(double)));
    const HipDevicePtr<double> dense_buffer(dense);
    rocblas_int* device_info;
    HIP_CHECK(hipMalloc(&device_info, sizeof(*device_info)));
    const HipDevicePtr<rocblas_int> info_buffer(device_info);

    const ParHipMultiVectorView solution({x, rows, 1}, global_rows, first_row);
    const ParHipMultiVectorView r({residual, rows, 1}, global_rows, first_row);
    const auto block = [&](double* data)
    {
        return ParHipMultiVectorView({data, rows, width}, global_rows, first_row);
    };

    int current = 0;
    int previous_blocks = 0;
    for (int iter = 0; iter < max_iter;)
    {
        const auto P = block(search[current].get());
        const auto AP = block(images[current].get());
        const HipMultiVectorView gram{dense_buffer.get(), width, width};

        if (previous_blocks == 0)
        {
            // W_k = split(r_k)
            par_hip_split(residual, P, blas_stream);
        }
        else
        {
            const int previous = (current + num_blocks - 1) % num_blocks;
            // W_k = A P_{k-1}
            hip_copy(P.local, block(images[previous].get()).local, blas_stream);
            for (int offset = 1; offset <= previous_blocks; ++offset)
            {
                const int index = (current + num_blocks - offset) % num_blocks;
                // C_{j,k} = (A P_j)^T W_k with j = k - offset
                par_hip_mult_T(1.0, block(images[index].get()), P, 0.0, gram,
                        host_dense.data(), blas_handle);
                // W_k <- W_k - P_j C_{j,k}
                par_hip_mult(-1.0, block(search[index].get()), gram, 1.0, P, blas_handle);
            }
        }

        if (!same_stream) HIP_CHECK(hipStreamSynchronize(blas_stream));
        // Z_k = A W_k
        par_hip_spmm(1.0, *A, P, 0.0, AP, sparse_handle, blas_handle);
        if (!same_stream) HIP_CHECK(hipStreamSynchronize(sparse_stream));
        // G_k = W_k^T Z_k
        par_hip_mult_T(1.0, P, AP, 0.0, gram, host_dense.data(), blas_handle);

        // P_k = W_k R_k^{-1} and A P_k = Z_k R_k^{-1}, with R_k^T R_k = G_k
        const int info = par_hip_a_orthonormalize(gram, P, P, AP, device_info, comm, blas_handle);
        if (info == 0)
        {
            const HipMultiVectorView alpha{dense_buffer.get(), width, 1};
            // alpha_k = P_k^T r_k
            par_hip_mult_T(1.0, P, r, 0.0, alpha, host_dense.data(), blas_handle);
            // x_{k+1} = x_k + P_k alpha_k
            par_hip_mult(1.0, P, alpha, 1.0, solution, blas_handle);
            // r_{k+1} = r_k - (A P_k) alpha_k
            par_hip_mult(-1.0, AP, alpha, 1.0, r, blas_handle);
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
                std::fprintf(stderr, "Warning: HIP ECG block split may contain all-zero columns.\n");
            return false;
        }
        previous_blocks = 0;
    }
    return false;
}
} // namespace raptor
