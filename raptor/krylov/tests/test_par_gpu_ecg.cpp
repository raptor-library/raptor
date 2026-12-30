// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "raptor/core/hip/gpu_memory.hpp"
#include "raptor/core/par_vector.hpp"
#include "raptor/gallery/par_stencil.hpp"
#include "raptor/krylov/par_gpu_ecg.hpp"
#include "raptor/util/tests/par_gpu_test_setup.hpp"
#include <cstdio>
#include <memory>
#include <vector>

using namespace raptor;

namespace
{
class ParGpuECGTest : public test::ParGpuTest, public ::testing::WithParamInterface<int>
{};

TEST_P(ParGpuECGTest, ParECGPoisson1D)
{
    ASSERT_EQ(size, 2);
    constexpr int rows = 24;
    constexpr int max_iter = 2 * rows;
    constexpr double tol = 1e-10;
    int grid[] = {rows};
    double stencil[] = {-1.0, 2.0, -1.0};
    const std::unique_ptr<ParCSRMatrix> A(par_stencil_grid(stencil, grid, 1));
    const int local_rows = A->partition->local_num_rows;
    const int first_row = A->partition->first_local_row;

    ParVector x(rows, local_rows), exact(rows, local_rows), b(rows, local_rows);
    x.set_const_value(0.0);
    for (int i = 0; i < local_rows; ++i)
    {
        const double j = first_row + i + 1;
        exact[i] = j * j; // x_exact = i^2, i = 1, ... ,24
    }
    A->mult(exact, b);

    GpuSparseHandle sparse_handle;
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_create(&sparse_handle));
    GpuBlasHandle blas_handle;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_create(&blas_handle));
    ParGpuCSRMatrix device_A;
    upload_gpu_matrix(*A, device_A);

    const auto device_x = allocate_device<double>(local_rows);
    const auto device_b = allocate_device<double>(local_rows);
    const auto bytes = static_cast<std::size_t>(local_rows) * sizeof(double);
    RAPTOR_GPU_CHECK(gpu_memcpy(device_x.get(), x.local.data(), bytes, gpu_memcpy_host_to_device));
    RAPTOR_GPU_CHECK(gpu_memcpy(device_b.get(), b.local.data(), bytes, gpu_memcpy_host_to_device));

    const int block_size = GetParam();
    std::vector<double> residuals;
    const bool converged = par_ECG(&device_A, device_x.get(), device_b.get(), residuals,
            sparse_handle, blas_handle, block_size, max_iter, tol);
    RAPTOR_GPU_CHECK(gpu_memcpy(x.local.data(), device_x.get(), bytes, gpu_memcpy_device_to_host));

    free_gpu_matrix(device_A);
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_destroy(blas_handle));
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_destroy(sparse_handle));

    ParVector residual(rows, local_rows);
    A->residual(x, b, residual);
    const double relative_residual = residual.norm(2) / b.norm(2);
    ParVector error = x - exact;
    const double relative_error = error.norm(2) / exact.norm(2);

    EXPECT_TRUE(converged);
    EXPECT_LE(relative_residual, tol);
    EXPECT_LE(relative_error, 1e-8);
    ASSERT_GE(residuals.size(), 2u);
    EXPECT_LE(residuals.back(), tol);

    if (rank == 0)
        std::printf("GPU ECG block size %d: %zu iterations, true relative residual %.6e, "
                    "relative solution error %.6e\n",
                block_size, residuals.size() - 1, relative_residual, relative_error);
}

INSTANTIATE_TEST_SUITE_P(BlockSizes, ParGpuECGTest, ::testing::Values(1, 2, 3));
} // namespace

int main(int argc, char** argv)
{
    return raptor::test::run_mpi_tests(argc, argv);
}
