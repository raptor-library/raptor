// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_gpu_test_setup.hpp"
#include "raptor/core/hip/gpu_memory.hpp"
#include "raptor/util/linalg/par_gpu_a_orthonormalize.hpp"
#include <algorithm>
#include <array>
#include <vector>

using namespace raptor;

namespace
{

class ParGpuAOrthonormalizeTest : public test::ParGpuTest
{
protected:
    void check_orthonormalization(bool in_place)
    {
        constexpr int global_rows = 4;
        constexpr int cols = 2;
        constexpr double tol = 1e-12;
        const int active_ranks = in_place ? 1 : std::min(size, 2);
        const int rows_per_rank = global_rows / active_ranks;
        const int first_row = std::min(rank, active_ranks) * rows_per_rank;
        const int rows = rank < active_ranks ? rows_per_rank : 0;

        // The two columns of basis are A-orthonormal for this diagonal A
        const std::array<double, global_rows> diagonal{2.0, 8.0, 2.0, 8.0};
        const std::array<double, global_rows * cols> basis{
            0.5, 0.0, 0.5, 0.0,
            0.0, 0.25, 0.0, 0.25
        };
        // Construct X = basis * R with R = [[2, 1], [0, 3]]
        std::vector<double> x(rows * cols), ax(rows * cols);
        for (int row = 0; row < rows; ++row)
        {
            const int global_row = first_row + row;
            x[row] = 2.0 * basis[global_row];
            x[rows + row] = basis[global_row] + 3.0 * basis[global_rows + global_row];
            ax[row] = diagonal[global_row] * x[row];
            ax[rows + row] = diagonal[global_row] * x[rows + row];
        }

        GpuBlasHandle handle;
        RAPTOR_GPU_BLAS_CHECK(gpu_blas_create(&handle));

        GpuStream stream;
        RAPTOR_GPU_BLAS_CHECK(gpu_blas_get_stream(handle, &stream));

        const std::array<double, cols * cols> gram{4.0, 2.0, 2.0, 10.0}; // R^T R
        std::vector<double> q(x.size(), 123.0), aq(ax.size());
        const auto device_x = allocate_device<double>(x.size());
        const auto device_q = allocate_device<double>(in_place ? 0 : q.size());
        const auto device_aq = allocate_device<double>(ax.size());
        const auto device_gram = allocate_device<double>(gram.size());
        const auto block_bytes = x.size() * sizeof(double);
        if (rows > 0)
        {
            RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_x.get(), x.data(), block_bytes,
                    gpu_memcpy_host_to_device, stream));
            if (!in_place)
                RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_q.get(), q.data(), block_bytes,
                        gpu_memcpy_host_to_device, stream));
            RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_aq.get(), ax.data(), block_bytes,
                    gpu_memcpy_host_to_device, stream));
        }
        RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_gram.get(), gram.data(), gram.size() * sizeof(double),
                gpu_memcpy_host_to_device, stream));

        const ParGpuMultiVectorView X({device_x.get(), rows, cols}, global_rows, first_row);
        const ParGpuMultiVectorView Q({in_place ? device_x.get() : device_q.get(), rows, cols},
                global_rows, first_row);
        const ParGpuMultiVectorView AQ({device_aq.get(), rows, cols}, global_rows, first_row);

        {
            GpuCholeskyWorkspace solver(handle, {device_gram.get(), cols, cols});
            EXPECT_EQ(0, par_gpu_a_orthonormalize(solver, X, Q, AQ, MPI_COMM_WORLD));
            if (in_place)
            {
                // Reuse the same workspace with Q^T A Q = I; Q and AQ should be unchanged
                const std::array<double, cols * cols> identity{1.0, 0.0, 0.0, 1.0};
                RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_gram.get(), identity.data(),
                        identity.size() * sizeof(double), gpu_memcpy_host_to_device, stream));
                EXPECT_EQ(0, par_gpu_a_orthonormalize(solver, Q, Q, AQ, MPI_COMM_WORLD));
            }
        }

        if (rows > 0)
        {
            RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(q.data(), Q.local.data, block_bytes,
                    gpu_memcpy_device_to_host, stream));
            RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(aq.data(), AQ.local.data, block_bytes,
                    gpu_memcpy_device_to_host, stream));
            if (!in_place)
            {
                std::vector<double> actual_x(x.size());
                RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(actual_x.data(), X.local.data, block_bytes,
                        gpu_memcpy_device_to_host, stream));
                EXPECT_EQ(x, actual_x);
            }
        }
        RAPTOR_GPU_BLAS_CHECK(gpu_blas_destroy(handle));

        for (int col = 0; col < cols; ++col)
        {
            for (int row = 0; row < rows; ++row)
            {
                const int global_row = first_row + row;
                const int index = col * rows + row;
                EXPECT_NEAR(basis[col * global_rows + global_row], q[index], tol);
                EXPECT_NEAR(diagonal[global_row] * q[index], aq[index], tol);
            }
        }

        std::array<double, cols * cols> qt_aq{};
        for (int i = 0; i < cols; ++i)
            for (int j = 0; j < cols; ++j)
                for (int row = 0; row < rows; ++row)
                    qt_aq[i * cols + j] += q[i * rows + row] * aq[j * rows + row];
        MPI_Allreduce(MPI_IN_PLACE, qt_aq.data(), cols * cols, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for (int i = 0; i < cols; ++i)
            for (int j = 0; j < cols; ++j)
                EXPECT_NEAR(i == j ? 1.0 : 0.0, qt_aq[i * cols + j], tol);
    }
};

TEST(GpuCholeskyWorkspaceTest, EmptyGramNeedsNoDevice)
{
    GpuCholeskyWorkspace solver(nullptr, {});
    EXPECT_EQ(0, solver.factor_upper());
}

TEST_F(ParGpuAOrthonormalizeTest, AOrthonormalizeProducesSeparateQ)
{
    check_orthonormalization(false);
}

TEST_F(ParGpuAOrthonormalizeTest, AOrthonormalizeReusesWorkspaceInPlaceWithEmptyRanks)
{
    check_orthonormalization(true);
}

TEST_F(ParGpuAOrthonormalizeTest, AOrthonormalizePropagatesCholeskyFailure)
{
    constexpr int cols = 2;
    const std::array<double, cols> x{1.0, 2.0}, q{12.0, 13.0}, ax{3.0, 4.0};
    const double diagonal = rank == size - 1 ? 0.0 : 1.0;
    const std::array<double, cols * cols> gram{diagonal, 0.0, 0.0, diagonal};
    GpuBlasHandle handle;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_create(&handle));

    GpuStream stream;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_get_stream(handle, &stream));

    const auto device_x = allocate_device<double>(x.size());
    const auto device_q = allocate_device<double>(q.size());
    const auto device_aq = allocate_device<double>(ax.size());
    const auto device_gram = allocate_device<double>(gram.size());
    constexpr auto block_bytes = cols * sizeof(double);
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_x.get(), x.data(), block_bytes, gpu_memcpy_host_to_device, stream));
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_q.get(), q.data(), block_bytes, gpu_memcpy_host_to_device, stream));
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_aq.get(), ax.data(), block_bytes, gpu_memcpy_host_to_device, stream));
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(device_gram.get(), gram.data(), gram.size() * sizeof(double),
            gpu_memcpy_host_to_device, stream));

    const ParGpuMultiVectorView X({device_x.get(), 1, cols}, size, rank);
    const ParGpuMultiVectorView Q({device_q.get(), 1, cols}, size, rank);
    const ParGpuMultiVectorView AQ({device_aq.get(), 1, cols}, size, rank);

    {
        GpuCholeskyWorkspace solver(handle, {device_gram.get(), cols, cols});
        EXPECT_EQ(1, par_gpu_a_orthonormalize(solver, X, Q, AQ, MPI_COMM_WORLD));
    }
    std::array<double, cols> actual_q, actual_aq;
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(actual_q.data(), Q.local.data, block_bytes, gpu_memcpy_device_to_host, stream));
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(actual_aq.data(), AQ.local.data, block_bytes, gpu_memcpy_device_to_host, stream));
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_destroy(handle));
    EXPECT_EQ(q, actual_q);
    EXPECT_EQ(ax, actual_aq);
}
} // namespace

int main(int argc, char** argv)
{
    return raptor::test::run_mpi_tests(argc, argv);
}
