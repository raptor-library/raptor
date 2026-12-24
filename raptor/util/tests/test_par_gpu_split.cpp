// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_gpu_test_setup.hpp"
#include "raptor/core/hip/gpu_memory.hpp"
#include "raptor/util/linalg/par_gpu_vector.hpp"
#include <stdexcept>
#include <vector>

using namespace raptor;

namespace
{
class ParGpuSplitTest : public test::ParGpuTest
{
protected:
    void check_split(int first_row, int rows, const std::vector<int>& column_ends)
    {
        const int cols = static_cast<int>(column_ends.size());
        std::vector<double> input(rows);
        for (int row = 0; row < rows; ++row)
            input[row] = -0.5 * (first_row + row + 1);

        GpuStream stream;
        RAPTOR_GPU_CHECK(gpu_stream_create_with_flags(&stream, gpu_stream_non_blocking));
        std::vector<double> actual(rows * cols, 123.0);
        const auto r = allocate_device<double>(input.size());
        const auto output = allocate_device<double>(actual.size());
        if (rows > 0)
        {
            RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(r.get(), input.data(), input.size() * sizeof(double),
                    gpu_memcpy_host_to_device, stream));
            RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(output.get(), actual.data(), actual.size() * sizeof(double),
                    gpu_memcpy_host_to_device, stream));
        }
        const ParGpuMultiVectorView W({output.get(), rows, cols}, column_ends.back(), first_row);
        par_gpu_split(r.get(), W, stream);
        if (rows > 0)
            RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(actual.data(), output.get(), actual.size() * sizeof(double),
                    gpu_memcpy_device_to_host, stream));
        RAPTOR_GPU_CHECK(gpu_stream_destroy(stream));

        int column_begin = 0;
        for (int col = 0; col < cols; ++col)
        {
            for (int row = 0; row < rows; ++row)
            {
                const int global_row = first_row + row;
                const double expected = global_row >= column_begin && global_row < column_ends[col]
                        ? input[row] : 0.0;
                EXPECT_EQ(expected, actual[col * rows + row])
                        << "global row " << global_row << ", column " << col;
            }
            column_begin = column_ends[col];
        }
    }
};

TEST_F(ParGpuSplitTest, SplitCopiesSingleColumn)
{
    check_split(3 * rank, 3, {3 * size});
}

TEST_F(ParGpuSplitTest, SplitHandlesUnevenGroupsAcrossRankBoundaries)
{
    const int first_row = rank == 0 ? 0 : (rank == 1 ? 2 : 7);
    const int rows = size == 1 ? 7 : (rank == 0 ? 2 : (rank == 1 ? 5 : 0));
    check_split(first_row, rows, {3, 5, 7});
}

TEST_F(ParGpuSplitTest, SplitHandlesEmptyRanks)
{
    check_split(rank == 0 ? 0 : 2, rank == 0 ? 2 : 0, {1, 2});
}

TEST(ParGpuSplitValidationTest, SplitRejectsNonpositiveColumns)
{
    for (int cols : {0, -1})
    {
        const ParGpuMultiVectorView W({nullptr, 0, cols}, 2, 2);
        EXPECT_THROW(par_gpu_split(nullptr, W, nullptr), std::invalid_argument)
                << "cols = " << cols;
    }
}

TEST(ParGpuSplitValidationTest, SplitRejectsMoreColumnsThanGlobalRows)
{
    const ParGpuMultiVectorView W({nullptr, 0, 3}, 2, 2);
    EXPECT_THROW(par_gpu_split(nullptr, W, nullptr), std::invalid_argument);
}

TEST_F(ParGpuSplitTest, SplitKeepsEachRanksRowsInItsColumn)
{
    constexpr int rows = 3;
    std::vector<int> column_ends(size);
    for (int col = 0; col < size; ++col)
        column_ends[col] = (col + 1) * rows;
    check_split(rank * rows, rows, column_ends);
}

} // namespace

int main(int argc, char** argv)
{
    return raptor::test::run_mpi_tests(argc, argv);
}
