// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_hip_test_setup.hpp"
#include "raptor/core/hip/hip_memory.hpp"
#include "raptor/util/linalg/par_hip_vector.hpp"
#include <stdexcept>
#include <vector>

using namespace raptor;

namespace
{
class ParHipSplitTest : public test::ParHipTest
{
protected:
    void check_split(int first_row, int rows, const std::vector<int>& column_ends)
    {
        const int cols = static_cast<int>(column_ends.size());
        std::vector<double> input(rows);
        for (int row = 0; row < rows; ++row)
            input[row] = -0.5 * (first_row + row + 1);

        hipStream_t stream;
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        std::vector<double> actual(rows * cols, 123.0);
        const auto r = allocate_device<double>(input.size());
        const auto output = allocate_device<double>(actual.size());
        if (rows > 0)
        {
            HIP_CHECK(hipMemcpyWithStream(r.get(), input.data(), input.size() * sizeof(double),
                    hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyWithStream(output.get(), actual.data(), actual.size() * sizeof(double),
                    hipMemcpyHostToDevice, stream));
        }
        const ParHipMultiVectorView W({output.get(), rows, cols}, column_ends.back(), first_row);
        par_hip_split(r.get(), W, stream);
        if (rows > 0)
            HIP_CHECK(hipMemcpyWithStream(actual.data(), output.get(), actual.size() * sizeof(double),
                    hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamDestroy(stream));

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

TEST_F(ParHipSplitTest, SplitCopiesSingleColumn)
{
    check_split(3 * rank, 3, {3 * size});
}

TEST_F(ParHipSplitTest, SplitHandlesUnevenGroupsAcrossRankBoundaries)
{
    const int first_row = rank == 0 ? 0 : (rank == 1 ? 2 : 7);
    const int rows = size == 1 ? 7 : (rank == 0 ? 2 : (rank == 1 ? 5 : 0));
    check_split(first_row, rows, {3, 5, 7});
}

TEST_F(ParHipSplitTest, SplitHandlesEmptyRanks)
{
    check_split(rank == 0 ? 0 : 2, rank == 0 ? 2 : 0, {1, 2});
}

TEST(ParHipSplitValidationTest, SplitRejectsMoreColumnsThanGlobalRows)
{
    const ParHipMultiVectorView W({nullptr, 0, 3}, 2, 2);
    EXPECT_THROW(par_hip_split(nullptr, W, nullptr), std::invalid_argument);
}

TEST_F(ParHipSplitTest, SplitKeepsEachRanksRowsInItsColumn)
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
