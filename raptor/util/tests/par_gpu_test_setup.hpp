// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_UTIL_TESTS_PAR_GPU_TEST_SETUP_HPP
#define RAPTOR_UTIL_TESTS_PAR_GPU_TEST_SETUP_HPP

#include "gtest/gtest.h"
#include "raptor/core/hip/gpu_error.hpp"

namespace raptor::test
{
class ParGpuTest : public ::testing::Test
{
protected:
    int rank = 0;
    int size = 0;

    void SetUp() override
    {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        int devices = 0;
        const int available = gpu_get_device_count(&devices) == gpu_success && devices > 0;
        int all_available;
        MPI_Allreduce(&available, &all_available, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!all_available)
            GTEST_SKIP() << "A GPU supported by the selected backend must be accessible on every MPI rank.";

        MPI_Comm node_comm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                MPI_INFO_NULL, &node_comm);
        int local_rank;
        MPI_Comm_rank(node_comm, &local_rank);
        MPI_Comm_free(&node_comm);
        RAPTOR_GPU_CHECK(gpu_set_device(local_rank % devices));
    }
};

inline int run_mpi_tests(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int local_result = RUN_ALL_TESTS();
    int result;
    MPI_Allreduce(&local_result, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return result;
}
} // namespace raptor::test

#endif
