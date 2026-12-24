// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_gpu_test_setup.hpp"
#include "raptor/core/hip/gpu_memory.hpp"
#include "raptor/util/linalg/gpu_spmm.hpp"

using namespace raptor;

namespace
{
class GpuSpMMTest : public test::ParGpuTest {};

TEST_F(GpuSpMMTest, EmptyMatrixScalesEveryOutputColumn)
{
    GpuCSRMatrix A;
    A.n_rows = 2;
    A.n_cols = 2;
    constexpr int nrhs = 3;
    const double initial[] = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    double result[6];
    const auto x = allocate_device<double>(A.n_cols * nrhs);
    const auto b = allocate_device<double>(A.n_rows * nrhs);
    RAPTOR_GPU_CHECK(gpu_memcpy(x.get(), initial, sizeof(initial), gpu_memcpy_host_to_device));

    GpuSparseHandle sparse;
    GpuBlasHandle blas;
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_create(&sparse));
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_create(&blas));
    for (double beta : {-0.5, 0.0, 1.0})
    {
        RAPTOR_GPU_CHECK(gpu_memcpy(b.get(), initial, sizeof(initial), gpu_memcpy_host_to_device));
        gpu_spmm(1.0, A, {x.get(), A.n_cols, nrhs}, beta, {b.get(), A.n_rows, nrhs},
                sparse, blas);
        RAPTOR_GPU_CHECK(gpu_memcpy(result, b.get(), sizeof(result), gpu_memcpy_device_to_host));
        for (int i = 0; i < A.n_rows * nrhs; ++i)
            EXPECT_EQ(beta * initial[i], result[i]) << "beta = " << beta << ", index = " << i;
    }
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_destroy(blas));
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_destroy(sparse));
}
} // namespace

int main(int argc, char** argv)
{
    return raptor::test::run_mpi_tests(argc, argv);
}
