// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_hip_a_orthonormalize.hpp"
#include "hip_vector.hpp"
#include "raptor/core/hip/hip_error.hpp"
#include <rocsolver/rocsolver.h>

namespace raptor
{
namespace
{
bool matches_shape(const ParHipMultiVectorView& view, int global_rows, int cols)
{
    const int local_rows = view.local.rows;
    return view.global_rows == global_rows && local_rows >= 0 && local_rows <= global_rows &&
            view.local.cols == cols && (local_rows == 0 || cols == 0 || view.local.data);
}
}

int par_hip_a_orthonormalize(HipMultiVectorView gram, const ParHipMultiVectorView& X,
        ParHipMultiVectorView Q, ParHipMultiVectorView AQ, rocblas_int* device_info,
        RAPtor_MPI_Comm comm, rocblas_handle blas_handle)
{
    // TODO: too many guards; some of the them should be resolved in the struct/class
    const int cols = X.local.cols;
    if (cols < 0 || gram.rows != cols || gram.cols != cols || Q.local.rows != X.local.rows ||
        !matches_shape(X, X.global_rows, cols) || !matches_shape(Q, X.global_rows, cols) ||
        !matches_shape(AQ, X.global_rows, cols))
    {
        std::fprintf(stderr, "Incompatible parallel HIP A-orthonormalization shapes\n");
        RAPTOR_HIP_ABORT();
        return -1;
    }
    if (cols == 0) return 0;

    const bool has_input_rows = X.local.rows != 0;
    const bool has_output_rows = AQ.local.rows != 0;
    if (comm == RAPtor_MPI_COMM_NULL || !gram.data || !device_info ||
        (has_input_rows && (gram.data == X.local.data || gram.data == Q.local.data)) ||
        (has_output_rows && gram.data == AQ.local.data) ||
        (has_input_rows && has_output_rows &&
                (AQ.local.data == X.local.data || AQ.local.data == Q.local.data)))
    {
        std::fprintf(stderr, "Invalid buffers for parallel HIP A-orthonormalization\n");
        RAPTOR_HIP_ABORT();
        return -1;
    }

    hipStream_t blas_stream;
    ROCBLAS_CHECK(rocblas_get_stream(blas_handle, &blas_stream));

    // Cholesky; gram.data hold R after sucess.
    ROCBLAS_CHECK(rocsolver_dpotrf(blas_handle, rocblas_fill_upper,
            cols, gram.data, gram.rows, device_info));
    rocblas_int local_info;
    HIP_CHECK(hipMemcpyWithStream(&local_info, device_info, sizeof(local_info),
            hipMemcpyDeviceToHost, blas_stream));

    // Check success on all ranks
    int info = static_cast<int>(local_info);
    RAPtor_MPI_Allreduce(RAPtor_MPI_IN_PLACE, &info, 1, RAPtor_MPI_INT,
            RAPtor_MPI_MAX, comm);
    if (info != 0) return info;

    hip_copy(Q.local, X.local, blas_stream);

    const double one = 1.0;
    const auto right_solve = [&](const HipMultiVectorView& view)
    {
        if (view.rows == 0) return;
        ROCBLAS_CHECK(rocblas_dtrsm(blas_handle, rocblas_side_right, rocblas_fill_upper,
                rocblas_operation_none, rocblas_diagonal_non_unit, view.rows, cols,
                &one, gram.data, gram.rows, view.data, view.rows));
    };
    right_solve(Q.local);
    right_solve(AQ.local);
    return 0;
}
}
