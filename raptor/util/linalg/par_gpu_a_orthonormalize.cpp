// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_gpu_a_orthonormalize.hpp"
#include "gpu_vector.hpp"
#include "raptor/core/hip/gpu_error.hpp"

namespace raptor
{
namespace
{
bool matches_shape(const ParGpuMultiVectorView& view, int global_rows, int cols)
{
    const int local_rows = view.local.rows;
    return view.global_rows == global_rows && local_rows >= 0 && local_rows <= global_rows &&
            view.local.cols == cols && (local_rows == 0 || cols == 0 || view.local.data);
}
}

int par_gpu_a_orthonormalize(GpuCholeskyWorkspace& solver, const ParGpuMultiVectorView& X,
        ParGpuMultiVectorView Q, ParGpuMultiVectorView AQ, RAPtor_MPI_Comm comm)
{
    // TODO: too many guards; some of the them should be resolved in the struct/class
    const auto& gram = solver.gram;
    const int cols = X.local.cols;
    if (cols < 0 || gram.rows != cols || gram.cols != cols || Q.local.rows != X.local.rows ||
        !matches_shape(X, X.global_rows, cols) || !matches_shape(Q, X.global_rows, cols) ||
        !matches_shape(AQ, X.global_rows, cols))
    {
        std::fprintf(stderr, "Incompatible parallel GPU A-orthonormalization shapes\n");
        RAPTOR_GPU_ABORT();
        return -1;
    }
    if (cols == 0) return 0;

    const bool has_input_rows = X.local.rows != 0;
    const bool has_output_rows = AQ.local.rows != 0;
    if (comm == RAPtor_MPI_COMM_NULL ||
        (has_input_rows && (gram.data == X.local.data || gram.data == Q.local.data)) ||
        (has_output_rows && gram.data == AQ.local.data) ||
        (has_input_rows && has_output_rows &&
                (AQ.local.data == X.local.data || AQ.local.data == Q.local.data)))
    {
        std::fprintf(stderr, "Invalid buffers for parallel GPU A-orthonormalization\n");
        RAPTOR_GPU_ABORT();
        return -1;
    }

    // TODO: do the Allreduce check once outside the iteration loop
    int info = static_cast<int>(solver.factor_upper());
    RAPtor_MPI_Allreduce(RAPtor_MPI_IN_PLACE, &info, 1, RAPtor_MPI_INT,
            RAPtor_MPI_MAX, comm);
    if (info != 0) return info;

    gpu_copy(Q.local, X.local, solver.stream());

    const auto right_solve = [&](const GpuMultiVectorView& view)
    {
        if (view.rows == 0) return;
        gpu_dtrsm(solver.blas_handle, view.rows, cols, gram.data, gram.rows,
                view.data, view.rows);
    };
    right_solve(Q.local);
    right_solve(AQ.local);
    return 0;
}
}
