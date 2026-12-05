// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_KRYLOV_PAR_HIP_ECG_HPP
#define RAPTOR_KRYLOV_PAR_HIP_ECG_HPP

#include <vector>
#include <rocblas/rocblas.h>
#include "raptor/core/mpi_types.hpp"
#include "raptor/core/hip/par_hip_matrix.hpp"

namespace raptor
{
// Enlarged CG
bool par_ECG(ParHipCSRMatrix* A, double* x, const double* b, std::vector<double>& res,
        rocsparse_handle sparse_handle, rocblas_handle blas_handle, int block_size,
        int max_iter, double tol = 1e-05, RAPtor_MPI_Comm comm = RAPtor_MPI_COMM_WORLD);
} // namespace raptor

#endif // RAPTOR_KRYLOV_PAR_HIP_ECG_HPP
