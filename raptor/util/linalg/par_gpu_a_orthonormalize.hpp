// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_UTIL_PAR_GPU_A_ORTHONORMALIZE_HPP
#define RAPTOR_UTIL_PAR_GPU_A_ORTHONORMALIZE_HPP

#include "raptor/core/mpi_types.hpp"
#include "raptor/core/hip/gpu_solver.hpp"
#include "raptor/core/hip/par_gpu_multivector.hpp"

namespace raptor
{
// Fill solver.gram with X^T A X and AQ with this rank's rows of A X before each call.
// On success, return Q = X R^-1 and AQ = A Q.
int par_gpu_a_orthonormalize(GpuCholeskyWorkspace& solver, const ParGpuMultiVectorView& X,
        ParGpuMultiVectorView Q, ParGpuMultiVectorView AQ, RAPtor_MPI_Comm comm);
}

#endif
