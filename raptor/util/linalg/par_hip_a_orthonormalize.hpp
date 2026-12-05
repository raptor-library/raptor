// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_UTIL_PAR_HIP_A_ORTHONORMALIZE_HPP
#define RAPTOR_UTIL_PAR_HIP_A_ORTHONORMALIZE_HPP

#include "raptor/core/mpi_types.hpp"
#include "raptor/core/hip/par_hip_multivector.hpp"
#include <rocblas/rocblas.h>

namespace raptor
{
// A-orthogonalize X. Gram = X^T A X, with AQ holding this rank's rows of A X.
// On success, return Q = X R^-1 and AQ = A Q.
int par_hip_a_orthonormalize(HipMultiVectorView gram, const ParHipMultiVectorView& X,
        ParHipMultiVectorView Q, ParHipMultiVectorView AQ, rocblas_int* device_info,
        RAPtor_MPI_Comm comm, rocblas_handle blas_handle);
}

#endif
