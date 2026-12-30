// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_CORE_GPU_SOLVER_HPP
#define RAPTOR_CORE_GPU_SOLVER_HPP

#include "gpu_backend.hpp"
#include "gpu_memory.hpp"
#include "gpu_multivector.hpp"

namespace raptor
{

/**************************************************************
 *****   GPU Cholesky Workspace
 **************************************************************
 ***** This class reuses GPU resources to factor a square Gram
 ***** matrix G in place. On success, factor_upper() stores R
 ***** in the upper triangle of G, where G = R^T R.
 *****
 ***** Attributes
 ***** -------------
 ***** blas_handle : GpuBlasHandle
 *****    Caller-owned BLAS handle
 ***** gram : GpuMultiVectorView
 *****    View of the caller's column-major Gram matrix on the device
 ***** blas_stream : GpuStream
 *****    Stream associated with the BLAS handle at construction
 ***** device_info : GpuDevicePtr<GpuBlasInt>
 *****    Device storage for the factorization status
 ***** solver_handle : GpuSolverHandle
 *****    cuSOLVER handle owned by this workspace (CUDA only)
 ***** workspace : GpuDevicePtr<double>
 *****    Device scratch space for cuSOLVER (CUDA only)
 ***** workspace_size : int
 *****    Number of doubles allocated in workspace (CUDA only)
 *****
 **************************************************************/
class GpuCholeskyWorkspace
{
public:
    GpuCholeskyWorkspace(GpuBlasHandle handle, GpuMultiVectorView matrix);
    ~GpuCholeskyWorkspace();
    GpuCholeskyWorkspace(const GpuCholeskyWorkspace&) = delete;
    GpuCholeskyWorkspace& operator=(const GpuCholeskyWorkspace&) = delete;

    GpuBlasInt factor_upper();
    GpuStream stream() const { return blas_stream; }

    const GpuBlasHandle blas_handle;
    const GpuMultiVectorView gram;

private:
    GpuStream blas_stream = nullptr;
    GpuDevicePtr<GpuBlasInt> device_info;
#ifdef RAPTOR_GPU_BACKEND_CUDA
    GpuSolverHandle solver_handle = nullptr;
    GpuDevicePtr<double> workspace;
    int workspace_size = 0;
#endif
};
} // namespace raptor

#endif
