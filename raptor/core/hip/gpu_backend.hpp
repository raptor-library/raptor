// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_CORE_GPU_BACKEND_HPP
#define RAPTOR_CORE_GPU_BACKEND_HPP

#include "gpu_runtime.hpp"

#ifdef RAPTOR_GPU_BACKEND_CUDA
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cusparse.h>
#else
#include <rocblas/rocblas.h>
#include <rocsparse/rocsparse.h>
#endif

namespace raptor
{
#ifdef RAPTOR_GPU_BACKEND_CUDA
using GpuBlasHandle = cublasHandle_t;
using GpuBlasInt = int;
using GpuSparseHandle = cusparseHandle_t;
using GpuSolverHandle = cusolverDnHandle_t;
using GpuSpMatDescr = cusparseSpMatDescr_t;
using GpuDnVecDescr = cusparseDnVecDescr_t;
using GpuConstDnVecDescr = cusparseConstDnVecDescr_t;
using GpuDnMatDescr = cusparseDnMatDescr_t;
using GpuConstDnMatDescr = cusparseConstDnMatDescr_t;

inline constexpr auto gpu_blas_create = cublasCreate;
inline constexpr auto gpu_blas_destroy = cublasDestroy;
inline constexpr auto gpu_blas_get_stream = cublasGetStream;
inline constexpr auto gpu_blas_gemm = cublasDgemm;
inline constexpr auto gpu_blas_dot = cublasDdot;
inline constexpr auto gpu_blas_axpy = cublasDaxpy;
inline constexpr auto gpu_blas_scale = cublasDscal_64;
inline constexpr auto gpu_blas_no_transpose = CUBLAS_OP_N;
inline constexpr auto gpu_blas_transpose = CUBLAS_OP_T;

inline constexpr auto gpu_sparse_create = cusparseCreate;
inline constexpr auto gpu_sparse_destroy = cusparseDestroy;
inline constexpr auto gpu_sparse_get_stream = cusparseGetStream;
inline constexpr auto gpu_sparse_destroy_matrix = cusparseDestroySpMat;
inline constexpr auto gpu_sparse_create_dnmat = cusparseCreateDnMat;
inline constexpr auto gpu_sparse_create_const_dnmat = cusparseCreateConstDnMat;
inline constexpr auto gpu_sparse_destroy_dnmat = cusparseDestroyDnMat;
inline constexpr auto gpu_sparse_double = CUDA_R_64F;
inline constexpr auto gpu_sparse_order_column = CUSPARSE_ORDER_COL;
#else
using GpuBlasHandle = rocblas_handle;
using GpuBlasInt = rocblas_int;
using GpuSparseHandle = rocsparse_handle;
using GpuSolverHandle = rocblas_handle;
using GpuSpMatDescr = rocsparse_spmat_descr;
using GpuDnVecDescr = rocsparse_dnvec_descr;
using GpuConstDnVecDescr = rocsparse_const_dnvec_descr;
using GpuDnMatDescr = rocsparse_dnmat_descr;
using GpuConstDnMatDescr = rocsparse_const_dnmat_descr;

inline constexpr auto gpu_blas_create = rocblas_create_handle;
inline constexpr auto gpu_blas_destroy = rocblas_destroy_handle;
inline constexpr auto gpu_blas_get_stream = rocblas_get_stream;
inline constexpr auto gpu_blas_gemm = rocblas_dgemm;
inline constexpr auto gpu_blas_dot = rocblas_ddot;
inline constexpr auto gpu_blas_axpy = rocblas_daxpy;
inline constexpr auto gpu_blas_scale = rocblas_dscal_64;
inline constexpr auto gpu_blas_no_transpose = rocblas_operation_none;
inline constexpr auto gpu_blas_transpose = rocblas_operation_transpose;

inline constexpr auto gpu_sparse_create = rocsparse_create_handle;
inline constexpr auto gpu_sparse_destroy = rocsparse_destroy_handle;
inline constexpr auto gpu_sparse_get_stream = rocsparse_get_stream;
inline constexpr auto gpu_sparse_destroy_matrix = rocsparse_destroy_spmat_descr;
inline constexpr auto gpu_sparse_create_dnmat = rocsparse_create_dnmat_descr;
inline constexpr auto gpu_sparse_create_const_dnmat = rocsparse_create_const_dnmat_descr;
inline constexpr auto gpu_sparse_destroy_dnmat = rocsparse_destroy_dnmat_descr;
inline constexpr auto gpu_sparse_double = rocsparse_datatype_f64_r;
inline constexpr auto gpu_sparse_order_column = rocsparse_order_column;
#endif

struct GpuCSRMatrix;

GpuSpMatDescr gpu_sparse_create_csr(const GpuCSRMatrix& matrix);
void gpu_spmv_backend(GpuCSRMatrix& matrix, double alpha, const double* x,
        double beta, double* y, GpuSparseHandle handle);

enum class GpuSpMMStage { buffer_size, preprocess, compute };

// B = alpha * A * X + beta * B
void gpu_spmm_backend(GpuSparseHandle handle, double alpha, GpuSpMatDescr A,
        GpuConstDnMatDescr X, double beta, GpuDnMatDescr B, GpuSpMMStage stage,
        std::size_t& buffer_size, void* buffer);

#ifdef USING_MPI
void gpu_dtrsm(GpuBlasHandle handle, int rows, int cols,
        const double* upper, int upper_ld, double* rhs, int rhs_ld);
#endif
} // namespace raptor

#endif
