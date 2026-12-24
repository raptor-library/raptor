// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "gpu_backend.hpp"
#include "gpu_error.hpp"
#include "gpu_matrix.hpp"

#ifdef USING_MPI
#include "gpu_solver.hpp"
#include <stdexcept>
#ifndef RAPTOR_GPU_BACKEND_CUDA
#include <rocsolver/rocsolver.h>
#endif
#endif

namespace raptor
{
GpuSpMatDescr gpu_sparse_create_csr(const GpuCSRMatrix& matrix)
{
    GpuSpMatDescr descr;
#ifdef RAPTOR_GPU_BACKEND_CUDA
    RAPTOR_GPU_SPARSE_CHECK(cusparseCreateCsr(&descr, matrix.n_rows, matrix.n_cols, matrix.nnz,
            matrix.idx1, matrix.idx2, matrix.vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
#else
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_create_csr_descr(&descr, matrix.n_rows, matrix.n_cols, matrix.nnz,
            matrix.idx1, matrix.idx2, matrix.vals,
            rocsparse_indextype_i32, rocsparse_indextype_i32,
            rocsparse_index_base_zero, rocsparse_datatype_f64_r));
#endif
    return descr;
}

static void prepare_gpu_spmv(GpuCSRMatrix& matrix, GpuConstDnVecDescr x,
        GpuDnVecDescr y, GpuSparseHandle handle)
{
    if (matrix.nnz == 0 || matrix.spmv_prepared) return;

    const double one = 1.0, zero = 0.0;
#ifdef RAPTOR_GPU_BACKEND_CUDA
    RAPTOR_GPU_SPARSE_CHECK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &one, matrix.descr, x, &zero, y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
            &matrix.spmv_buf_size));
#else
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_spmv(handle, rocsparse_operation_none,
            &one, matrix.descr, x, &zero, y, rocsparse_datatype_f64_r,
            rocsparse_spmv_alg_default, rocsparse_spmv_stage_buffer_size,
            &matrix.spmv_buf_size, nullptr));
#endif
    if (matrix.spmv_buf_size != 0)
        RAPTOR_GPU_CHECK(gpu_malloc(&matrix.d_spmv_buf, matrix.spmv_buf_size));

#ifdef RAPTOR_GPU_BACKEND_CUDA
    RAPTOR_GPU_SPARSE_CHECK(cusparseSpMV_preprocess(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &one, matrix.descr, x, &zero, y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
            matrix.d_spmv_buf));
#else
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_spmv(handle, rocsparse_operation_none,
            &one, matrix.descr, x, &zero, y, rocsparse_datatype_f64_r,
            rocsparse_spmv_alg_default, rocsparse_spmv_stage_preprocess,
            &matrix.spmv_buf_size, matrix.d_spmv_buf));
#endif
    matrix.spmv_prepared = true;
}

void gpu_spmv_backend(GpuCSRMatrix& matrix, double alpha, const double* x,
        double beta, double* y, GpuSparseHandle handle)
{
    GpuConstDnVecDescr input;
    GpuDnVecDescr output;
#ifdef RAPTOR_GPU_BACKEND_CUDA
    RAPTOR_GPU_SPARSE_CHECK(cusparseCreateConstDnVec(&input, matrix.n_cols, x, CUDA_R_64F));
    RAPTOR_GPU_SPARSE_CHECK(cusparseCreateDnVec(&output, matrix.n_rows, y, CUDA_R_64F));
    prepare_gpu_spmv(matrix, input, output, handle);
    RAPTOR_GPU_SPARSE_CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matrix.descr, input, &beta, output, CUDA_R_64F,
            CUSPARSE_SPMV_ALG_DEFAULT, matrix.d_spmv_buf));
    RAPTOR_GPU_SPARSE_CHECK(cusparseDestroyDnVec(input));
    RAPTOR_GPU_SPARSE_CHECK(cusparseDestroyDnVec(output));
#else
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_create_const_dnvec_descr(&input, matrix.n_cols,
            x, rocsparse_datatype_f64_r));
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_create_dnvec_descr(&output, matrix.n_rows,
            y, rocsparse_datatype_f64_r));
    prepare_gpu_spmv(matrix, input, output, handle);
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_spmv(handle, rocsparse_operation_none,
            &alpha, matrix.descr, input, &beta, output, rocsparse_datatype_f64_r,
            rocsparse_spmv_alg_default, rocsparse_spmv_stage_compute,
            &matrix.spmv_buf_size, matrix.d_spmv_buf));
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_destroy_dnvec_descr(input));
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_destroy_dnvec_descr(output));
#endif
}

void gpu_spmm_backend(GpuSparseHandle handle, double alpha, GpuSpMatDescr A,
        GpuConstDnMatDescr X, double beta, GpuDnMatDescr B, GpuSpMMStage stage,
        std::size_t& buffer_size, void* buffer)
{
#ifdef RAPTOR_GPU_BACKEND_CUDA
    constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr auto alg = CUSPARSE_SPMM_ALG_DEFAULT;
    switch (stage)
    {
        case GpuSpMMStage::buffer_size:
            RAPTOR_GPU_SPARSE_CHECK(cusparseSpMM_bufferSize(handle, op, op,
                    &alpha, A, X, &beta, B, gpu_sparse_double, alg, &buffer_size));
            break;
        case GpuSpMMStage::preprocess:
            RAPTOR_GPU_SPARSE_CHECK(cusparseSpMM_preprocess(handle, op, op,
                    &alpha, A, X, &beta, B, gpu_sparse_double, alg, buffer));
            break;
        case GpuSpMMStage::compute:
            RAPTOR_GPU_SPARSE_CHECK(cusparseSpMM(handle, op, op,
                    &alpha, A, X, &beta, B, gpu_sparse_double, alg, buffer));
            break;
    }
#else
    const auto roc_stage = stage == GpuSpMMStage::buffer_size ? rocsparse_spmm_stage_buffer_size :
            stage == GpuSpMMStage::preprocess ? rocsparse_spmm_stage_preprocess :
            rocsparse_spmm_stage_compute;
    RAPTOR_GPU_SPARSE_CHECK(rocsparse_spmm(handle, rocsparse_operation_none,
            rocsparse_operation_none, &alpha, A, X, &beta, B, gpu_sparse_double,
            rocsparse_spmm_alg_default, roc_stage, &buffer_size, buffer));
#endif
}

#ifdef USING_MPI
GpuCholeskyWorkspace::GpuCholeskyWorkspace(GpuBlasHandle handle, GpuMultiVectorView matrix)
    : blas_handle(handle), gram(matrix)
{
    if (gram.rows < 0 || gram.rows != gram.cols || (gram.rows && (!gram.data || !blas_handle)))
        throw std::invalid_argument("Cholesky requires a square Gram matrix and a BLAS handle");
    if (gram.rows == 0) return;

    RAPTOR_GPU_BLAS_CHECK(gpu_blas_get_stream(blas_handle, &blas_stream));
    device_info = allocate_device<GpuBlasInt>(1);
#ifdef RAPTOR_GPU_BACKEND_CUDA
    RAPTOR_GPU_LIBRARY_CHECK(cusolverDnCreate(&solver_handle), "cuSOLVER");
    RAPTOR_GPU_LIBRARY_CHECK(cusolverDnSetStream(solver_handle, blas_stream), "cuSOLVER");
    RAPTOR_GPU_LIBRARY_CHECK(cusolverDnDpotrf_bufferSize(solver_handle, CUBLAS_FILL_MODE_UPPER,
            gram.rows, gram.data, gram.rows, &workspace_size), "cuSOLVER");
    workspace = allocate_device<double>(workspace_size);
#endif
}

GpuCholeskyWorkspace::~GpuCholeskyWorkspace()
{
#ifdef RAPTOR_GPU_BACKEND_CUDA
    if (solver_handle)
        RAPTOR_GPU_LIBRARY_CHECK(cusolverDnDestroy(solver_handle), "cuSOLVER");
#endif
}

GpuBlasInt GpuCholeskyWorkspace::factor_upper()
{
    if (gram.rows == 0) return 0;
#ifdef RAPTOR_GPU_BACKEND_CUDA
    RAPTOR_GPU_LIBRARY_CHECK(cusolverDnDpotrf(solver_handle, CUBLAS_FILL_MODE_UPPER,
            gram.rows, gram.data, gram.rows, workspace.get(), workspace_size, device_info.get()),
            "cuSOLVER");
#else
    RAPTOR_GPU_BLAS_CHECK(rocsolver_dpotrf(blas_handle, rocblas_fill_upper,
            gram.rows, gram.data, gram.rows, device_info.get()));
#endif
    GpuBlasInt info;
    RAPTOR_GPU_CHECK(gpu_memcpy_with_stream(&info, device_info.get(), sizeof(info),
            gpu_memcpy_device_to_host, blas_stream));
    return info;
}

void gpu_dtrsm(GpuBlasHandle handle, int rows, int cols,
        const double* upper, int upper_ld, double* rhs, int rhs_ld)
{
    const double one = 1.0;
#ifdef RAPTOR_GPU_BACKEND_CUDA
    RAPTOR_GPU_BLAS_CHECK(cublasDtrsm(handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
            CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, rows, cols, &one, upper, upper_ld, rhs, rhs_ld));
#else
    RAPTOR_GPU_BLAS_CHECK(rocblas_dtrsm(handle, rocblas_side_right, rocblas_fill_upper,
            rocblas_operation_none, rocblas_diagonal_non_unit, rows, cols, &one,
            upper, upper_ld, rhs, rhs_ld));
#endif
}
#endif
} // namespace raptor
