// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#ifndef RAPTOR_CORE_GPU_MATRIX_HPP
#define RAPTOR_CORE_GPU_MATRIX_HPP

#include <cstddef>
#include "gpu_backend.hpp"

namespace raptor
{
class CSRMatrix;

/**************************************************************
 *****   GPU CSR Matrix
 **************************************************************
 ***** This struct stores a sparse matrix in device CSR format.
 *****
 ***** Attributes
 ***** -------------
 ***** n_rows : int
 *****    Number of rows
 ***** n_cols : int
 *****    Number of columns
 ***** nnz : int
 *****    Number of nonzeros
 ***** idx1 : int*
 *****    Device row offsets, containing n_rows + 1 entries
 ***** idx2 : int*
 *****    Device column indices, containing nnz entries
 ***** vals : double*
 *****    Device nonzero values, containing nnz entries
 ***** descr : GpuSpMatDescr
 *****    Sparse descriptor referencing the device CSR arrays
 ***** d_spmv_buf : void*
 *****    Device workspace reused by SpMV
 ***** spmv_buf_size : std::size_t
 *****    Size of the SpMV workspace in bytes
 ***** d_spmm_buf : void*
 *****    Device workspace reused by SpMM
 ***** spmm_buf_size : std::size_t
 *****    Size of the SpMM workspace in bytes
 *****
 **************************************************************/
struct GpuCSRMatrix
{
    int n_rows = 0;
    int n_cols = 0;
    int nnz = 0;

    int* idx1 = nullptr;
    int* idx2 = nullptr;
    double* vals = nullptr;

    GpuSpMatDescr descr = nullptr;

    void* d_spmv_buf = nullptr;
    std::size_t spmv_buf_size = 0;
    bool spmv_prepared = false;

    void* d_spmm_buf = nullptr;
    std::size_t spmm_buf_size = 0;
    int spmm_nrhs = 0;
};

// Copies CPU matrix to GPU memory
// Creates a backend sparse matrix descriptor
void upload_gpu_matrix(const CSRMatrix& host, GpuCSRMatrix& device);

// Allocate workspace and preprocess for SpMM
void prepare_gpu_spmm(GpuCSRMatrix& device, GpuConstDnMatDescr X,
        GpuDnMatDescr B, int nrhs, GpuSparseHandle handle);

// Release the matrix and its workspaces after GPU operations finish
void free_gpu_matrix(GpuCSRMatrix& device);

} // namespace raptor

#endif // RAPTOR_CORE_GPU_MATRIX_HPP
