// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#ifndef RAPTOR_CORE_PAR_GPU_MATRIX_HPP
#define RAPTOR_CORE_PAR_GPU_MATRIX_HPP

#include <cstddef>
#include "gpu_matrix.hpp"

namespace raptor
{
class ParComm;
class ParCSRMatrix;

/**************************************************************
 *****   Parallel GPU CSR Matrix
 **************************************************************
 ***** This struct stores the device CSR blocks and halo buffers
 ***** needed for distributed GPU SpMV and SpMM with MPI.
 *****
 ***** Attributes
 ***** -------------
 ***** global_num_rows : int
 *****    Number of rows in the global matrix
 ***** global_num_cols : int
 *****    Number of columns in the global matrix
 ***** first_global_row : int
 *****    Global index of the first local row
 ***** on_proc : GpuCSRMatrix
 *****    Local matrix block with columns indexing the local vector
 ***** off_proc : GpuCSRMatrix
 *****    Local matrix block with columns indexing the ghost vector
 ***** d_sendbuf : double*
 *****    Device buffer containing packed outgoing vector values
 ***** d_recvbuf : double*
 *****    Device buffer containing incoming ghost values in column-major order
 ***** d_recvbuf_size : std::size_t
 *****    Number of doubles allocated in each of d_recvbuf and h_recvbuf
 ***** d_send_idx : int*
 *****    Device local-vector indices used to pack the send buffer
 ***** h_sendbuf : double*
 *****    Pinned host send buffer for staged MPI communication
 ***** h_recvbuf : double*
 *****    Pinned host buffer for staging incoming ghost values
 ***** comm : ParComm*
 *****    MPI communicator
 *****
 **************************************************************/
struct ParGpuCSRMatrix
{
    int global_num_rows = 0;
    int global_num_cols = 0;
    int first_global_row = 0;

    GpuCSRMatrix on_proc;
    GpuCSRMatrix off_proc;

    double* d_sendbuf = nullptr;
    double* d_recvbuf = nullptr;
    std::size_t d_recvbuf_size = 0;
    int* d_send_idx = nullptr;

    double* h_sendbuf = nullptr;
    double* h_recvbuf = nullptr;

    ParComm* comm = nullptr;
};

// Copies CPU matrix to GPU memory
// Creates a backend sparse matrix descriptor
void upload_gpu_matrix(ParCSRMatrix& host, ParGpuCSRMatrix& device);

// Release both blocks and halo buffers after GPU operations finish
void free_gpu_matrix(ParGpuCSRMatrix& device);

} // namespace raptor

#endif // RAPTOR_CORE_PAR_GPU_MATRIX_HPP
