// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#include "gpu_matrix.hpp"
#include "gpu_error.hpp"
#include "raptor/core/matrix.hpp"

namespace raptor
{
void upload_gpu_matrix(const CSRMatrix& host, GpuCSRMatrix& device)
{
    device.n_rows = host.n_rows;
    device.n_cols = host.n_cols;
    device.nnz = host.nnz;

    if (host.nnz == 0) return;

    std::size_t row_bytes = (static_cast<std::size_t>(host.n_rows) + 1) * sizeof(int);
    std::size_t index_bytes = static_cast<std::size_t>(host.nnz) * sizeof(int);
    std::size_t value_bytes = static_cast<std::size_t>(host.nnz) * sizeof(double);
    RAPTOR_GPU_CHECK(gpu_malloc(&device.idx1, row_bytes));
    RAPTOR_GPU_CHECK(gpu_malloc(&device.idx2, index_bytes));
    RAPTOR_GPU_CHECK(gpu_malloc(&device.vals, value_bytes));
    RAPTOR_GPU_CHECK(gpu_memcpy(device.idx1, host.idx1.data(), row_bytes, gpu_memcpy_host_to_device));
    RAPTOR_GPU_CHECK(gpu_memcpy(device.idx2, host.idx2.data(), index_bytes, gpu_memcpy_host_to_device));
    RAPTOR_GPU_CHECK(gpu_memcpy(device.vals, host.vals.data(), value_bytes, gpu_memcpy_host_to_device));

    device.descr = gpu_sparse_create_csr(device);
}

void prepare_gpu_spmm(GpuCSRMatrix& device, GpuConstDnMatDescr X,
        GpuDnMatDescr B, int nrhs, GpuSparseHandle handle)
{
    if (device.nnz == 0 || nrhs == 0 || device.spmm_nrhs == nrhs) return;

    std::size_t buffer_size = 0;
    gpu_spmm_backend(handle, 1.0, device.descr, X, 0.0, B,
            GpuSpMMStage::buffer_size, buffer_size, nullptr);

    if (buffer_size > device.spmm_buf_size)
    {
        if (device.d_spmm_buf) RAPTOR_GPU_CHECK(gpu_free(device.d_spmm_buf));
        RAPTOR_GPU_CHECK(gpu_malloc(&device.d_spmm_buf, buffer_size));
        device.spmm_buf_size = buffer_size;
    }

    gpu_spmm_backend(handle, 1.0, device.descr, X, 0.0, B,
            GpuSpMMStage::preprocess, buffer_size, device.d_spmm_buf);
    device.spmm_nrhs = nrhs;
}

void free_gpu_matrix(GpuCSRMatrix& device)
{
    if (device.descr) RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_destroy_matrix(device.descr));
    if (device.idx1) RAPTOR_GPU_CHECK(gpu_free(device.idx1));
    if (device.idx2) RAPTOR_GPU_CHECK(gpu_free(device.idx2));
    if (device.vals) RAPTOR_GPU_CHECK(gpu_free(device.vals));
    if (device.d_spmv_buf) RAPTOR_GPU_CHECK(gpu_free(device.d_spmv_buf));
    if (device.d_spmm_buf) RAPTOR_GPU_CHECK(gpu_free(device.d_spmm_buf));
    device = {};
}
} // namespace raptor
