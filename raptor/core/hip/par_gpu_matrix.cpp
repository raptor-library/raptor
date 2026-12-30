// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause
// Reference: Communication-Performance-Tutorial/cg-solver-example

#include "par_gpu_matrix.hpp"
#include "gpu_error.hpp"
#include "raptor/core/par_matrix.hpp"
#include "raptor/core/comm_pkg.hpp"

namespace raptor
{
void upload_gpu_matrix(ParCSRMatrix& host, ParGpuCSRMatrix& device)
{
    device.global_num_rows = host.global_num_rows;
    device.global_num_cols = host.global_num_cols;
    device.first_global_row = host.partition->first_local_row;
    upload_gpu_matrix(static_cast<CSRMatrix&>(*host.on_proc), device.on_proc);
    upload_gpu_matrix(static_cast<CSRMatrix&>(*host.off_proc), device.off_proc);

    auto& send = *host.comm->send_data;
    auto& recv = *host.comm->recv_data;
    if (send.size_msgs > 0)
    {
        RAPTOR_GPU_CHECK(gpu_malloc(&device.d_sendbuf,
                static_cast<std::size_t>(send.size_msgs) * sizeof(double)));
        RAPTOR_GPU_CHECK(gpu_malloc(&device.d_send_idx,
                static_cast<std::size_t>(send.size_msgs) * sizeof(int)));
        RAPTOR_GPU_CHECK(gpu_memcpy(device.d_send_idx, send.indices.data(),
                static_cast<std::size_t>(send.size_msgs) * sizeof(int), gpu_memcpy_host_to_device));
    }
    else
    {
        device.d_sendbuf = nullptr;
        device.d_send_idx = nullptr;
    }
    device.d_recvbuf_size = recv.size_msgs;
    if (device.d_recvbuf_size > 0)
    {
        const std::size_t recv_bytes = device.d_recvbuf_size * sizeof(double);
        RAPTOR_GPU_CHECK(gpu_malloc(&device.d_recvbuf, recv_bytes));
        RAPTOR_GPU_CHECK(gpu_host_malloc(&device.h_recvbuf, recv_bytes, gpu_host_malloc_default));
    }
    else
    {
        device.d_recvbuf = nullptr;
        device.h_recvbuf = nullptr;
    }

    if (send.size_msgs > 0)
        RAPTOR_GPU_CHECK(gpu_host_malloc(&device.h_sendbuf,
                static_cast<std::size_t>(send.size_msgs) * sizeof(double), gpu_host_malloc_default));
    else
        device.h_sendbuf = nullptr;
    device.comm = host.comm;
}

void free_gpu_matrix(ParGpuCSRMatrix& device)
{
    free_gpu_matrix(device.on_proc);
    free_gpu_matrix(device.off_proc);
    if (device.d_sendbuf) RAPTOR_GPU_CHECK(gpu_free(device.d_sendbuf));
    if (device.d_recvbuf) RAPTOR_GPU_CHECK(gpu_free(device.d_recvbuf));
    if (device.d_send_idx) RAPTOR_GPU_CHECK(gpu_free(device.d_send_idx));
    if (device.h_sendbuf) RAPTOR_GPU_CHECK(gpu_host_free(device.h_sendbuf));
    if (device.h_recvbuf) RAPTOR_GPU_CHECK(gpu_host_free(device.h_recvbuf));
    device = {};
}
} // namespace raptor
