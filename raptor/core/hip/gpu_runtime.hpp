// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_CORE_GPU_RUNTIME_HPP
#define RAPTOR_CORE_GPU_RUNTIME_HPP

#include <cstddef>
#ifdef RAPTOR_GPU_BACKEND_CUDA
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime_api.h>
#endif

namespace raptor
{
#ifdef RAPTOR_GPU_BACKEND_CUDA
using GpuError = cudaError_t;
using GpuStream = cudaStream_t;
using GpuMemcpyKind = cudaMemcpyKind;
inline constexpr auto gpu_success = cudaSuccess;
inline constexpr auto gpu_memcpy_host_to_device = cudaMemcpyHostToDevice;
inline constexpr auto gpu_memcpy_device_to_host = cudaMemcpyDeviceToHost;
inline constexpr auto gpu_memcpy_device_to_device = cudaMemcpyDeviceToDevice;
inline constexpr auto gpu_host_malloc_default = cudaHostAllocDefault;
inline constexpr auto gpu_stream_non_blocking = cudaStreamNonBlocking;
inline constexpr auto gpu_get_error_string = cudaGetErrorString;
inline constexpr auto gpu_get_device_count = cudaGetDeviceCount;
inline constexpr auto gpu_set_device = cudaSetDevice;
inline constexpr auto gpu_free = cudaFree;
inline constexpr auto gpu_host_free = cudaFreeHost;
inline constexpr auto gpu_memcpy = cudaMemcpy;
using GpuMemcpyAsyncFn = GpuError (*)(void*, const void*, std::size_t, GpuMemcpyKind, GpuStream);
inline constexpr GpuMemcpyAsyncFn gpu_memcpy_async = cudaMemcpyAsync;
inline constexpr auto gpu_memset_async = cudaMemsetAsync;
inline constexpr auto gpu_device_synchronize = cudaDeviceSynchronize;
inline constexpr auto gpu_stream_synchronize = cudaStreamSynchronize;
inline constexpr auto gpu_stream_create_with_flags = cudaStreamCreateWithFlags;
inline constexpr auto gpu_stream_destroy = cudaStreamDestroy;

template <typename T>
GpuError gpu_malloc(T** ptr, std::size_t bytes)
{
    return cudaMalloc(ptr, bytes);
}

template <typename T>
GpuError gpu_host_malloc(T** ptr, std::size_t bytes, unsigned int flags = gpu_host_malloc_default)
{
    return cudaHostAlloc(ptr, bytes, flags);
}

inline GpuError gpu_memcpy_with_stream(void* dst, const void* src, std::size_t bytes,
        GpuMemcpyKind kind, GpuStream stream)
{
    const auto status = cudaMemcpyAsync(dst, src, bytes, kind, stream);
    if (status != cudaSuccess) return status;
    return cudaStreamSynchronize(stream);
}
#else
using GpuError = hipError_t;
using GpuStream = hipStream_t;
using GpuMemcpyKind = hipMemcpyKind;
inline constexpr auto gpu_success = hipSuccess;
inline constexpr auto gpu_memcpy_host_to_device = hipMemcpyHostToDevice;
inline constexpr auto gpu_memcpy_device_to_host = hipMemcpyDeviceToHost;
inline constexpr auto gpu_memcpy_device_to_device = hipMemcpyDeviceToDevice;
inline constexpr auto gpu_host_malloc_default = hipHostMallocDefault;
inline constexpr auto gpu_stream_non_blocking = hipStreamNonBlocking;

inline constexpr auto gpu_get_error_string = hipGetErrorString;
inline constexpr auto gpu_get_device_count = hipGetDeviceCount;
inline constexpr auto gpu_set_device = hipSetDevice;
inline constexpr auto gpu_free = hipFree;
inline constexpr auto gpu_host_free = hipHostFree;
inline constexpr auto gpu_memcpy = hipMemcpy;
inline constexpr auto gpu_memcpy_async = hipMemcpyAsync;
inline constexpr auto gpu_memcpy_with_stream = hipMemcpyWithStream;
inline constexpr auto gpu_memset_async = hipMemsetAsync;
inline constexpr auto gpu_device_synchronize = hipDeviceSynchronize;
inline constexpr auto gpu_stream_synchronize = hipStreamSynchronize;
inline constexpr auto gpu_stream_create_with_flags = hipStreamCreateWithFlags;
inline constexpr auto gpu_stream_destroy = hipStreamDestroy;

template <typename T>
GpuError gpu_malloc(T** ptr, std::size_t bytes)
{
    return hipMalloc(ptr, bytes);
}

template <typename T>
GpuError gpu_host_malloc(T** ptr, std::size_t bytes, unsigned int flags = gpu_host_malloc_default)
{
    return hipHostMalloc(ptr, bytes, flags);
}
#endif
} // namespace raptor

#endif
