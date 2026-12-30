// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_CORE_GPU_MEMORY_HPP_
#define RAPTOR_CORE_GPU_MEMORY_HPP_

#include "gpu_error.hpp"
#include <cstddef>
#include <memory>

namespace raptor
{

struct GpuDeviceDeleter
{
    void operator()(void* ptr) const noexcept
    {
        RAPTOR_GPU_CHECK(gpu_free(ptr));
    }
};

template <typename T>
using GpuDevicePtr = std::unique_ptr<T, GpuDeviceDeleter>;

template <typename T>
GpuDevicePtr<T> allocate_device(std::size_t count)
{
    T* data = nullptr;
    if (count != 0) RAPTOR_GPU_CHECK(gpu_malloc(&data, count * sizeof(T)));
    return GpuDevicePtr<T>(data);
}

} // namespace raptor

#endif // RAPTOR_CORE_GPU_MEMORY_HPP_
