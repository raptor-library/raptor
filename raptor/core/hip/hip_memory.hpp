// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_CORE_HIP_MEMORY_HPP_
#define RAPTOR_CORE_HIP_MEMORY_HPP_

#include "hip_error.hpp"
#include <hip/hip_runtime_api.h>
#include <memory>

namespace raptor
{

struct HipDeviceDeleter
{
    void operator()(void* ptr) const noexcept
    {
        HIP_CHECK(hipFree(ptr));
    }
};

template <typename T>
using HipDevicePtr = std::unique_ptr<T, HipDeviceDeleter>;

} // namespace raptor

#endif // RAPTOR_CORE_HIP_MEMORY_HPP_
