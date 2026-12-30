set(RAPTOR_HIP_BACKEND "ROCM" CACHE STRING "GPU backend for RAPtor (ROCM or CUDA)")
set_property(CACHE RAPTOR_HIP_BACKEND PROPERTY STRINGS ROCM CUDA)

if (RAPTOR_HIP_BACKEND STREQUAL "CUDA")
    if (CMAKE_VERSION VERSION_LESS 3.17)
        message(FATAL_ERROR "RAPtor's CUDA backend requires CMake 3.17 or newer")
    endif()
    find_package(CUDAToolkit 12.4 REQUIRED)
elseif (RAPTOR_HIP_BACKEND STREQUAL "ROCM")
    # Cray wrappers can report the underlying compiler as GNU or Clang.
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" --cray-print-opts=libs
        RESULT_VARIABLE raptor_cray_link_result
        OUTPUT_VARIABLE raptor_cray_link_options
        ERROR_QUIET
    )
    if (raptor_cray_link_result STREQUAL "0" AND raptor_cray_link_options MATCHES
            "(^|[ \t\r\n,])-l(cuda|cudart(_static)?|cupti(_static)?|mpi_gtl_cuda)([ \t\r\n,]|$)")
        message(WARNING
            "WITH_HIP is enabled and the Cray C++ compiler wrapper reports NVIDIA link "
            "option -l${CMAKE_MATCH_2}. This can prevent RAPtor from loading on AMD-only "
            "compute nodes. For an AMD-only build, select the Cray AMD accelerator module "
            "and unload the CUDA toolkit module before reconfiguring.")
    endif()

    set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation prefix")
    find_package(hip CONFIG REQUIRED HINTS "${ROCM_PATH}")
    find_package(rocsparse CONFIG REQUIRED HINTS "${ROCM_PATH}")
    find_package(rocblas CONFIG REQUIRED HINTS "${ROCM_PATH}")
    if (WITH_MPI)
        find_package(rocsolver CONFIG REQUIRED HINTS "${ROCM_PATH}")
    endif()
else()
    message(FATAL_ERROR "RAPTOR_HIP_BACKEND must be ROCM or CUDA")
endif()
