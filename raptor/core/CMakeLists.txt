# Include the directory itself as a path to include directories
set(CMAKE_INCLUDE_CURRENT_DIR ON)
 
# Create a variable called core_SOURCES containing all .cpp files:
if (WITH_MPI)
    set(par_core_HEADERS
        core/mpi_types.hpp
        core/topology.hpp
        core/partition.hpp
        core/comm_data.hpp
        core/comm_pkg.hpp
        core/par_vector.hpp
        core/par_matrix.hpp
		core/matrix_traits.hpp
        )
    set(par_core_SOURCES
        core/mpi_types.cpp
        core/comm_data.cpp
        core/tap_comm.cpp
        core/comm_pkg.cpp
        core/comm_mat.cpp
        core/par_vector.cpp
        core/par_matrix.cpp
        )
else ()
    set(par_core_HEADERS
        ""
        )

    set (par_core_SOURCES
        ""
        )
endif()

if (WITH_HIP)
    set(gpu_core_SOURCES core/hip/gpu_matrix.cpp core/hip/gpu_backend.cpp)
    set(gpu_core_HEADERS
        core/hip/gpu_backend.hpp
        core/hip/gpu_matrix.hpp
        core/hip/gpu_error.hpp
        core/hip/gpu_memory.hpp
        core/hip/gpu_multivector.hpp
        core/hip/gpu_runtime.hpp
        )
    if (WITH_MPI)
        list(APPEND gpu_core_SOURCES core/hip/par_gpu_matrix.cpp)
        list(APPEND gpu_core_HEADERS core/hip/gpu_solver.hpp
                core/hip/par_gpu_matrix.hpp core/hip/par_gpu_multivector.hpp)
    endif()
    set(gpu_core_HEADERS ${gpu_core_HEADERS} PARENT_SCOPE)
endif()

set(core_SOURCES 
    core/vector.cpp
    core/matrix.cpp
    ${gpu_core_SOURCES}
    ${par_core_SOURCES}
    PARENT_SCOPE
    )
set(core_HEADERS
    core/types.hpp
    core/vector.hpp
    core/matrix.hpp
    core/utilities.hpp
    ${par_core_HEADERS}
    PARENT_SCOPE
    )
