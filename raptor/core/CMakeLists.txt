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
    set(hip_core_SOURCES core/hip/hip_matrix.cpp)
    set(hip_core_HEADERS
        core/hip/hip_matrix.hpp
        core/hip/hip_error.hpp
        core/hip/hip_memory.hpp
        core/hip/hip_multivector.hpp
        )
    if (WITH_MPI)
        list(APPEND hip_core_SOURCES core/hip/par_hip_matrix.cpp)
        list(APPEND hip_core_HEADERS core/hip/par_hip_matrix.hpp core/hip/par_hip_multivector.hpp)
    endif()
    set(hip_core_HEADERS ${hip_core_HEADERS} PARENT_SCOPE)
endif()

set(core_SOURCES 
    core/vector.cpp
    core/matrix.cpp
    ${hip_core_SOURCES}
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
