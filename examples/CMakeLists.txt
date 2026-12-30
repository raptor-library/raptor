include_directories(${raptor_INCDIR})


# Core examples
set(examples benchmark_spmv)

# Examples with optional MFEM test problems (#ifdef USING_MFEM)
set(mfem_examples)

if (WITH_MPI)
    if (WITH_HIP)
        list(APPEND examples benchmark_par_gpu_ecg)
    endif()
    list(APPEND examples
        benchmark_setup benchmark_solve coo_example csr_example example
        matop_example)
    list(APPEND mfem_examples
        benchmark_amg benchmark_amg_spgemm benchmark_matmult benchmark_matops benchmark_pcg
        benchmark_reader benchmark_setup_sweeps benchmark_spgemm_overlap
        benchmark_spmv_overlap benchmark_tap_spgemm benchmark_tap_spmv
        model_tap_steps profile_tap_amg profile_tap_rss profile_tap_sas
        profile_tap_spgemm profile_tap_steps test_tap)
endif()

foreach(ex ${examples} ${mfem_examples})
    add_executable(${ex} ${ex}.cpp)
    target_link_libraries(${ex} raptor)
endforeach()

# Examples that call hypre
if (WITH_HYPRE)
    set(hypre_examples benchmark_par_spmv benchmark_rss benchmark_tap_amg)
    foreach(ex ${hypre_examples})
        add_executable(${ex} ${ex}.cpp)
        target_link_libraries(${ex} raptor::hypre_wrapper)
    endforeach()
    list(APPEND mfem_examples ${hypre_examples})
endif()

if (WITH_MFEM)
    add_executable(benchmark_par_bsr_amg_linear_elasticity
        benchmark_par_bsr_amg_linear_elasticity.cpp)
    target_link_libraries(benchmark_par_bsr_amg_linear_elasticity
        raptor::mfem_wrapper)
    foreach(ex ${mfem_examples})
        target_link_libraries(${ex} raptor::mfem_wrapper)
    endforeach()
endif()
