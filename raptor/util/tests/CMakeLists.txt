add_executable(test_spmv_laplacian test_spmv_laplacian.cpp)
target_link_libraries(test_spmv_laplacian raptor ${MPI_LIBRARIES} googletest )
add_test(LaplacianSpMVTest ./test_spmv_laplacian)

add_executable(test_spmv_aniso test_spmv_aniso.cpp)
target_link_libraries(test_spmv_aniso raptor ${MPI_LIBRARIES} googletest )
add_test(AnisoSpMVTest ./test_spmv_aniso)

add_executable(test_spmv_random test_spmv_random.cpp)
target_link_libraries(test_spmv_random raptor ${MPI_LIBRARIES} googletest )
add_test(RandomSpMVTest ./test_spmv_random)

if (WITH_MPI)
    if (WITH_HIP)
        add_executable(test_gpu_spmm test_gpu_spmm.cpp)
        target_link_libraries(test_gpu_spmm raptor googletest)
        add_test(NAME TestGpuSpMM
            COMMAND ${MPIRUN} -n 1 ${HOST} $<TARGET_FILE:test_gpu_spmm>)

        add_executable(test_par_gpu_split test_par_gpu_split.cpp)
        target_link_libraries(test_par_gpu_split raptor googletest)
        add_test(NAME TestParGpuSplit
            COMMAND ${MPIRUN} -n 1 ${HOST} $<TARGET_FILE:test_par_gpu_split>)
        add_test(NAME TestParGpuSplitMPI
            COMMAND ${MPIRUN} -n ${TEST_COMM_SIZE} ${HOST} $<TARGET_FILE:test_par_gpu_split>)

        add_executable(test_par_gpu_a_orthonormalize test_par_gpu_a_orthonormalize.cpp)
        target_link_libraries(test_par_gpu_a_orthonormalize raptor googletest)
        add_test(NAME TestParGpuAOrthonormalize
            COMMAND ${MPIRUN} -n 1 ${HOST} $<TARGET_FILE:test_par_gpu_a_orthonormalize>)
        add_test(NAME TestParGpuAOrthonormalizeMPI
            COMMAND ${MPIRUN} -n ${TEST_COMM_SIZE} ${HOST} $<TARGET_FILE:test_par_gpu_a_orthonormalize>)

        set_tests_properties(TestGpuSpMM TestParGpuSplit TestParGpuSplitMPI
            TestParGpuAOrthonormalize TestParGpuAOrthonormalizeMPI
            PROPERTIES SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")
    endif()

    add_executable(test_par_add test_par_add.cpp)
    target_link_libraries(test_par_add raptor ${MPI_LIBRARIES} googletest )
    add_test(ParAddTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_par_add)
    add_test(ParAddTest_n16 ${MPIRUN} -n 16 ${HOST} ./test_par_add)

    add_executable(test_par_spmv_laplacian test_par_spmv_laplacian.cpp)
    target_link_libraries(test_par_spmv_laplacian raptor ${MPI_LIBRARIES} googletest )
    add_test(ParLaplacianSpMVTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_par_spmv_laplacian)
    add_test(ParLaplacianSpMVTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_par_spmv_laplacian)
    add_test(ParLaplacianSpMVTest_n4 ${MPIRUN} -n 4 ${HOST} ./test_par_spmv_laplacian)
    add_test(ParLaplacianSpMVTest_n8 ${MPIRUN} -n 8 ${HOST} ./test_par_spmv_laplacian)
    add_test(ParLaplacianSpMVTest_n16 ${MPIRUN} -n 16 ${HOST} ./test_par_spmv_laplacian)

    add_executable(test_par_spmv_aniso test_par_spmv_aniso.cpp)
    target_link_libraries(test_par_spmv_aniso raptor ${MPI_LIBRARIES} googletest )
    add_test(ParAnisoSpMVTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_par_spmv_aniso)
    add_test(ParAnisoSpMVTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_par_spmv_aniso)
    add_test(ParAnisoSpMVTest_n4 ${MPIRUN} -n 4 ${HOST} ./test_par_spmv_aniso)
    add_test(ParAnisoSpMVTest_n8 ${MPIRUN} -n 8 ${HOST} ./test_par_spmv_aniso)
    add_test(ParAnisoSpMVTest_n16 ${MPIRUN} -n 16 ${HOST} ./test_par_spmv_aniso)

    add_executable(test_par_spmv_random test_par_spmv_random.cpp)
    target_link_libraries(test_par_spmv_random ${MPI_LIBRARIES} raptor googletest )
    add_test(ParRandomSpMVTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_par_spmv_random)
    add_test(ParRandomSpMVTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_par_spmv_random)
    add_test(ParRandomSpMVTest_n4 ${MPIRUN} -n 4 ${HOST} ./test_par_spmv_random)
    add_test(ParRandomSpMVTest_n8 ${MPIRUN} -n 8 ${HOST} ./test_par_spmv_random)
    add_test(ParRandomSpMVTest_n16 ${MPIRUN} -n 16 ${HOST} ./test_par_spmv_random)

    add_executable(test_par_matmult test_par_matmult.cpp)
	target_link_libraries(test_par_matmult ${MPI_LIBRARIES} raptor googletest)
	add_test(ParMatMultTest ${MPIRUN} -n 4 ${HOST} ./test_par_matmult)

    add_executable(test_tap_spmv_laplacian test_tap_spmv_laplacian.cpp)
    target_link_libraries(test_tap_spmv_laplacian raptor ${MPI_LIBRARIES} googletest )
    add_test(TAPLaplacianSpMVTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_tap_spmv_laplacian)
    add_test(TAPLaplacianSpMVTest_n4 ${MPIRUN} -n 4 ${HOST} ./test_tap_spmv_laplacian)
    add_test(TAPLaplacianSpMVTest_n8 ${MPIRUN} -n 8 ${HOST} ./test_tap_spmv_laplacian)
    add_test(TAPLaplacianSpMVTest_n16 ${MPIRUN} -n 16 ${HOST} ./test_tap_spmv_laplacian)

    add_executable(test_tap_spmv_aniso test_tap_spmv_aniso.cpp)
    target_link_libraries(test_tap_spmv_aniso raptor ${MPI_LIBRARIES} googletest )
    add_test(TAPAnisoSpMVTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_tap_spmv_aniso)
    add_test(TAPAnisoSpMVTest_n4 ${MPIRUN} -n 4 ${HOST} ./test_tap_spmv_aniso)
    add_test(TAPAnisoSpMVTest_n8 ${MPIRUN} -n 8 ${HOST} ./test_tap_spmv_aniso)
    add_test(TAPAnisoSpMVTest_n16 ${MPIRUN} -n 16 ${HOST} ./test_tap_spmv_aniso)

    add_executable(test_tap_spmv_random test_tap_spmv_random.cpp)
    target_link_libraries(test_tap_spmv_random ${MPI_LIBRARIES} raptor googletest )
    add_test(TAPRandomSpMVTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_tap_spmv_random)
    add_test(TAPRandomSpMVTest_n4 ${MPIRUN} -n 4 ${HOST} ./test_tap_spmv_random)
    add_test(TAPRandomSpMVTest_n8 ${MPIRUN} -n 8 ${HOST} ./test_tap_spmv_random)

    add_executable(test_par_scale_aniso test_par_scale_aniso.cpp)
    target_link_libraries(test_par_scale_aniso raptor ${MPI_LIBRARIES} googletest )
    add_test(ParScaleAnisoTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_par_scale_aniso)
    add_test(ParScaleAnisoTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_par_scale_aniso)
    add_test(ParScaleAnisoTest_n3 ${MPIRUN} -n 3 ${HOST} ./test_par_scale_aniso)
    add_test(ParScaleAnisoTest_n6 ${MPIRUN} -n 6 ${HOST} ./test_par_scale_aniso)

    add_executable(test_repartition test_repartition.cpp)
    target_link_libraries(test_repartition raptor ${MPI_LIBRARIES} googletest )
    add_test(RepartitionTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_repartition)
    add_test(RepartitionTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_repartition)
    add_test(RepartitionTest_n3 ${MPIRUN} -n 3 ${HOST} ./test_repartition)
    add_test(RepartitionTest_n6 ${MPIRUN} -n 6 ${HOST} ./test_repartition)
    add_test(RepartitionTest_n16 ${MPIRUN} -n 16 ${HOST} ./test_repartition)

    if (WITH_PTSCOTCH)
        add_executable(test_ptscotch test_ptscotch.cpp)
        target_link_libraries(test_ptscotch raptor::ptscotch_wrapper ${MPI_LIBRARIES} googletest )
        add_test(PTScotchTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_ptscotch)
        add_test(PTScotchTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_ptscotch)
        add_test(PTScotchTest_n3 ${MPIRUN} -n 3 ${HOST} ./test_ptscotch)
        add_test(PTScotchTest_n6 ${MPIRUN} -n 6 ${HOST} ./test_ptscotch)
    endif()

    if (WITH_PARMETIS)
        add_executable(test_parmetis test_parmetis.cpp)
        target_link_libraries(test_parmetis raptor::parmetis_wrapper ${MPI_LIBRARIES} googletest )
        add_test(ParMetisTest_n1 ${MPIRUN} -n 1 ${HOST} ./test_parmetis)
        add_test(ParMetisTest_n2 ${MPIRUN} -n 2 ${HOST} ./test_parmetis)
        add_test(ParMetisTest_n3 ${MPIRUN} -n 3 ${HOST} ./test_parmetis)
        add_test(ParMetisTest_n6 ${MPIRUN} -n 6 ${HOST} ./test_parmetis)
    endif()
endif()
