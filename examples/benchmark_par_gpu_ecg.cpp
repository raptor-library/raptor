// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "raptor/core/hip/gpu_memory.hpp"
#include "raptor/core/par_matrix.hpp"
#include "raptor/core/par_vector.hpp"
#include "raptor/gallery/par_stencil.hpp"
#include "raptor/krylov/par_gpu_ecg.hpp"
#include <mpi.h>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
raptor::ParCSRMatrix* poisson_2d(int n, int ranks)
{
    // nine entries per local row
    const int rows = n * n;
    const int max_local_rows = rows / ranks + (rows % ranks != 0);
    if (max_local_rows > std::numeric_limits<int>::max() / 9)
        throw std::invalid_argument("Poisson grid exceeds the local stencil index range");

    // Five-point negative Laplacian with homogeneous Dirichlet boundaries.
    int grid[] = {n, n};
    double stencil[] = { 0, -1,  0,
                        -1,  4, -1,
                         0, -1,  0};
    return raptor::par_stencil_grid(stencil, grid, 2);
}

int parse_int(const std::string& value)
{
    int result;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("invalid integer: " + value);
    return result;
}

void print_usage(const char* program)
{
    std::printf("Usage: %s [--N grid_size] [--t block_size ...] [--tol tolerance] "
                "[--maxiter iterations]\n", program);
    std::printf("Defaults: --N 500 --t 1 2 4 8 16 --tol 1e-8 --maxiter 5000\n");
}

int setup(int argc, char** argv, int rank, int ranks)
{
    using namespace raptor;
    int n = 500;
    int max_iter = 5000;
    double tol = 1e-8;
    std::vector<int> block_sizes{1, 2, 4, 8, 16};
    bool help = false;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const auto next_value = [&]() -> std::string
        {
            if (++i == argc) throw std::invalid_argument("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--help" || arg == "-h")
            help = true;
        else if (arg == "--N")
            n = parse_int(next_value());
        else if (arg == "--maxiter")
            max_iter = parse_int(next_value());
        else if (arg == "--tol")
        {
            const std::string value = next_value();
            std::size_t end;
            tol = std::stod(value, &end);
            if (end != value.size()) throw std::invalid_argument("invalid tolerance: " + value);
        }
        else if (arg == "--t")
        {
            block_sizes = {parse_int(next_value())};
            while (i + 1 < argc && argv[i + 1][0] != '-')
                block_sizes.push_back(parse_int(next_value()));
        }
        else
            throw std::invalid_argument("unknown option: " + arg);
    }
    if (help)
    {
        if (rank == 0) print_usage(argv[0]);
        return 0;
    }

    const int max_count = std::numeric_limits<int>::max();
    if (n < 1 || n > max_count / n || max_iter < 1 || !std::isfinite(tol) || tol <= 0.0)
        throw std::invalid_argument("invalid grid size, iteration limit, or tolerance");

    const int global_rows = n * n;
    if (global_rows < ranks)
        throw std::invalid_argument("grid size is smaller than the MPI size");
    for (const int width : block_sizes)
        if (width < 1 || width > global_rows || width > max_count / width)
            throw std::invalid_argument("block size exceeds the grid or Gram matrix index range");

    int devices = 0;
    const int available = gpu_get_device_count(&devices) == gpu_success && devices > 0;
    int all_available;
    MPI_Allreduce(&available, &all_available, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all_available)
    {
        if (rank == 0) std::fprintf(stderr, "Every MPI rank needs access to a GPU.\n");
        return 1;
    }

    MPI_Comm comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &comm);
    int local_rank;
    MPI_Comm_rank(comm, &local_rank);
    MPI_Comm_free(&comm);
    RAPTOR_GPU_CHECK(gpu_set_device(local_rank % devices));

    const std::unique_ptr<ParCSRMatrix> A(poisson_2d(n, ranks));
    const int local_rows = A->local_num_rows;
    ParVector b(global_rows, local_rows), x(global_rows, local_rows), residual(global_rows, local_rows);
    std::mt19937 rhs_rng(1);
    rhs_rng.discard(A->partition->first_local_row);

    // random b
    for (int i = 0; i < local_rows; ++i)
        b[i] = (rhs_rng() + 0.5) / (rhs_rng.max() + 1.0);
    const double b_norm = b.norm(2);

    const auto bytes = static_cast<std::size_t>(local_rows) * sizeof(double);
    const auto device_b = allocate_device<double>(local_rows);
    const auto device_x = allocate_device<double>(local_rows);
    RAPTOR_GPU_CHECK(gpu_memcpy(device_b.get(), b.local.data(), bytes, gpu_memcpy_host_to_device));

    GpuSparseHandle sparse_handle;
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_create(&sparse_handle));
    GpuBlasHandle blas_handle;
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_create(&blas_handle));

    if (rank == 0)
    {
        std::printf("2D five-point Poisson, %d x %d grid, %d unknowns, %d MPI ranks\n",
                n, n, global_rows, ranks);
        std::printf("Unpreconditioned GPU ECG, tolerance %.2e, iteration cap %d\n",
                tol, max_iter);
        std::printf("%6s %11s %15s %18s %10s\n", "block", "iterations", "max rank (s)",
                "relative residual", "converged");
    }

    ParGpuCSRMatrix device_A;
    upload_gpu_matrix(*A, device_A);
    for (const int width : block_sizes)
    {
        RAPTOR_GPU_CHECK(gpu_memset_async(device_x.get(), 0, bytes, nullptr));
        RAPTOR_GPU_CHECK(gpu_device_synchronize());

        std::vector<double> residuals;
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        const bool converged = par_ECG(&device_A, device_x.get(), device_b.get(), residuals,
                sparse_handle, blas_handle, width, max_iter, tol);
        RAPTOR_GPU_CHECK(gpu_device_synchronize());
        const double elapsed = MPI_Wtime() - start;
        double max_elapsed;
        MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        RAPTOR_GPU_CHECK(gpu_memcpy(x.local.data(), device_x.get(), bytes, gpu_memcpy_device_to_host));
        A->residual(x, b, residual);
        const double relative_residual = residual.norm(2) / b_norm;
        if (rank == 0)
        {
            const std::size_t iterations = residuals.empty() ? 0 : residuals.size() - 1;
            std::printf("%6d %11zu %15.6f %18.8e %10s\n", width, iterations, max_elapsed,
                    relative_residual, converged && relative_residual <= tol ? "yes" : "no");
            std::fflush(stdout);
        }
    }

    free_gpu_matrix(device_A);
    RAPTOR_GPU_BLAS_CHECK(gpu_blas_destroy(blas_handle));
    RAPTOR_GPU_SPARSE_CHECK(gpu_sparse_destroy(sparse_handle));
    return 0;
}
} // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int status = 0;
    try
    {
        status = setup(argc, argv, rank, ranks);
    }
    catch (const std::invalid_argument& error)
    {
        if (rank == 0)
        {
            std::fprintf(stderr, "%s\n", error.what());
            print_usage(argv[0]);
        }
        status = 2;
    }
    catch (const std::out_of_range& error)
    {
        if (rank == 0) std::fprintf(stderr, "Numeric argument out of range (%s)\n", error.what());
        status = 2;
    }
    MPI_Finalize();
    return status;
}
