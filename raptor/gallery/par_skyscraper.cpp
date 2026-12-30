// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#include "par_skyscraper.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>

namespace raptor
{

ParCSRMatrix* par_skyscraper(int n, int p)
{
    const int max_count = std::numeric_limits<int>::max();
    if (n < 1 || n > max_count / n)
        throw std::invalid_argument("Invalid skyscraper grid size");
    if (p < 0 || std::pow(10.0, -p) <= zero_tol)
        throw std::invalid_argument("Invalid skyscraper jump size");

    const int global_rows = n * n;
    int ranks;
    RAPtor_MPI_Comm_size(RAPtor_MPI_COMM_WORLD, &ranks);
    const int largest_local_rows = global_rows / ranks + (global_rows % ranks != 0);
    if (global_rows < ranks || largest_local_rows > max_count / 5)
        throw std::invalid_argument("Skyscraper grid exceeds the MPI or CSR index limits");

    auto A = std::make_unique<ParCSRMatrix>(global_rows, global_rows);
    constexpr int coefficient_blocks = 20;
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> exponent(-p, p);
    std::array<double, coefficient_blocks * coefficient_blocks> coefficients;
    for (double& k : coefficients) k = std::pow(10.0, exponent(rng));

    const int cells_per_block = (n + coefficient_blocks - 1) / coefficient_blocks;
    const auto coefficient = [&](int row, int col)
    {
        return coefficients[(row / cells_per_block) * coefficient_blocks + col / cells_per_block];
    };

    constexpr int directions[][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    for (int i = 0; i < A->local_num_rows; ++i)
    {
        const int global_row = A->partition->first_local_row + i;
        const int row = global_row / n;
        const int col = global_row % n;
        const double center = coefficient(row, col);
        double diagonal = 0.0;
        for (const auto& direction : directions)
        {
            const int neighbor_row = row + direction[0];
            const int neighbor_col = col + direction[1];
            if (neighbor_row < 0 || neighbor_row >= n || neighbor_col < 0 || neighbor_col >= n)
            {
                diagonal += 2.0 * center;
                continue;
            }
            const double neighbor = coefficient(neighbor_row, neighbor_col);
            const double weight = 2.0 * center * neighbor / (center + neighbor);
            A->add_value(i, neighbor_row * n + neighbor_col, -weight);
            diagonal += weight;
        }
        A->add_value(i, global_row, diagonal);
        A->on_proc->idx1[i + 1] = A->on_proc->nnz;
        A->off_proc->idx1[i + 1] = A->off_proc->nnz;
    }
    A->finalize();
    return A.release();
}

} // namespace raptor
