// SPDX-FileCopyrightText: RAPtor Core Developers
// SPDX-License-Identifier: BSD-2-Clause
// See LICENSE.txt in the top-level directory for the full license.

#include "gtest/gtest.h"
#include "raptor/raptor.hpp"

using namespace raptor;

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    int temp=RUN_ALL_TESTS();
    MPI_Finalize();
    return temp;
} // end of main() //

TEST(ParPreBiCGStabTest, TestsInKrylov)
{
    int grid[2] = {50, 50};
    double* stencil = diffusion_stencil_2d(0.001, M_PI/8.0);
    ParCSRMatrix* A = par_stencil_grid(stencil, grid, 2);

    ParVector x(A->global_num_rows, A->local_num_rows);
    ParVector b(A->global_num_rows, A->local_num_rows);
    std::vector<double> residuals;
    std::vector<double> pre_residuals;
    double tol = 1e-05;

    x.set_const_value(1.0);
    A->mult(x, b);

    // BiCGStab
    x.set_const_value(0.0);
    BiCGStab(A, x, b, residuals, tol);

    // AMG Preconditioned BiCGStab
    ParMultilevel* ml = new ParSmoothedAggregationSolver(0.0);
    ml->max_levels = 3;
    ml->setup(A);

    x.set_const_value(0.0);
    Pre_BiCGStab(A, x, b, ml, pre_residuals, tol);

    // residuals are absolute: check the relative reduction
    ASSERT_LE(pre_residuals.back(), tol * pre_residuals.front());

    // preconditioning should need fewer iterations
    ASSERT_LT(pre_residuals.size(), residuals.size());

    delete ml;
    delete[] stencil;
    delete A;

} // end of TEST(ParPreBiCGStabTest, TestsInKrylov) //
