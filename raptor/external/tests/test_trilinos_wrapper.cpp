// SPDX-FileCopyrightText: RAPtor Core Developers
// SPDX-License-Identifier: BSD-2-Clause
// See LICENSE.txt in the top-level directory for the full license.

#include "gtest/gtest.h"
#include "raptor/raptor.hpp"
#include "external/trilinos_wrapper.hpp"

#include <Tpetra_Core.hpp>

using namespace raptor;

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    Tpetra::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    int temp=RUN_ALL_TESTS();
    Tpetra::finalize();
    MPI_Finalize();
    return temp;
} // end of main() //


TEST(TrilinosWrapperTest, TestsInExternal)
{
    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    // Create RAPtor Matrix to be solved
    int n = 100;
    int dim = 2;
    std::vector<int> grid;
    grid.resize(dim, n);
    double eps = 0.001;
    double theta = M_PI/4.0;
    double* stencil = diffusion_stencil_2d(eps, theta);
    ParCSRMatrix* A = par_stencil_grid(stencil, grid.data(), dim);
    ParVector x(A->global_num_rows, A->local_num_rows);
    delete[] stencil;
    x.set_rand_values();
    ParVector b(A->global_num_rows, A->local_num_rows);
    b.set_const_value(0.0);

    Teuchos::RCP<tpetra_crs_t> A_tpetra = tpetra_convert(A);
    Teuchos::RCP<tpetra_vector_t> x_tpetra = tpetra_convert(x);
    Teuchos::RCP<tpetra_vector_t> b_tpetra = tpetra_convert(b);

    Teuchos::ArrayRCP<const double> x_data = x_tpetra->getData();

    for (int i = 0; i < A->local_num_rows; i++)
    {
        ASSERT_EQ(x[i], x_data[i]);
    }
    x_data = Teuchos::null;

    // check b == A @ x
    A->mult(x, b);
    A_tpetra->apply(*x_tpetra, *b_tpetra);
    Teuchos::ArrayRCP<const double> b_data = b_tpetra->getData();
    for (int i = 0; i < A->local_num_rows; i++)
    {
        ASSERT_NEAR(b[i], b_data[i], 1e-06);
    }
    b_data = Teuchos::null;

    // Check solving A x = b
    // global row i is at coord ((i / n) , (i % n))
    std::vector<double> coords(A->local_num_rows * dim);
    for (int i = 0; i < A->local_num_rows; i++)
    {
        int global_row = A->local_row_map[i];
        coords[dim*i] = global_row / n;
        coords[dim*i+1] = global_row % n;
    }
    double tol = 1e-07;
    Teuchos::RCP<muelu_operator_t> M = create_muelu_hierarchy(A_tpetra,
            *x_tpetra, *b_tpetra, dim, coords.data(), 100, tol);
    ASSERT_FALSE(M.is_null());

    tpetra_vector_t r(A_tpetra->getRowMap());
    A_tpetra->apply(*x_tpetra, r);
    r.update(1.0, *b_tpetra, -1.0);
    double rel_res = r.norm2() / b_tpetra->norm2();
    if (rank == 0) printf("MueLu relative residual: %e\n", rel_res);
    ASSERT_LT(rel_res, 1e-6);

    delete A;
}
