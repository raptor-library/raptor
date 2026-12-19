// SPDX-FileCopyrightText: RAPtor Core Developers
// SPDX-License-Identifier: BSD-2-Clause
// See LICENSE.txt in the top-level directory for the full license.

#include "trilinos_wrapper.hpp"

#include <Teuchos_DefaultMpiComm.hpp>
#include <Teuchos_ParameterList.hpp>
#include <MueLu_CreateTpetraPreconditioner.hpp>

using Teuchos::RCP;
using Teuchos::rcp;
using raptor::tpetra_map_t;

using GO = tpetra_map_t::global_ordinal_type;

static RCP<const tpetra_map_t> row_map(raptor::index_t global_n, int local_n,
        RAPtor_MPI_Comm comm_mat)
{
    RCP<const Teuchos::Comm<int>> comm = rcp(new Teuchos::MpiComm<int>(comm_mat));
    return rcp(new tpetra_map_t(global_n, local_n, 0, comm));
}

RCP<raptor::tpetra_vector_t> raptor::tpetra_convert(raptor::ParVector& x_rap,
        RAPtor_MPI_Comm comm_mat)
{
    RCP<tpetra_vector_t> x = rcp(new tpetra_vector_t(
                row_map(x_rap.global_n, x_rap.local_n, comm_mat)));
    Teuchos::ArrayRCP<double> x_data = x->getDataNonConst();
    for (int i = 0; i < x_rap.local_n; i++)
    {
        x_data[i] = x_rap.local.values[i];
    }
    return x;
}

RCP<raptor::tpetra_crs_t> raptor::tpetra_convert(raptor::ParCSRMatrix* A_rap,
        RAPtor_MPI_Comm comm_mat)
{
    RCP<const tpetra_map_t> map = row_map(A_rap->global_num_rows,
            A_rap->local_num_rows, comm_mat);

    // Number of entries in each local row
    std::vector<size_t> row_sizes(A_rap->local_num_rows);
    for (int i = 0; i < A_rap->local_num_rows; i++)
    {
        row_sizes[i] = (A_rap->on_proc->idx1[i+1] - A_rap->on_proc->idx1[i])
            + (A_rap->off_proc->idx1[i+1] - A_rap->off_proc->idx1[i]);
    }
    RCP<tpetra_crs_t> A = rcp(new tpetra_crs_t(map,
                Teuchos::ArrayView<const size_t>(row_sizes)));

    // Insert each row with global column indices
    std::vector<GO> indices;
    std::vector<double> values;
    for (int i = 0; i < A_rap->local_num_rows; i++)
    {
        indices.clear();
        values.clear();
        for (int j = A_rap->on_proc->idx1[i]; j < A_rap->on_proc->idx1[i+1]; j++)
        {
            indices.push_back(A_rap->on_proc_column_map[A_rap->on_proc->idx2[j]]);
            values.push_back(A_rap->on_proc->vals[j]);
        }
        for (int j = A_rap->off_proc->idx1[i]; j < A_rap->off_proc->idx1[i+1]; j++)
        {
            indices.push_back(A_rap->off_proc_column_map[A_rap->off_proc->idx2[j]]);
            values.push_back(A_rap->off_proc->vals[j]);
        }
        A->insertGlobalValues(A_rap->local_row_map[i],
                Teuchos::ArrayView<const GO>(indices),
                Teuchos::ArrayView<const double>(values));
    }
    A->fillComplete();
    return A;
}

RCP<raptor::muelu_operator_t> raptor::create_muelu_hierarchy(
        const RCP<tpetra_crs_t>& A, tpetra_vector_t& x,
        const tpetra_vector_t& b, int dim, const double* coords,
        int num_iter, double tol)
{
    Teuchos::ParameterList params;
    params.set("verbosity", "none");
    params.set("multigrid algorithm", "sa");
    params.set("aggregation: type", "uncoupled");
    params.set("coarse: max size", 50);
    if (coords)
    {
        using coord_t = Tpetra::MultiVector<double>;
        RCP<coord_t> xcoords = rcp(new coord_t(A->getRowMap(), dim));
        for (int j = 0; j < dim; j++)
        {
            Teuchos::ArrayRCP<double> c = xcoords->getDataNonConst(j);
            for (size_t i = 0; i < xcoords->getLocalLength(); i++)
            {
                c[i] = coords[dim*i + j];
            }
        }
        params.sublist("user data").set("Coordinates", xcoords);
    }
    RCP<Tpetra::Operator<double>> A_op = A;
    RCP<muelu_operator_t> M = MueLu::CreateTpetraPreconditioner(A_op, params);

    // Fixed point iteration: x += M (b - A x)
    tpetra_vector_t r(A->getRowMap());
    tpetra_vector_t e(A->getRowMap());
    x.putScalar(0.0);
    double b_norm = b.norm2();
    if (b_norm == 0.0) b_norm = 1.0;
    for (int iter = 0; iter < num_iter; iter++)
    {
        A->apply(x, r);
        r.update(1.0, b, -1.0);
        if (r.norm2() / b_norm < tol) break;
        M->apply(r, e);
        x.update(1.0, e, 1.0);
    }

    return M;
}
