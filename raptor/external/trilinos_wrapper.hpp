// SPDX-FileCopyrightText: RAPtor Core Developers
// SPDX-License-Identifier: BSD-2-Clause
// See LICENSE.txt in the top-level directory for the full license.

#ifndef RAPTOR_TRILINOS_WRAPPER_H
#define RAPTOR_TRILINOS_WRAPPER_H

#include "raptor/core/types.hpp"
#include "raptor/core/par_matrix.hpp"
#include "raptor/core/par_vector.hpp"

#include <Teuchos_RCP.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_Vector.hpp>
#include <MueLu_TpetraOperator.hpp>

namespace raptor {

// Tpetra types used by the wrapper (Tpetra's default ordinals and node)
using tpetra_map_t = Tpetra::Map<>;
using tpetra_crs_t = Tpetra::CrsMatrix<double>;
using tpetra_vector_t = Tpetra::Vector<double>;
using muelu_operator_t = MueLu::TpetraOperator<double>;

// Copy a RAPtor vector/matrix into Tpetra (same row distribution)
Teuchos::RCP<tpetra_vector_t> tpetra_convert(raptor::ParVector& x_rap,
        RAPtor_MPI_Comm comm_mat = RAPtor_MPI_COMM_WORLD);
Teuchos::RCP<tpetra_crs_t> tpetra_convert(raptor::ParCSRMatrix* A_rap,
        RAPtor_MPI_Comm comm_mat = RAPtor_MPI_COMM_WORLD);

// Build a MueLu smoothed aggregation preconditioner for A and use it in a
// stationary (fixed point) iteration on A x = b, starting from x = 0.
// coords (optional) holds dim coordinates per local row, interleaved.
// Returns the preconditioner; x holds the approximate solution.
Teuchos::RCP<muelu_operator_t> create_muelu_hierarchy(
        const Teuchos::RCP<tpetra_crs_t>& A, tpetra_vector_t& x,
        const tpetra_vector_t& b, int dim = 2, const double* coords = NULL,
        int num_iter = 100, double tol = 1e-07);

}

#endif
