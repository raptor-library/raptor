// SPDX-FileCopyrightText: RAPtor Core Developers
// SPDX-License-Identifier: BSD-2-Clause
// See LICENSE.txt in the top-level directory for the full license.

// Python bindings for RAPtor with nanobind

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include "raptor/raptor.hpp"

namespace nb = nanobind;
using namespace raptor;

// if not yet initialized by mpi4py, initialize MPI on import
static bool mpi_initialized = false;

static void init_mpi()
{
    int initialized;
    MPI_Initialized(&initialized);
    if (!initialized)
    {
        MPI_Init(NULL, NULL);
        mpi_initialized = true;
    }
}

static void finalize_mpi()
{
    int finalized;
    MPI_Finalized(&finalized);
    if (mpi_initialized && !finalized)
        MPI_Finalize();
}

// 2D FD Laplacian on n x n grid
static ParCSRMatrix* laplacian_2d(int n)
{
    data_t* stencil = diffusion_stencil_2d(1.0, 0.0);
    std::vector<int> grid(2, n);
    ParCSRMatrix* A = par_stencil_grid(stencil, grid.data(), 2);
    delete[] stencil;
    return A;
}

NB_MODULE(_raptor, m)
{
    m.doc() = "Python bindings for RAPtor";

    // RAPtor destructors call MPI (e.g. MPI_Comm_free) so
    // finalize MPI after Python has freed its objects
    init_mpi();
    Py_AtExit(finalize_mpi);

    m.def("comm_rank", []() {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank;
    });
    m.def("comm_size", []() {
        int size;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        return size;
    });

    nb::class_<ParVector>(m, "ParVector")
        .def(nb::init<index_t, int>(), nb::arg("global_n"), nb::arg("local_n"))
        .def_ro("global_n", &ParVector::global_n)
        .def_ro("local_n", &ParVector::local_n)
        .def("set_const_value", &ParVector::set_const_value)
        .def("set_rand_values", &ParVector::set_rand_values)
        .def("norm", &ParVector::norm, nb::arg("p") = 2)
        // numpy view of the local values (no copy); this keeps the ParVector alive
        .def_prop_ro("array", [](ParVector& v) {
                return nb::ndarray<nb::numpy, double, nb::ndim<1>>(
                        v.local.data(), {(size_t) v.local.size()}, nb::handle());
            }, nb::rv_policy::reference_internal)
        // np.asarray(x) returns the same view
        .def("__array__", [](nb::handle self, nb::handle, nb::handle) {
                return self.attr("array");
            }, nb::arg("dtype") = nb::none(), nb::arg("copy") = nb::none());

    nb::class_<ParCSRMatrix>(m, "ParCSRMatrix")
        .def_ro("global_num_rows", &ParCSRMatrix::global_num_rows)
        .def_ro("global_num_cols", &ParCSRMatrix::global_num_cols)
        .def_ro("local_num_rows", &ParCSRMatrix::local_num_rows)
        .def_ro("on_proc_num_cols", &ParCSRMatrix::on_proc_num_cols)
        .def("mult", [](ParCSRMatrix& A, ParVector& x, ParVector& b) { A.mult(x, b); });

    m.def("laplacian_2d", &laplacian_2d, nb::arg("n"), nb::rv_policy::take_ownership);

    nb::class_<ParMultilevel>(m, "ParMultilevel")
        .def("setup", &ParMultilevel::setup)
        .def("solve", &ParMultilevel::solve, nb::arg("x"), nb::arg("b"))
        .def_ro("num_levels", &ParMultilevel::num_levels)
        .def_rw("max_iterations", &ParMultilevel::max_iterations)
        .def_rw("solve_tol", &ParMultilevel::solve_tol)
        .def("get_residuals", &ParMultilevel::get_residuals);

    nb::class_<ParRugeStubenSolver, ParMultilevel>(m, "RugeStubenSolver")
        .def(nb::init<double>(), nb::arg("strong_threshold") = 0.25);
}
