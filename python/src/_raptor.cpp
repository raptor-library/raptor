// SPDX-FileCopyrightText: RAPtor Core Developers
// SPDX-License-Identifier: BSD-2-Clause
// See LICENSE.txt in the top-level directory for the full license.

// Python bindings for RAPtor with nanobind

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdio>
#include <string>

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

using int_array = nb::ndarray<const int, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using double_array = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Local matrix from the rows of this rank
// CSR format (global column indices)
//
// For square matrices:
//      the column partition (first_local_col, local_num_cols) defaults to the
//      row partition
//
// For rectangular matrices:
//      need to provide this
static ParCSRMatrix* par_csr_from_local(int_array indptr, int_array indices,
        double_array data, index_t global_num_rows, index_t first_local_row,
        std::optional<index_t> global_num_cols, std::optional<index_t> first_local_col,
        std::optional<int> local_num_cols)
{
    int local_num_rows = (int) indptr.shape(0) - 1;
    if (local_num_rows < 0)
        throw std::invalid_argument("indptr must have at least one entry");
    if (indices.shape(0) != data.shape(0))
        throw std::invalid_argument("indices and data must have the same length");

    index_t n_cols = global_num_cols.value_or(global_num_rows);
    if (n_cols != global_num_rows && !(first_local_col && local_num_cols))
        throw std::invalid_argument(
                "rectangular matrices need first_local_col and local_num_cols");

    ParCSRMatrix* A = new ParCSRMatrix(global_num_rows, n_cols,
            local_num_rows, local_num_cols.value_or(local_num_rows),
            first_local_row, first_local_col.value_or(first_local_row));

    const int* ptr = indptr.data();
    const int* idx = indices.data();
    const double* val = data.data();
    index_t first_col = A->partition->first_local_col;
    index_t last_col = A->partition->last_local_col;

    A->on_proc->idx1[0] = 0;
    A->off_proc->idx1[0] = 0;
    for (int i = 0; i < local_num_rows; i++)
    {
        for (int j = ptr[i]; j < ptr[i + 1]; j++)
        {
            if (idx[j] >= first_col && idx[j] <= last_col)
            {
                A->on_proc->idx2.emplace_back(idx[j] - first_col);
                A->on_proc->vals.emplace_back(val[j]);
            }
            else
            {
                A->off_proc->idx2.emplace_back(idx[j]);
                A->off_proc->vals.emplace_back(val[j]);
            }
        }
        A->on_proc->idx1[i + 1] = A->on_proc->idx2.size();
        A->off_proc->idx1[i + 1] = A->off_proc->idx2.size();
    }
    A->on_proc->nnz = A->on_proc->idx2.size();
    A->off_proc->nnz = A->off_proc->idx2.size();

    A->finalize();
    return A;
}

// Set up the hierarchy and get the global nnz of each level.
static void multilevel_setup(nb::handle self, ParCSRMatrix* A)
{
    ParMultilevel& ml = nb::cast<ParMultilevel&>(self);
    ml.setup(A);

    std::vector<long> nnz(ml.num_levels);
    for (int i = 0; i < ml.num_levels; i++)
    {
        long _local_nnz = ml.levels[i]->A->local_nnz;
        MPI_Allreduce(&_local_nnz, &nnz[i], 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    }
    nb::setattr(self, "_level_nnz", nb::cast(nnz));
}

// pyamg print format of the hierarchy
static std::string multilevel_str(nb::handle self)
{
    ParMultilevel& ml = nb::cast<ParMultilevel&>(self);
    std::string name = nb::cast<std::string>(self.type().attr("__name__"));
    if (!nb::hasattr(self, "_level_nnz"))
        return name + " (not set up)";
    std::vector<long> nnz = nb::cast<std::vector<long>>(self.attr("_level_nnz"));

    double rows_total = 0, nnz_total = 0;
    for (int i = 0; i < ml.num_levels; i++)
    {
        rows_total += ml.levels[i]->A->global_num_rows;
        nnz_total += nnz[i];
    }

    char line[128];
    std::string out = name + "\n";
    std::snprintf(line, sizeof(line), "Number of Levels:     %d\n", ml.num_levels);
    out += line;
    std::snprintf(line, sizeof(line), "Operator Complexity:  %.3f\n", nnz_total / nnz[0]);
    out += line;
    std::snprintf(line, sizeof(line), "Grid Complexity:      %.3f\n",
            rows_total / ml.levels[0]->A->global_num_rows);
    out += line;
    out += "  level   unknowns     nonzeros\n";
    for (int i = 0; i < ml.num_levels; i++)
    {
        std::snprintf(line, sizeof(line), "  %5d %10d %12ld [%5.2f%%]\n", i,
                ml.levels[i]->A->global_num_rows, nnz[i], 100.0 * nnz[i] / nnz_total);
        out += line;
    }
    return out;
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
        .def_prop_ro("first_local_row", [](ParCSRMatrix& A) { return A.partition->first_local_row; })
        .def_ro("local_nnz", &ParCSRMatrix::local_nnz)
        // note: collective
        .def("global_nnz", [](ParCSRMatrix& A) {
            long lcl_nnz = A.local_nnz, nnz;
            MPI_Allreduce(&lcl_nnz, &nnz, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
            return nnz;
        })
        .def("mult", [](ParCSRMatrix& A, ParVector& x, ParVector& b) { A.mult(x, b); })
        .def_static("from_local_csr", &par_csr_from_local,
                nb::arg("indptr"), nb::arg("indices"), nb::arg("data"),
                nb::arg("global_num_rows"), nb::arg("first_local_row"),
                nb::arg("global_num_cols") = nb::none(),
                nb::arg("first_local_col") = nb::none(),
                nb::arg("local_num_cols") = nb::none(),
                nb::rv_policy::take_ownership);

    m.def("laplacian_2d", &laplacian_2d, nb::arg("n"), nb::rv_policy::take_ownership);

    // level of the hierarchy
    nb::class_<ParLevel>(m, "ParLevel")
        .def_ro("A", &ParLevel::A, nb::rv_policy::reference_internal)
        .def_ro("P", &ParLevel::P, nb::rv_policy::reference_internal);

    nb::class_<ParMultilevel>(m, "ParMultilevel", nb::dynamic_attr())
        .def("setup", &multilevel_setup, nb::arg("A"))
        .def("__str__", &multilevel_str)
        .def("solve", &ParMultilevel::solve, nb::arg("x"), nb::arg("b"))
        .def_ro("num_levels", &ParMultilevel::num_levels)
        .def_rw("max_iterations", &ParMultilevel::max_iterations)
        .def_rw("solve_tol", &ParMultilevel::solve_tol)
        // hierarchy settings
        .def_rw("max_levels", &ParMultilevel::max_levels)
        .def_rw("max_coarse", &ParMultilevel::max_coarse)
        .def_rw("num_smooth_sweeps", &ParMultilevel::num_smooth_sweeps)
        .def_rw("relax_weight", &ParMultilevel::relax_weight)
        // levels[i] view
        .def_prop_ro("levels", [](nb::handle self) {
            ParMultilevel& ml = nb::cast<ParMultilevel&>(self);
            nb::list levels;
            for (int i = 0; i < ml.num_levels; i++)
                levels.append(nb::cast(ml.levels[i], nb::rv_policy::reference_internal, self));
            return levels;
        })
        .def("get_residuals", &ParMultilevel::get_residuals);

    // Krylov solvers
    m.def("CG", [](ParCSRMatrix* A, ParVector& x, ParVector& b, double tol, int max_iter) {
            std::vector<double> res;
            CG(A, x, b, res, tol, max_iter);
            return res;
        }, nb::arg("A"), nb::arg("x"), nb::arg("b"), nb::arg("tol") = 1e-05, nb::arg("max_iter") = -1);

    m.def("PCG", [](ParCSRMatrix* A, ParMultilevel* ml, ParVector& x, ParVector& b, double tol, int max_iter) {
            std::vector<double> res;
            PCG(A, ml, x, b, res, tol, max_iter);
            return res;
        }, nb::arg("A"), nb::arg("ml"), nb::arg("x"), nb::arg("b"), nb::arg("tol") = 1e-05, nb::arg("max_iter") = -1);

    m.def("BiCGStab", [](ParCSRMatrix* A, ParVector& x, ParVector& b, double tol, int max_iter) {
            std::vector<double> res;
            BiCGStab(A, x, b, res, tol, max_iter);
            return res;
        }, nb::arg("A"), nb::arg("x"), nb::arg("b"), nb::arg("tol") = 1e-05, nb::arg("max_iter") = -1);

    m.def("Pre_BiCGStab", [](ParCSRMatrix* A, ParVector& x, ParVector& b, ParMultilevel* ml, double tol, int max_iter) {
            std::vector<double> res;
            Pre_BiCGStab(A, x, b, ml, res, tol, max_iter);
            return res;
        }, nb::arg("A"), nb::arg("x"), nb::arg("b"), nb::arg("ml"), nb::arg("tol") = 1e-05, nb::arg("max_iter") = -1);

    nb::enum_<strength_t>(m, "strength_t")
        .value("Classical", Classical)
        .value("Symmetric", Symmetric)
        .export_values();

    nb::enum_<coarsen_t>(m, "coarsen_t")
        .value("RS", RS)
        .value("CLJP", CLJP)
        .value("Falgout", Falgout)
        .value("PMIS", PMIS)
        .value("HMIS", HMIS)
        .export_values();

    nb::enum_<interp_t>(m, "interp_t")
        .value("Direct", Direct)
        .value("ModClassical", ModClassical)
        .value("Extended", Extended)
        .value("OnePoint", OnePoint)
        .export_values();

    nb::enum_<relax_t>(m, "relax_t")
        .value("Jacobi", Jacobi)
        .value("SOR", SOR)
        .value("SSOR", SSOR)
        .value("FCJacobi", FCJacobi)
        .value("BlockJacobi", BlockJacobi)
        .export_values();

    nb::enum_<agg_t>(m, "agg_t")
        .value("MIS", MIS)
        .export_values();

    nb::enum_<prolong_t>(m, "prolong_t")
        .value("JacobiProlongation", JacobiProlongation)
        .value("BlockJacobiProlongation", BlockJacobiProlongation)
        .value("BlockJacobiSpectralProlongation", BlockJacobiSpectralProlongation)
        .export_values();

    nb::class_<ParRugeStubenSolver, ParMultilevel>(m, "ParRugeStubenSolver")
        .def(nb::init<double, coarsen_t, interp_t, strength_t, relax_t>(),
                nb::arg("strong_threshold") = 0.0,
                nb::arg("coarsen_type") = RS,
                nb::arg("interp_type") = Direct,
                nb::arg("strength_type") = Classical,
                nb::arg("relax_type") = SOR);

    nb::class_<ParSmoothedAggregationSolver, ParMultilevel>(m, "ParSmoothedAggregationSolver")
        .def(nb::init<double, agg_t, prolong_t, strength_t, relax_t, int, double>(),
                nb::arg("strong_threshold") = 0.0,
                nb::arg("agg_type") = MIS,
                nb::arg("prolong_type") = JacobiProlongation,
                nb::arg("strength_type") = Classical,
                nb::arg("relax_type") = SOR,
                nb::arg("prolong_smooth_steps") = 1,
                nb::arg("prolong_weight") = 4.0 / 3);
}
