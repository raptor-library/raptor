"""Python interface to RAPtor."""

from ._raptor import (
    # MPI
    comm_rank, comm_size,
    # vectors and matrices
    ParVector, ParCSRMatrix, laplacian_2d,
    # solvers
    ParLevel, ParMultilevel, ParRugeStubenSolver, ParSmoothedAggregationSolver,
    # Krylov
    CG, PCG, BiCGStab, Pre_BiCGStab,
    # options
    strength_t, Classical, Symmetric,
    coarsen_t, RS, CLJP, Falgout, PMIS, HMIS,
    interp_t, Direct, ModClassical, Extended, OnePoint,
    relax_t, Jacobi, SOR, SSOR, FCJacobi, BlockJacobi,
    agg_t, MIS,
    prolong_t, JacobiProlongation, BlockJacobiProlongation,
    BlockJacobiSpectralProlongation,
)
