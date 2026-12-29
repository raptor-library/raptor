"""Krylov solvers with and without AMG on a 2D Laplacian.

mpiexec -n 4 python krylov.py
"""
import raptorpy as raptor

A = raptor.laplacian_2d(100)

# use symmetric SOR for CG
rs = raptor.ParRugeStubenSolver(strong_threshold=0.25, relax_type=raptor.SSOR)
rs.setup(A)
sa = raptor.ParSmoothedAggregationSolver(strong_threshold=0.25, relax_type=raptor.SSOR)
sa.setup(A)

x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
x.set_const_value(1.0)
A.mult(x, b)


def report(name, res):
    if raptor.comm_rank() == 0:
        print(f"{name:<20} {len(res) - 1:>5} {res[-1] / res[0]:>10.2e}")


if raptor.comm_rank() == 0:
    print(f"number of ranks: {raptor.comm_size()}, rows: {A.global_num_rows}")
    print(f"{'solver':<20} {'iters':>5} {'reduction':>10}")

x.set_const_value(0.0)
report("CG", raptor.CG(A, x, b))

x.set_const_value(0.0)
report("PCG (RS)", raptor.PCG(A, rs, x, b))

x.set_const_value(0.0)
report("PCG (SA)", raptor.PCG(A, sa, x, b))

x.set_const_value(0.0)
report("BiCGStab", raptor.BiCGStab(A, x, b))

x.set_const_value(0.0)
report("Pre_BiCGStab (RS)", raptor.Pre_BiCGStab(A, x, b, rs))

x.set_const_value(0.0)
report("Pre_BiCGStab (SA)", raptor.Pre_BiCGStab(A, x, b, sa))
