"""Compare Ruge-Stuben options on a 2D Laplacian.

mpiexec -n 4 python ruge_stuben_options.py
"""
import pyraptor as raptor

A = raptor.laplacian_2d(100)

# every run starts from these settings (RAPtor's default threshold is 0.0)
base = dict(strong_threshold=0.25)

options = [
    dict(),
    dict(coarsen_type=raptor.CLJP),
    dict(coarsen_type=raptor.Falgout),
    dict(coarsen_type=raptor.PMIS, interp_type=raptor.Extended),
    dict(coarsen_type=raptor.HMIS, interp_type=raptor.Extended),
    dict(relax_type=raptor.Jacobi),
    dict(relax_type=raptor.SSOR),
    dict(strong_threshold=0.5),
]

if raptor.comm_rank() == 0:
    print(f"number of ranks: {raptor.comm_size()}, rows: {A.global_num_rows}")
    print(f"{'options':<50} {'levels':>6} {'iters':>5}")

for opts in options:
    x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
    b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
    x.set_const_value(1.0)
    A.mult(x, b)
    x.set_const_value(0.0)

    # replace base options with opts
    ml = raptor.ParRugeStubenSolver(**(base | opts))
    ml.setup(A)
    iterations = ml.solve(x, b)

    if raptor.comm_rank() == 0:
        label = ', '.join(f'{k}={getattr(v, "name", v)}' for k, v in (opts or base).items())
        print(f"{label:<50} {ml.num_levels:>6} {iterations:>5}")
