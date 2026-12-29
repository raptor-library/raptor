"""Compare AMG solvers and parameters on a 2D Laplacian.

mpiexec -n 4 python amg_parameter_example.py
"""
import raptorpy as raptor

A = raptor.laplacian_2d(100)

# every run starts from these settings (RAPtor's default threshold is 0.0)
base = dict(strong_threshold=0.25)

RS = raptor.ParRugeStubenSolver
SA = raptor.ParSmoothedAggregationSolver

options = [
    (RS, dict()),
    (RS, dict(coarsen_type=raptor.CLJP)),
    (RS, dict(coarsen_type=raptor.Falgout)),
    (RS, dict(coarsen_type=raptor.PMIS, interp_type=raptor.Extended)),
    (RS, dict(coarsen_type=raptor.HMIS, interp_type=raptor.Extended)),
    (RS, dict(relax_type=raptor.Jacobi)),
    (RS, dict(relax_type=raptor.SSOR)),
    (RS, dict(strong_threshold=0.5)),
    (SA, dict()),
    (SA, dict(strong_threshold=0.0)),
    (SA, dict(relax_type=raptor.SSOR)),
    (SA, dict(prolong_smooth_steps=2)),
]

if raptor.comm_rank() == 0:
    print(f"number of ranks: {raptor.comm_size()}, rows: {A.global_num_rows}")
    print(f"{'solver':<6} {'options':<50} {'levels':>6} {'iters':>5}")

for solver, opts in options:
    x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
    b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
    x.set_const_value(1.0)
    A.mult(x, b)
    x.set_const_value(0.0)

    # replace base options with opts
    ml = solver(**(base | opts))
    ml.setup(A)
    iterations = ml.solve(x, b)

    if raptor.comm_rank() == 0:
        label = ', '.join(f'{k}={getattr(v, "name", v)}' for k, v in (opts or base).items())
        print(f"{'RS' if solver is RS else 'SA':<6} {label:<50} {ml.num_levels:>6} {iterations:>5}")
