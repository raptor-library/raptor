"""2D Laplacian with Ruge-Stuben AMG.

mpiexec -n 4 python laplacian.py
"""
import pyraptor as raptor

A = raptor.laplacian_2d(100)

x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
x.set_const_value(1.0)
A.mult(x, b)
x.set_const_value(0.0)

ml = raptor.ParRugeStubenSolver(strong_threshold=0.25)
ml.setup(A)
iterations = ml.solve(x, b)

if raptor.comm_rank() == 0:
    res = ml.get_residuals()
    print(f"number of ranks: {raptor.comm_size()}\n"
          f"number of rows: {A.global_num_rows}\n"
          f"number of levels: {ml.num_levels}\n"
          f"number of iterations: {iterations}\n"
          f"residual history: {res[0]:.2e} -> {res[iterations]:.2e}")
