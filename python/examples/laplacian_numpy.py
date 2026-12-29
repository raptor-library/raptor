"""2D Laplacian with Ruge-Stuben AMG, using numpy views of the vectors.

mpiexec -n 4 python laplacian_numpy.py
"""
import numpy as np
import raptorpy as raptor

A = raptor.laplacian_2d(100)

x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
b = raptor.ParVector(A.global_num_rows, A.local_num_rows)

# x.array is a numpy view of this rank's part of the vector (no copy)
xv = x.array
xv[:] = 1.0
A.mult(x, b)
xv[:] = 0.0

ml = raptor.ParRugeStubenSolver(strong_threshold=0.25)
ml.setup(A)
iterations = ml.solve(x, b)

# error against the exact solution (all ones)
e = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
e.array[:] = xv - 1.0
error = e.norm(2)

if raptor.comm_rank() == 0:
    print(f"number of ranks: {raptor.comm_size()}\n"
          f"array type: {type(xv).__name__} {xv.dtype} {xv.shape}\n"
          f"number of iterations: {iterations}\n"
          f"error: {error:.2e}")
