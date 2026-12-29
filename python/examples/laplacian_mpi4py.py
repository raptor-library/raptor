"""2D Laplacian with Ruge-Stuben AMG, using mpi4py alongside RAPtor.

mpiexec -n 4 python laplacian_mpi4py.py
"""
from mpi4py import MPI
import raptorpy as raptor

comm = MPI.COMM_WORLD

A = raptor.laplacian_2d(100)

x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
x.set_const_value(1.0)
A.mult(x, b)
x.set_const_value(0.0)

ml = raptor.ParRugeStubenSolver(strong_threshold=0.25)
ml.setup(A)
iterations = ml.solve(x, b)

# mpi4py and RAPtor share MPI_COMM_WORLD
rows = comm.gather(A.local_num_rows, root=0)
if comm.rank == 0:
    print(f"number of ranks: {comm.size}\n"
          f"rows per rank: {rows}\n"
          f"number of iterations: {iterations}")
