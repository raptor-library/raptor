"""2D Laplacian built with SciPy, solved with Ruge-Stuben AMG.

mpiexec -n 4 python laplacian_scipy.py
"""
import numpy as np
import scipy.sparse as sp
import pyraptor as raptor

# 2D Laplacian (5-point) on an n x n grid (every rank builds the full matrix and keeps the local part)
n = 100
T = sp.diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n))
I = sp.eye_array(n)
A_global = (sp.kron(I, T) + sp.kron(T, I)).tocsr()
N = A_global.shape[0]

# contiguous block of rows for this rank
rank, size = raptor.comm_rank(), raptor.comm_size()
rows = np.array_split(np.arange(N), size)[rank]
first_row = int(rows[0])
A_local = A_global[first_row:first_row + len(rows)]

A = raptor.ParCSRMatrix.from_local_csr(
    A_local.indptr.astype(np.int32), A_local.indices.astype(np.int32),
    A_local.data, global_num_rows=N, first_local_row=first_row)

x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
x.array[:] = 1.0
A.mult(x, b)
x.array[:] = 0.0

# check A @ 1
check = np.allclose(b.array, A_local @ np.ones(N))

ml = raptor.ParRugeStubenSolver(strong_threshold=0.25)
ml.setup(A)
iterations = ml.solve(x, b)
res = ml.get_residuals()

if rank == 0:
    print(f"number of ranks: {size}\n"
          f"number of rows: {A.global_num_rows}\n"
          f"A@1 == SciPy on rank 0: {check}\n"
          f"number of levels: {ml.num_levels}\n"
          f"number of iterations: {iterations}\n"
          f"residual history: {res[0]:.2e} -> {res[iterations]:.2e}")
