import numpy as np

import raptorpy as raptor


def my_rows(n):
    """Block of rows 0..n-1 owned by this rank."""
    return np.array_split(np.arange(n), raptor.comm_size())[raptor.comm_rank()]


def local_csr(M, rows):
    """CSR arrays for the given rows of a dense matrix M."""
    r, c = np.nonzero(M[rows])
    indptr = np.searchsorted(r, np.arange(len(rows) + 1))
    return indptr.astype(np.int32), c.astype(np.int32), M[rows][r, c]


def test_square():
    # 1D Laplacian
    n = 50
    M = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    rows = my_rows(n)
    A = raptor.ParCSRMatrix.from_local_csr(*local_csr(M, rows),
                                           global_num_rows=n,
                                           first_local_row=int(rows[0]))

    x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
    b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
    x.array[:] = rows
    A.mult(x, b)
    assert np.allclose(b.array, (M @ np.arange(n))[rows])


def test_rectangular():
    # 1D linear interpolation from nc to 2 nc + 1 points
    nc = 50
    nf = 2 * nc + 1
    M = np.zeros((nf, nc))
    for j in range(nc):
        M[2 * j:2 * j + 3, j] = [0.5, 1.0, 0.5]
    rows = my_rows(nf)
    cols = my_rows(nc)
    P = raptor.ParCSRMatrix.from_local_csr(*local_csr(M, rows),
                                           global_num_rows=nf,
                                           first_local_row=int(rows[0]),
                                           global_num_cols=nc,
                                           first_local_col=int(cols[0]),
                                           local_num_cols=len(cols))

    x = raptor.ParVector(P.global_num_cols, P.on_proc_num_cols)
    y = raptor.ParVector(P.global_num_rows, P.local_num_rows)
    x.array[:] = cols
    P.mult(x, y)
    assert np.allclose(y.array, (M @ np.arange(nc))[rows])
