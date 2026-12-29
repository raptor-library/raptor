import numpy as np

import raptorpy as raptor


def test_vector():
    A = raptor.laplacian_2d(50)
    v = raptor.ParVector(A.global_num_rows, A.local_num_rows)
    v.set_const_value(2.0)
    assert np.isclose(v.norm(2), 2.0 * np.sqrt(A.global_num_rows))

    # array is a view of the local values
    v.array[:] = 3.0
    assert np.isclose(v.norm(2), 3.0 * np.sqrt(A.global_num_rows))
