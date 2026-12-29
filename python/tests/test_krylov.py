import raptorpy as raptor


def test_krylov():
    A = raptor.laplacian_2d(50)
    x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
    b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
    x.set_const_value(1.0)
    A.mult(x, b)

    ml = raptor.ParRugeStubenSolver(strong_threshold=0.25, relax_type=raptor.SSOR)
    ml.setup(A)

    tol = 1e-5
    for solve in [raptor.CG, raptor.BiCGStab]:
        x.set_const_value(0.0)
        res = solve(A, x, b, tol=tol)
        assert res[-1] <= tol * res[0]

    x.set_const_value(0.0)
    res = raptor.PCG(A, ml, x, b, tol=tol)
    assert res[-1] <= tol * res[0]

    x.set_const_value(0.0)
    res = raptor.Pre_BiCGStab(A, x, b, ml, tol=tol)
    assert res[-1] <= tol * res[0]
