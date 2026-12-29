import raptorpy as raptor


def laplacian_problem():
    """2D Laplacian, right-hand side b = A @ 1, and zero initial guess x."""
    A = raptor.laplacian_2d(50)
    x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
    b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
    x.set_const_value(1.0)
    A.mult(x, b)
    x.set_const_value(0.0)
    return A, x, b


def test_ruge_stuben():
    A, x, b = laplacian_problem()
    ml = raptor.ParRugeStubenSolver(strong_threshold=0.25)
    ml.setup(A)
    iterations = ml.solve(x, b)
    assert ml.get_residuals()[iterations] < ml.solve_tol


def test_smoothed_aggregation():
    A, x, b = laplacian_problem()
    ml = raptor.ParSmoothedAggregationSolver(strong_threshold=0.25)
    ml.setup(A)
    iterations = ml.solve(x, b)
    assert ml.get_residuals()[iterations] < ml.solve_tol


def test_hierarchy():
    A = raptor.laplacian_2d(50)
    ml = raptor.ParRugeStubenSolver(strong_threshold=0.25)
    ml.max_levels = 2
    ml.setup(A)
    assert ml.num_levels == 2
    assert ml.levels[1].A.global_num_rows == ml.levels[0].P.global_num_cols
    assert "Number of Levels:     2" in str(ml)
