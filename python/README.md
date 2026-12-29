# RAPtor Python bindings

[nanobind](https://github.com/wjakob/nanobind) bindings for RAPtor.

## Install

Install RAPtor first, then install `pyraptor` into a virtual environment:

```bash
python -m venv pyraptor && . pyraptor/bin/activate
CMAKE_PREFIX_PATH=/path/to/raptor/install pip install ./python
```

## Example

```python
import pyraptor as raptor

A = raptor.laplacian_2d(100)

x = raptor.ParVector(A.global_num_cols, A.on_proc_num_cols)
b = raptor.ParVector(A.global_num_rows, A.local_num_rows)
b.set_const_value(1.0)
x.set_const_value(0.0)

ml = raptor.ParRugeStubenSolver(strong_threshold=0.25)
ml.setup(A)
iterations = ml.solve(x, b)

if raptor.comm_rank() == 0:
    print(ml)
```

```bash
mpiexec -n 4 python python/examples/laplacian.py
```

More in `examples/`:

| Example | Notes |
|---|---|
| `laplacian.py` | Ruge-Stuben AMG and `print(ml)` |
| `laplacian_numpy.py` | NumPy views of vectors (`x.array`) |
| `laplacian_scipy.py` | SciPy matrix split across ranks (`from_local_csr`) |
| `laplacian_mpi4py.py` | mpi4py and RAPtor |
| `amg_parameter_example.py` | Ruge-Stuben and smoothed aggregation options |
| `krylov.py` | CG and BiCGStab, with and without AMG |

The SciPy and mpi4py examples need `pip install "./python[examples]"`.

## Tests

```bash
pip install "./python[test]"
mpiexec -n 4 python -m pytest python/tests
```

## Notes

- For now, the naming follows the C++ (e.g. `ParRugeStubenSolver`, `coarsen_type=raptor.HMIS`, ...).
- `x.array` is a NumPy view of a rank's part of a vector.
- Some calls are global, e.g. `norm`, `global_nnz`, `setup`,
  `solve` and the Krylov solvers.
  `print(ml)` is fine on just one rank (the global has been done in setup)
- RAPtor uses `MPI_COMM_WORLD`.  mpi4py can be imported before or after
  `pyraptor`.
