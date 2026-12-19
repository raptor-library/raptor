# RAPtor Python bindings

[nanobind](https://github.com/wjakob/nanobind) bindings for RAPtor.

## Build

Install RAPtor first, then build the Python bindings.

```bash
python -m venv pyraptor && . pyraptor/bin/activate
pip install nanobind

cmake -S python -B build-python -DCMAKE_PREFIX_PATH=/path/to/raptor/install
cmake --build build-python
```

## Example

```bash
PYTHONPATH=build-python mpiexec -n 4 python python/examples/laplacian.py
```
