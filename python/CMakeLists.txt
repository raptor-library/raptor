cmake_minimum_required(VERSION 3.18...3.31)
project(raptor_python LANGUAGES CXX)

find_package(raptor 1.0 REQUIRED)
find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_raptor src/_raptor.cpp)
target_link_libraries(_raptor PRIVATE raptor::raptor)

# Set up the build dir as a Python package:
#   <build>/pyraptor/__init__.py
#   <build>/pyraptor/_raptor.*.so
# then PYTHONPATH=<build> allows "import pyraptor".
set_target_properties(_raptor PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/pyraptor)
configure_file(pyraptor/__init__.py
    ${CMAKE_CURRENT_BINARY_DIR}/pyraptor/__init__.py COPYONLY)
