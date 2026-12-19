# Run clang-tidy on the sources using the compile commands from a CMake build.
#   cmake -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
#   sh utils/check.sh [build]
BUILD=${1:-build}
CLANG_TIDY=${CLANG_TIDY:-clang-tidy}
files=`git ls-files '*.cpp'`
$CLANG_TIDY -p $BUILD $files
