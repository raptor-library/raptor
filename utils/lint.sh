files=`git ls-files '*.[ch]pp' '*.[ch]'`
for file in $files; do
  echo 'linting' $file
  clang-format -style=file -i $file
done
