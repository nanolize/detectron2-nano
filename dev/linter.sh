#!/bin/bash -e
# Formats and lints the whole repository.

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! black --version | grep -E "25\." > /dev/null; then
  echo "Linter requires 'black==25.*' !"
  exit 1
fi

if [[ "$(isort --version-number)" != 4.3* ]]; then
  echo "Linter requires isort==4.3.21 !"
  exit 1
fi

set -v

echo "Running isort ..."
isort -y -sp . --atomic

echo "Running black ..."
black -l 100 .

echo "Running flake8 ..."
if [ -x "$(command -v flake8)" ]; then
  flake8 .
else
  python3 -m flake8 .
fi

echo "Running clang-format ..."
find . -regex ".*\.\(cpp\|c\|cc\|cu\|cxx\|h\|hh\|hpp\|hxx\|tcc\|mm\|m\)" -print0 | xargs -0 clang-format -i

command -v arc > /dev/null && arc lint
