#!/bin/bash
# Builds one wheel inside a manylinux container, for the versions in the environment:
# CU_VERSION (cu101), D2_VERSION_SUFFIX (+cu101 or empty), PYTHON_VERSION (3.7), PYTORCH_VERSION (1.4)
set -ex

ldconfig  # https://github.com/NVIDIA/nvidia-docker/issues/854

script_dir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
. "$script_dir/pkg_helpers.bash"

echo "Build Settings:"
for name in CU_VERSION D2_VERSION_SUFFIX PYTHON_VERSION PYTORCH_VERSION; do
  echo "$name: ${!name}"
done

setup_cuda
setup_wheel_python

yum install ninja-build -y
ln -sv /usr/bin/ninja-build /usr/bin/ninja || true

pip_install pip numpy -U
pip_install "torch==$PYTORCH_VERSION" \
  -f https://download.pytorch.org/whl/"$CU_VERSION"/torch_stable.html

# a build directory of its own, so that builds can run in parallel
BASE_BUILD_DIR=build/$CU_VERSION-py$PYTHON_VERSION-pt$PYTORCH_VERSION
python setup.py \
  build -b "$BASE_BUILD_DIR" \
  bdist_wheel -b "$BASE_BUILD_DIR/build_dist" -d "wheels/$CU_VERSION/torch$PYTORCH_VERSION"
rm -rf "$BASE_BUILD_DIR"
