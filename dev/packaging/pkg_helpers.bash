#!/bin/bash -e

# runs a flaky command up to five times
retry () {
    $*  || (sleep 1 && $*) || (sleep 2 && $*) || (sleep 4 && $*) || (sleep 8 && $*)
}

pip_install() {
  retry pip install --progress-bar off "$@"
}

# exports the CUDA settings of $CU_VERSION, with the GPU architectures torch's own wheels target
setup_cuda() {
  export FORCE_CUDA=1
  local arch="3.7;5.0;5.2;6.0;6.1+PTX;7.0"
  case "$CU_VERSION" in
    cu113|cu112|cu111) arch="$arch;7.5+PTX;8.0;8.6+PTX" ;;
    cu110) arch="$arch;7.5+PTX;8.0+PTX" ;;
    cu102|cu101|cu100) arch="$arch;7.5+PTX" ;;
    cu92) arch="$arch+PTX" ;;
    cpu)
      unset FORCE_CUDA
      export CUDA_VISIBLE_DEVICES=
      return
      ;;
    *)
      echo "Unrecognized CU_VERSION=$CU_VERSION"
      exit 1
      ;;
  esac
  local digits=${CU_VERSION#cu}  # 113 is CUDA 11.3
  export CUDA_HOME=/usr/local/cuda-${digits%?}.${digits: -1}/
  export TORCH_CUDA_ARCH_LIST="$arch"
}

# puts the manylinux interpreter of $PYTHON_VERSION first in PATH
setup_wheel_python() {
  case "$PYTHON_VERSION" in
    3.7) python_abi=cp37-cp37m ;;
    3.8) python_abi=cp38-cp38 ;;
    3.9) python_abi=cp39-cp39 ;;
    *)
      echo "Unrecognized PYTHON_VERSION=$PYTHON_VERSION"
      exit 1
      ;;
  esac
  export PATH="/opt/python/$python_abi/bin:$PATH"
}
