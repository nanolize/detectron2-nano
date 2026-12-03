#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates.
import glob
import os
from setuptools import find_packages, setup
import torch
from torch.utils.cpp_extension import CUDA_HOME, CppExtension, CUDAExtension


def get_extensions():
    extensions_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "tensormask", "layers", "csrc"
    )
    sources = [os.path.join(extensions_dir, "vision.cpp")]
    sources += glob.glob(os.path.join(extensions_dir, "**", "*.cpp"))

    extension = CppExtension
    extra_compile_args = {"cxx": []}
    define_macros = []

    if (torch.cuda.is_available() and CUDA_HOME is not None) or os.getenv("FORCE_CUDA", "0") == "1":
        extension = CUDAExtension
        sources += glob.glob(os.path.join(extensions_dir, "**", "*.cu"))
        sources += glob.glob(os.path.join(extensions_dir, "*.cu"))
        define_macros += [("WITH_CUDA", None)]
        extra_compile_args["nvcc"] = [
            "-DCUDA_HAS_FP16=1",
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
        ]
        # nvcc has to use the same host compiler as the C++ sources
        CC = os.environ.get("CC", None)
        if CC is not None:
            extra_compile_args["nvcc"].append("-ccbin={}".format(CC))

    return [
        extension(
            "tensormask._C",
            sources,
            include_dirs=[extensions_dir],
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
        )
    ]


setup(
    name="tensormask",
    version="0.1",
    author="FAIR",
    packages=find_packages(exclude=("configs", "tests")),
    python_requires=">=3.7",
    ext_modules=get_extensions(),
    cmdclass={"build_ext": torch.utils.cpp_extension.BuildExtension},
)
