import re
from pathlib import Path

from setuptools import find_packages, setup

try:
    import torch  # noqa: F401
except ImportError as e:
    raise Exception(
        """
You must install PyTorch prior to installing DensePose:
pip install torch

For more information:
    https://pytorch.org/get-started/locally/
    """
    ) from e


def get_detectron2_current_version():
    # detectron2 lies above this package and may not be importable, so its version is read
    # from the source
    source = (Path(__file__).parents[2] / "detectron2" / "__init__.py").read_text()
    return re.findall(r'__version__ = "([0-9\.]+)"', source)[0]


setup(
    name="detectron2-densepose",
    author="FAIR",
    version=get_detectron2_current_version(),
    url="https://github.com/facebookresearch/detectron2/tree/main/projects/DensePose",
    packages=find_packages(),
    python_requires=">=3.7",
    install_requires=[
        "av>=8.0.3",
        "detectron2@git+https://github.com/facebookresearch/detectron2.git",
        "opencv-python-headless>=4.5.3.56",
        "scipy>=1.5.4",
    ],
)
