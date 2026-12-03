from iopath.common.file_io import HTTPURLHandler, OneDrivePathHandler, PathHandler
from iopath.common.file_io import PathManager as PathManagerBase

__all__ = ["PathManager", "PathHandler"]

# Project-specific instance, kept apart from fvcore's global PathManager.
PathManager = PathManagerBase()


class Detectron2Handler(PathHandler):
    PREFIX = "detectron2://"
    S3_DETECTRON2_PREFIX = "https://dl.fbaipublicfiles.com/detectron2/"

    def _get_supported_prefixes(self):
        return [self.PREFIX]

    def _url(self, path):
        return self.S3_DETECTRON2_PREFIX + path[len(self.PREFIX) :]

    def _get_local_path(self, path, **kwargs):
        return PathManager.get_local_path(self._url(path), **kwargs)

    def _open(self, path, mode="r", **kwargs):
        return PathManager.open(self._url(path), mode, **kwargs)


for _handler in (HTTPURLHandler(), OneDrivePathHandler(), Detectron2Handler()):
    PathManager.register_handler(_handler)
