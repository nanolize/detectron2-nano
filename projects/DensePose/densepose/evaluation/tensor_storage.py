# Copyright (c) Facebook, Inc. and its affiliates.
import io
import numpy as np
import os
from dataclasses import dataclass
from typing import BinaryIO, Dict, Optional, Tuple
import torch

from detectron2.utils.comm import gather, get_rank
from detectron2.utils.file_io import PathManager


@dataclass
class SizeData:
    dtype: str
    shape: Tuple[int]


class SingleProcessTensorStorage:
    """
    A record holds the raw bytes of its fields in the order of the sorted field
    names; record `i` starts at byte `i * record_size_b` of the stream.
    """

    def __init__(self, data_schema: Dict[str, SizeData], storage_impl: BinaryIO):
        self.data_schema = data_schema
        self.record_field_sizes_b = {
            name: int(np.prod(spec.shape)) * np.dtype(spec.dtype).itemsize
            for name, spec in data_schema.items()
        }
        self.record_size_b = sum(self.record_field_sizes_b.values())
        self.storage_impl = storage_impl
        self.next_record_id = 0

    def get(self, record_id: int) -> Dict[str, torch.Tensor]:
        self.storage_impl.seek(record_id * self.record_size_b, os.SEEK_SET)
        data_bytes = self.storage_impl.read(self.record_size_b)
        assert len(data_bytes) == self.record_size_b, (
            f"Expected data size {self.record_size_b} B could not be read: "
            f"got {len(data_bytes)} B"
        )
        record = {}
        offset = 0
        for name in sorted(self.data_schema):
            spec = self.data_schema[name]
            size_b = self.record_field_sizes_b[name]
            values = np.frombuffer(data_bytes[offset : offset + size_b], dtype=spec.dtype)
            record[name] = torch.from_numpy(values.reshape(spec.shape))
            offset += size_b
        return record

    def put(self, data: Dict[str, torch.Tensor]) -> int:
        """Appends a record and returns its id."""
        for name in sorted(self.data_schema):
            assert (
                name in data
            ), f"Field '{name}' not present in data: data keys are {data.keys()}"
            value = data[name]
            shape = self.data_schema[name].shape
            assert value.shape == shape, (
                f"Mismatched tensor shapes for field '{name}': "
                f"expected {shape}, got {value.shape}"
            )
            data_bytes = value.cpu().numpy().tobytes()
            size_b = self.record_field_sizes_b[name]
            assert (
                len(data_bytes) == size_b
            ), f"Expected field {name} to be of size {size_b} B, got {len(data_bytes)} B"
            self.storage_impl.write(data_bytes)
        self.next_record_id += 1
        return self.next_record_id - 1


class SingleProcessFileTensorStorage(SingleProcessTensorStorage):
    def __init__(self, data_schema: Dict[str, SizeData], fpath: str, mode: str):
        self.fpath = fpath
        assert "b" in mode, f"Tensor storage should be opened in binary mode, got '{mode}'"
        if "w" in mode:
            file_h = PathManager.open(fpath, mode)
        elif "r" in mode:
            file_h = open(PathManager.get_local_path(fpath), mode)
        else:
            raise ValueError(f"Unsupported file mode {mode}, supported modes: rb, wb")
        super().__init__(data_schema, file_h)


class SingleProcessRamTensorStorage(SingleProcessTensorStorage):
    def __init__(self, data_schema: Dict[str, SizeData], buf: io.BytesIO):
        super().__init__(data_schema, buf)


class MultiProcessTensorStorage:
    def __init__(self, rank_to_storage: Dict[int, SingleProcessTensorStorage]):
        self.rank_to_storage = rank_to_storage

    def get(self, rank: int, record_id: int) -> Dict[str, torch.Tensor]:
        return self.rank_to_storage[rank].get(record_id)

    def put(self, rank: int, data: Dict[str, torch.Tensor]) -> int:
        return self.rank_to_storage[rank].put(data)


class MultiProcessFileTensorStorage(MultiProcessTensorStorage):
    def __init__(self, data_schema: Dict[str, SizeData], rank_to_fpath: Dict[int, str], mode: str):
        super().__init__(
            {
                rank: SingleProcessFileTensorStorage(data_schema, fpath, mode)
                for rank, fpath in rank_to_fpath.items()
            }
        )


class MultiProcessRamTensorStorage(MultiProcessTensorStorage):
    def __init__(self, data_schema: Dict[str, SizeData], rank_to_buffer: Dict[int, io.BytesIO]):
        super().__init__(
            {
                rank: SingleProcessRamTensorStorage(data_schema, buf)
                for rank, buf in rank_to_buffer.items()
            }
        )


def storage_gather(
    storage: SingleProcessTensorStorage, dst_rank: int = 0
) -> Optional[MultiProcessTensorStorage]:
    """Returns None in all processes but `dst_rank`; closes a file storage."""
    if isinstance(storage, SingleProcessRamTensorStorage):
        storage.storage_impl.seek(0, os.SEEK_SET)
        buffers = gather(storage.storage_impl.read(), dst=dst_rank)
        if get_rank() != dst_rank:
            return None
        return MultiProcessRamTensorStorage(
            storage.data_schema, {rank: io.BytesIO(buf) for rank, buf in enumerate(buffers)}
        )
    if isinstance(storage, SingleProcessFileTensorStorage):
        storage.storage_impl.close()
        fpaths = gather(storage.fpath, dst=dst_rank)
        if get_rank() != dst_rank:
            return None
        return MultiProcessFileTensorStorage(storage.data_schema, dict(enumerate(fpaths)), "rb")
    raise Exception(f"Unsupported storage for gather operation: {storage}")
