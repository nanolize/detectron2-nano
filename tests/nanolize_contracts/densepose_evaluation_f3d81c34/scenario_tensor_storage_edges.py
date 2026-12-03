"""Edges of the tensor storages: how refusals read and what a sequence of calls leaves."""

import io
import os
import struct
import sys
import warnings
import torch

try:
    from densepose.evaluation.tensor_storage import (
        SingleProcessFileTensorStorage,
        SingleProcessRamTensorStorage,
        SizeData,
        storage_gather,
    )
except ModuleNotFoundError as error:
    # DensePose is not installed: it is used from its project directory.
    if error.name != "densepose":
        raise
    sys.path.insert(0, os.path.join(os.getcwd(), "projects", "DensePose"))
    from densepose.evaluation.tensor_storage import (
        SingleProcessFileTensorStorage,
        SingleProcessRamTensorStorage,
        SizeData,
        storage_gather,
    )


def make_schema():
    return {
        "b": SizeData(dtype="int32", shape=(2,)),
        "a": SizeData(dtype="float32", shape=(1, 2)),
    }


def make_record(k):
    return {
        "a": torch.tensor([[k + 0.5, k + 1.25]], dtype=torch.float32),
        "b": torch.tensor([10 * k + 3, 10 * k + 4], dtype=torch.int32),
    }


def packed_record(k):
    return struct.pack("=2f", k + 0.5, k + 1.25) + struct.pack("=2i", 10 * k + 3, 10 * k + 4)


def plain(record):
    # the fields by name, with what a user reads of each tensor
    return {
        name: [str(record[name].dtype), list(record[name].shape), record[name].tolist()]
        for name in sorted(record)
    }


def read_plain(storage, *where):
    # torch warns once a process that a tensor made of read bytes is not writable
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return plain(storage.get(*where))


def scenario_put_data_without_first_field():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.put({"b": torch.tensor([1, 2], dtype=torch.int32)})


def scenario_put_data_without_second_field():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.put({"a": torch.tensor([[1.0, 2.0]], dtype=torch.float32)})


def scenario_put_empty_data():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.put({})


def scenario_put_tensor_of_transposed_shape():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    data = make_record(0)
    data["a"] = torch.zeros((2, 1), dtype=torch.float32)
    storage.put(data)


def scenario_put_tensor_with_more_elements():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    data = make_record(0)
    data["b"] = torch.zeros((3,), dtype=torch.int32)
    storage.put(data)


def scenario_put_int64_tensor_into_int32_field():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    data = make_record(0)
    data["b"] = torch.tensor([3, 4], dtype=torch.int64)
    storage.put(data)


def scenario_put_int8_tensor_into_int32_field():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    data = make_record(0)
    data["b"] = torch.tensor([3, 4], dtype=torch.int8)
    storage.put(data)


def scenario_put_float32_tensor_into_int32_field():
    # the same number of bytes: stored as they are and read as the schema says
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    data = make_record(0)
    data["b"] = torch.tensor([1.0, -2.0], dtype=torch.float32)
    return [storage.put(data), read_plain(storage, 0)]


def scenario_put_fails_at_second_field_then_put_again():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    shown = []
    try:
        storage.put({"a": torch.tensor([[1.0, 2.0]], dtype=torch.float32)})
    except AssertionError as error:
        shown.append(str(error))
    shown.append(len(buf.getvalue()))
    shown.append(storage.put(make_record(1)))
    shown.append(len(buf.getvalue()))
    return shown


def scenario_get_from_empty_buffer():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.get(0)


def scenario_get_record_cut_short():
    buf = io.BytesIO(packed_record(1) + packed_record(2)[:9])
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    storage.get(1)


def scenario_get_far_past_the_end():
    buf = io.BytesIO(packed_record(1))
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    storage.get(1000)


def scenario_get_same_record_twice():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.put(make_record(3))
    return [read_plain(storage, 0), read_plain(storage, 0)]


def scenario_put_three_get_in_reverse():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    ids = [storage.put(make_record(k)) for k in (4, 5, 6)]
    return [ids, [read_plain(storage, i) for i in (2, 1, 0)]]


def scenario_ram_put_after_get_of_first_record():
    # a read leaves the buffer where it ended, and the next record is written there
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    ids = [storage.put(make_record(0)), storage.put(make_record(1))]
    first = read_plain(storage, 0)
    ids.append(storage.put(make_record(2)))
    return [ids, first, len(buf.getvalue()), read_plain(storage, 0), read_plain(storage, 1)]


def scenario_empty_schema_put_and_get():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage({}, buf)
    ids = [storage.put({}), storage.put({"ignored": torch.zeros(2)})]
    return [ids, len(buf.getvalue()), storage.get(0), storage.get(1)]


def scenario_schema_of_float64_and_uint8_fields():
    schema = {
        "wide": SizeData(dtype="float64", shape=(2,)),
        "tiny": SizeData(dtype="uint8", shape=(3, 1)),
    }
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(schema, buf)
    record_id = storage.put(
        {
            "wide": torch.tensor([0.1, -2.5], dtype=torch.float64),
            "tiny": torch.tensor([[0], [7], [255]], dtype=torch.uint8),
        }
    )
    return [record_id, len(buf.getvalue()), read_plain(storage, 0)]


def scenario_file_mode_w(tmp_path):
    SingleProcessFileTensorStorage(make_schema(), str(tmp_path / "f.bin"), "w")


def scenario_file_mode_r(tmp_path):
    SingleProcessFileTensorStorage(make_schema(), str(tmp_path / "f.bin"), "r")


def scenario_file_mode_empty(tmp_path):
    SingleProcessFileTensorStorage(make_schema(), str(tmp_path / "f.bin"), "")


def scenario_file_mode_ab(tmp_path):
    SingleProcessFileTensorStorage(make_schema(), str(tmp_path / "f.bin"), "ab")


def scenario_file_mode_b(tmp_path):
    SingleProcessFileTensorStorage(make_schema(), str(tmp_path / "f.bin"), "b")


def scenario_file_write_gather_read(tmp_path):
    path = str(tmp_path / "f.bin")
    storage = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    ids = [storage.put(make_record(k)) for k in (2, 7)]
    # the storages that read are let go where a warning of a file left open is not shown
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gathered = storage_gather(storage)
        reader = SingleProcessFileTensorStorage(make_schema(), path, "rb")
        shown = [
            ids,
            os.path.getsize(path),
            plain(gathered.get(0, 1)),
            plain(gathered.get(0, 0)),
            plain(reader.get(1)),
        ]
        del gathered, reader
    return shown


def scenario_file_gather_to_rank_one(tmp_path):
    path = str(tmp_path / "f.bin")
    storage = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    storage.put(make_record(1))
    return [storage_gather(storage, dst_rank=1), os.path.getsize(path)]


def scenario_ram_gather_to_rank_one():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.put(make_record(1))
    return storage_gather(storage, dst_rank=1)


def scenario_ram_gather_then_get_record_never_put():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.put(make_record(1))
    storage_gather(storage).get(0, 1)


def scenario_ram_gather_put_gather_again():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    ids = [storage.put(make_record(1))]
    first = storage_gather(storage)
    ids.append(storage.put(make_record(2)))
    second = storage_gather(storage)
    return [ids, read_plain(first, 0, 0), read_plain(second, 0, 0), read_plain(second, 0, 1)]


def scenario_gather_of_a_string():
    storage_gather("not a storage")


def scenario_gather_of_none():
    storage_gather(None)


def scenario_gather_of_a_bytes_buffer():
    storage_gather(b"raw")
