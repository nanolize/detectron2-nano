"""storage_gather in one process: the storage of rank 0 is all there is to gather.

The tests of the original that gather over eight processes cannot run here; these check what
their workers do in the one process a test has.
"""

import io
import os
import re
import struct
import sys
import pytest
import torch

from detectron2.utils import comm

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


def assert_record(record, k):
    assert set(record) == {"a", "b"}
    assert record["a"].dtype == torch.float32
    assert record["b"].dtype == torch.int32
    assert tuple(record["a"].shape) == (1, 2)
    assert tuple(record["b"].shape) == (2,)
    assert record["a"].tolist() == [[k + 0.5, k + 1.25]]
    assert record["b"].tolist() == [10 * k + 3, 10 * k + 4]


NOT_READ = "Expected data size 16 B could not be read: got 0 B"


def worker_schema():
    return {
        "tf": SizeData(dtype="float32", shape=(112, 112)),
        "ti": SizeData(dtype="int32", shape=(4, 64, 64)),
    }


def worker_put_records(storage, count):
    world_size = comm.get_world_size()
    rank = comm.get_rank()
    for i in range(count):
        data_elt = {
            "tf": torch.ones((112, 112), dtype=torch.float32) * (rank + i * world_size + 1),
            "ti": torch.ones((4, 64, 64), dtype=torch.int32) * (rank + i * world_size + 1),
        }
        assert storage.put(data_elt) == i


def worker_check_records(multi_storage, count):
    world_size = comm.get_world_size()
    rank = comm.get_rank()
    assert multi_storage is not None
    for i in range(count):
        record = multi_storage.get(rank, i)
        value = rank + i * world_size + 1
        assert set(record) == {"tf", "ti"}
        assert tuple(record["tf"].shape) == (112, 112)
        assert tuple(record["ti"].shape) == (4, 64, 64)
        assert record["tf"].dtype == torch.float32
        assert record["ti"].dtype == torch.int32
        assert torch.equal(record["tf"], torch.full((112, 112), float(value)))
        assert torch.equal(record["ti"], torch.full((4, 64, 64), value, dtype=torch.int32))


def test_ram_worker_of_a_single_process():
    assert comm.get_world_size() == 1
    assert comm.get_rank() == 0
    storage = SingleProcessRamTensorStorage(worker_schema(), io.BytesIO())
    worker_put_records(storage, 3)
    comm.synchronize()
    multi_storage = storage_gather(storage)
    worker_check_records(multi_storage, 3)
    with pytest.raises(AssertionError, match="could not be read"):
        multi_storage.get(0, 3)


def test_file_worker_of_a_single_process(tmp_path):
    assert comm.get_world_size() == 1
    assert comm.get_rank() == 0
    path = str(tmp_path / "rank0.bin")
    storage = SingleProcessFileTensorStorage(worker_schema(), path, "wb")
    worker_put_records(storage, 3)
    comm.synchronize()
    multi_storage = storage_gather(storage)
    worker_check_records(multi_storage, 3)
    assert os.path.getsize(path) == 3 * (112 * 112 * 4 + 4 * 64 * 64 * 4)
    with pytest.raises(AssertionError, match="could not be read"):
        multi_storage.get(0, 3)


def test_ram_gather_gives_the_records_under_rank_zero():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    for k in (5, 2):
        storage.put(make_record(k))
    gathered = storage_gather(storage)
    assert gathered is not None
    assert_record(gathered.get(0, 1), 2)
    assert_record(gathered.get(0, 0), 5)
    with pytest.raises(AssertionError, match=re.escape(NOT_READ)):
        gathered.get(0, 2)
    with pytest.raises(KeyError):
        gathered.get(1, 0)


def test_ram_gather_with_explicit_destination_rank_zero():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    storage.put(make_record(3))
    gathered = storage_gather(storage, dst_rank=0)
    assert gathered is not None
    assert_record(gathered.get(0, 0), 3)
    gathered = storage_gather(storage, 0)
    assert_record(gathered.get(0, 0), 3)


def test_ram_gather_of_a_buffer_filled_elsewhere():
    buf = io.BytesIO(packed_record(4) + packed_record(7))
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    gathered = storage_gather(storage)
    assert_record(gathered.get(0, 0), 4)
    assert_record(gathered.get(0, 1), 7)
    # the gathered storage has the bytes, the buffer keeps them
    assert buf.getvalue() == packed_record(4) + packed_record(7)


def test_ram_gather_of_an_empty_storage():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    gathered = storage_gather(storage)
    assert gathered is not None
    with pytest.raises(AssertionError, match=re.escape(NOT_READ)):
        gathered.get(0, 0)


def test_ram_gather_is_a_snapshot_and_the_storage_goes_on():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    assert storage.put(make_record(0)) == 0
    assert storage.put(make_record(1)) == 1
    first = storage_gather(storage)
    # the storage still takes records after it was gathered, under the next id
    assert storage.put(make_record(2)) == 2
    assert buf.getvalue() == packed_record(0) + packed_record(1) + packed_record(2)
    assert_record(storage.get(2), 2)
    # what was gathered before does not see the new record
    with pytest.raises(AssertionError, match=re.escape(NOT_READ)):
        first.get(0, 2)
    assert_record(first.get(0, 1), 1)
    second = storage_gather(storage)
    for k in range(3):
        assert_record(second.get(0, k), k)


def test_gather_to_another_rank_gives_nothing_here(tmp_path):
    ram = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    ram.put(make_record(1))
    assert storage_gather(ram, dst_rank=1) is None
    assert storage_gather(ram, 3) is None
    # the storage is as it was
    assert_record(ram.get(0), 1)
    assert_record(storage_gather(ram).get(0, 0), 1)

    path = str(tmp_path / "other_rank.bin")
    on_disk = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    on_disk.put(make_record(2))
    assert storage_gather(on_disk, dst_rank=1) is None
    # the file was closed all the same: its records are complete
    with open(path, "rb") as stream:
        assert stream.read() == packed_record(2)


def test_file_gather_gives_the_records_under_rank_zero(tmp_path):
    path = str(tmp_path / "gathered.bin")
    storage = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    for k in (8, 1, 6):
        storage.put(make_record(k))
    gathered = storage_gather(storage)
    assert gathered is not None
    assert_record(gathered.get(0, 2), 6)
    assert_record(gathered.get(0, 0), 8)
    assert_record(gathered.get(0, 1), 1)
    with pytest.raises(AssertionError, match=re.escape(NOT_READ)):
        gathered.get(0, 3)
    with pytest.raises(KeyError):
        gathered.get(1, 0)
    with open(path, "rb") as stream:
        assert stream.read() == packed_record(8) + packed_record(1) + packed_record(6)


def test_file_storage_takes_no_record_after_it_was_gathered(tmp_path):
    path = str(tmp_path / "closed.bin")
    storage = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    assert storage.put(make_record(0)) == 0
    gathered = storage_gather(storage)
    with pytest.raises(ValueError):
        storage.put(make_record(1))
    # the file and what was gathered are as before
    with open(path, "rb") as stream:
        assert stream.read() == packed_record(0)
    assert_record(gathered.get(0, 0), 0)


def test_file_gather_of_a_storage_in_read_mode(tmp_path):
    path = tmp_path / "existing.bin"
    path.write_bytes(packed_record(3) + packed_record(9))
    storage = SingleProcessFileTensorStorage(make_schema(), str(path), "rb")
    assert_record(storage.get(1), 9)
    gathered = storage_gather(storage)
    assert_record(gathered.get(0, 0), 3)
    assert_record(gathered.get(0, 1), 9)


@pytest.mark.parametrize("unsupported, shown", [("abc", "abc"), (None, "None"), (12, "12")])
def test_gather_rejects_what_is_no_ram_or_file_storage(unsupported, shown):
    message = f"Unsupported storage for gather operation: {shown}"
    with pytest.raises(Exception, match=re.escape(message) + "$"):
        storage_gather(unsupported)
