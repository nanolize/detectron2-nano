"""SingleProcessFileTensorStorage: records of fixed size kept in a file, written or read."""

import os
import re
import struct
import sys
import pytest
import torch

try:
    from densepose.evaluation.tensor_storage import (
        SingleProcessFileTensorStorage,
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
        SizeData,
        storage_gather,
    )


def make_schema():
    # deliberately not in alphabetical order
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
    # field "a" (two float32) before field "b" (two int32), in the machine's byte order
    return struct.pack("=2f", k + 0.5, k + 1.25) + struct.pack("=2i", 10 * k + 3, 10 * k + 4)


def assert_record(record, k):
    assert set(record) == {"a", "b"}
    assert record["a"].dtype == torch.float32
    assert record["b"].dtype == torch.int32
    assert tuple(record["a"].shape) == (1, 2)
    assert tuple(record["b"].shape) == (2,)
    assert record["a"].tolist() == [[k + 0.5, k + 1.25]]
    assert record["b"].tolist() == [10 * k + 3, 10 * k + 4]


def read_bytes(path):
    with open(path, "rb") as stream:
        return stream.read()


def test_read_mode_gets_records_of_an_existing_file(tmp_path):
    path = tmp_path / "records.bin"
    path.write_bytes(packed_record(4) + packed_record(7) + packed_record(1))
    storage = SingleProcessFileTensorStorage(make_schema(), str(path), "rb")
    assert storage.fpath == str(path)
    for position, k in ((1, 7), (2, 1), (0, 4), (1, 7)):
        assert_record(storage.get(position), k)
    # reading changes nothing of the file
    assert read_bytes(str(path)) == packed_record(4) + packed_record(7) + packed_record(1)


def test_write_mode_puts_records_into_the_file(tmp_path):
    path = str(tmp_path / "written.bin")
    storage = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    assert storage.fpath == path
    assert os.path.isfile(path)
    assert [storage.put(make_record(k)) for k in range(3)] == [0, 1, 2]
    # gathering closes the written file
    storage_gather(storage)
    assert read_bytes(path) == packed_record(0) + packed_record(1) + packed_record(2)


def test_written_file_is_read_back_by_a_storage_in_read_mode(tmp_path):
    path = str(tmp_path / "round_trip.bin")
    writer = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    for k in (6, 2, 9):
        writer.put(make_record(k))
    storage_gather(writer)
    reader = SingleProcessFileTensorStorage(make_schema(), path, "rb")
    assert_record(reader.get(2), 9)
    assert_record(reader.get(0), 6)
    assert_record(reader.get(1), 2)


def test_write_mode_replaces_an_existing_file(tmp_path):
    path = tmp_path / "old.bin"
    path.write_bytes(b"\xff" * 100)
    storage = SingleProcessFileTensorStorage(make_schema(), str(path), "wb")
    assert storage.put(make_record(1)) == 0
    storage_gather(storage)
    assert read_bytes(str(path)) == packed_record(1)


def test_write_mode_without_records_leaves_an_empty_file(tmp_path):
    path = str(tmp_path / "empty.bin")
    storage = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    storage_gather(storage)
    assert read_bytes(path) == b""
    reader = SingleProcessFileTensorStorage(make_schema(), path, "rb")
    message = "Expected data size 16 B could not be read: got 0 B"
    with pytest.raises(AssertionError, match=re.escape(message)):
        reader.get(0)


def test_read_mode_rejects_record_past_the_end(tmp_path):
    path = tmp_path / "short.bin"
    path.write_bytes(packed_record(3) + packed_record(8)[:5])
    storage = SingleProcessFileTensorStorage(make_schema(), str(path), "rb")
    assert_record(storage.get(0), 3)
    with pytest.raises(
        AssertionError,
        match=re.escape("Expected data size 16 B could not be read: got 5 B"),
    ):
        storage.get(1)
    with pytest.raises(
        AssertionError,
        match=re.escape("Expected data size 16 B could not be read: got 0 B"),
    ):
        storage.get(2)
    assert_record(storage.get(0), 3)


def test_write_mode_rejects_wrong_shape(tmp_path):
    path = str(tmp_path / "wrong_shape.bin")
    storage = SingleProcessFileTensorStorage(make_schema(), path, "wb")
    data = make_record(0)
    data["a"] = torch.zeros((2, 1), dtype=torch.float32)
    message = "Mismatched tensor shapes for field 'a': expected (1, 2), got torch.Size([2, 1])"
    with pytest.raises(AssertionError, match=re.escape(message)):
        storage.put(data)
    assert storage.put(make_record(4)) == 0
    storage_gather(storage)
    assert read_bytes(path) == packed_record(4)


@pytest.mark.parametrize("mode", ["w", "r", "a", ""])
def test_text_modes_are_rejected(tmp_path, mode):
    path = str(tmp_path / "text.bin")
    message = f"Tensor storage should be opened in binary mode, got '{mode}'"
    with pytest.raises(AssertionError, match=re.escape(message)):
        SingleProcessFileTensorStorage(make_schema(), path, mode)
    assert not os.path.exists(path)


@pytest.mark.parametrize("mode", ["ab", "b", "xb"])
def test_binary_modes_other_than_read_and_write_are_rejected(tmp_path, mode):
    path = str(tmp_path / "other.bin")
    message = f"Unsupported file mode {mode}, supported modes: rb, wb"
    with pytest.raises(ValueError, match=re.escape(message)):
        SingleProcessFileTensorStorage(make_schema(), path, mode)
    assert not os.path.exists(path)


def test_read_mode_needs_an_existing_file(tmp_path):
    path = str(tmp_path / "missing.bin")
    with pytest.raises(FileNotFoundError):
        SingleProcessFileTensorStorage(make_schema(), path, "rb")
    assert not os.path.exists(path)
