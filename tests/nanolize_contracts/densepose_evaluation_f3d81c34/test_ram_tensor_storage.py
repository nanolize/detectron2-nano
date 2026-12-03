"""SingleProcessRamTensorStorage and SizeData: records of fixed size kept in a memory buffer."""

import io
import os
import re
import struct
import sys
import pytest
import torch

try:
    from densepose.evaluation.tensor_storage import SingleProcessRamTensorStorage, SizeData
except ModuleNotFoundError as error:
    # DensePose is not installed: it is used from its project directory.
    if error.name != "densepose":
        raise
    sys.path.insert(0, os.path.join(os.getcwd(), "projects", "DensePose"))
    from densepose.evaluation.tensor_storage import SingleProcessRamTensorStorage, SizeData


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


def test_size_data_fields_equality_and_repr():
    positional = SizeData("float32", (2, 3))
    keyword = SizeData(dtype="float32", shape=(2, 3))
    assert positional.dtype == "float32"
    assert positional.shape == (2, 3)
    assert positional == keyword
    assert positional != SizeData(dtype="int32", shape=(2, 3))
    assert positional != SizeData(dtype="float32", shape=(3, 2))
    assert repr(keyword) == "SizeData(dtype='float32', shape=(2, 3))"
    with pytest.raises(TypeError):
        SizeData("float32")
    # a schema of such values is what a storage is made from
    storage = SingleProcessRamTensorStorage({"x": positional}, io.BytesIO())
    values = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert storage.put({"x": values}) == 0
    assert storage.get(0)["x"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]


def test_put_returns_consecutive_ids_and_get_reads_any_record():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    assert [storage.put(make_record(k)) for k in range(3)] == [0, 1, 2]
    # any order, and the same record more than once
    for k in (2, 0, 1, 1, 0, 2):
        assert_record(storage.get(k), k)


def test_buffer_holds_fields_in_sorted_name_order_as_raw_bytes():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    assert buf.getvalue() == b""
    storage.put(make_record(0))
    assert buf.getvalue() == packed_record(0)
    storage.put(make_record(1))
    assert buf.getvalue() == packed_record(0) + packed_record(1)
    assert len(buf.getvalue()) == 2 * 16


def test_get_reads_records_of_a_buffer_filled_elsewhere():
    buf = io.BytesIO(packed_record(4) + packed_record(7) + packed_record(1))
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    assert_record(storage.get(1), 7)
    assert_record(storage.get(2), 1)
    assert_record(storage.get(0), 4)


@pytest.mark.parametrize(
    "dtype, torch_dtype, values",
    [
        ("uint8", torch.uint8, [0, 1, 255]),
        ("int16", torch.int16, [-32768, 0, 32767]),
        ("int64", torch.int64, [-(2**63), 0, 2**63 - 1]),
        ("float16", torch.float16, [-0.5, 0.0, 2.0]),
        ("float64", torch.float64, [-1.5, 0.1, 1e300]),
        ("bool", torch.bool, [True, False, True]),
    ],
)
def test_round_trip_keeps_dtype_and_values(dtype, torch_dtype, values):
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage({"t": SizeData(dtype=dtype, shape=(3,))}, buf)
    assert storage.put({"t": torch.tensor(values, dtype=torch_dtype)}) == 0
    assert len(buf.getvalue()) == 3 * torch.tensor([], dtype=torch_dtype).element_size()
    record = storage.get(0)
    assert set(record) == {"t"}
    assert record["t"].dtype == torch_dtype
    assert tuple(record["t"].shape) == (3,)
    assert record["t"].tolist() == values


def test_single_element_field():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage({"one": SizeData(dtype="int32", shape=(1,))}, buf)
    assert storage.put({"one": torch.tensor([-7], dtype=torch.int32)}) == 0
    assert storage.put({"one": torch.tensor([9], dtype=torch.int32)}) == 1
    assert buf.getvalue() == struct.pack("=2i", -7, 9)
    assert storage.get(1)["one"].tolist() == [9]
    assert storage.get(0)["one"].tolist() == [-7]


def test_multi_dimensional_field_is_stored_row_major():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage({"t": SizeData(dtype="int32", shape=(2, 3, 4))}, buf)
    values = torch.arange(24, dtype=torch.int32).reshape(2, 3, 4)
    assert storage.put({"t": values}) == 0
    assert buf.getvalue() == struct.pack("=24i", *range(24))
    record = storage.get(0)
    assert tuple(record["t"].shape) == (2, 3, 4)
    assert record["t"].tolist() == values.tolist()


def test_non_contiguous_tensor_is_stored_as_it_reads():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage({"t": SizeData(dtype="int32", shape=(3, 2))}, buf)
    transposed = torch.arange(6, dtype=torch.int32).reshape(2, 3).t()
    assert not transposed.is_contiguous()
    assert storage.put({"t": transposed}) == 0
    assert buf.getvalue() == struct.pack("=6i", 0, 3, 1, 4, 2, 5)
    assert storage.get(0)["t"].tolist() == [[0, 3], [1, 4], [2, 5]]


def test_keys_outside_the_schema_are_not_stored():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    data = make_record(2)
    data["extra"] = torch.ones((5, 5), dtype=torch.float64)
    assert storage.put(data) == 0
    assert buf.getvalue() == packed_record(2)
    assert_record(storage.get(0), 2)


def test_empty_schema_stores_empty_records():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage({}, buf)
    assert storage.put({}) == 0
    assert storage.put({}) == 1
    assert buf.getvalue() == b""
    assert storage.get(0) == {}
    assert storage.get(1) == {}


def test_put_rejects_missing_field():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    with pytest.raises(AssertionError, match=re.escape("Field 'a' not present in data")):
        storage.put({"b": torch.tensor([1, 2], dtype=torch.int32)})
    assert buf.getvalue() == b""


def test_put_rejects_wrong_shape():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    data = make_record(0)
    data["a"] = torch.tensor([0.5, 1.25], dtype=torch.float32)
    message = "Mismatched tensor shapes for field 'a': expected (1, 2), got torch.Size([2])"
    with pytest.raises(AssertionError, match=re.escape(message)):
        storage.put(data)
    assert buf.getvalue() == b""


def test_put_rejects_tensor_of_other_element_size():
    buf = io.BytesIO()
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    data = make_record(0)
    data["a"] = data["a"].to(dtype=torch.float64)
    message = "Expected field a to be of size 8 B, got 16 B"
    with pytest.raises(AssertionError, match=re.escape(message)):
        storage.put(data)
    assert buf.getvalue() == b""


def test_rejected_put_takes_no_record_id():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    assert storage.put(make_record(5)) == 0
    with pytest.raises(AssertionError):
        storage.put({"b": torch.tensor([1, 2], dtype=torch.int32)})
    with pytest.raises(AssertionError):
        storage.put({"a": torch.zeros((2, 1), dtype=torch.float32), "b": make_record(0)["b"]})
    assert storage.put(make_record(6)) == 1
    assert_record(storage.get(0), 5)
    assert_record(storage.get(1), 6)


def test_get_rejects_record_that_was_never_stored():
    storage = SingleProcessRamTensorStorage(make_schema(), io.BytesIO())
    message = "Expected data size 16 B could not be read: got 0 B"
    with pytest.raises(AssertionError, match=re.escape(message)):
        storage.get(0)
    storage.put(make_record(0))
    assert_record(storage.get(0), 0)
    with pytest.raises(AssertionError, match=re.escape(message)):
        storage.get(1)
    # the failed reads change nothing of what is stored
    assert_record(storage.get(0), 0)


def test_get_rejects_truncated_record():
    buf = io.BytesIO(packed_record(3) + packed_record(8)[:5])
    storage = SingleProcessRamTensorStorage(make_schema(), buf)
    assert_record(storage.get(0), 3)
    message = "Expected data size 16 B could not be read: got 5 B"
    with pytest.raises(AssertionError, match=re.escape(message)):
        storage.get(1)
