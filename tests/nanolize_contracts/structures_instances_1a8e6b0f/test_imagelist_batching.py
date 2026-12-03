# ImageList: padded batching of images with from_tensors, and access to the batch.
import pytest
import torch

from detectron2.structures import ImageList


def chw_images():
    first = torch.arange(6, dtype=torch.float32, device="cpu").reshape(1, 2, 3)
    second = torch.arange(6, dtype=torch.float32, device="cpu").reshape(1, 3, 2) + 10
    return first, second


def test_from_tensors_pads_to_common_size_with_zeros():
    first, second = chw_images()
    images = ImageList.from_tensors([first, second])
    assert isinstance(images, ImageList)
    assert len(images) == 2
    assert images.image_sizes == [(2, 3), (3, 2)]
    expected = torch.tensor(
        [
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [0.0, 0.0, 0.0]]],
            [[[10.0, 11.0, 0.0], [12.0, 13.0, 0.0], [14.0, 15.0, 0.0]]],
        ]
    )
    assert tuple(images.tensor.shape) == (2, 1, 3, 3)
    assert images.tensor.dtype == torch.float32
    assert torch.equal(images.tensor, expected)


def test_getitem_gives_each_image_in_its_original_size():
    first, second = chw_images()
    images = ImageList.from_tensors([first, second], 4, pad_value=-1.0)
    assert tuple(images[0].shape) == (1, 2, 3)
    assert tuple(images[1].shape) == (1, 3, 2)
    assert torch.equal(images[0], first)
    assert torch.equal(images[1], second)
    assert torch.equal(images[-1], second)


def test_from_tensors_pads_with_pad_value_up_to_divisible_size():
    first, second = chw_images()
    images = ImageList.from_tensors([first, second], 4, pad_value=-1.0)
    expected = torch.tensor(
        [
            [
                [
                    [0.0, 1.0, 2.0, -1.0],
                    [3.0, 4.0, 5.0, -1.0],
                    [-1.0, -1.0, -1.0, -1.0],
                    [-1.0, -1.0, -1.0, -1.0],
                ]
            ],
            [
                [
                    [10.0, 11.0, -1.0, -1.0],
                    [12.0, 13.0, -1.0, -1.0],
                    [14.0, 15.0, -1.0, -1.0],
                    [-1.0, -1.0, -1.0, -1.0],
                ]
            ],
        ]
    )
    assert torch.equal(images.tensor, expected)
    assert images.image_sizes == [(2, 3), (3, 2)]


@pytest.mark.parametrize(
    "divisibility, single_shape, pair_shape",
    [
        (0, (1, 1, 2, 3), (2, 1, 3, 3)),
        (1, (1, 1, 2, 3), (2, 1, 3, 3)),
        (2, (1, 1, 2, 4), (2, 1, 4, 4)),
        (3, (1, 1, 3, 3), (2, 1, 3, 3)),
        (4, (1, 1, 4, 4), (2, 1, 4, 4)),
        (5, (1, 1, 5, 5), (2, 1, 5, 5)),
    ],
)
def test_size_divisibility_rounds_height_and_width_up(divisibility, single_shape, pair_shape):
    first, second = chw_images()
    single = ImageList.from_tensors([first], divisibility)
    assert tuple(single.tensor.shape) == single_shape
    assert single.image_sizes == [(2, 3)]
    assert torch.equal(single[0], first)
    pair = ImageList.from_tensors([first, second], size_divisibility=divisibility)
    assert tuple(pair.tensor.shape) == pair_shape
    assert pair.image_sizes == [(2, 3), (3, 2)]
    assert torch.equal(pair[0], first)
    assert torch.equal(pair[1], second)


def test_single_image_is_padded_at_the_bottom_and_right():
    image = torch.tensor([[1, 2], [3, 4]], device="cpu")
    images = ImageList.from_tensors([image], 3, pad_value=7)
    assert len(images) == 1
    assert images.image_sizes == [(2, 2)]
    assert images.tensor.dtype == torch.int64
    assert images.tensor.tolist() == [[[1, 2, 7], [3, 4, 7], [7, 7, 7]]]
    assert images[0].tolist() == [[1, 2], [3, 4]]


def test_images_without_channel_dimension_keep_dtype():
    big = torch.tensor([[1, 2], [3, 4]], device="cpu")
    small = torch.tensor([[5]], device="cpu")
    images = ImageList.from_tensors([big, small], 0, pad_value=7)
    assert images.tensor.dtype == torch.int64
    assert images.tensor.tolist() == [[[1, 2], [3, 4]], [[5, 7], [7, 7]]]
    assert images.image_sizes == [(2, 2), (1, 1)]
    assert images[1].tolist() == [[5]]


def test_images_of_equal_size_are_stacked_without_padding():
    first = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    second = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device="cpu")
    images = ImageList.from_tensors([first, second], pad_value=9.0)
    assert images.tensor.tolist() == [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    assert images.image_sizes == [(2, 2), (2, 2)]


def test_from_tensors_accepts_a_tuple_and_leaves_inputs_unchanged():
    first, second = chw_images()
    first_before = first.clone()
    second_before = second.clone()
    images = ImageList.from_tensors((first, second), 4, pad_value=5.0)
    assert tuple(images.tensor.shape) == (2, 1, 4, 4)
    images.tensor.fill_(-3.0)
    assert torch.equal(first, first_before)
    assert torch.equal(second, second_before)
    again = ImageList.from_tensors((first, second), 4, pad_value=5.0)
    assert torch.equal(again[0], first_before)
    assert torch.equal(again[1], second_before)
    assert again.tensor[0, 0, 3].tolist() == [5.0, 5.0, 5.0, 5.0]


@pytest.mark.parametrize(
    "divisibility, constraints, shape",
    [
        (0, {"square_size": 6}, (6, 6)),
        (0, {"square_size": 6, "size_divisibility": 4}, (8, 8)),
        (4, {"square_size": 5}, (8, 8)),
        (4, {"size_divisibility": 0}, (3, 3)),
        (0, {"size_divisibility": 4}, (4, 4)),
        (0, {"square_size": 0}, (3, 3)),
        (4, {}, (4, 4)),
        (4, None, (4, 4)),
    ],
)
def test_padding_constraints_set_square_size_and_override_divisibility(
    divisibility, constraints, shape
):
    first, second = chw_images()
    images = ImageList.from_tensors(
        [first, second], divisibility, pad_value=2.0, padding_constraints=constraints
    )
    assert tuple(images.tensor.shape) == (2, 1) + shape
    assert images.image_sizes == [(2, 3), (3, 2)]
    assert torch.equal(images[0], first)
    assert torch.equal(images[1], second)
    # everything outside the two images is the pad value
    total = images.tensor.sum().item()
    padded = 2 * shape[0] * shape[1] - 12
    assert total == first.sum().item() + second.sum().item() + 2.0 * padded


def test_padding_constraints_apply_to_a_single_image():
    first = chw_images()[0]
    images = ImageList.from_tensors([first], padding_constraints={"square_size": 4})
    assert tuple(images.tensor.shape) == (1, 1, 4, 4)
    assert images.tensor.tolist() == [
        [[[0.0, 1.0, 2.0, 0.0], [3.0, 4.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
    ]
    assert images.image_sizes == [(2, 3)]


def test_from_tensors_rejects_empty_and_wrong_inputs():
    first = chw_images()[0]
    with pytest.raises(AssertionError):
        ImageList.from_tensors([])
    with pytest.raises(AssertionError):
        ImageList.from_tensors(first)
    with pytest.raises(AssertionError):
        ImageList.from_tensors([first, [[1.0, 2.0]]])
    with pytest.raises(AssertionError):
        ImageList.from_tensors([first, torch.zeros(2, 2, 3)])


def test_constructor_keeps_sizes_and_getitem_crops():
    tensor = torch.arange(24, device="cpu").reshape(2, 3, 4)
    images = ImageList(tensor, [(2, 3), (3, 1)])
    assert len(images) == 2
    assert images.image_sizes == [(2, 3), (3, 1)]
    assert torch.equal(images.tensor, tensor)
    assert images[0].tolist() == [[0, 1, 2], [4, 5, 6]]
    assert images[1].tolist() == [[12], [16], [20]]
    assert images[-2].tolist() == [[0, 1, 2], [4, 5, 6]]


def test_len_counts_image_sizes():
    assert len(ImageList(torch.zeros(1, 2, 2), [(2, 2)])) == 1
    assert len(ImageList(torch.zeros(3, 1, 2, 2), [(2, 2), (1, 2), (2, 1)])) == 3
    assert len(ImageList(torch.zeros(0, 2, 2), [])) == 0


def test_to_converts_the_batch_and_keeps_sizes():
    first, second = chw_images()
    images = ImageList.from_tensors([first, second])
    converted = images.to(torch.float64)
    assert isinstance(converted, ImageList)
    assert converted.tensor.dtype == torch.float64
    assert converted.image_sizes == [(2, 3), (3, 2)]
    assert len(converted) == 2
    assert converted.tensor.tolist() == images.tensor.tolist()
    assert converted[1].tolist() == second.tolist()
    # the source keeps its type
    assert images.tensor.dtype == torch.float32
    by_keyword = images.to(device="cpu", dtype=torch.int32)
    assert by_keyword.tensor.dtype == torch.int32
    assert by_keyword[0].tolist() == [[[0, 1, 2], [3, 4, 5]]]


def test_device_is_the_device_of_the_batch():
    first, second = chw_images()
    images = ImageList.from_tensors([first, second])
    assert images.device == torch.device("cpu")
    assert images.to("cpu").device == torch.device("cpu")
    direct = ImageList(torch.zeros(1, 2, 2, device="cpu"), [(2, 2)])
    assert direct.device == torch.device("cpu")
