# Inputs at the edges of ImageList that the tests leave open; each function gives one input.
import torch

from detectron2.structures import ImageList


def show(images):
    sizes = [[int(v) for v in size] for size in images.image_sizes]
    return [
        len(images),
        sizes,
        list(images.tensor.shape),
        str(images.tensor.dtype),
        images.tensor.tolist(),
    ]


def image(height, width, start=1):
    count = height * width
    return torch.arange(start, start + count, dtype=torch.float32, device="cpu").reshape(
        height, width
    )


def scenario_three_images_of_different_sizes():
    return show(ImageList.from_tensors([image(1, 3), image(2, 1, 10), image(2, 2, 20)]))


def scenario_three_images_divisibility_three_pad_minus_two():
    tensors = [image(1, 3), image(2, 1, 10), image(2, 2, 20)]
    return show(ImageList.from_tensors(tensors, 3, pad_value=-2.0))


def scenario_single_image_already_divisible():
    return show(ImageList.from_tensors([image(2, 4)], 2, pad_value=9.0))


def scenario_single_image_divisibility_larger_than_image():
    return show(ImageList.from_tensors([image(1, 2)], 4, pad_value=0.5))


def scenario_negative_size_divisibility():
    return show(ImageList.from_tensors([image(1, 3), image(2, 1, 10)], -4))


def scenario_two_leading_dimensions():
    first = torch.arange(8, dtype=torch.float32, device="cpu").reshape(2, 2, 1, 2)
    second = torch.arange(8, dtype=torch.float32, device="cpu").reshape(2, 2, 2, 1) + 10
    return show(ImageList.from_tensors([first, second], pad_value=-1.0))


def scenario_uint8_images_padded_with_255():
    first = torch.tensor([[1, 2, 3]], dtype=torch.uint8, device="cpu")
    second = torch.tensor([[4], [5]], dtype=torch.uint8, device="cpu")
    return show(ImageList.from_tensors([first, second], pad_value=255))


def scenario_bool_images_padded_with_true():
    first = torch.tensor([[False, False]], device="cpu")
    second = torch.tensor([[False], [False]], device="cpu")
    return show(ImageList.from_tensors([first, second], pad_value=True))


def scenario_image_of_zero_height_with_another():
    empty = torch.zeros(0, 2, dtype=torch.float32, device="cpu")
    return show(ImageList.from_tensors([empty, image(1, 1)], pad_value=3.0))


def scenario_single_image_of_zero_size():
    empty = torch.zeros(0, 0, dtype=torch.float32, device="cpu")
    return show(ImageList.from_tensors([empty], 2, pad_value=3.0))


def scenario_square_size_with_divisibility_argument():
    tensors = [image(1, 2), image(2, 1, 10)]
    return show(ImageList.from_tensors(tensors, 2, 1.5, {"square_size": 3}))


def scenario_square_size_negative():
    tensors = [image(1, 2), image(2, 1, 10)]
    return show(ImageList.from_tensors(tensors, padding_constraints={"square_size": -5}))


def scenario_constraints_divisibility_one():
    tensors = [image(1, 2), image(2, 1, 10)]
    return show(ImageList.from_tensors(tensors, 4, padding_constraints={"size_divisibility": 1}))


def scenario_constraints_with_unknown_key():
    tensors = [image(1, 2), image(2, 1, 10)]
    return show(ImageList.from_tensors(tensors, padding_constraints={"other": 8}))


def scenario_from_tensors_empty_tuple():
    return ImageList.from_tensors(())


def scenario_from_tensors_list_holding_a_list():
    return ImageList.from_tensors([image(1, 2), [[1.0, 2.0]]])


def scenario_from_tensors_different_channel_counts():
    first = torch.zeros(1, 2, 2, device="cpu")
    second = torch.zeros(3, 2, 2, device="cpu")
    return ImageList.from_tensors([first, second])


def scenario_from_tensors_dict_of_tensors():
    return ImageList.from_tensors({"a": image(1, 2)})


def scenario_from_tensors_result_of_from_tensors_split_again():
    images = ImageList.from_tensors([image(1, 3), image(2, 1, 10)], 2, pad_value=-1.0)
    again = ImageList.from_tensors([images[0], images[1]], 4, pad_value=7.0)
    return show(again)


def scenario_getitem_each_image_after_padding():
    images = ImageList.from_tensors([image(1, 3), image(2, 1, 10)], 4, pad_value=-1.0)
    return [images[0].tolist(), images[1].tolist(), images[-1].tolist(), images[-2].tolist()]


def scenario_getitem_with_sizes_smaller_than_tensor():
    tensor = torch.arange(36, device="cpu").reshape(2, 2, 3, 3)
    images = ImageList(tensor, [(1, 2), (3, 0)])
    return [images[0].tolist(), list(images[1].shape), len(images)]


def scenario_len_follows_image_sizes_not_tensor():
    tensor = torch.zeros(3, 2, 2, device="cpu")
    return [len(ImageList(tensor, [(2, 2)])), len(ImageList(tensor, []))]


def scenario_to_int_then_to_float():
    images = ImageList.from_tensors([image(1, 2), image(2, 1, 10)], pad_value=0.5)
    as_int = images.to(torch.int64)
    as_float = as_int.to(torch.float32)
    return [show(as_int), show(as_float), str(images.tensor.dtype)]


def scenario_device_shown_as_text():
    images = ImageList.from_tensors([image(1, 2)])
    return [str(images.device), str(images.to("cpu").device), images.device.type]
