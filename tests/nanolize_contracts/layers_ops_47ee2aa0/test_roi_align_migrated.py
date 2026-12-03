# Migrated from tests/layers/test_roi_align.py (ROIAlignTest), CPU part.
import numpy as np
import cv2
import torch

from detectron2.layers.roi_align import ROIAlign


def simple_roialign(img, box, resolution, sampling_ratio=0, aligned=True):
    """
    RoiAlign with scale 1.0.
    """
    if isinstance(resolution, int):
        resolution = (resolution, resolution)
    op = ROIAlign(resolution, 1.0, sampling_ratio, aligned=aligned)
    input = torch.from_numpy(img[None, None, :, :].astype("float32"))

    rois = [0] + list(box)
    rois = torch.from_numpy(np.asarray(rois)[None, :].astype("float32"))
    output = op.forward(input, rois)
    return output[0, 0]


def test_forward_output():
    input = np.arange(25).reshape(5, 5).astype("float32")

    output = simple_roialign(input, [1, 1, 3, 3], (4, 4), aligned=False)
    output_correct = simple_roialign(input, [1, 1, 3, 3], (4, 4), aligned=True)

    # without correction:
    old_results = [
        [7.5, 8, 8.5, 9],
        [10, 10.5, 11, 11.5],
        [12.5, 13, 13.5, 14],
        [15, 15.5, 16, 16.5],
    ]

    # with 0.5 correction:
    correct_results = [
        [4.5, 5.0, 5.5, 6.0],
        [7.0, 7.5, 8.0, 8.5],
        [9.5, 10.0, 10.5, 11.0],
        [12.0, 12.5, 13.0, 13.5],
    ]
    # This is an upsampled version of [[6, 7], [11, 12]]

    assert np.allclose(output.flatten(), np.asarray(old_results).flatten())
    assert np.allclose(output_correct.flatten(), np.asarray(correct_results).flatten())


def test_resize():
    H, W = 30, 30
    input = np.random.rand(H, W).astype("float32") * 100
    box = [10, 10, 20, 20]
    output = simple_roialign(input, box, (5, 5), aligned=True)

    input2x = cv2.resize(input, (W // 2, H // 2), interpolation=cv2.INTER_LINEAR)
    box2x = [x / 2 for x in box]
    output2x = simple_roialign(input2x, box2x, (5, 5), aligned=True)
    diff = np.abs(output2x - output)
    assert diff.max() < 1e-4


def test_empty_box():
    img = np.random.rand(5, 5)
    box = [3, 4, 5, 4]
    o = simple_roialign(img, box, 7)
    assert o.shape == (7, 7)
    assert (o == 0).all()


def test_empty_batch():
    input = torch.zeros(0, 3, 10, 10, dtype=torch.float32)
    rois = torch.zeros(0, 5, dtype=torch.float32)
    op = ROIAlign((7, 7), 1.0, 0, aligned=True)
    output = op.forward(input, rois)
    assert output.shape == (0, 3, 7, 7)
