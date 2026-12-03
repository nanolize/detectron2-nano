# Migrated from tests/layers/test_deformable.py (DeformableTest), the tests that run on the CPU.
import numpy as np
import torch

from detectron2.layers import DeformConv, ModulatedDeformConv


def test_forward_output_on_cpu():
    device = torch.device("cpu")
    N, C, H, W = shape = 1, 1, 5, 5
    kernel_size = 3
    padding = 1

    inputs = torch.arange(np.prod(shape), dtype=torch.float32).reshape(*shape).to(device)

    offset_channels = kernel_size * kernel_size * 2
    offset = torch.full((N, offset_channels, H, W), 0.5, dtype=torch.float32).to(device)

    # Test DCN v1 on cpu
    deform = DeformConv(C, C, kernel_size=kernel_size, padding=padding).to(device)
    # all weights are one (the original test puts a parameter of ones in the weight's place)
    torch.nn.init.ones_(deform.weight)
    output = deform(inputs, offset)
    output = output.detach().cpu().numpy()
    deform_results = np.array(
        [
            [30, 41.25, 48.75, 45, 28.75],
            [62.25, 81, 90, 80.25, 50.25],
            [99.75, 126, 135, 117.75, 72.75],
            [105, 131.25, 138.75, 120, 73.75],
            [71.75, 89.25, 93.75, 80.75, 49.5],
        ]
    )
    assert np.allclose(output.flatten(), deform_results.flatten())


def test_repr():
    module = DeformConv(3, 10, kernel_size=3, padding=1, deformable_groups=2)
    correct_string = (
        "DeformConv(in_channels=3, out_channels=10, kernel_size=(3, 3), "
        "stride=(1, 1), padding=(1, 1), dilation=(1, 1), "
        "groups=1, deformable_groups=2, bias=False)"
    )
    assert repr(module) == correct_string

    module = ModulatedDeformConv(3, 10, kernel_size=3, padding=1, deformable_groups=2)
    correct_string = (
        "ModulatedDeformConv(in_channels=3, out_channels=10, kernel_size=(3, 3), "
        "stride=1, padding=1, dilation=1, groups=1, deformable_groups=2, bias=True)"
    )
    assert repr(module) == correct_string
