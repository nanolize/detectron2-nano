import pytest
import torch

from detectron2.modeling.backbone.utils import (
    PatchEmbed,
    add_decomposed_rel_pos,
    get_abs_pos,
    window_partition,
    window_unpartition,
)


def test_window_partition_exact_windows_without_padding():
    x = torch.arange(16.0).reshape(1, 4, 4, 1)
    windows, pad_hw = window_partition(x, 2)
    assert tuple(pad_hw) == (4, 4)
    assert tuple(windows.shape) == (4, 2, 2, 1)
    # windows are ordered row by row, each window keeps its own row-major layout
    expected = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
    assert windows.flatten().tolist() == [float(v) for v in expected]


def test_window_partition_pads_bottom_and_right_with_zeros():
    x = torch.arange(1.0, 16.0).reshape(1, 3, 5, 1)
    windows, pad_hw = window_partition(x, 2)
    assert tuple(pad_hw) == (4, 6)
    assert tuple(windows.shape) == (6, 2, 2, 1)
    expected = [1, 2, 6, 7, 3, 4, 8, 9, 5, 0, 10, 0, 11, 12, 0, 0, 13, 14, 0, 0, 15, 0, 0, 0]
    assert windows.flatten().tolist() == [float(v) for v in expected]


def test_window_partition_window_equal_and_larger_than_input():
    x = torch.arange(18.0).reshape(1, 3, 3, 2)
    same, pad_same = window_partition(x, 3)
    assert tuple(pad_same) == (3, 3)
    assert tuple(same.shape) == (1, 3, 3, 2)
    assert torch.equal(same, x)

    larger, pad_larger = window_partition(x, 7)
    assert tuple(pad_larger) == (7, 7)
    assert tuple(larger.shape) == (1, 7, 7, 2)
    assert torch.equal(larger[:, :3, :3, :], x)
    assert larger.sum().item() == x.sum().item()


def test_window_partition_keeps_batch_and_channels():
    x = torch.arange(2 * 4 * 6 * 3, dtype=torch.float32).reshape(2, 4, 6, 3)
    windows, pad_hw = window_partition(x, 2)
    assert tuple(pad_hw) == (4, 6)
    assert tuple(windows.shape) == (12, 2, 2, 3)
    # first window of the second image is its top-left 2x2 block
    assert torch.equal(windows[6], x[1, :2, :2, :])
    # last window of the first image is its bottom-right 2x2 block
    assert torch.equal(windows[5], x[0, 2:, 4:, :])


@pytest.mark.parametrize(
    "shape,window_size",
    [((1, 4, 4, 1), 2), ((1, 3, 5, 1), 2), ((2, 5, 7, 3), 3), ((1, 3, 3, 2), 7), ((2, 1, 1, 1), 1)],
)
def test_window_unpartition_inverts_partition(shape, window_size):
    n = 1
    for s in shape:
        n *= s
    x = torch.arange(1.0, n + 1.0).reshape(shape)
    windows, pad_hw = window_partition(x, window_size)
    restored = window_unpartition(windows, window_size, pad_hw, (shape[1], shape[2]))
    assert tuple(restored.shape) == shape
    assert torch.equal(restored, x)


def test_window_unpartition_exact_values_and_cropping():
    windows = torch.arange(16.0).reshape(4, 2, 2, 1)
    full = window_unpartition(windows, 2, (4, 4), (4, 4))
    assert tuple(full.shape) == (1, 4, 4, 1)
    assert full.flatten().tolist() == [
        float(v) for v in [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
    ]
    cropped = window_unpartition(windows, 2, (4, 4), (3, 2))
    assert tuple(cropped.shape) == (1, 3, 2, 1)
    assert cropped.flatten().tolist() == [0.0, 1.0, 2.0, 3.0, 8.0, 9.0]


def test_get_abs_pos_same_size_reshapes_and_drops_cls_token():
    abs_pos = torch.arange(10.0).reshape(1, 5, 2)
    out = get_abs_pos(abs_pos, True, (2, 2))
    assert out.tolist() == [[[[2.0, 3.0], [4.0, 5.0]], [[6.0, 7.0], [8.0, 9.0]]]]

    no_cls = torch.arange(8.0).reshape(1, 4, 2)
    out = get_abs_pos(no_cls, False, (2, 2))
    assert out.tolist() == [[[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]]]]


def test_get_abs_pos_bicubic_resize_values():
    abs_pos = torch.arange(9.0).reshape(1, 9, 1)
    out = get_abs_pos(abs_pos, False, (2, 4))
    assert tuple(out.shape) == (1, 2, 4, 1)
    expected = [
        0.50244140625,
        1.10400390625,
        2.04443359375,
        2.64599609375,
        5.35400390625,
        5.95556640625,
        6.89599609375,
        7.49755859375,
    ]
    assert out.flatten().tolist() == pytest.approx(expected, abs=1e-4)

    up = get_abs_pos(abs_pos, False, (6, 6))
    assert tuple(up.shape) == (1, 6, 6, 1)
    assert up.flatten()[:8].tolist() == pytest.approx(
        [-0.421875, -0.125, 0.3515625, 1.015625, 1.4921875, 1.7890625, 0.46875, 0.765625],
        abs=1e-4,
    )


def test_get_abs_pos_resize_with_cls_token_keeps_channels_last():
    abs_pos = torch.cat([torch.full((1, 1, 3), 100.0), torch.full((1, 16, 3), 0.5)], dim=1)
    out = get_abs_pos(abs_pos, True, (3, 5))
    assert tuple(out.shape) == (1, 3, 5, 3)
    # the cls embedding is removed, so a constant grid stays constant after resizing
    assert out.flatten().tolist() == pytest.approx([0.5] * 45, abs=1e-5)


def test_get_abs_pos_rejects_non_square_number_of_positions():
    with pytest.raises(AssertionError):
        get_abs_pos(torch.zeros(1, 8, 2), False, (2, 2))
    with pytest.raises(AssertionError):
        # 9 positions with a cls token leave 8 grid positions
        get_abs_pos(torch.zeros(1, 9, 2), True, (3, 3))


def test_add_decomposed_rel_pos_zero_embeddings_leave_attention_unchanged():
    attn = torch.arange(24.0).reshape(1, 6, 4)
    q = torch.arange(18.0).reshape(1, 6, 3)
    out = add_decomposed_rel_pos(attn, q, torch.zeros(5, 3), torch.zeros(3, 3), (3, 2), (2, 2))
    assert tuple(out.shape) == (1, 6, 4)
    assert torch.equal(out, attn)


def test_add_decomposed_rel_pos_exact_values_square():
    attn = torch.zeros(1, 4, 4)
    q = torch.ones(1, 4, 2)
    rel_pos_h = torch.arange(6.0).reshape(3, 2)
    rel_pos_w = torch.arange(6.0).reshape(3, 2) * 10
    out = add_decomposed_rel_pos(attn, q, rel_pos_h, rel_pos_w, (2, 2), (2, 2))
    assert out.tolist() == [
        [
            [55.0, 15.0, 51.0, 11.0],
            [95.0, 55.0, 91.0, 51.0],
            [59.0, 19.0, 55.0, 15.0],
            [99.0, 59.0, 95.0, 55.0],
        ]
    ]
    # the result is added on top of the given attention map
    shifted = add_decomposed_rel_pos(attn + 1.5, q, rel_pos_h, rel_pos_w, (2, 2), (2, 2))
    assert torch.equal(shifted, out + 1.5)


def test_add_decomposed_rel_pos_different_query_and_key_sizes():
    q = torch.ones(1, 4, 2)
    rel_pos_h = torch.arange(6.0).reshape(3, 2)
    rel_pos_w = torch.arange(6.0).reshape(3, 2) * 10
    out = add_decomposed_rel_pos(torch.zeros(1, 4, 2), q, rel_pos_h, rel_pos_w, (2, 2), (1, 2))
    assert out.tolist() == [[[51.0, 11.0], [91.0, 51.0], [55.0, 15.0], [95.0, 55.0]]]

    out = add_decomposed_rel_pos(
        torch.zeros(1, 2, 8),
        torch.ones(1, 2, 2),
        torch.arange(14.0).reshape(7, 2),
        rel_pos_w,
        (1, 2),
        (4, 2),
    )
    assert out.tolist() == [
        [
            [63.0, 23.0, 59.0, 19.0, 55.0, 15.0, 51.0, 11.0],
            [103.0, 63.0, 99.0, 59.0, 95.0, 55.0, 91.0, 51.0],
        ]
    ]


def test_add_decomposed_rel_pos_interpolates_embeddings_of_other_length():
    q = torch.ones(1, 4, 2)
    rel_pos_h = torch.arange(10.0).reshape(5, 2)
    rel_pos_w = torch.arange(6.0).reshape(3, 2) * 10
    out = add_decomposed_rel_pos(torch.zeros(1, 4, 4), q, rel_pos_h, rel_pos_w, (2, 2), (2, 2))
    expected = [
        [59.0, 19.0, 52.333332, 12.333333],
        [99.0, 59.0, 92.333336, 52.333332],
        [65.666664, 25.666666, 59.0, 19.0],
        [105.666664, 65.666664, 99.0, 59.0],
    ]
    assert tuple(out.shape) == (1, 4, 4)
    for row, expected_row in zip(out[0].tolist(), expected):
        assert row == pytest.approx(expected_row, abs=1e-3)


def test_patch_embed_default_configuration():
    embed = PatchEmbed()
    assert isinstance(embed, torch.nn.Module)
    shapes = {name: tuple(p.shape) for name, p in embed.named_parameters()}
    assert shapes == {"proj.weight": (768, 3, 16, 16), "proj.bias": (768,)}
    out = embed(torch.zeros(2, 3, 32, 48))
    # channels-last output: (B, H / 16, W / 16, embed_dim)
    assert tuple(out.shape) == (2, 2, 3, 768)


def test_patch_embed_projects_patches_and_moves_channels_last():
    embed = PatchEmbed(kernel_size=(2, 2), stride=(2, 2), in_chans=1, embed_dim=2)
    with torch.no_grad():
        params = dict(embed.named_parameters())
        params["proj.weight"].copy_(
            torch.tensor([[[[1.0, 1.0], [1.0, 1.0]]], [[[1.0, 0.0], [0.0, 0.0]]]])
        )
        params["proj.bias"].copy_(torch.tensor([0.5, -1.0]))
        out = embed(torch.arange(16.0).reshape(1, 1, 4, 4))
    assert tuple(out.shape) == (1, 2, 2, 2)
    # channel 0: patch sum + 0.5, channel 1: top-left pixel of the patch - 1
    assert out.tolist() == [
        [[[10.5, -1.0], [18.5, 1.0]], [[42.5, 7.0], [50.5, 9.0]]],
    ]


def test_patch_embed_padding_and_overlapping_stride():
    embed = PatchEmbed(kernel_size=(7, 7), stride=(4, 4), padding=(3, 3), in_chans=3, embed_dim=5)
    out = embed(torch.zeros(1, 3, 32, 20))
    assert tuple(out.shape) == (1, 8, 5, 5)
    with torch.no_grad():
        bias = dict(embed.named_parameters())["proj.bias"]
        # a zero image yields the projection bias at every position
        assert torch.allclose(out, bias.expand(1, 8, 5, 5), atol=1e-6)

    no_pad = PatchEmbed(kernel_size=(3, 3), stride=(2, 2), in_chans=1, embed_dim=1)
    with torch.no_grad():
        params = dict(no_pad.named_parameters())
        params["proj.weight"].fill_(1.0)
        params["proj.bias"].fill_(0.0)
        out = no_pad(torch.ones(1, 1, 5, 7))
    assert out.tolist() == [[[[9.0], [9.0], [9.0]], [[9.0], [9.0], [9.0]]]]
