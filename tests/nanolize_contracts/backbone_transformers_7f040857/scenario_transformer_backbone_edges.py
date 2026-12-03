import warnings

import torch
import torch.nn as nn

from detectron2.modeling import SimpleFeaturePyramid, SwinTransformer, ViT, get_vit_lr_decay_rate
from detectron2.modeling.backbone.utils import (
    add_decomposed_rel_pos,
    get_abs_pos,
    window_partition,
    window_unpartition,
)


def quiet_vit(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ViT(img_size=32, patch_size=16, embed_dim=8, depth=1, num_heads=2, **kwargs)


def scenario_window_partition_window_size_one():
    windows, pad_hw = window_partition(torch.arange(6.0).reshape(1, 2, 3, 1), 1)
    return [list(windows.shape), list(pad_hw), windows.flatten().tolist()]


def scenario_window_partition_two_images_with_padding():
    windows, pad_hw = window_partition(torch.arange(1.0, 13.0).reshape(2, 2, 3, 1), 2)
    return [list(windows.shape), list(pad_hw), windows.flatten().tolist()]


def scenario_window_unpartition_two_images_cropped():
    windows = torch.arange(16.0).reshape(4, 2, 2, 1)
    out = window_unpartition(windows, 2, (2, 4), (2, 3))
    return [list(out.shape), out.flatten().tolist()]


def scenario_get_abs_pos_single_position_to_grid():
    out = get_abs_pos(torch.tensor([[[9.0, 1.0], [2.0, 4.0]]]), True, (2, 3))
    return [list(out.shape), [round(v, 4) for v in out.flatten().tolist()]]


def scenario_get_abs_pos_non_square_positions():
    return get_abs_pos(torch.zeros(1, 6, 2), False, (2, 3))


def scenario_add_decomposed_rel_pos_wide_query_narrow_key():
    out = add_decomposed_rel_pos(
        torch.zeros(1, 3, 1),
        torch.ones(1, 3, 2),
        torch.arange(2.0).reshape(1, 2),
        torch.arange(10.0).reshape(5, 2),
        (1, 3),
        (1, 1),
    )
    return [list(out.shape), [round(v, 4) for v in out.flatten().tolist()]]


def scenario_lr_decay_rate_block_index_not_a_number():
    return get_vit_lr_decay_rate("backbone.net.blocks.first.norm1.weight", 0.5, 2)


def scenario_lr_decay_rate_block_beyond_num_layers():
    return get_vit_lr_decay_rate("backbone.net.blocks.3.norm1.weight", 0.5, 2)


def scenario_lr_decay_rate_zero_layers_position_embedding():
    return get_vit_lr_decay_rate("backbone.net.pos_embed", 0.25, 0)


def scenario_pyramid_integer_scale_eight():
    return SimpleFeaturePyramid(quiet_vit(), "last_feat", 4, (8, 4))


def scenario_pyramid_strides_in_ascending_scale_order():
    return SimpleFeaturePyramid(quiet_vit(), "last_feat", 4, (0.5, 1.0))


def scenario_pyramid_net_is_not_a_backbone():
    return SimpleFeaturePyramid(nn.Identity(), "last_feat", 4, (1.0,))


def scenario_pyramid_square_pad_constraints():
    sfp = SimpleFeaturePyramid(quiet_vit(), "last_feat", 4, (2.0, 1.0, 0.5), square_pad=1024)
    return sorted(sfp.padding_constraints.items())


def scenario_pyramid_called_twice_same_input():
    sfp = SimpleFeaturePyramid(quiet_vit(), "last_feat", 4, (2.0, 1.0, 0.5)).eval()
    x = torch.ones(1, 3, 32, 64)
    with torch.no_grad():
        first = sfp(x)
        second = sfp(x)
    return [
        [name, list(first[name].shape), bool(torch.equal(first[name], second[name]))]
        for name in first
    ]


def scenario_swin_out_indices_beyond_number_of_stages():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SwinTransformer(embed_dim=8, depths=(1, 1), num_heads=(1, 2), window_size=2)


def scenario_swin_input_smaller_than_one_patch():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swin = SwinTransformer(
            embed_dim=8, depths=(1, 1), num_heads=(1, 2), window_size=2, out_indices=(0, 1)
        ).eval()
        with torch.no_grad():
            out = swin(torch.ones(1, 3, 2, 3))
    return [[name, list(t.shape)] for name, t in out.items()]


def scenario_swin_three_stage_output_shapes():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swin = SwinTransformer(
            embed_dim=4, depths=(1, 1, 1), num_heads=(1, 1, 2), window_size=3, out_indices=(0, 2)
        ).eval()
        with torch.no_grad():
            out = swin(torch.ones(2, 3, 24, 40))
    specs = swin.output_shape()
    return [[name, list(out[name].shape), specs[name].channels, specs[name].stride] for name in out]
