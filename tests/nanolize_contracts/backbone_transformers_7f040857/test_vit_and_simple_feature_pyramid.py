import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from detectron2.modeling import Backbone, SimpleFeaturePyramid, ViT, get_vit_lr_decay_rate


def fill_parameters(model):
    # deterministic weights that depend only on each parameter's own shape
    with torch.no_grad():
        for p in model.parameters():
            values = torch.sin(torch.arange(p.numel(), dtype=torch.float32) * 0.37 + 0.5) * 0.3
            p.copy_(values.reshape(p.shape))


def image(b, c, h, w):
    n = b * c * h * w
    return torch.cos(torch.arange(n, dtype=torch.float32) * 0.11).reshape(b, c, h, w)


def tiny_vit(**kwargs):
    args = dict(img_size=16, patch_size=4, embed_dim=8, depth=2, num_heads=2, pretrain_img_size=16)
    args.update(kwargs)
    return ViT(**args)


def stride16_vit():
    return ViT(img_size=32, patch_size=16, embed_dim=8, depth=1, num_heads=2, pretrain_img_size=32)


class MaxPoolTop(nn.Module):
    def __init__(self, in_feature, num_levels=1):
        super().__init__()
        self.in_feature = in_feature
        self.num_levels = num_levels

    def forward(self, x):
        results = []
        for _ in range(self.num_levels):
            x = F.max_pool2d(x, kernel_size=1, stride=2, padding=0)
            results.append(x)
        return results


def shapes(outputs):
    return {name: tuple(t.shape) for name, t in outputs.items()}


def spec(model):
    return {name: (s.channels, s.stride) for name, s in model.output_shape().items()}


def test_vit_is_backbone_with_single_named_output():
    vit = tiny_vit().eval()
    assert isinstance(vit, Backbone)
    assert spec(vit) == {"last_feat": (8, 4)}
    with torch.no_grad():
        out = vit(image(1, 3, 16, 16))
    assert shapes(out) == {"last_feat": (1, 8, 4, 4)}


def test_vit_default_configuration_shapes():
    vit = ViT(depth=1)
    assert spec(vit) == {"last_feat": (768, 16)}
    params = {name: tuple(p.shape) for name, p in vit.named_parameters()}
    # 224 // 16 = 14 -> 14 * 14 patches plus one class token position
    assert params["pos_embed"] == (1, 197, 768)
    assert params["patch_embed.proj.weight"] == (768, 3, 16, 16)
    assert params["blocks.0.attn.qkv.weight"] == (2304, 768)
    assert params["blocks.0.mlp.fc1.weight"] == (3072, 768)
    assert sum(p.numel() for p in vit.parameters()) == 7829760


def test_vit_accepts_other_input_sizes_and_batches():
    vit = tiny_vit().eval()
    with torch.no_grad():
        out = vit(image(2, 3, 8, 24))
    assert shapes(out) == {"last_feat": (2, 8, 2, 6)}


def test_vit_custom_output_name_and_no_qkv_bias():
    vit = tiny_vit(depth=1, out_feature="feat", qkv_bias=False).eval()
    assert spec(vit) == {"feat": (8, 4)}
    names = [name for name, _ in vit.named_parameters()]
    assert "blocks.0.attn.qkv.weight" in names
    assert "blocks.0.attn.qkv.bias" not in names
    with torch.no_grad():
        out = vit(image(1, 3, 16, 16))
    assert list(out) == ["feat"]


def test_vit_absolute_position_embedding_options():
    with_cls = dict(tiny_vit(pretrain_img_size=224).named_parameters())
    assert tuple(with_cls["pos_embed"].shape) == (1, 56 * 56 + 1, 8)
    no_cls = dict(tiny_vit(pretrain_img_size=32, pretrain_use_cls_token=False).named_parameters())
    assert tuple(no_cls["pos_embed"].shape) == (1, 64, 8)
    without = tiny_vit(use_abs_pos=False).eval()
    assert "pos_embed" not in dict(without.named_parameters())
    with torch.no_grad():
        assert shapes(without(image(1, 3, 16, 16))) == {"last_feat": (1, 8, 4, 4)}


def test_vit_position_embedding_is_added_to_patch_tokens():
    vit = tiny_vit(depth=0).eval()
    x = image(1, 3, 16, 16)
    with torch.no_grad():
        before = vit(x)["last_feat"]
        pos = dict(vit.named_parameters())["pos_embed"]
        pos.add_(1.0)
        after = vit(x)["last_feat"]
    # with no blocks the output is the patch embedding plus the position embedding
    assert torch.allclose(after - before, torch.ones(1, 8, 4, 4), atol=1e-5)


def test_vit_initialization_of_norms_and_linear_biases():
    vit = tiny_vit()
    params = dict(vit.named_parameters())
    for i in (0, 1):
        for norm in ("norm1", "norm2"):
            assert params[f"blocks.{i}.{norm}.weight"].tolist() == [1.0] * 8
            assert params[f"blocks.{i}.{norm}.bias"].tolist() == [0.0] * 8
        assert params[f"blocks.{i}.attn.qkv.bias"].tolist() == [0.0] * 24
        assert params[f"blocks.{i}.attn.proj.bias"].tolist() == [0.0] * 8
        assert params[f"blocks.{i}.mlp.fc1.bias"].tolist() == [0.0] * 32
        assert params[f"blocks.{i}.mlp.fc2.bias"].tolist() == [0.0] * 8
        # truncated normal with std 0.02: never beyond +-2 and not constant
        weight = params[f"blocks.{i}.attn.qkv.weight"]
        assert weight.abs().max().item() < 0.5
        assert weight.std().item() > 0.0


def test_vit_forward_values_with_fixed_weights():
    vit = tiny_vit().eval()
    fill_parameters(vit)
    with torch.no_grad():
        out = vit(image(1, 3, 16, 16))["last_feat"]
        again = vit(image(1, 3, 16, 16))["last_feat"]
    assert tuple(out.shape) == (1, 8, 4, 4)
    assert out.sum().item() == pytest.approx(80.72901, abs=2e-2)
    assert out.abs().sum().item() == pytest.approx(191.11345, abs=2e-2)
    assert out[0, :, 0, 0].tolist() == pytest.approx(
        [3.563843, -0.117771, 0.099218, -0.923577, 1.827929, 0.264832, 0.505575, -1.734097],
        abs=2e-3,
    )
    assert out[0, 3].flatten()[:6].tolist() == pytest.approx(
        [-0.923577, 0.381935, 0.469610, 1.357302, 0.375602, 1.198995], abs=2e-3
    )
    # a second call on the same input gives the same result
    assert torch.equal(out, again)


def test_vit_zero_initialized_relative_positions_do_not_change_output():
    plain = tiny_vit().eval()
    rel = tiny_vit(use_rel_pos=True).eval()
    result = rel.load_state_dict(plain.state_dict(), strict=False)
    assert sorted(result.missing_keys) == [
        "blocks.0.attn.rel_pos_h",
        "blocks.0.attn.rel_pos_w",
        "blocks.1.attn.rel_pos_h",
        "blocks.1.attn.rel_pos_w",
    ]
    assert result.unexpected_keys == []
    rel_params = dict(rel.named_parameters())
    # 2 * (16 // 4) - 1 positions per axis, head dim 8 // 2
    assert tuple(rel_params["blocks.0.attn.rel_pos_h"].shape) == (7, 4)
    assert tuple(rel_params["blocks.1.attn.rel_pos_w"].shape) == (7, 4)
    assert rel_params["blocks.0.attn.rel_pos_h"].abs().sum().item() == 0.0
    x = image(1, 3, 16, 16)
    with torch.no_grad():
        expected = plain(x)["last_feat"]
        assert torch.allclose(rel(x)["last_feat"], expected, atol=1e-5)
        # non-zero relative positions take part in the attention
        rel_params["blocks.0.attn.rel_pos_h"].fill_(0.0).add_(
            torch.arange(28, dtype=torch.float32).reshape(7, 4)
        )
        changed = rel(x)["last_feat"]
    assert (changed - expected).abs().max().item() > 1e-4


def test_vit_relative_positions_not_zero_initialized_when_disabled():
    rel = tiny_vit(use_rel_pos=True, rel_pos_zero_init=False)
    params = dict(rel.named_parameters())
    for name in ("blocks.0.attn.rel_pos_h", "blocks.1.attn.rel_pos_w"):
        assert tuple(params[name].shape) == (7, 4)
        assert params[name].abs().sum().item() > 0.0
        assert params[name].abs().max().item() < 0.5


def test_vit_window_blocks_use_window_size_for_relative_positions():
    vit = tiny_vit(use_rel_pos=True, window_size=2, window_block_indexes=(0,))
    params = dict(vit.named_parameters())
    assert tuple(params["blocks.0.attn.rel_pos_h"].shape) == (3, 4)
    assert tuple(params["blocks.0.attn.rel_pos_w"].shape) == (3, 4)
    assert tuple(params["blocks.1.attn.rel_pos_h"].shape) == (7, 4)


def test_vit_window_attention_keeps_windows_independent():
    windowed = tiny_vit(depth=1, window_size=2, window_block_indexes=(0,)).eval()
    global_attn = tiny_vit(depth=1).eval()
    a = image(1, 3, 16, 16)
    b = a.clone()
    b[:, :, :8, :8] += 1.0  # only the top-left 2x2 window of tokens changes
    with torch.no_grad():
        diff_w = (windowed(a)["last_feat"] - windowed(b)["last_feat"]).abs().amax(dim=(0, 1))
        diff_g = (global_attn(a)["last_feat"] - global_attn(b)["last_feat"]).abs().amax(dim=(0, 1))
    changed_w = (diff_w > 1e-7).int().tolist()
    assert changed_w == [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert (diff_g > 1e-7).int().tolist() == [[1, 1, 1, 1]] * 4


def test_vit_window_size_ignored_for_blocks_not_listed():
    plain = tiny_vit(depth=1).eval()
    unused_window = tiny_vit(depth=1, window_size=2, window_block_indexes=()).eval()
    unused_window.load_state_dict(plain.state_dict())
    x = image(1, 3, 16, 16)
    with torch.no_grad():
        assert torch.equal(unused_window(x)["last_feat"], plain(x)["last_feat"])


def test_vit_residual_block_is_identity_at_initialization():
    plain = tiny_vit().eval()
    residual = tiny_vit(residual_block_indexes=(1,)).eval()
    result = residual.load_state_dict(plain.state_dict(), strict=False)
    assert sorted(result.missing_keys) == [
        "blocks.1.residual.conv1.weight",
        "blocks.1.residual.conv2.weight",
        "blocks.1.residual.conv3.weight",
        "blocks.1.residual.norm1.bias",
        "blocks.1.residual.norm1.weight",
        "blocks.1.residual.norm2.bias",
        "blocks.1.residual.norm2.weight",
        "blocks.1.residual.norm3.bias",
        "blocks.1.residual.norm3.weight",
    ]
    params = {name: tuple(p.shape) for name, p in residual.named_parameters()}
    # bottleneck of half the embedding dimension: 1x1, 3x3, 1x1
    assert params["blocks.1.residual.conv1.weight"] == (4, 8, 1, 1)
    assert params["blocks.1.residual.conv2.weight"] == (4, 4, 3, 3)
    assert params["blocks.1.residual.conv3.weight"] == (8, 4, 1, 1)
    x = image(1, 3, 16, 16)
    with torch.no_grad():
        # the last norm of the residual block starts at zero
        assert torch.allclose(residual(x)["last_feat"], plain(x)["last_feat"], atol=1e-6)


def test_vit_drop_path_only_acts_in_training_mode():
    plain = tiny_vit().eval()
    dropping = tiny_vit(drop_path_rate=0.9)
    dropping.load_state_dict(plain.state_dict())
    dropping.eval()
    x = image(1, 3, 16, 16)
    with torch.no_grad():
        assert torch.equal(dropping(x)["last_feat"], plain(x)["last_feat"])


def test_simple_feature_pyramid_four_levels():
    sfp = SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (4.0, 2.0, 1.0, 0.5)).eval()
    assert isinstance(sfp, Backbone)
    assert spec(sfp) == {"p2": (4, 4), "p3": (4, 8), "p4": (4, 16), "p5": (4, 32)}
    assert list(sfp.output_shape()) == ["p2", "p3", "p4", "p5"]
    assert sfp.padding_constraints == {"size_divisiblity": 32, "square_size": 0}
    with torch.no_grad():
        out = sfp(image(1, 3, 64, 32))
    assert list(out) == ["p2", "p3", "p4", "p5"]
    assert shapes(out) == {
        "p2": (1, 4, 16, 8),
        "p3": (1, 4, 8, 4),
        "p4": (1, 4, 4, 2),
        "p5": (1, 4, 2, 1),
    }


def test_simple_feature_pyramid_forward_values_with_fixed_weights():
    sfp = SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (4.0, 2.0, 1.0, 0.5)).eval()
    fill_parameters(sfp)
    with torch.no_grad():
        out = sfp(image(1, 3, 32, 32))
    assert shapes(out) == {
        "p2": (1, 4, 8, 8),
        "p3": (1, 4, 4, 4),
        "p4": (1, 4, 2, 2),
        "p5": (1, 4, 1, 1),
    }
    sums = {name: t.sum().item() for name, t in out.items()}
    abs_sums = {name: t.abs().sum().item() for name, t in out.items()}
    assert sums == pytest.approx(
        {"p2": 45.93685, "p3": 14.68015, "p4": 2.90767, "p5": 0.71904}, abs=1e-2
    )
    assert abs_sums == pytest.approx(
        {"p2": 48.3362, "p3": 15.20628, "p4": 3.50942, "p5": 0.86075}, abs=1e-2
    )
    assert out["p5"].flatten().tolist() == pytest.approx(
        [0.341888, 0.335046, 0.112962, -0.070855], abs=2e-3
    )
    assert out["p4"][0, :, 0, 0].tolist() == pytest.approx(
        [0.373691, 0.251146, 0.032900, 0.057133], abs=2e-3
    )


def test_simple_feature_pyramid_subset_of_scales_sets_divisibility():
    two = SimpleFeaturePyramid(stride16_vit(), "last_feat", 6, (2.0, 1.0), square_pad=128)
    assert spec(two) == {"p3": (6, 8), "p4": (6, 16)}
    assert two.padding_constraints == {"size_divisiblity": 16, "square_size": 128}
    one = SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, [1.0]).eval()
    assert spec(one) == {"p4": (4, 16)}
    assert one.padding_constraints == {"size_divisiblity": 16, "square_size": 0}
    with torch.no_grad():
        assert shapes(one(image(2, 3, 32, 48))) == {"p4": (2, 4, 2, 3)}


def test_simple_feature_pyramid_top_block_on_pyramid_output():
    sfp = SimpleFeaturePyramid(
        stride16_vit(), "last_feat", 4, (4.0, 2.0, 1.0, 0.5), top_block=MaxPoolTop("p5")
    ).eval()
    assert spec(sfp) == {"p2": (4, 4), "p3": (4, 8), "p4": (4, 16), "p5": (4, 32), "p6": (4, 64)}
    assert sfp.padding_constraints == {"size_divisiblity": 32, "square_size": 0}
    with torch.no_grad():
        out = sfp(image(1, 3, 64, 64))
    assert shapes(out) == {
        "p2": (1, 4, 16, 16),
        "p3": (1, 4, 8, 8),
        "p4": (1, 4, 4, 4),
        "p5": (1, 4, 2, 2),
        "p6": (1, 4, 1, 1),
    }
    # the top block received the p5 output
    assert torch.equal(out["p6"], out["p5"][:, :, ::2, ::2])


def test_simple_feature_pyramid_top_block_on_bottom_up_feature():
    net = stride16_vit()
    sfp = SimpleFeaturePyramid(
        net, "last_feat", 4, (4.0, 2.0, 1.0, 0.5), top_block=MaxPoolTop("last_feat", 2)
    ).eval()
    assert list(sfp.output_shape()) == ["p2", "p3", "p4", "p5", "p6", "p7"]
    assert spec(sfp)["p6"] == (4, 64)
    assert spec(sfp)["p7"] == (4, 128)
    x = image(1, 3, 64, 64)
    with torch.no_grad():
        out = sfp(x)
        bottom_up = net(x)["last_feat"]
    assert shapes(out)["p6"] == (1, 8, 2, 2)
    assert shapes(out)["p7"] == (1, 8, 1, 1)
    # the top block received the feature of the wrapped net, not a pyramid level
    assert torch.equal(out["p6"], bottom_up[:, :, ::2, ::2])
    assert torch.equal(out["p7"], bottom_up[:, :, ::4, ::4])


def test_simple_feature_pyramid_empty_norm_uses_conv_biases():
    with_norm = SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (2.0, 1.0, 0.5))
    no_norm = SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (2.0, 1.0, 0.5), norm="").eval()
    names_norm = sorted(n for n, _ in with_norm.named_parameters() if n.startswith("simfp_4."))
    names_plain = sorted(n for n, _ in no_norm.named_parameters() if n.startswith("simfp_4."))
    assert names_norm == [
        "simfp_4.0.norm.bias",
        "simfp_4.0.norm.weight",
        "simfp_4.0.weight",
        "simfp_4.1.norm.bias",
        "simfp_4.1.norm.weight",
        "simfp_4.1.weight",
    ]
    assert names_plain == [
        "simfp_4.0.bias",
        "simfp_4.0.weight",
        "simfp_4.1.bias",
        "simfp_4.1.weight",
    ]
    with torch.no_grad():
        out = no_norm(image(1, 3, 32, 32))
    assert shapes(out) == {"p3": (1, 4, 4, 4), "p4": (1, 4, 2, 2), "p5": (1, 4, 1, 1)}


def test_simple_feature_pyramid_rejects_unsupported_scale():
    with pytest.raises(NotImplementedError, match=r"scale_factor=8\.0 is not supported yet\."):
        SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (8.0, 4.0, 2.0, 1.0))
    with pytest.raises(NotImplementedError, match=r"scale_factor=0\.25 is not supported yet\."):
        SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (0.25,))


def test_simple_feature_pyramid_rejects_non_contiguous_strides():
    with pytest.raises(AssertionError, match="Strides 16 4 are not log2 contiguous"):
        SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (4.0, 1.0))
    with pytest.raises(AssertionError, match="Strides 8 16 are not log2 contiguous"):
        SimpleFeaturePyramid(stride16_vit(), "last_feat", 4, (1.0, 2.0))


def test_simple_feature_pyramid_rejects_bad_net_and_feature():
    with pytest.raises(AssertionError):
        SimpleFeaturePyramid(nn.Identity(), "last_feat", 4, (1.0,))
    with pytest.raises(KeyError):
        SimpleFeaturePyramid(stride16_vit(), "missing", 4, (1.0,))


@pytest.mark.parametrize(
    "name,expected",
    [
        ("backbone.net.pos_embed", 0.7**13),
        ("backbone.net.patch_embed.proj.weight", 0.7**13),
        ("backbone.net.blocks.0.norm1.weight", 0.7**12),
        ("backbone.net.blocks.3.attn.qkv.weight", 0.7**9),
        ("backbone.net.blocks.11.mlp.fc2.bias", 0.7),
        ("backbone.net.blocks.3.residual.conv1.weight", 1.0),
        ("backbone.simfp_2.0.weight", 1.0),
        ("net.blocks.0.attn.qkv.weight", 1.0),
        ("roi_heads.box_head.fc1.weight", 1.0),
        ("net.pos_embed", 1.0),
    ],
)
def test_get_vit_lr_decay_rate_by_parameter_name(name, expected):
    assert get_vit_lr_decay_rate(name, 0.7, 12) == pytest.approx(expected, rel=1e-9)


def test_get_vit_lr_decay_rate_defaults_and_layer_count():
    # default base rate is 1.0, so every parameter keeps rate 1.0
    assert get_vit_lr_decay_rate("backbone.net.pos_embed") == 1.0
    assert get_vit_lr_decay_rate("backbone.net.blocks.5.attn.proj.bias") == 1.0
    # default number of layers is 12
    assert get_vit_lr_decay_rate("backbone.net.blocks.0.norm1.bias", 0.5) == 0.5**12
    assert get_vit_lr_decay_rate("backbone.net.pos_embed", 0.5) == 0.5**13
    assert get_vit_lr_decay_rate("backbone.net.pos_embed", 0.5, 2) == 0.125
    assert get_vit_lr_decay_rate("backbone.net.blocks.1.norm1.bias", 0.5, 2) == 0.5
    assert get_vit_lr_decay_rate(
        "backbone.net.blocks.0.norm1.bias", lr_decay_rate=0.5, num_layers=24
    ) == (0.5**24)


def test_get_vit_lr_decay_rate_over_parameters_of_a_pyramid_backbone():
    sfp = SimpleFeaturePyramid(tiny_vit(patch_size=16, img_size=32), "last_feat", 4, (1.0,))
    rates = {
        name: get_vit_lr_decay_rate("backbone." + name, 0.5, 2)
        for name, _ in sfp.named_parameters()
    }
    assert rates["net.pos_embed"] == 0.125
    assert rates["net.patch_embed.proj.weight"] == 0.125
    assert rates["net.patch_embed.proj.bias"] == 0.125
    block0 = {r for n, r in rates.items() if n.startswith("net.blocks.0.")}
    block1 = {r for n, r in rates.items() if n.startswith("net.blocks.1.")}
    pyramid = {r for n, r in rates.items() if n.startswith("simfp_4.")}
    assert block0 == {0.25}
    assert block1 == {0.5}
    assert pyramid == {1.0}
    assert len(rates) == 3 + 12 * 2 + 6
