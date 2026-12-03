import pytest
import torch

from detectron2.modeling import Backbone, MViT, SwinTransformer


def fill_parameters(model):
    # deterministic weights that depend only on each parameter's own shape
    with torch.no_grad():
        for p in model.parameters():
            values = torch.sin(torch.arange(p.numel(), dtype=torch.float32) * 0.37 + 0.5) * 0.3
            p.copy_(values.reshape(p.shape))


def image(b, c, h, w):
    n = b * c * h * w
    return torch.cos(torch.arange(n, dtype=torch.float32) * 0.11).reshape(b, c, h, w)


def tiny_mvit(**kwargs):
    args = dict(
        img_size=32,
        embed_dim=8,
        depth=4,
        num_heads=1,
        last_block_indexes=(0, 1, 2, 3),
        adaptive_kv_stride=2,
        adaptive_window_size=4,
    )
    args.update(kwargs)
    return MViT(**args)


def tiny_swin(**kwargs):
    args = dict(embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 2, 2, 4), window_size=2)
    args.update(kwargs)
    return SwinTransformer(**args)


def shapes(outputs):
    return {name: tuple(t.shape) for name, t in outputs.items()}


def spec(model):
    return {name: (s.channels, s.stride) for name, s in model.output_shape().items()}


def test_mvit_multi_scale_outputs():
    mvit = tiny_mvit().eval()
    assert isinstance(mvit, Backbone)
    assert spec(mvit) == {
        "scale2": (8, 4),
        "scale3": (16, 8),
        "scale4": (32, 16),
        "scale5": (64, 32),
    }
    with torch.no_grad():
        out = mvit(image(1, 3, 32, 32))
        wide = mvit(image(2, 3, 64, 32))
    assert shapes(out) == {
        "scale2": (1, 8, 8, 8),
        "scale3": (1, 16, 4, 4),
        "scale4": (1, 32, 2, 2),
        "scale5": (1, 64, 1, 1),
    }
    assert shapes(wide) == {
        "scale2": (2, 8, 16, 8),
        "scale3": (2, 16, 8, 4),
        "scale4": (2, 32, 4, 2),
        "scale5": (2, 64, 2, 1),
    }


def test_mvit_default_configuration():
    mvit = MViT().eval()
    assert spec(mvit) == {
        "scale2": (96, 4),
        "scale3": (192, 8),
        "scale4": (384, 16),
        "scale5": (768, 32),
    }
    assert sum(p.numel() for p in mvit.parameters()) == 44724000
    assert "pos_embed" not in dict(mvit.named_parameters())
    with torch.no_grad():
        out = mvit(image(1, 3, 64, 64))
    assert shapes(out) == {
        "scale2": (1, 96, 16, 16),
        "scale3": (1, 192, 8, 8),
        "scale4": (1, 384, 4, 4),
        "scale5": (1, 768, 2, 2),
    }


def test_mvit_selected_out_features_and_absolute_positions():
    mvit = tiny_mvit(
        out_features=("scale3", "scale5"),
        use_abs_pos=True,
        use_rel_pos=False,
        pretrain_img_size=32,
    ).eval()
    assert spec(mvit) == {"scale3": (16, 8), "scale5": (64, 32)}
    params = dict(mvit.named_parameters())
    # (32 // 4) ** 2 positions plus the class token
    assert tuple(params["pos_embed"].shape) == (1, 65, 8)
    assert not [n for n in params if "rel_pos" in n]
    with torch.no_grad():
        out = mvit(image(1, 3, 32, 32))
    assert shapes(out) == {"scale3": (1, 16, 4, 4), "scale5": (1, 64, 1, 1)}


def test_mvit_zero_initialized_relative_positions_do_not_change_output():
    plain = tiny_mvit(use_rel_pos=False).eval()
    rel = tiny_mvit().eval()
    result = rel.load_state_dict(plain.state_dict(), strict=False)
    assert sorted(result.missing_keys) == sorted(
        f"blocks.{i}.attn.rel_pos_{axis}" for i in range(4) for axis in "hw"
    )
    assert result.unexpected_keys == []
    params = dict(rel.named_parameters())
    assert tuple(params["blocks.0.attn.rel_pos_h"].shape) == (15, 8)
    assert tuple(params["blocks.1.attn.rel_pos_w"].shape) == (7, 8)
    assert params["blocks.0.attn.rel_pos_h"].abs().sum().item() == 0.0
    x = image(1, 3, 32, 32)
    with torch.no_grad():
        expected = plain(x)
        actual = rel(x)
    assert sorted(actual) == sorted(expected)
    for name in expected:
        assert torch.allclose(actual[name], expected[name], atol=1e-5)


def test_mvit_forward_values_with_fixed_weights():
    mvit = tiny_mvit().eval()
    fill_parameters(mvit)
    with torch.no_grad():
        out = mvit(image(1, 3, 32, 32))
    sums = {name: t.sum().item() for name, t in out.items()}
    abs_sums = {name: t.abs().sum().item() for name, t in out.items()}
    assert sums == pytest.approx(
        {"scale2": 102.03449, "scale3": 9.37165, "scale4": 8.23983, "scale5": 2.87719}, abs=2e-2
    )
    assert abs_sums == pytest.approx(
        {"scale2": 115.82359, "scale3": 58.79308, "scale4": 29.73709, "scale5": 14.35769},
        abs=2e-2,
    )
    assert out["scale5"].flatten()[:8].tolist() == pytest.approx(
        [0.405877, 0.637688, 0.606740, 0.387238, 0.171432, 0.033816, -0.023143, -0.004323],
        abs=2e-3,
    )


def test_swin_pyramid_outputs_and_padding_of_odd_sizes():
    swin = tiny_swin().eval()
    assert isinstance(swin, Backbone)
    assert spec(swin) == {"p0": (8, 4), "p1": (16, 8), "p2": (32, 16), "p3": (64, 32)}
    with torch.no_grad():
        out = swin(image(1, 3, 32, 32))
        odd = swin(image(2, 3, 30, 45))
    assert shapes(out) == {
        "p0": (1, 8, 8, 8),
        "p1": (1, 16, 4, 4),
        "p2": (1, 32, 2, 2),
        "p3": (1, 64, 1, 1),
    }
    # sizes that the patch size or a merge does not divide are padded up
    assert shapes(odd) == {
        "p0": (2, 8, 8, 12),
        "p1": (2, 16, 4, 6),
        "p2": (2, 32, 2, 3),
        "p3": (2, 64, 1, 2),
    }


def test_swin_default_configuration():
    swin = SwinTransformer().eval()
    assert spec(swin) == {"p0": (96, 4), "p1": (192, 8), "p2": (384, 16), "p3": (768, 32)}
    assert sum(p.numel() for p in swin.parameters()) == 27520698
    with torch.no_grad():
        out = swin(image(1, 3, 64, 64))
    assert shapes(out) == {
        "p0": (1, 96, 16, 16),
        "p1": (1, 192, 8, 8),
        "p2": (1, 384, 4, 4),
        "p3": (1, 768, 2, 2),
    }


def test_swin_out_indices_position_embedding_and_frozen_stages():
    swin = SwinTransformer(
        embed_dim=8,
        depths=(2, 2),
        num_heads=(1, 2),
        window_size=4,
        out_indices=(1,),
        ape=True,
        patch_norm=False,
        frozen_stages=2,
        pretrain_img_size=32,
    )
    assert spec(swin) == {"p1": (16, 8)}
    params = dict(swin.named_parameters())
    assert tuple(params["absolute_pos_embed"].shape) == (1, 8, 8, 8)
    assert "patch_embed.norm.weight" not in params
    assert tuple(params["layers.0.blocks.0.attn.relative_position_bias_table"].shape) == (49, 1)
    frozen = sorted(name for name, p in params.items() if not p.requires_grad)
    expected_frozen = sorted(
        name
        for name in params
        if name == "absolute_pos_embed"
        or name.startswith("patch_embed.")
        or name.startswith("layers.0.")
    )
    assert frozen == expected_frozen
    assert len(frozen) == 32
    assert params["layers.1.blocks.0.norm1.weight"].requires_grad is True
    with torch.no_grad():
        out = swin.eval()(image(1, 3, 32, 32))
    assert shapes(out) == {"p1": (1, 16, 4, 4)}


def test_swin_nothing_frozen_by_default_and_patch_norm_present():
    swin = tiny_swin()
    params = dict(swin.named_parameters())
    assert all(p.requires_grad for p in params.values())
    assert "absolute_pos_embed" not in params
    assert tuple(params["patch_embed.norm.weight"].shape) == (8,)
    assert tuple(params["layers.0.downsample.reduction.weight"].shape) == (16, 32)
    assert "layers.3.downsample.reduction.weight" not in params


def test_swin_forward_values_with_fixed_weights():
    swin = tiny_swin().eval()
    fill_parameters(swin)
    with torch.no_grad():
        out = swin(image(1, 3, 32, 32))
        again = swin(image(1, 3, 32, 32))
    sums = {name: t.sum().item() for name, t in out.items()}
    abs_sums = {name: t.abs().sum().item() for name, t in out.items()}
    assert sums == pytest.approx(
        {"p0": 99.18897, "p1": 14.36667, "p2": 2.9486, "p3": 1.70708}, abs=2e-2
    )
    assert abs_sums == pytest.approx(
        {"p0": 114.68246, "p1": 59.36471, "p2": 29.93881, "p3": 13.44962}, abs=2e-2
    )
    assert out["p3"].flatten()[:8].tolist() == pytest.approx(
        [0.338353, 0.262070, 0.865158, 0.227813, 0.241981, -0.022612, 0.093621, 0.006885],
        abs=2e-3,
    )
    # in eval mode stochastic depth is off: the same input gives the same output
    for name in out:
        assert torch.equal(out[name], again[name])
