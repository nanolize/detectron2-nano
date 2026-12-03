"""TridentBottleneckBlock and make_trident_stage, through tridentnet.trident_backbone."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def project_dir():
    # The TridentNet project is run from its own directory (projects/TridentNet), which
    # is what makes ``tridentnet`` importable for a user.
    for base in list(Path(__file__).resolve().parents) + [Path.cwd()]:
        candidate = base / "projects" / "TridentNet"
        if (candidate / "train_net.py").is_file():
            return candidate
    raise RuntimeError("projects/TridentNet not found")


if str(project_dir()) not in sys.path:
    sys.path.insert(0, str(project_dir()))

from detectron2.modeling import ResNetBlockBase  # noqa: E402
from tridentnet.trident_backbone import TridentBottleneckBlock, make_trident_stage  # noqa: E402


def fill(module, seed=0):
    """Give every parameter a known, seed-determined value through load_state_dict."""
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for key, value in module.state_dict().items():
        if value.dtype.is_floating_point:
            state[key] = torch.randn(value.shape, generator=gen) * 0.5
        else:
            state[key] = value.clone()
    module.load_state_dict(state)
    return state


def reference(state, x_per_branch, dilations, stride=1, stride_in_1x1=False, groups=1):
    """The bottleneck computation of a norm-free trident block, written out with conv2d."""
    s1, s3 = (stride, 1) if stride_in_1x1 else (1, stride)
    outs = []
    for x, d in zip(x_per_branch, dilations):
        out = F.relu(F.conv2d(x, state["conv1.weight"], stride=s1))
        out = F.relu(
            F.conv2d(out, state["conv2.weight"], stride=s3, padding=d, dilation=d, groups=groups)
        )
        out = F.conv2d(out, state["conv3.weight"])
        if "shortcut.weight" in state:
            short = F.conv2d(x, state["shortcut.weight"], stride=stride)
        else:
            short = x
        outs.append(F.relu(out + short))
    return outs


def image(n=2, c=2, h=9, w=8, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, c, h, w, generator=gen)


def test_block_is_a_resnet_block_with_channel_and_stride_attributes():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, stride=2)
    assert isinstance(block, ResNetBlockBase)
    assert isinstance(block, torch.nn.Module)
    assert block.in_channels == 2
    assert block.out_channels == 4
    assert block.stride == 2
    assert block.num_branch == 3
    assert block.concat_output is False
    assert block.test_branch_idx == -1


def test_default_block_parameter_names_and_shapes():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3)
    shapes = {k: tuple(v.shape) for k, v in block.state_dict().items()}
    assert shapes == {
        "shortcut.weight": (4, 2, 1, 1),
        "shortcut.norm.weight": (4,),
        "shortcut.norm.bias": (4,),
        "shortcut.norm.running_mean": (4,),
        "shortcut.norm.running_var": (4,),
        "shortcut.norm.num_batches_tracked": (),
        "conv1.weight": (3, 2, 1, 1),
        "conv1.norm.weight": (3,),
        "conv1.norm.bias": (3,),
        "conv1.norm.running_mean": (3,),
        "conv1.norm.running_var": (3,),
        "conv1.norm.num_batches_tracked": (),
        "conv2.weight": (3, 3, 3, 3),
        "conv2.norm.weight": (3,),
        "conv2.norm.bias": (3,),
        "conv2.norm.running_mean": (3,),
        "conv2.norm.running_var": (3,),
        "conv2.norm.num_batches_tracked": (),
        "conv3.weight": (4, 3, 1, 1),
        "conv3.norm.weight": (4,),
        "conv3.norm.bias": (4,),
        "conv3.norm.running_mean": (4,),
        "conv3.norm.running_var": (4,),
        "conv3.norm.num_batches_tracked": (),
    }


def test_same_channels_has_no_shortcut_and_no_norm_means_weights_only():
    block = TridentBottleneckBlock(4, 4, bottleneck_channels=2, norm="")
    assert block.shortcut is None
    shapes = {k: tuple(v.shape) for k, v in block.state_dict().items()}
    assert shapes == {
        "conv1.weight": (2, 4, 1, 1),
        "conv2.weight": (2, 2, 3, 3),
        "conv3.weight": (4, 2, 1, 1),
    }


def test_num_groups_divides_the_3x3_weight():
    block = TridentBottleneckBlock(4, 8, bottleneck_channels=4, num_groups=2, norm="")
    assert tuple(block.state_dict()["conv2.weight"].shape) == (4, 2, 3, 3)
    state = fill(block, seed=5)
    x = image(n=1, c=4, h=6, w=6)
    out = block(x)
    expected = reference(state, [x] * 3, (1, 2, 3), groups=2)
    assert len(out) == 3
    for got, want in zip(out, expected):
        assert got.shape == (1, 8, 6, 6)
        assert torch.allclose(got, want, atol=1e-5)


def test_tensor_input_gives_one_output_per_branch_with_shared_weights():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="")
    state = fill(block, seed=1)
    x = image()
    out = block(x)
    assert isinstance(out, list)
    assert len(out) == 3
    expected = reference(state, [x, x, x], (1, 2, 3))
    for got, want in zip(out, expected):
        assert got.shape == (2, 4, 9, 8)
        assert torch.allclose(got, want, atol=1e-5)
    # the branches differ only by dilation, so their outputs are not the same
    assert not torch.allclose(out[0], out[1], atol=1e-4)
    assert not torch.allclose(out[1], out[2], atol=1e-4)
    # relu at the end
    assert all(bool((o >= 0).all()) for o in out)


def test_list_input_feeds_each_branch_its_own_tensor():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="")
    state = fill(block, seed=2)
    xs = [image(seed=10), image(seed=11), image(seed=12)]
    out = block(xs)
    expected = reference(state, xs, (1, 2, 3))
    assert len(out) == 3
    for got, want in zip(out, expected):
        assert torch.allclose(got, want, atol=1e-5)


def test_identity_shortcut_adds_the_input():
    block = TridentBottleneckBlock(3, 3, bottleneck_channels=2, norm="", num_branch=2, dilations=(1, 4))
    state = fill(block, seed=4)
    assert "shortcut.weight" not in state
    x = image(n=1, c=3, h=10, w=10)
    out = block(x)
    expected = reference(state, [x, x], (1, 4))
    assert len(out) == 2
    for got, want in zip(out, expected):
        assert got.shape == (1, 3, 10, 10)
        assert torch.allclose(got, want, atol=1e-5)


def test_zero_weights_with_identity_shortcut_return_relu_of_input():
    block = TridentBottleneckBlock(2, 2, bottleneck_channels=2, norm="")
    block.load_state_dict({k: torch.zeros_like(v) for k, v in block.state_dict().items()})
    x = torch.tensor([[[[1.0, -2.0], [0.5, -0.25]], [[-1.0, 3.0], [0.0, 4.0]]]])
    out = block(x)
    assert len(out) == 3
    for o in out:
        assert o.tolist() == [[[[1.0, 0.0], [0.5, 0.0]], [[0.0, 3.0], [0.0, 4.0]]]]


def test_constant_weights_pin_exact_values_per_dilation():
    # one channel everywhere, all weights 1: conv2 sums the 3x3 neighbourhood at the
    # branch's dilation (zero padded), then the input is added back.
    block = TridentBottleneckBlock(1, 1, bottleneck_channels=1, norm="", num_branch=2, dilations=(1, 2))
    block.load_state_dict({k: torch.ones_like(v) for k, v in block.state_dict().items()})
    x = torch.arange(1.0, 17.0).reshape(1, 1, 4, 4)
    out = block(x)
    assert out[0].tolist() == [
        [
            [
                [15.0, 26.0, 33.0, 26.0],
                [38.0, 60.0, 70.0, 53.0],
                [66.0, 100.0, 110.0, 81.0],
                [59.0, 86.0, 93.0, 70.0],
            ]
        ]
    ]
    assert out[1].tolist() == [
        [
            [
                [25.0, 30.0, 27.0, 32.0],
                [45.0, 50.0, 47.0, 52.0],
                [33.0, 38.0, 35.0, 40.0],
                [53.0, 58.0, 55.0, 60.0],
            ]
        ]
    ]


@pytest.mark.parametrize("stride_in_1x1", [False, True])
def test_stride_two_halves_the_output_and_goes_where_stride_in_1x1_says(stride_in_1x1):
    block = TridentBottleneckBlock(
        2, 4, bottleneck_channels=3, stride=2, norm="", stride_in_1x1=stride_in_1x1
    )
    state = fill(block, seed=6)
    x = image(n=1, c=2, h=8, w=8)
    out = block(x)
    expected = reference(state, [x] * 3, (1, 2, 3), stride=2, stride_in_1x1=stride_in_1x1)
    other = reference(state, [x] * 3, (1, 2, 3), stride=2, stride_in_1x1=not stride_in_1x1)
    assert len(out) == 3
    for got, want, wrong in zip(out, expected, other):
        assert got.shape == (1, 4, 4, 4)
        assert torch.allclose(got, want, atol=1e-5)
        assert not torch.allclose(got, wrong, atol=1e-4)


def test_concat_output_stacks_branches_along_the_batch_in_branch_order():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="", concat_output=True)
    state = fill(block, seed=7)
    x = image()
    out = block(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (6, 4, 9, 8)
    expected = torch.cat(reference(state, [x, x, x], (1, 2, 3)))
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize("idx,dilation", [(0, 1), (1, 2), (2, 3)])
def test_eval_with_test_branch_idx_runs_only_that_branch(idx, dilation):
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="", test_branch_idx=idx)
    state = fill(block, seed=8)
    x = image()
    block.eval()
    out = block(x)
    assert isinstance(out, list)
    assert len(out) == 1
    assert torch.allclose(out[0], reference(state, [x], (dilation,))[0], atol=1e-5)
    # a one-element list is accepted as input as well
    again = block([x])
    assert len(again) == 1
    assert torch.equal(again[0], out[0])


def test_training_ignores_test_branch_idx_and_mode_switch_is_reversible():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="", test_branch_idx=1)
    state = fill(block, seed=9)
    x = image()
    all_branches = reference(state, [x, x, x], (1, 2, 3))

    assert block.training
    out = block(x)
    assert len(out) == 3
    for got, want in zip(out, all_branches):
        assert torch.allclose(got, want, atol=1e-5)

    block.eval()
    out = block(x)
    assert len(out) == 1
    assert torch.allclose(out[0], all_branches[1], atol=1e-5)

    block.train()
    out = block(x)
    assert len(out) == 3
    assert torch.allclose(out[2], all_branches[2], atol=1e-5)


def test_eval_with_test_branch_idx_minus_one_keeps_all_branches():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="", concat_output=True)
    state = fill(block, seed=10)
    x = image(n=1)
    block.eval()
    out = block(x)
    assert out.shape == (3, 4, 9, 8)
    assert torch.allclose(out, torch.cat(reference(state, [x] * 3, (1, 2, 3))), atol=1e-5)


def test_eval_with_test_branch_idx_and_concat_output_returns_plain_batch():
    block = TridentBottleneckBlock(
        2, 4, bottleneck_channels=3, norm="", concat_output=True, test_branch_idx=2
    )
    state = fill(block, seed=11)
    x = image()
    block.eval()
    out = block(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (2, 4, 9, 8)
    assert torch.allclose(out, reference(state, [x], (3,))[0], atol=1e-5)


def test_single_branch_block():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="", num_branch=1, dilations=(2,))
    state = fill(block, seed=12)
    x = image()
    out = block(x)
    assert len(out) == 1
    assert torch.allclose(out[0], reference(state, [x], (2,))[0], atol=1e-5)


def test_default_batch_norm_in_eval_uses_running_statistics():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3)
    state = {k: v.clone() for k, v in block.state_dict().items()}
    gen = torch.Generator().manual_seed(13)
    for key in list(state):
        if key.endswith("running_mean") or key.endswith("norm.bias"):
            state[key] = torch.randn(state[key].shape, generator=gen)
        elif key.endswith("running_var") or key.endswith("norm.weight"):
            state[key] = torch.rand(state[key].shape, generator=gen) + 0.5
        elif key.endswith(".weight"):
            state[key] = torch.randn(state[key].shape, generator=gen) * 0.5
    block.load_state_dict(state)
    block.eval()
    x = image()

    def bn(t, name):
        return F.batch_norm(
            t,
            state[name + ".norm.running_mean"],
            state[name + ".norm.running_var"],
            state[name + ".norm.weight"],
            state[name + ".norm.bias"],
            training=False,
            eps=1e-5,
        )

    out = block(x)
    assert len(out) == 3
    for got, d in zip(out, (1, 2, 3)):
        t = F.relu(bn(F.conv2d(x, state["conv1.weight"]), "conv1"))
        t = F.relu(bn(F.conv2d(t, state["conv2.weight"], padding=d, dilation=d), "conv2"))
        t = bn(F.conv2d(t, state["conv3.weight"]), "conv3")
        short = bn(F.conv2d(x, state["shortcut.weight"]), "shortcut")
        assert torch.allclose(got, F.relu(t + short), atol=1e-5)
    # eval leaves the running statistics as they were
    assert torch.equal(block.state_dict()["conv2.norm.running_mean"], state["conv2.norm.running_mean"])


def test_frozen_bn_norm_gives_buffers_and_no_trainable_norm_parameters():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="FrozenBN")
    names = sorted(name for name, _ in block.named_parameters())
    assert names == ["conv1.weight", "conv2.weight", "conv3.weight", "shortcut.weight"]
    assert "conv2.norm.running_var" in block.state_dict()


def test_num_branch_must_match_the_number_of_dilations():
    with pytest.raises(AssertionError):
        TridentBottleneckBlock(2, 4, bottleneck_channels=3, num_branch=2, dilations=(1, 2, 3))
    with pytest.raises(AssertionError):
        TridentBottleneckBlock(2, 4, bottleneck_channels=3, num_branch=3, dilations=(1, 2))


def test_bottleneck_channels_is_keyword_only_and_required():
    with pytest.raises(TypeError):
        TridentBottleneckBlock(2, 4, 3)
    with pytest.raises(TypeError):
        TridentBottleneckBlock(2, 4)


def test_list_input_of_the_wrong_length_is_rejected():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=3, norm="")
    x = image()
    with pytest.raises(AssertionError):
        block([x, x])
    block.eval()
    out = block([x, x, x])
    assert len(out) == 3


def test_make_trident_stage_concatenates_only_in_the_last_block():
    blocks = make_trident_stage(
        TridentBottleneckBlock,
        3,
        in_channels=2,
        out_channels=4,
        bottleneck_channels=3,
        stride_per_block=[2, 1, 1],
        norm="",
    )
    assert isinstance(blocks, list)
    assert len(blocks) == 3
    assert all(isinstance(b, TridentBottleneckBlock) for b in blocks)
    assert [b.concat_output for b in blocks] == [False, False, True]
    assert [b.in_channels for b in blocks] == [2, 4, 4]
    assert [b.out_channels for b in blocks] == [4, 4, 4]
    assert [b.stride for b in blocks] == [2, 1, 1]
    assert [b.shortcut is None for b in blocks] == [False, True, True]

    states = [fill(b, seed=20 + i) for i, b in enumerate(blocks)]
    x = image(n=2, c=2, h=8, w=8)
    out = torch.nn.Sequential(*blocks)(x)
    assert out.shape == (6, 4, 4, 4)

    branches = reference(states[0], [x] * 3, (1, 2, 3), stride=2)
    branches = reference(states[1], branches, (1, 2, 3))
    branches = reference(states[2], branches, (1, 2, 3))
    assert torch.allclose(out, torch.cat(branches), atol=1e-4)


def test_make_trident_stage_with_one_block_concatenates_it():
    blocks = make_trident_stage(
        TridentBottleneckBlock,
        1,
        in_channels=2,
        out_channels=2,
        bottleneck_channels=2,
        norm="",
        num_branch=2,
        dilations=(1, 2),
    )
    assert len(blocks) == 1
    assert blocks[0].concat_output is True
    assert blocks[0].num_branch == 2
    out = blocks[0](image(n=1, c=2, h=5, w=5))
    assert out.shape == (2, 2, 5, 5)


def test_make_trident_stage_passes_test_branch_idx_to_every_block():
    blocks = make_trident_stage(
        TridentBottleneckBlock,
        2,
        in_channels=2,
        out_channels=4,
        bottleneck_channels=2,
        norm="",
        test_branch_idx=0,
    )
    assert [b.test_branch_idx for b in blocks] == [0, 0]
    states = [fill(b, seed=30 + i) for i, b in enumerate(blocks)]
    stage = torch.nn.Sequential(*blocks)
    x = image(n=2, c=2, h=6, w=6)
    assert stage(x).shape == (6, 4, 6, 6)
    stage.eval()
    out = stage(x)
    assert out.shape == (2, 4, 6, 6)
    want = reference(states[1], reference(states[0], [x], (1,)), (1,))[0]
    assert torch.allclose(out, want, atol=1e-5)


def test_make_trident_stage_rejects_its_own_concat_argument_twice():
    with pytest.raises(AssertionError, match="concat_output_per_block"):
        make_trident_stage(
            TridentBottleneckBlock,
            2,
            in_channels=2,
            out_channels=4,
            bottleneck_channels=2,
            concat_output=True,
        )


def test_make_trident_stage_requires_matching_per_block_lengths():
    with pytest.raises(AssertionError, match="stride_per_block"):
        make_trident_stage(
            TridentBottleneckBlock,
            2,
            in_channels=2,
            out_channels=4,
            bottleneck_channels=2,
            stride_per_block=[1, 1, 1],
        )
