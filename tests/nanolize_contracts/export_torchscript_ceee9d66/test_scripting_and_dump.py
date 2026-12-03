import os
import warnings

import pytest
import torch
from torch import Tensor, nn

from detectron2.export import dump_torchscript_IR, scripting_with_instances
from detectron2.export.torchscript_patch import (
    freeze_training_mode,
    patch_builtin_len,
    patch_instances,
)
from detectron2.structures import Boxes, Instances
from detectron2.utils.testing import convert_scripted_instances


class KeepConfident(nn.Module):
    def forward(self, boxes: Tensor, scores: Tensor):
        inst = Instances((10, 20))
        inst.pred_boxes = Boxes(boxes)
        inst.scores = scores
        keep = inst.scores > 0.5
        return inst[keep]


class ProposalAreas(nn.Module):
    def forward(self, boxes: Tensor):
        inst = Instances((10, 20))
        inst.proposal_boxes = Boxes(boxes)
        return inst.proposal_boxes.area()


BOXES = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 3.0, 3.0], [2.0, 2.0, 5.0, 6.0]]
SCORES = [0.9, 0.1, 0.7]


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def test_scripting_with_instances_scripts_a_model_that_uses_instances():
    model = KeepConfident().eval()
    scripted = scripting_with_instances(model, {"pred_boxes": Boxes, "scores": Tensor})
    assert isinstance(scripted, torch.jit.ScriptModule)

    out = scripted(torch.tensor(BOXES), torch.tensor(SCORES))
    assert tuple(out.image_size) == (10, 20)
    assert out.has("scores")
    assert not out.has("pred_classes")
    assert len(out) == 2
    fields = out.get_fields()
    assert sorted(fields.keys()) == ["pred_boxes", "scores"]
    assert fields["pred_boxes"].tolist() == [BOXES[0], BOXES[2]]
    assert torch.allclose(fields["scores"], torch.tensor([0.9, 0.7]))

    converted = convert_scripted_instances(out)
    assert isinstance(converted, Instances)
    eager = model(torch.tensor(BOXES), torch.tensor(SCORES))
    assert torch.equal(converted.pred_boxes.tensor, eager.pred_boxes.tensor)
    assert torch.equal(converted.scores, eager.scores)


def test_scripting_with_instances_requires_eval_mode():
    model = KeepConfident()
    assert model.training
    with pytest.raises(AssertionError, match="only support exporting models in evaluation mode"):
        scripting_with_instances(model, {"pred_boxes": Boxes, "scores": Tensor})


def test_scripting_with_instances_other_fields_afterwards_and_after_a_failure():
    first = scripting_with_instances(
        KeepConfident().eval(), {"pred_boxes": Boxes, "scores": Tensor}
    )
    assert len(first(torch.tensor(BOXES), torch.tensor(SCORES))) == 2

    # another model with other fields can be scripted after the first
    second = scripting_with_instances(ProposalAreas().eval(), {"proposal_boxes": Boxes})
    assert second(torch.tensor(BOXES)).tolist() == [1.0, 4.0, 12.0]

    # a field the model uses but that is not declared cannot be compiled
    with pytest.raises(RuntimeError):
        scripting_with_instances(KeepConfident().eval(), {"pred_boxes": Boxes})

    # the failure leaves nothing behind: the full set of fields works again
    third = scripting_with_instances(
        KeepConfident().eval(), {"pred_boxes": Boxes, "scores": Tensor}
    )
    out = convert_scripted_instances(third(torch.tensor(BOXES), torch.tensor(SCORES)))
    assert out.pred_boxes.tensor.tolist() == [BOXES[0], BOXES[2]]
    # and the first scripted model still runs
    assert len(first(torch.tensor(BOXES), torch.tensor([0.9, 0.8, 0.7]))) == 3


def test_patch_instances_yields_class_with_static_fields():
    with patch_instances({"a": Tensor, "b": Boxes}) as new_instances:
        x = new_instances((3, 4))
        assert x.image_size == (3, 4)
        assert not x.has("a")
        assert not x.has("b")
        assert not x.has("zz")
        assert x.get_fields() == {}
        with pytest.raises(NotImplementedError, match="Empty Instances does not support __len__!"):
            len(x)
        with pytest.raises(AssertionError, match="b is None and cannot be accessed!"):
            x.b

        x.a = torch.tensor([1.0, 2.0])
        assert x.has("a")
        assert not x.has("b")
        assert len(x) == 2
        assert x.a.tolist() == [1.0, 2.0]
        fields = x.get_fields()
        assert list(fields.keys()) == ["a"]
        assert fields["a"].tolist() == [1.0, 2.0]

        picked = x[torch.tensor([False, True])]
        assert isinstance(picked, new_instances)
        assert picked.image_size == (3, 4)
        assert picked.a.tolist() == [2.0]
        assert not picked.has("b")

        joined = x.cat([x, picked])
        assert joined.a.tolist() == [1.0, 2.0, 2.0]

        moved = x.to(torch.device("cpu"))
        assert isinstance(moved, new_instances)
        assert moved.a.tolist() == [1.0, 2.0]


def test_patch_instances_from_instances_copies_fields():
    inst = Instances((5, 6), a=torch.tensor([1.0]), b=Boxes(torch.ones(1, 4)))
    with patch_instances({"a": Tensor, "b": Boxes}) as new_instances:
        z = new_instances.from_instances(inst)
        assert isinstance(z, new_instances)
        assert tuple(z.image_size) == (5, 6)
        assert z.a.tolist() == [1.0]
        assert isinstance(z.b, Boxes)
        assert z.b.tensor.tolist() == [[1.0, 1.0, 1.0, 1.0]]
        fields = z.get_fields()
        assert sorted(fields.keys()) == ["a", "b"]
        assert fields["b"].tolist() == [[1.0, 1.0, 1.0, 1.0]]
        # a copy: changing the original afterwards does not change it
        inst.a.fill_(7.0)
        assert z.a.tolist() == [1.0]

        with pytest.raises(AssertionError, match="No attribute named q in"):
            new_instances.from_instances(Instances((5, 6), q=torch.tensor([1.0])))


def test_patch_instances_gives_a_new_class_each_time_and_accepts_no_fields():
    with patch_instances({"a": Tensor}) as first:
        first_name = first.__name__
    with patch_instances({"a": Tensor}) as second:
        assert second.__name__ != first_name
        assert second((1, 2)).image_size == (1, 2)
    with patch_instances({}) as empty:
        e = empty((1, 2))
        assert e.image_size == (1, 2)
        assert e.get_fields() == {}
        assert not e.has("a")


def test_patch_instances_makes_instances_scriptable_only_inside():
    with patch_instances({"proposal_boxes": Boxes}):
        scripted = torch.jit.script(ProposalAreas().eval())
        assert scripted(torch.tensor(BOXES)).tolist() == [1.0, 4.0, 12.0]
    # outside the context the eager class is back to what it was
    inst = Instances((10, 20), proposal_boxes=Boxes(torch.tensor(BOXES)))
    assert len(inst) == 3
    assert ProposalAreas()(torch.tensor(BOXES)).tolist() == [1.0, 4.0, 12.0]


def test_freeze_training_mode_compiles_training_branch_away_and_reverts():
    class Inner(nn.Module):
        def forward(self, x):
            if self.training:
                return x + 1
            return x

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner()

        def forward(self, x):
            return self.inner(x)

    model = Outer().eval()
    with freeze_training_mode(model):
        frozen = torch.jit.script(model)
        assert "training" not in frozen.inner.code
        assert frozen(torch.tensor([1.0])).tolist() == [1.0]

    # after the context, the training attribute is an ordinary flag again
    again = torch.jit.script(Outer().eval())
    assert "training" in again.inner.code
    assert again(torch.tensor([1.0])).tolist() == [1.0]
    again.train()
    assert again(torch.tensor([1.0])).tolist() == [2.0]
    # the eager model is untouched
    assert not model.training
    assert model(torch.tensor([1.0])).tolist() == [1.0]
    model.train()
    assert model(torch.tensor([1.0])).tolist() == [2.0]


def test_patch_builtin_len_trace_follows_the_number_of_instances():
    from detectron2.layers import ShapeSpec
    from detectron2.modeling.roi_heads import KRCNNConvDeconvUpsampleHead

    torch.manual_seed(0)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = KRCNNConvDeconvUpsampleHead(
                ShapeSpec(channels=4, height=14, width=14), num_keypoints=3, conv_dims=(4,)
            )

        def forward(self, x, box1, box2):
            inst = [
                Instances((100, 100), pred_boxes=Boxes(box1)),
                Instances((100, 100), pred_boxes=Boxes(box2)),
            ]
            return tuple(i.pred_keypoints for i in self.model(x, inst))

    def boxes(n):
        lo = torch.arange(n, dtype=torch.float32).reshape(n, 1) * 3 + 1
        return torch.cat([lo, lo + 2, lo + 30, lo + 40], dim=1)

    model = Head().eval()
    trace_inputs = (torch.randn(3, 4, 14, 14), boxes(2), boxes(1))
    inputs = (torch.randn(4, 4, 14, 14), boxes(1), boxes(3))
    with torch.no_grad():
        before = model(*inputs)
        with patch_builtin_len(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = torch.jit.trace(model, trace_inputs, check_trace=False)
            inside = model(*inputs)
        with patch_builtin_len(modules=["detectron2.modeling.roi_heads.box_head"]):
            inside_extra = model(*inputs)
        traced = trace(*inputs)
        after = model(*inputs)

    assert [tuple(x.shape) for x in before] == [(1, 3, 3), (3, 3, 3)]
    # the trace made with 2 and 1 boxes splits its result for 1 and 3 boxes
    assert [tuple(x.shape) for x in traced] == [(1, 3, 3), (3, 3, 3)]
    for other in (traced, inside, inside_extra, after):
        assert len(other) == len(before)
        for a, b in zip(before, other):
            assert torch.allclose(a, b, atol=1e-5)


class Double(nn.Module):
    def forward(self, x):
        return x * 2


class DoublePlusOne(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Double()

    def forward(self, x):
        return self.a(x) + 1


def test_dump_ir_of_scripted_module_writes_four_files(tmp_path):
    out_dir = tmp_path / "not" / "yet" / "there"
    ret = dump_torchscript_IR(torch.jit.script(DoublePlusOne()), str(out_dir))
    assert ret is None
    assert sorted(os.listdir(out_dir)) == [
        "model.txt",
        "model_ts_IR.txt",
        "model_ts_IR_inlined.txt",
        "model_ts_code.txt",
    ]
    code = read(out_dir / "model_ts_code.txt")
    assert code.startswith("\nCode for root model, type=DoublePlusOne:\n")
    assert "\nCode for .a, type=Double:\n" in code
    assert code.index("Code for root model") < code.index("Code for .a")
    assert "torch.mul(x, 2)" in code
    assert code.count("\n" + "-" * 80) == 2
    assert code.endswith("-" * 80)

    ir = read(out_dir / "model_ts_IR.txt")
    assert "method forward" in ir
    assert "prim::CallMethod" in ir
    inlined = read(out_dir / "model_ts_IR_inlined.txt")
    assert inlined.startswith("graph(")
    assert "aten::mul" in inlined and "aten::add" in inlined
    assert "prim::CallMethod" not in inlined

    text = read(out_dir / "model.txt")
    assert "original_name=DoublePlusOne" in text
    assert "(a): " in text and "original_name=Double)" in text


def test_dump_ir_of_traced_module(tmp_path):
    traced = torch.jit.trace(DoublePlusOne(), (torch.ones(2),))
    dump_torchscript_IR(traced, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == [
        "model.txt",
        "model_ts_IR.txt",
        "model_ts_IR_inlined.txt",
        "model_ts_code.txt",
    ]
    code = read(tmp_path / "model_ts_code.txt")
    assert code.startswith("\nCode for root model, type=DoublePlusOne:\n")
    assert "\nCode for .a, type=Double:\n" in code
    assert "torch.mul(" in code
    assert code.count("\n" + "-" * 80) == 2
    assert "method forward" in read(tmp_path / "model_ts_IR.txt")
    inlined = read(tmp_path / "model_ts_IR_inlined.txt")
    assert inlined.startswith("graph(")
    assert "aten::mul" in inlined and "aten::add" in inlined
    assert "original_name=DoublePlusOne" in read(tmp_path / "model.txt")


def test_dump_ir_of_script_function_writes_three_files_and_overwrites(tmp_path):
    @torch.jit.script
    def add(x, y):
        return x + y

    @torch.jit.script
    def sub(x, y):
        return x - y

    dump_torchscript_IR(add, str(tmp_path))
    names = ["model_ts_IR.txt", "model_ts_IR_inlined.txt", "model_ts_code.txt"]
    assert sorted(os.listdir(tmp_path)) == names
    assert read(tmp_path / "model_ts_code.txt") == (
        "def add(x: Tensor,\n    y: Tensor) -> Tensor:\n  return torch.add(x, y)\n"
    )
    for name in ("model_ts_IR.txt", "model_ts_IR_inlined.txt"):
        graph = read(tmp_path / name)
        assert graph.startswith("graph(%x.1 : Tensor,\n      %y.1 : Tensor):\n")
        assert "aten::add" in graph

    # a second dump into the same directory replaces what the first wrote
    dump_torchscript_IR(sub, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == names
    assert read(tmp_path / "model_ts_code.txt") == (
        "def sub(x: Tensor,\n    y: Tensor) -> Tensor:\n  return torch.sub(x, y)\n"
    )
    assert "aten::sub" in read(tmp_path / "model_ts_IR.txt")
    assert "aten::add" not in read(tmp_path / "model_ts_IR.txt")


def test_dump_ir_of_traced_function(tmp_path):
    def diff(x, y):
        return x - y

    traced = torch.jit.trace(diff, (torch.ones(2), torch.ones(2)))
    dump_torchscript_IR(traced, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == [
        "model_ts_IR.txt",
        "model_ts_IR_inlined.txt",
        "model_ts_code.txt",
    ]
    assert read(tmp_path / "model_ts_code.txt") == (
        "def diff(x: Tensor,\n    y: Tensor) -> Tensor:\n  return torch.sub(x, y)\n"
    )
    assert "aten::sub" in read(tmp_path / "model_ts_IR.txt")
    assert "aten::sub" in read(tmp_path / "model_ts_IR_inlined.txt")
