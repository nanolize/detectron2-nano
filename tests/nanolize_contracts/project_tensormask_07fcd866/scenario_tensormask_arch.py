"""Inputs to the public methods of TensorMask whose results are recorded on the original."""
import pathlib
import sys

import torch

for base in (pathlib.Path(__file__).resolve().parents[3], pathlib.Path.cwd()):
    project_dir = base / "projects" / "TensorMask"
    if project_dir.is_dir() and str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

from detectron2.config import CfgNode, get_cfg  # noqa: E402
from detectron2.layers import ShapeSpec  # noqa: E402
from detectron2.modeling import BACKBONE_REGISTRY, Backbone  # noqa: E402
from detectron2.structures import BitMasks, Boxes, Instances  # noqa: E402

from tensormask.arch import TensorMask  # noqa: E402


@BACKBONE_REGISTRY.register()
class NanolizeTensorMaskScenarioBackbone(Backbone):
    def __init__(self, cfg, input_shape):
        super().__init__()

    def forward(self, x):
        n, h, w = x.shape[0], x.shape[2], x.shape[3]
        return {
            "p2": x.new_zeros((n, 4, h // 4, w // 4)),
            "p3": x.new_zeros((n, 4, h // 8, w // 8)),
        }

    def output_shape(self):
        return {"p2": ShapeSpec(channels=4, stride=4), "p3": ShapeSpec(channels=4, stride=8)}

    @property
    def size_divisibility(self):
        return 8


def make_model(*extra):
    cfg = get_cfg()
    cfg.MODEL.set_new_allowed(True)
    cfg.merge_from_other_cfg(
        CfgNode(
            {
                "MODEL": {
                    "TENSOR_MASK": {
                        "IN_FEATURES": ["p2", "p3"],
                        "NUM_CONVS": 1,
                        "NUM_CLASSES": 3,
                        "CLS_CHANNELS": 8,
                        "SCORE_THRESH_TEST": 0.05,
                        "TOPK_CANDIDATES_TEST": 6000,
                        "NMS_THRESH_TEST": 0.5,
                        "BBOX_CHANNELS": 8,
                        "BBOX_REG_WEIGHTS": (1.5, 1.5, 0.75, 0.75),
                        "FOCAL_LOSS_GAMMA": 3.0,
                        "FOCAL_LOSS_ALPHA": 0.3,
                        "MASK_CHANNELS": 8,
                        "MASK_LOSS_WEIGHT": 2.0,
                        "POSITIVE_WEIGHT": 1.5,
                        "ALIGNED_ON": False,
                        "BIPYRAMID_ON": False,
                    }
                }
            }
        )
    )
    cfg.merge_from_list(
        [
            "MODEL.META_ARCHITECTURE", "TensorMask",
            "MODEL.MASK_ON", True,
            "MODEL.DEVICE", "cpu",
            "MODEL.BACKBONE.NAME", "NanolizeTensorMaskScenarioBackbone",
            "MODEL.ANCHOR_GENERATOR.SIZES", [[44, 60], [88, 120]],
            "MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS", [[1.0]],
            "MODEL.PIXEL_MEAN", [10.0, 20.0, 30.0],
            "MODEL.PIXEL_STD", [2.0, 4.0, 5.0],
        ]
        + list(extra)
    )
    return TensorMask(cfg)


def one_image_anchors():
    level0 = Boxes(
        torch.tensor(
            [[10.0, 10, 54, 54], [2, 2, 62, 62], [14, 10, 58, 54], [18, 10, 62, 54]]
        )
    )
    level1 = Boxes(torch.tensor([[-12.0, -12, 76, 76], [0, 0, 88, 88]]))
    units = [torch.full((4,), 4.0), torch.full((2,), 8.0)]
    indexes = [
        torch.tensor([[0, 0, 8, 8, 0], [0, 0, 8, 8, 1], [0, 0, 8, 9, 0], [0, 0, 8, 10, 0]]),
        torch.tensor([[1, 0, 4, 4, 0], [1, 0, 5, 5, 0]]),
    ]
    return [level0, level1], units, indexes


def make_target(boxes, classes, size=(64, 64), left=30):
    masks = torch.zeros((len(classes),) + size, dtype=torch.bool)
    masks[:, :, :left] = True
    return Instances(
        size,
        gt_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)),
        gt_classes=torch.tensor(classes, dtype=torch.int64),
        gt_masks=BitMasks(masks),
    )


def rounded(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return rounded(value.tolist())
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    return value


def show_ground_truth(model, target):
    anchors, units, indexes = one_image_anchors()
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    return {
        "classes": rounded(class_info[0]),
        "valid": rounded(class_info[1]),
        "deltas": rounded(delta_info[0]),
        "foreground": rounded(delta_info[1]),
        "mask_shapes": [[None if m is None else list(m.shape) for m in lv] for lv in mask_info[0]],
        "mask_rows": [[None if m is None else m.sum(dim=2).tolist() for m in lv] for lv in mask_info[0]],
        "mask_locations": [[rounded(m) for m in lv] for lv in mask_info[1]],
        "num_fg": num_fg,
    }


def scenario_ground_truth_box_off_centre_by_one_unit():
    return show_ground_truth(make_model(), make_target([[24.0, 20, 48, 44]], [0]))


def scenario_ground_truth_box_touching_anchor_border():
    return show_ground_truth(make_model(), make_target([[10.0, 10, 54, 54]], [1]))


def scenario_ground_truth_box_larger_than_every_anchor():
    return show_ground_truth(make_model(), make_target([[-40.0, -40, 104, 104]], [2]))


def scenario_ground_truth_three_boxes_with_bipyramid_masks():
    model = make_model("MODEL.TENSOR_MASK.BIPYRAMID_ON", True)
    target = make_target(
        [[20.0, 20, 44, 44], [6, 6, 58, 58], [0, 0, 64, 64]], [2, 0, 1], left=40
    )
    return show_ground_truth(model, target)


def show_losses(model, target, logit, delta, mask_logit):
    anchors, units, indexes = one_image_anchors()
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    logits = [torch.full((1, 6, 1, 2), logit), torch.full((1, 6, 1, 1), logit)]
    deltas = [torch.full((1, 8, 1, 2), delta), torch.full((1, 8, 1, 1), delta)]
    masks = [
        [torch.full((1, 121, 12, 12), mask_logit), torch.full((1, 225, 12, 12), mask_logit)],
        [torch.full((1, 121, 6, 6), mask_logit), torch.full((1, 225, 6, 6), mask_logit)],
    ]
    losses = model.losses(class_info, delta_info, mask_info, num_fg, logits, deltas, masks)
    return {name: round(value.item(), 4) + 0.0 for name, value in sorted(losses.items())}


def scenario_losses_two_boxes_nonzero_predictions():
    target = make_target([[20.0, 20, 44, 44], [6, 6, 58, 58]], [2, 0])
    return show_losses(make_model(), target, 1.5, -0.25, 0.75)


def scenario_losses_no_boxes_nonzero_predictions():
    return show_losses(make_model(), make_target([], []), 1.5, -0.25, 0.75)


def scenario_losses_two_boxes_other_focal_and_mask_weights():
    model = make_model(
        "MODEL.TENSOR_MASK.FOCAL_LOSS_ALPHA", 0.5,
        "MODEL.TENSOR_MASK.FOCAL_LOSS_GAMMA", 1.0,
        "MODEL.TENSOR_MASK.MASK_LOSS_WEIGHT", 4.0,
        "MODEL.TENSOR_MASK.POSITIVE_WEIGHT", 3.0,
    )
    target = make_target([[20.0, 20, 44, 44], [6, 6, 58, 58]], [2, 0])
    return show_losses(model, target, -1.0, 0.5, -0.5)


def show_single_image(model, logits, image_size=(64, 80)):
    anchors = Boxes(
        torch.tensor(
            [[10.0, 10, 54, 54], [12, 10, 56, 54], [2, 2, 62, 62], [40, 40, 100, 100]]
        )
    )
    indexes = torch.tensor([[0, 0, 1, 2, 0], [0, 0, 1, 3, 0], [0, 0, 2, 2, 1], [1, 0, 0, 1, 1]])
    deltas = torch.tensor(
        [[0.0, 0, 0, 0], [0.3, -0.3, 0.15, 0.3], [-0.6, 0.6, -0.3, 0.0], [0.0, 0.0, 0.75, 0.75]]
    )
    masks = [
        [torch.full((121, 4, 4), -1.0), torch.full((225, 4, 4), 0.5)],
        [torch.full((121, 2, 2), 1.0), torch.full((225, 2, 2), 2.0)],
    ]
    result, mask_info = model.inference_single_image(
        torch.tensor(logits), deltas, masks, anchors, indexes, image_size
    )
    return {
        "image_size": list(result.image_size),
        "boxes": rounded(result.pred_boxes.tensor),
        "scores": rounded(result.scores),
        "classes": result.pred_classes.tolist(),
        "mask_shapes": [list(m.shape) for m in mask_info[0]],
        "mask_first_values": [round(m.flatten()[0].item(), 4) for m in mask_info[0]],
        "mask_anchors": None if mask_info[1] is None else rounded(mask_info[1].tensor),
    }


LOGITS = [[2.0, -1.0, 0.0], [1.0, 2.5, 0.5], [-0.5, 1.5, -4.0], [-2.0, 3.0, 0.25]]


def scenario_single_image_all_classes_scored_with_moved_boxes():
    return show_single_image(make_model(), LOGITS)


def scenario_single_image_top_three_candidates_only():
    return show_single_image(make_model("MODEL.TENSOR_MASK.TOPK_CANDIDATES_TEST", 3), LOGITS)


def scenario_single_image_two_detections_per_image():
    return show_single_image(make_model("TEST.DETECTIONS_PER_IMAGE", 2), LOGITS)


def scenario_single_image_score_threshold_one_half():
    return show_single_image(make_model("MODEL.TENSOR_MASK.SCORE_THRESH_TEST", 0.5), LOGITS)


def scenario_single_image_masks_off():
    return show_single_image(make_model("MODEL.MASK_ON", False), LOGITS)


def scenario_preprocess_three_images_of_different_sizes():
    model = make_model()
    images = model.preprocess_image(
        [
            {"image": torch.full((3, 3, 4), 20.0)},
            {"image": torch.full((3, 9, 2), 40.0)},
            {"image": torch.full((3, 1, 17), 0.0)},
        ]
    )
    return {
        "shape": list(images.tensor.shape),
        "sizes": [list(s) for s in images.image_sizes],
        "corner_values": rounded(images.tensor[:, :, 0, 0]),
        "sums": rounded(images.tensor.sum(dim=(1, 2, 3))),
    }


def scenario_forward_eval_two_images_low_score_threshold():
    model = make_model(
        "MODEL.TENSOR_MASK.SCORE_THRESH_TEST", 0.005,
        "MODEL.TENSOR_MASK.NMS_THRESH_TEST", 1.0,
        "TEST.DETECTIONS_PER_IMAGE", 1000,
    ).eval()
    with torch.no_grad():
        outputs = model(
            [
                {"image": torch.zeros(3, 16, 8), "height": 32, "width": 24},
                {"image": torch.zeros(3, 8, 8)},
            ]
        )
    shown = []
    for output in outputs:
        inst = output["instances"]
        rows = sorted(
            [cls] + rounded(box)
            for cls, box in zip(inst.pred_classes.tolist(), inst.pred_boxes.tensor.tolist())
        )
        shown.append(
            {
                "image_size": list(inst.image_size),
                "count": len(inst),
                "rows": rows,
                "scores": sorted(set(rounded(inst.scores))),
                "mask_shape": list(inst.pred_masks.shape),
            }
        )
    return shown


def scenario_forward_training_box_in_image_corner():
    model = make_model()
    target = make_target([[0.0, 0, 30, 20]], [2], size=(64, 64), left=64)
    losses = model([{"image": torch.zeros(3, 64, 64), "instances": target}])
    return {name: round(value.item(), 3) + 0.0 for name, value in sorted(losses.items())}
