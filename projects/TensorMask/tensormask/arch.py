# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import math
from typing import List
import torch
import torch.nn.functional as F
from fvcore.nn import sigmoid_focal_loss_star_jit, smooth_l1_loss
from torch import nn

from detectron2.layers.mask_ops import paste_masks_in_image
from detectron2.layers.nms import batched_nms
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import cat
from detectron2.modeling.anchor_generator import DefaultAnchorGenerator
from detectron2.modeling.backbone.build import build_backbone
from detectron2.modeling.box_regression import Box2BoxTransform
from detectron2.modeling.meta_arch.build import META_ARCH_REGISTRY
from detectron2.modeling.meta_arch.dense_detector import permute_to_N_HWA_K
from detectron2.structures.boxes import Boxes
from detectron2.structures.image_list import ImageList
from detectron2.structures.instances import Instances

from tensormask.layers import SwapAlign2Nat

__all__ = ["TensorMask"]


def _flatten_predictions(predictions, num_values):
    """#lvl tensors (N, A x K, Hi, Wi) -> (N, sum(Hi x Wi x A), K), with K = num_values."""
    return cat([permute_to_N_HWA_K(x, num_values) for x in predictions], dim=1)


def _assignment_rule(
    gt_boxes,
    anchor_boxes,
    unit_lengths,
    min_anchor_size,
    scale_thresh=2.0,
    spatial_thresh=1.0,
    uniqueness_on=True,
):
    """
    Assignment rules of https://arxiv.org/abs/1903.12174 for N gt boxes and M
    anchors (Boxes, XYXY) with the unit lengths (M,). An anchor matches a box
    that it contains, when its longer side less the unit length u is at most
    scale_thresh times that of the box (or min_anchor_size) and the centers
    are at most spatial_thresh * u apart.

    Returns for each anchor the index of a matched box (int64) and a label
    (int8): 1 for a match, 0 for none; for several matches 0 if uniqueness_on,
    else -1 (ignored).
    """
    gt_boxes, anchor_boxes = gt_boxes.tensor, anchor_boxes.tensor
    N = gt_boxes.shape[0]
    M = anchor_boxes.shape[0]
    if N == 0 or M == 0:
        return (
            gt_boxes.new_full((N,), 0, dtype=torch.int64),
            gt_boxes.new_full((N,), -1, dtype=torch.int8),
        )

    gt_min, gt_max = gt_boxes[:, None, :2], gt_boxes[:, None, 2:]  # [N,1,2]
    anchor_min, anchor_max = anchor_boxes[:, :2], anchor_boxes[:, 2:]  # [M,2]
    contained = torch.all((anchor_min <= gt_min) & (anchor_max >= gt_max), dim=2)  # [N,M]

    max_anchor_size = (gt_max - gt_min).max(dim=2)[0] * scale_thresh  # [N,1]
    max_anchor_size = max_anchor_size.clamp(min=min_anchor_size)
    # anchors are sampled at steps of the unit length, which their size is reduced by
    anchor_size = (anchor_max - anchor_min).max(dim=1)[0] - unit_lengths  # [M]
    scale_fits = max_anchor_size - anchor_size >= 0

    center_offset = (gt_max + gt_min) / 2 - (anchor_max + anchor_min) / 2  # [N,M,2]
    center_offset /= unit_lengths[:, None]
    centered = torch.sum(center_offset * center_offset, dim=2) <= spatial_thresh * spatial_thresh

    assign_matrix = (contained & scale_fits & centered).int()
    matched_vals, matches = assign_matrix.max(dim=0)
    match_labels = matched_vals.to(torch.int8)
    match_labels[assign_matrix.sum(dim=0) > 1] = 0 if uniqueness_on else -1
    return matches, match_labels


def _paste_mask_lists_in_image(masks, boxes, image_shape, threshold=0.5):
    """masks: list of soft masks (1, Mi, Mi). Returns binary masks (#masks, Himage, Wimage)."""
    if len(masks) == 0:
        return torch.empty((0, 1) + image_shape, dtype=torch.uint8)

    # masks of the same size are pasted together
    mask_sizes = torch.tensor([m.shape[-1] for m in masks])
    groups = [torch.where(mask_sizes == size)[0] for size in torch.unique(mask_sizes).tolist()]
    img_masks = [
        paste_masks_in_image(cat([masks[i] for i in group]), boxes[group], image_shape, threshold)
        for group in groups
    ]
    img_masks = cat(img_masks)
    img_masks_out = torch.empty_like(img_masks)
    img_masks_out[cat(groups), :, :] = img_masks
    return img_masks_out


def _postprocess(results, result_mask_info, output_height, output_width, mask_threshold=0.5):
    """
    Takes what `TensorMask.inference_single_image` returns and the output
    resolution; scales the boxes and the mask anchors in place.
    """
    input_height, input_width = results.image_size
    scale = output_width / input_width, output_height / input_height
    results = Instances((output_height, output_width), **results.get_fields())
    results.pred_boxes.scale(*scale)
    results.pred_boxes.clip(results.image_size)
    nonempty = results.pred_boxes.nonempty()
    results = results[nonempty]

    masks, anchors = result_mask_info
    if masks:
        anchors.scale(*scale)
        results.pred_masks = _paste_mask_lists_in_image(
            [mask for mask, keep in zip(masks, nonempty.tolist()) if keep],
            anchors[nonempty],
            results.image_size,
            threshold=mask_threshold,
        )
    return results


class TensorMaskAnchorGenerator(DefaultAnchorGenerator):
    def grid_anchors_with_unit_lengths_and_indexes(self, grid_sizes):
        """
        Returns per feature level, for its Hi x Wi x A anchors: the anchors
        (-1, 4), their unit lengths (the stride) and their indexes (level, 0
        for the image, h, w, anchor).
        """
        anchors = []
        unit_lengths = []
        indexes = []
        for lvl, ((grid_height, grid_width), stride, base_anchors) in enumerate(
            zip(grid_sizes, self.strides, self.cell_anchors)
        ):
            device = base_anchors.device
            shifts_x = torch.arange(
                0, grid_width * stride, step=stride, dtype=torch.float32, device=device
            )
            shifts_y = torch.arange(
                0, grid_height * stride, step=stride, dtype=torch.float32, device=device
            )
            # both meshgrid calls omit `indexing` on purpose: torch's warning about it is observed output
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x)
            shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=2)
            cur_anchors = (shifts[:, :, None, :] + base_anchors.view(1, 1, -1, 4)).view(-1, 4)
            anchors.append(cur_anchors)
            unit_lengths.append(
                torch.full((cur_anchors.shape[0],), stride, dtype=torch.float32, device=device)
            )
            ranges = [
                torch.arange(start, end, dtype=torch.int64, device=device)
                for start, end in (
                    (lvl, lvl + 1),
                    (0, 1),
                    (0, grid_height),
                    (0, grid_width),
                    (0, base_anchors.shape[0]),
                )
            ]
            indexes.append(torch.stack(torch.meshgrid(*ranges), dim=5).view(-1, 5))
        return anchors, unit_lengths, indexes

    def forward(self, features):
        """Returns anchors (Boxes), unit lengths and indexes as [image][level] lists."""
        num_images = len(features[0])
        grid_sizes = [feature_map.shape[-2:] for feature_map in features]
        anchors, unit_lengths, indexes = self.grid_anchors_with_unit_lengths_and_indexes(grid_sizes)
        anchors = [Boxes(x) for x in anchors]
        return tuple(
            [copy.deepcopy(per_image) for _ in range(num_images)]
            for per_image in (anchors, unit_lengths, indexes)
        )


@META_ARCH_REGISTRY.register()
class TensorMask(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        tm_cfg = cfg.MODEL.TENSOR_MASK
        self.num_classes = tm_cfg.NUM_CLASSES
        self.in_features = tm_cfg.IN_FEATURES
        self.anchor_sizes = cfg.MODEL.ANCHOR_GENERATOR.SIZES
        self.num_levels = len(cfg.MODEL.ANCHOR_GENERATOR.SIZES)
        self.focal_loss_alpha = tm_cfg.FOCAL_LOSS_ALPHA
        self.focal_loss_gamma = tm_cfg.FOCAL_LOSS_GAMMA
        self.score_threshold = tm_cfg.SCORE_THRESH_TEST
        self.topk_candidates = tm_cfg.TOPK_CANDIDATES_TEST
        self.nms_threshold = tm_cfg.NMS_THRESH_TEST
        self.detections_im = cfg.TEST.DETECTIONS_PER_IMAGE
        self.mask_on = cfg.MODEL.MASK_ON
        self.mask_loss_weight = tm_cfg.MASK_LOSS_WEIGHT
        self.mask_pos_weight = torch.tensor(tm_cfg.POSITIVE_WEIGHT, dtype=torch.float32)
        self.bipyramid_on = tm_cfg.BIPYRAMID_ON

        self.backbone = build_backbone(cfg)

        backbone_shape = self.backbone.output_shape()
        feature_shapes = [backbone_shape[f] for f in self.in_features]
        min_stride = feature_shapes[0].stride
        self.anchor_generator = TensorMaskAnchorGenerator(cfg, feature_shapes)
        self.num_anchors = self.anchor_generator.num_cell_anchors[0]
        anchors_min_level = cfg.MODEL.ANCHOR_GENERATOR.SIZES[0]
        # side of the masks of each anchor at the first level, in cells
        self.mask_sizes = [size // min_stride for size in anchors_min_level]
        self.min_anchor_size = min(anchors_min_level) - min_stride

        self.head = TensorMaskHead(
            cfg, self.num_levels, self.num_anchors, self.mask_sizes, feature_shapes
        )
        self.box2box_transform = Box2BoxTransform(weights=tm_cfg.BBOX_REG_WEIGHTS)
        self.register_buffer("pixel_mean", torch.tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1), False)

    @property
    def device(self):
        return self.pixel_mean.device

    def _mask_size(self, lvl, anc):
        return self.mask_sizes[anc] * (2**lvl if self.bipyramid_on else 1)

    def forward(self, batched_inputs):
        """
        batched_inputs: dicts with "image" (C, H, W), "instances" in training
        and optionally the output resolution "height" and "width".
        """
        images = self.preprocess_image(batched_inputs)
        if "instances" in batched_inputs[0]:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        else:
            gt_instances = None

        features = self.backbone(images.tensor)
        features = [features[f] for f in self.in_features]
        pred_logits, pred_deltas, pred_masks = self.head(features)
        anchors, unit_lengths, indexes = self.anchor_generator(features)

        if self.training:
            gt_info = self.get_ground_truth(anchors, unit_lengths, indexes, gt_instances)
            return self.losses(*gt_info, pred_logits, pred_deltas, pred_masks)

        results = self.inference(pred_logits, pred_deltas, pred_masks, anchors, indexes, images)
        processed_results = []
        for (result_box, result_mask), input_im, image_size in zip(
            results, batched_inputs, images.image_sizes
        ):
            height = input_im.get("height", image_size[0])
            width = input_im.get("width", image_size[1])
            r = _postprocess(result_box, result_mask, height, width)
            processed_results.append({"instances": r})
        return processed_results

    def losses(
        self,
        gt_class_info,
        gt_delta_info,
        gt_mask_info,
        num_fg,
        pred_logits,
        pred_deltas,
        pred_masks,
    ):
        """Takes the output of `get_ground_truth` and of the head."""
        gt_classes_target, gt_valid_inds = gt_class_info
        gt_deltas, gt_fg_inds = gt_delta_info
        gt_masks, gt_mask_inds = gt_mask_info
        loss_normalizer = torch.tensor(max(1, num_fg), dtype=torch.float32, device=self.device)

        pred_logits = _flatten_predictions(pred_logits, self.num_classes).view(-1, self.num_classes)
        pred_deltas = _flatten_predictions(pred_deltas, 4).view(-1, 4)
        loss_cls = (
            sigmoid_focal_loss_star_jit(
                pred_logits[gt_valid_inds],
                gt_classes_target[gt_valid_inds],
                alpha=self.focal_loss_alpha,
                gamma=self.focal_loss_gamma,
                reduction="sum",
            )
            / loss_normalizer
        )

        if num_fg == 0:
            loss_box_reg = pred_deltas.sum() * 0
        else:
            loss_box_reg = (
                smooth_l1_loss(pred_deltas[gt_fg_inds], gt_deltas, beta=0.0, reduction="sum")
                / loss_normalizer
            )
        losses = {"loss_cls": loss_cls, "loss_box_reg": loss_box_reg}

        if self.mask_on:
            loss_mask = 0
            for lvl in range(self.num_levels):
                for anc in range(self.num_anchors):
                    inds = gt_mask_inds[lvl][anc]
                    if inds is None:
                        loss_mask += pred_masks[lvl][anc][0, 0, 0, 0] * 0
                        continue
                    mask_size = self._mask_size(lvl, anc)
                    # masks of every size weigh the same
                    pixel_weight = torch.tensor(
                        self.mask_loss_weight / (mask_size**2),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    # (#masks, V x U) at the locations (N, H, W) of the gt masks
                    cur_pred_masks = pred_masks[lvl][anc][inds[:, 0], :, inds[:, 1], inds[:, 2]]
                    loss_mask += F.binary_cross_entropy_with_logits(
                        cur_pred_masks.view(-1, mask_size, mask_size),
                        gt_masks[lvl][anc].to(dtype=torch.float32),
                        reduction="sum",
                        weight=pixel_weight,
                        pos_weight=self.mask_pos_weight,
                    )
            losses["loss_mask"] = loss_mask / loss_normalizer
        return losses

    @torch.no_grad()
    def get_ground_truth(self, anchors, unit_lengths, indexes, targets):
        """
        Takes the output of the anchor generator and the gt Instances of each
        image. With R anchors in the batch, F of them foreground, returns:
            gt_class_info: one-hot labels (R, #classes), bool (R,) of the
                anchors that are not ignored
            gt_delta_info: box deltas (F, 4) or None, bool (R,) of the
                foreground anchors
            gt_mask_info: as [level][anchor] lists, the gt masks (#masks, M, M)
                and their locations (#masks, 3) as (image, h, w); None if empty
            num_fg: F
        """
        gt_classes = []
        gt_deltas = []
        gt_masks = [[[] for _ in range(self.num_anchors)] for _ in range(self.num_levels)]
        gt_mask_inds = [[[] for _ in range(self.num_anchors)] for _ in range(self.num_levels)]

        num_fg = 0
        for i, (anchors_im, unit_lengths_im, indexes_im, targets_im) in enumerate(
            zip(anchors, unit_lengths, indexes, targets)
        ):
            anchors_im = Boxes.cat(anchors_im)
            unit_lengths_im = cat(unit_lengths_im)
            indexes_im = cat(indexes_im)
            # background until matched; -1 for ignored anchors
            gt_classes_i = torch.full_like(
                unit_lengths_im, self.num_classes, dtype=torch.int64, device=self.device
            )
            gt_classes.append(gt_classes_i)
            if len(targets_im) == 0:
                continue
            gt_matched_inds, anchor_labels = _assignment_rule(
                targets_im.gt_boxes, anchors_im, unit_lengths_im, self.min_anchor_size
            )
            fg_inds = anchor_labels == 1
            fg_anchors = anchors_im[fg_inds]
            num_fg += len(fg_anchors)
            gt_fg_matched_inds = gt_matched_inds[fg_inds]
            gt_classes_i[fg_inds] = targets_im.gt_classes[gt_fg_matched_inds]
            gt_classes_i[anchor_labels == -1] = -1

            matched_gt_boxes = targets_im[gt_fg_matched_inds].gt_boxes
            gt_deltas.append(
                self.box2box_transform.get_deltas(fg_anchors.tensor, matched_gt_boxes.tensor)
            )

            if not self.mask_on:
                continue
            matched_indexes = indexes_im[fg_inds, :]
            for lvl in range(self.num_levels):
                for anc in range(self.num_anchors):
                    selected = (matched_indexes[:, 0] == lvl) & (matched_indexes[:, 4] == anc)
                    if not torch.any(selected):
                        continue
                    gt_masks[lvl][anc].append(
                        targets_im[gt_fg_matched_inds[selected]].gt_masks.crop_and_resize(
                            fg_anchors[selected].tensor, self._mask_size(lvl, anc)
                        )
                    )
                    mask_inds = matched_indexes[selected, 1:4]
                    mask_inds[:, 0] = i
                    gt_mask_inds[lvl][anc].append(mask_inds)

        gt_classes = cat(gt_classes)
        gt_valid_inds = gt_classes >= 0
        gt_fg_inds = gt_valid_inds & (gt_classes < self.num_classes)
        gt_classes_target = torch.zeros(
            (gt_classes.shape[0], self.num_classes), dtype=torch.float32, device=self.device
        )
        gt_classes_target[gt_fg_inds, gt_classes[gt_fg_inds]] = 1
        gt_deltas = cat(gt_deltas) if gt_deltas else None

        gt_masks = [[cat(mla) if mla else None for mla in ml] for ml in gt_masks]
        gt_mask_inds = [[cat(ila) if ila else None for ila in il] for il in gt_mask_inds]
        return (
            (gt_classes_target, gt_valid_inds),
            (gt_deltas, gt_fg_inds),
            (gt_masks, gt_mask_inds),
            num_fg,
        )

    def inference(self, pred_logits, pred_deltas, pred_masks, anchors, indexes, images):
        """Returns, for each image of the ImageList, what `inference_single_image` returns."""
        assert len(anchors) == len(images)
        pred_logits = _flatten_predictions(pred_logits, self.num_classes)
        pred_deltas = _flatten_predictions(pred_deltas, 4)

        results = []
        for img_idx, (anchors_im, indexes_im) in enumerate(zip(anchors, indexes)):
            if self.mask_on:
                masks_im = [[mla[img_idx] for mla in ml] for ml in pred_masks]
            else:
                masks_im = [None] * self.num_levels
            results.append(
                self.inference_single_image(
                    pred_logits[img_idx],
                    pred_deltas[img_idx],
                    masks_im,
                    Boxes.cat(anchors_im),
                    cat(indexes_im),
                    tuple(images.image_sizes[img_idx]),
                )
            )
        return results

    def inference_single_image(
        self, pred_logits, pred_deltas, pred_masks, anchors, indexes, image_size
    ):
        """
        Args:
            pred_logits: (R, K) for the R anchors of the image; turned into
                probabilities in place
            pred_deltas: (R, 4)
            pred_masks: [level][anchor] lists of (M x M, Hi, Wi)
            anchors (Boxes), indexes: the R anchors and their indexes (R, 5)

        Returns:
            Instances with pred_boxes, scores and pred_classes, and the pair
            of the soft masks (1, M, M) of the detections and their anchors
            (Boxes); ([], None) without masks.
        """
        pred_logits = pred_logits.flatten().sigmoid_()
        logits_top_idxs = torch.where(pred_logits > self.score_threshold)[0]
        num_topk = min(self.topk_candidates, logits_top_idxs.shape[0])
        pred_prob, topk_idxs = pred_logits[logits_top_idxs].sort(descending=True)
        pred_prob = pred_prob[:num_topk]
        top_idxs = logits_top_idxs[topk_idxs[:num_topk]]

        cls_idxs = top_idxs % self.num_classes
        # now the index of the anchor
        top_idxs //= self.num_classes
        pred_boxes = self.box2box_transform.apply_deltas(
            pred_deltas[top_idxs], anchors[top_idxs].tensor
        )
        keep = batched_nms(pred_boxes, pred_prob, cls_idxs, self.nms_threshold)
        keep = keep[: self.detections_im]

        results = Instances(image_size)
        results.pred_boxes = Boxes(pred_boxes[keep])
        results.scores = pred_prob[keep]
        results.pred_classes = cls_idxs[keep]

        result_masks, result_anchors = [], None
        if self.mask_on:
            result_anchors = anchors[top_idxs][keep]
            for lvl, _, h, w, anc in indexes[top_idxs][keep].tolist():
                mask_size = self._mask_size(lvl, anc)
                result_masks.append(
                    torch.sigmoid(pred_masks[lvl][anc][:, h, w].view(1, mask_size, mask_size))
                )

        return results, (result_masks, result_anchors)

    def preprocess_image(self, batched_inputs):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        return ImageList.from_tensors(images, self.backbone.size_divisibility)


def _conv_tower(in_channels, channels, num_convs):
    """Returns the tower and the number of its output channels."""
    layers = []
    for _ in range(num_convs):
        layers += [nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1), nn.ReLU()]
        in_channels = channels
    return nn.Sequential(*layers), in_channels


class TensorMaskHead(nn.Module):
    def __init__(self, cfg, num_levels, num_anchors, mask_sizes, input_shape: List[ShapeSpec]):
        super().__init__()
        tm_cfg = cfg.MODEL.TENSOR_MASK
        self.in_features = tm_cfg.IN_FEATURES
        in_channels = input_shape[0].channels
        num_convs = tm_cfg.NUM_CONVS
        self.mask_on = cfg.MODEL.MASK_ON
        self.mask_sizes = mask_sizes
        self.align_on = tm_cfg.ALIGNED_ON
        self.bipyramid_on = tm_cfg.BIPYRAMID_ON

        self.cls_subnet, channels = _conv_tower(in_channels, tm_cfg.CLS_CHANNELS, num_convs)
        self.cls_score = nn.Conv2d(
            channels, num_anchors * tm_cfg.NUM_CLASSES, kernel_size=3, stride=1, padding=1
        )
        self.bbox_subnet, channels = _conv_tower(in_channels, tm_cfg.BBOX_CHANNELS, num_convs)
        self.bbox_pred = nn.Conv2d(channels, num_anchors * 4, kernel_size=3, stride=1, padding=1)

        if self.mask_on:
            self.mask_subnet, channels = _conv_tower(in_channels, tm_cfg.MASK_CHANNELS, num_convs)
            for mask_size in self.mask_sizes:
                self.add_module(
                    "mask_pred_%02d" % mask_size,
                    nn.Conv2d(channels, mask_size * mask_size, kernel_size=1, stride=1, padding=0),
                )
            if self.align_on:
                if self.bipyramid_on:
                    for lvl in range(num_levels):
                        setattr(self, "align2nat_%02d" % lvl, SwapAlign2Nat(2**lvl))
                    # fuses the upsampled features of a level with the finest ones
                    self.mask_fuse = nn.Sequential(
                        nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),
                    )
                else:
                    self.align2nat = SwapAlign2Nat(1)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                torch.nn.init.normal_(layer.weight, mean=0, std=0.01)
                torch.nn.init.constant_(layer.bias, 0)

        # the scores start at a prior probability of 0.01, which stabilizes the training
        bias_value = -(math.log((1 - 0.01) / 0.01))
        torch.nn.init.constant_(self.cls_score.bias, bias_value)

    def forward(self, features):
        """
        Returns per level the logits (N, A x K, Hi, Wi), the box deltas
        (N, A x 4, Hi, Wi) and, unless None, a list with the masks
        (N, M x M, Hi, Wi) of each of the A anchors.
        """
        pred_logits = [self.cls_score(self.cls_subnet(x)) for x in features]
        pred_deltas = [self.bbox_pred(self.bbox_subnet(x)) for x in features]
        if not self.mask_on:
            return pred_logits, pred_deltas, None

        mask_feats = [self.mask_subnet(x) for x in features]
        if self.bipyramid_on:
            mask_feat_high_res = mask_feats[0]
            H, W = mask_feat_high_res.shape[-2:]
            for lvl, mask_feat in enumerate(mask_feats):
                if lvl > 0:
                    mask_feat = F.interpolate(
                        mask_feat, scale_factor=2.0**lvl, mode="bilinear", align_corners=False
                    )
                mask_feats[lvl] = self.mask_fuse(mask_feat[:, :, :H, :W] + mask_feat_high_res)

        pred_masks = []
        for lvl, mask_feat in enumerate(mask_feats):
            cur_masks = []
            for mask_size in self.mask_sizes:
                cur_mask = getattr(self, "mask_pred_%02d" % mask_size)(mask_feat)
                if self.align_on:
                    if self.bipyramid_on:
                        cur_mask = getattr(self, "align2nat_%02d" % lvl)(cur_mask)
                    else:
                        cur_mask = self.align2nat(cur_mask)
                cur_masks.append(cur_mask)
            pred_masks.append(cur_masks)
        return pred_logits, pred_deltas, pred_masks
