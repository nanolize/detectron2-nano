import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
from torch import nn

from detectron2.config.config import configurable
from detectron2.data.detection_utils import convert_image_to_rgb
from detectron2.layers.wrappers import move_device_like
from detectron2.structures.image_list import ImageList
from detectron2.structures.instances import Instances
from detectron2.utils.events import get_event_storage
from detectron2.utils.logger import log_first_n

from ..backbone.backbone import Backbone
from ..backbone.build import build_backbone
from ..postprocessing import detector_postprocess
from ..proposal_generator.build import build_proposal_generator
from ..roi_heads.roi_heads import build_roi_heads
from .build import META_ARCH_REGISTRY

__all__ = ["GeneralizedRCNN", "ProposalNetwork"]


@META_ARCH_REGISTRY.register()
class GeneralizedRCNN(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        proposal_generator: nn.Module,
        roi_heads: nn.Module,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        input_format: Optional[str] = None,
        vis_period: int = 0,
    ):
        """
        proposal_generator: None to use the precomputed "proposals" of the inputs.
        input_format, vis_period: channel order of the input images and the number of
            iterations between two visualizations of a training batch (0 for none).
        """
        super().__init__()
        self.backbone = backbone
        self.proposal_generator = proposal_generator
        self.roi_heads = roi_heads
        self.input_format = input_format
        self.vis_period = vis_period
        if vis_period > 0:
            assert input_format is not None, "input_format is required for visualization!"
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)
        assert (
            self.pixel_mean.shape == self.pixel_std.shape
        ), f"{self.pixel_mean} and {self.pixel_std} have different shapes!"

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        return {
            "backbone": backbone,
            "proposal_generator": build_proposal_generator(cfg, backbone.output_shape()),
            "roi_heads": build_roi_heads(cfg, backbone.output_shape()),
            "input_format": cfg.INPUT.FORMAT,
            "vis_period": cfg.VIS_PERIOD,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def _move_to_current_device(self, x):
        return move_device_like(x, self.pixel_mean)

    def visualize_training(self, batched_inputs, proposals):
        from detectron2.utils.visualizer import Visualizer

        inp, prop = batched_inputs[0], proposals[0]
        img = convert_image_to_rgb(inp["image"].permute(1, 2, 0), self.input_format)
        gt_img = Visualizer(img, None).overlay_instances(boxes=inp["instances"].gt_boxes)
        top = prop.proposal_boxes[0:20].tensor.cpu().numpy()
        prop_img = Visualizer(img, None).overlay_instances(boxes=top)
        both = np.concatenate((gt_img.get_image(), prop_img.get_image()), axis=1)
        get_event_storage().put_image(
            "Left: GT bounding boxes;  Right: Predicted proposals", both.transpose(2, 0, 1)
        )

    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        """
        batched_inputs: per image a dict with "image" (C, H, W) and optionally "instances"
            (ground truth), "proposals", and the "height" and "width" wanted for the output.
        Returns the loss dict in training, else per image {"instances": Instances}.
        """
        if not self.training:
            return self.inference(batched_inputs)

        images = self.preprocess_image(batched_inputs)
        if "instances" in batched_inputs[0]:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        else:
            gt_instances = None
        features = self.backbone(images.tensor)

        if self.proposal_generator is not None:
            proposals, proposal_losses = self.proposal_generator(images, features, gt_instances)
        else:
            assert "proposals" in batched_inputs[0]
            proposals = [x["proposals"].to(self.device) for x in batched_inputs]
            proposal_losses = {}

        _, detector_losses = self.roi_heads(images, features, proposals, gt_instances)
        if self.vis_period > 0 and get_event_storage().iter % self.vis_period == 0:
            self.visualize_training(batched_inputs, proposals)

        losses = {}
        losses.update(detector_losses)
        losses.update(proposal_losses)
        return losses

    def inference(
        self,
        batched_inputs: List[Dict[str, torch.Tensor]],
        detected_instances: Optional[List[Instances]] = None,
        do_postprocess: bool = True,
    ):
        """
        detected_instances: known boxes (pred_boxes, pred_classes) to predict only the
            other outputs for, instead of detecting.
        do_postprocess: False returns the raw Instances at the network's input resolution.
        """
        assert not self.training

        images = self.preprocess_image(batched_inputs)
        features = self.backbone(images.tensor)

        if detected_instances is None:
            if self.proposal_generator is not None:
                proposals, _ = self.proposal_generator(images, features, None)
            else:
                assert "proposals" in batched_inputs[0]
                proposals = [x["proposals"].to(self.device) for x in batched_inputs]
            results, _ = self.roi_heads(images, features, proposals, None)
        else:
            detected_instances = [x.to(self.device) for x in detected_instances]
            results = self.roi_heads.forward_with_given_boxes(features, detected_instances)

        if do_postprocess:
            assert not torch.jit.is_scripting(), "Scripting is not supported for postprocess."
            return GeneralizedRCNN._postprocess(results, batched_inputs, images.image_sizes)
        return results

    def preprocess_image(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        normalized = [
            (self._move_to_current_device(x["image"]) - self.pixel_mean) / self.pixel_std
            for x in batched_inputs
        ]
        return ImageList.from_tensors(
            normalized,
            self.backbone.size_divisibility,
            padding_constraints=self.backbone.padding_constraints,
        )

    @staticmethod
    def _postprocess(
        instances, batched_inputs: List[Dict[str, torch.Tensor]], image_sizes, key="instances"
    ):
        """Rescales each output to its input's "height" and "width", or to its image size."""
        return [
            {key: detector_postprocess(r, inp.get("height", size[0]), inp.get("width", size[1]))}
            for r, inp, size in zip(instances, batched_inputs, image_sizes)
        ]


@META_ARCH_REGISTRY.register()
class ProposalNetwork(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        proposal_generator: nn.Module,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
    ):
        super().__init__()
        self.backbone = backbone
        self.proposal_generator = proposal_generator
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        return {
            "backbone": backbone,
            "proposal_generator": build_proposal_generator(cfg, backbone.output_shape()),
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def _move_to_current_device(self, x):
        return move_device_like(x, self.pixel_mean)

    def forward(self, batched_inputs):
        """Returns the loss dict in training, else per image {"proposals": Instances}."""
        images = GeneralizedRCNN.preprocess_image(self, batched_inputs)
        features = self.backbone(images.tensor)

        key = "instances"
        if key not in batched_inputs[0] and "targets" in batched_inputs[0]:
            log_first_n(
                logging.WARN, "'targets' in the model inputs is now renamed to 'instances'!", n=10
            )
            key = "targets"
        gt_instances = None
        if key in batched_inputs[0]:
            gt_instances = [x[key].to(self.device) for x in batched_inputs]

        proposals, losses = self.proposal_generator(images, features, gt_instances)
        if self.training:
            return losses
        return GeneralizedRCNN._postprocess(
            proposals, batched_inputs, images.image_sizes, "proposals"
        )
