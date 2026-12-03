import logging
import os
import re

import torch

_re = re.compile

# (old, new) pairs applied in order to every name; old is a plain substring or a compiled regex
_BASIC_RULES = [
    (_re(r"^pred_([bw])$"), r"linear_\1"),
    ("_", "."),
    (_re(r"\.b$"), ".bias"),
    (_re(r"\.w$"), ".weight"),
    (_re(r"bn\.s$"), "norm.weight"),
    (_re(r"bn\.bias$"), "norm.bias"),
    (_re(r"bn\.rm"), "norm.running_mean"),
    (_re(r"bn\.running.mean$"), "norm.running_mean"),
    (_re(r"bn\.riv$"), "norm.running_var"),
    (_re(r"bn\.running.var$"), "norm.running_var"),
    (_re(r"bn\.gamma$"), "norm.weight"),
    (_re(r"bn\.beta$"), "norm.bias"),
    (_re(r"gn\.s$"), "norm.weight"),
    (_re(r"gn\.bias$"), "norm.bias"),
    (_re(r"^res\.conv1\.norm\."), "conv1.norm."),
    (_re(r"^conv1\."), "stem.conv1."),
    (".branch1.", ".shortcut."),
    (".branch2a.", ".conv1."),
    (".branch2b.", ".conv2."),
    (".branch2c.", ".conv3."),
    (_re(r"^body.conv.fcn"), "body_conv_fcn"),
    ("AnnIndex.lowres", "ann_index_lowres"),
    ("Index.UV.lowres", "index_uv_lowres"),
    ("U.lowres", "u_lowres"),
    ("V.lowres", "v_lowres"),
]
# the RPN convs of FPN models are defined on level 2 and shared, hence "fpn2"
_RPN_BOX_RULES = [
    ("conv.rpn.fpn2", "proposal_generator.rpn_head.conv"),
    ("conv.rpn", "proposal_generator.rpn_head.conv"),
    ("rpn.bbox.pred.fpn2", "proposal_generator.rpn_head.anchor_deltas"),
    ("rpn.cls.logits.fpn2", "proposal_generator.rpn_head.objectness_logits"),
    ("rpn.bbox.pred", "proposal_generator.rpn_head.anchor_deltas"),
    ("rpn.cls.logits", "proposal_generator.rpn_head.objectness_logits"),
    (_re(r"^bbox\.pred"), "bbox_pred"),
    (_re(r"^cls\.score"), "cls_score"),
    (_re(r"^fc6\."), "box_head.fc1."),
    (_re(r"^fc7\."), "box_head.fc2."),
    (_re(r"^head\.conv"), "box_head.conv"),
]
_MASK_KEYPOINT_RULES = [
    (".[mask].fcn", "mask_head.mask_fcn"),
    (_re(r"^\.mask\.fcn"), "mask_head.mask_fcn"),
    ("mask.fcn.logits", "mask_head.predictor"),
    ("conv5.mask", "mask_head.deconv"),
    ("conv.fcn", "roi_heads.keypoint_head.conv_fcn"),
    ("kps.score.lowres", "roi_heads.keypoint_head.score_lowres"),
    ("kps.score.", "roi_heads.keypoint_head.score."),
]


def _rename(keys, rules):
    for old, new in rules:
        if isinstance(old, str):
            keys = [k.replace(old, new) for k in keys]
        else:
            keys = [old.sub(new, k) for k in keys]
    return keys


def convert_basic_c2_names(original_keys):
    return _rename(original_keys, _BASIC_RULES)


def _fpn_name(name):
    # "fpn.inner.res2.2.sum.lateral.weight": lateral conv; "fpn.res2.2.sum.weight": output conv
    parts = name.split(".")
    for prefix, new, stage in (("fpn.inner.", "fpn_lateral", 2), ("fpn.res", "fpn_output", 1)):
        if name.startswith(prefix):
            norm = ".norm" if "norm" in parts else ""
            return f"{new}{int(parts[stage][3:])}{norm}.{parts[-1]}"
    return name


def convert_c2_detectron_names(weights):
    """Returns (detectron2 name -> tensor, detectron2 name -> Caffe2 name)."""
    logger = logging.getLogger(__name__)
    logger.info("Renaming Caffe2 weights ......")
    original_keys = sorted(weights.keys())
    keys = _rename(convert_basic_c2_names(original_keys), _RPN_BOX_RULES)
    keys = _rename([_fpn_name(k) for k in keys], _MASK_KEYPOINT_RULES)
    assert len(set(keys)) == len(keys) == len(original_keys)

    new_weights = {}
    for orig, renamed in zip(original_keys, keys):
        w = weights[orig]
        if renamed.startswith(("bbox_pred.", "mask_head.predictor.")):
            # Caffe2 predicts the background class first; detectron2 has no outputs for it here
            new_weights[renamed] = w[4 if renamed.startswith("bbox_pred.") else 1 :]
            logger.info(
                "Remove prediction weight for background class in {}. The shape changes from "
                "{} to {}.".format(renamed, tuple(w.shape), tuple(new_weights[renamed].shape))
            )
        elif renamed.startswith("cls_score."):
            logger.info(
                "Move classification weights for background class in {} from index 0 to "
                "index {}.".format(renamed, w.shape[0] - 1)
            )
            new_weights[renamed] = torch.cat([w[1:], w[:1]])
        else:
            new_weights[renamed] = w
    return new_weights, dict(zip(keys, original_keys))


def align_and_update_state_dicts(model_state_dict, ckpt_state_dict, c2_conversion=True):
    """Renames checkpoint keys to the model keys they are a dotted suffix of (longest wins)."""
    model_keys = sorted(model_state_dict.keys())
    if c2_conversion:
        ckpt_state_dict, original_keys = convert_c2_detectron_names(ckpt_state_dict)
    else:
        original_keys = {k: k for k in ckpt_state_dict}
    ckpt_keys = sorted(ckpt_state_dict.keys())

    sizes = torch.as_tensor(
        [len(c) if m == c or m.endswith("." + c) else 0 for m in model_keys for c in ckpt_keys]
    ).view(len(model_keys), len(ckpt_keys))
    best_size, best = sizes.max(1)

    logger = logging.getLogger(__name__)
    matched = {}  # checkpoint key -> model key
    result = {}
    for key_model, idx, size in zip(model_keys, best.tolist(), best_size.tolist()):
        if size == 0:
            continue
        key_ckpt = ckpt_keys[idx]
        value = ckpt_state_dict[key_ckpt]
        shape = model_state_dict[key_model].shape
        if shape != value.shape:
            logger.warning(
                "Shape of {} in checkpoint is {}, while shape of {} in model is {}.".format(
                    key_ckpt, value.shape, key_model, shape
                )
            )
            logger.warning(
                "{} will not be loaded. Please double check and see if this is desired.".format(
                    key_ckpt
                )
            )
            continue

        result[key_model] = value
        if key_ckpt in matched:
            logger.error(
                "Ambiguity found for {} in checkpoint!"
                "It matches at least two keys in the model ({} and {}).".format(
                    key_ckpt, key_model, matched[key_ckpt]
                )
            )
            raise ValueError("Cannot match one checkpoint key to multiple keys in the model.")
        matched[key_ckpt] = key_model

    if not matched:
        logger.warning("No weights in checkpoint matched with model.")
        return ckpt_state_dict
    names = {m: original_keys[c] for c, m in matched.items()}
    matched_model_keys = sorted(names)
    groups = _group_keys_by_module(matched_model_keys, names)
    seen = set()
    total = 0
    for k in matched_model_keys:
        if k not in seen:
            seen.update(groups.get(k, ()))
            total += 1
    submodule = _longest_common_prefix(matched_model_keys)[:-1] or "model"
    logger.info(f"Following weights matched with submodule {submodule} - Total num: {total}")

    for k in ckpt_keys:
        if k not in matched:
            result[k] = ckpt_state_dict[k]
    return result


def _group_keys_by_module(keys, original_names):
    """Maps each key to the keys of its submodule, when their checkpoint names share a prefix."""
    prefixes = sorted((k[: k.rfind(".") + 1] for k in keys if "." in k), key=len)
    ret = {}
    for prefix in prefixes:
        group = [k for k in keys if k.startswith(prefix)]
        if len(group) > 1 and os.path.commonprefix([original_names[k] for k in group]):
            for k in group:
                ret.setdefault(k, group)
    return ret


def _longest_common_prefix(names):
    # keeps every component the smallest and largest name agree on, not only the leading ones
    names = [n.split(".") for n in names]
    same = [a for a, b in zip(min(names), max(names)) if a == b]
    return ".".join(same) + "." if same else ""
