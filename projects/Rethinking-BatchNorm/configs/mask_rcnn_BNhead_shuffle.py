import math
import torch
import torch.distributed as dist
from fvcore.nn.distributed import differentiable_all_gather

from detectron2.modeling.roi_heads.box_head import FastRCNNConvFCHead
from detectron2.modeling.roi_heads.mask_head import MaskRCNNConvUpsampleHead
from detectron2.utils import comm


def concat_all_gather(input):
    batch_size = input.shape[0]
    size_list = comm.all_gather(batch_size)
    # all_gather needs tensors of one shape: pad the batch to the largest one
    padded_input = input.new_zeros((max(size_list),) + input.shape[1:])
    padded_input[:batch_size] = input
    all_inputs = differentiable_all_gather(padded_input)
    return [x[:sz] for sz, x in zip(size_list, all_inputs)], size_list


def batch_shuffle(x):
    """Returns this worker's share of the shuffled samples of all workers, and the indices
    into the samples gathered from all workers that restore this worker's own samples."""
    all_xs, batch_size_all = concat_all_gather(x)
    total_bs = sum(batch_size_all)
    rank = dist.get_rank()
    assert batch_size_all[rank] == x.shape[0]
    start = sum(batch_size_all[:rank])

    idx_shuffle = torch.randperm(total_bs, device=x.device)
    # all workers use the permutation of worker 0
    dist.broadcast(idx_shuffle, src=0)
    idx_unshuffle = torch.argsort(idx_shuffle)

    splits = torch.split(idx_shuffle, math.ceil(total_bs / dist.get_world_size()))
    idx_this = splits[rank] if len(splits) > rank else idx_shuffle.new_zeros([0])
    return torch.cat(all_xs, dim=0)[idx_this], idx_unshuffle[start : start + batch_size_all[rank]]


def batch_unshuffle(x, idx_unshuffle):
    all_x, _ = concat_all_gather(x)
    return torch.cat(all_x, dim=0)[idx_unshuffle]


def wrap_shuffle(module_type, method):
    def new_method(self, x):
        if self.training:
            x, idx = batch_shuffle(x)
        x = getattr(module_type, method)(self, x)
        if self.training:
            x = batch_unshuffle(x, idx)
        return x

    return type(module_type.__name__ + "WithShuffle", (module_type,), {method: new_method})


from .mask_rcnn_BNhead import model, dataloader, lr_multiplier, optimizer, train


model.roi_heads.box_head._target_ = wrap_shuffle(FastRCNNConvFCHead, "forward")
model.roi_heads.mask_head._target_ = wrap_shuffle(MaskRCNNConvUpsampleHead, "layers")
