import torch
import torch.distributed as dist
from fvcore.nn.distributed import differentiable_all_reduce
from torch import nn
from torch.nn import functional as F

from detectron2.utils import comm, env

from .wrappers import BatchNorm2d


def _convert_children(module, convert):
    """Applies `convert` to each child and installs the ones that it replaced."""
    for name, child in module.named_children():
        new_child = convert(child)
        if new_child is not child:
            module.add_module(name, new_child)
    return module


class FrozenBatchNorm2d(nn.Module):
    """
    BatchNorm2d whose statistics and affine parameters are fixed buffers, initialized to the
    identity. Caffe2 backbones provide only "weight" and "bias", with the statistics folded in.
    """

    _version = 3

    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features) - eps)
        self.register_buffer("num_batches_tracked", None)

    def forward(self, x):
        if x.requires_grad:
            # F.batch_norm's backward would also compute gradients of weight and bias.
            scale = self.weight * (self.running_var + self.eps).rsqrt()
            bias = self.bias - self.running_mean * scale
            scale = scale.reshape(1, -1, 1, 1)
            bias = bias.reshape(1, -1, 1, 1)
            out_dtype = x.dtype  # may be half
            return x * scale.to(out_dtype) + bias.to(out_dtype)
        else:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                eps=self.eps,
            )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        version = local_metadata.get("version", None)
        if version is None or version < 2:
            # Checkpoints before version 2 have no statistics; fill in the identity.
            for name, fill in (("running_mean", torch.zeros_like), ("running_var", torch.ones_like)):
                state_dict.setdefault(prefix + name, fill(getattr(self, name)))

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def __repr__(self):
        return "FrozenBatchNorm2d(num_features={}, eps={})".format(self.num_features, self.eps)

    @classmethod
    def convert_frozen_batchnorm(cls, module):
        """
        Converts all BatchNorm2d/SyncBatchNorm in `module`: in place, unless `module` is one
        itself, in which case the new module is returned.
        """
        if not isinstance(module, (nn.modules.batchnorm.BatchNorm2d, nn.SyncBatchNorm)):
            return _convert_children(module, cls.convert_frozen_batchnorm)
        res = cls(module.num_features)
        if module.affine:
            res.weight.data = module.weight.data.clone().detach()
            res.bias.data = module.bias.data.clone().detach()
        res.running_mean.data = module.running_mean.data
        res.running_var.data = module.running_var.data
        res.eps = module.eps
        res.num_batches_tracked = module.num_batches_tracked
        return res

    @classmethod
    def convert_frozenbatchnorm2d_to_batchnorm2d(cls, module: nn.Module) -> nn.Module:
        """The inverse of convert_frozen_batchnorm (for quantization)."""
        if not isinstance(module, FrozenBatchNorm2d):
            return _convert_children(module, cls.convert_frozenbatchnorm2d_to_batchnorm2d)
        res = torch.nn.BatchNorm2d(module.num_features, module.eps)
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(res, name).data = getattr(module, name).data.clone().detach()
        res.eps = module.eps
        res.num_batches_tracked = module.num_batches_tracked
        return res


def get_norm(norm, out_channels):
    """
    norm: BN, SyncBN, FrozenBN, GN, LN, nnSyncBN, naiveSyncBN, naiveSyncBN_N, or a callable
    that takes the number of channels. None and "" give None.
    """
    if norm is None:
        return None
    if isinstance(norm, str):
        if len(norm) == 0:
            return None
        norm = {
            "BN": BatchNorm2d,
            # nn.SyncBatchNorm has wrong gradients up to PyTorch 1.5.
            "SyncBN": NaiveSyncBatchNorm if env.TORCH_VERSION <= (1, 5) else nn.SyncBatchNorm,
            "FrozenBN": FrozenBatchNorm2d,
            "GN": lambda channels: nn.GroupNorm(32, channels),
            "nnSyncBN": nn.SyncBatchNorm,
            "naiveSyncBN": NaiveSyncBatchNorm,
            "naiveSyncBN_N": lambda channels: NaiveSyncBatchNorm(channels, stats_mode="N"),
            "LN": lambda channels: LayerNorm(channels),
        }[norm]
    return norm(out_channels)


class NaiveSyncBatchNorm(BatchNorm2d):
    """
    A slower SyncBatchNorm whose gradient is also correct when workers have different batch
    sizes (nn.SyncBatchNorm's is not in PyTorch <= 1.5).

    stats_mode "": the statistics of the workers are averaged with equal weights; exact only
    if all have the same (N, H, W), and no zero batch size. stats_mode "N": weighted by each
    worker's N; exact if all have the same (H, W).
    """

    def __init__(self, *args, stats_mode="", **kwargs):
        super().__init__(*args, **kwargs)
        assert stats_mode in ["", "N"]
        self._stats_mode = stats_mode

    def forward(self, input):
        if comm.get_world_size() == 1 or not self.training:
            return super().forward(input)

        B, C = input.shape[0], input.shape[1]

        half_input = input.dtype == torch.float16
        if half_input:
            # fp16 is not precise enough for the reduction.
            input = input.float()
        mean = torch.mean(input, dim=[0, 2, 3])
        meansqr = torch.mean(input * input, dim=[0, 2, 3])

        if self._stats_mode == "":
            assert B > 0, 'SyncBatchNorm(stats_mode="") does not support zero batch size.'
            vec = torch.cat([mean, meansqr], dim=0)
            vec = differentiable_all_reduce(vec) * (1.0 / dist.get_world_size())
            mean, meansqr = torch.split(vec, C)
            momentum = self.momentum
        else:
            if B == 0:
                vec = torch.zeros([2 * C + 1], device=mean.device, dtype=mean.dtype)
                vec = vec + input.sum()  # keeps a gradient w.r.t. the input
            else:
                ones = torch.ones([1], device=mean.device, dtype=mean.dtype)
                vec = torch.cat([mean, meansqr, ones], dim=0)
            vec = differentiable_all_reduce(vec * B)

            total_batch = vec[-1].detach()
            # A total batch of 0 leaves the running statistics unchanged.
            momentum = total_batch.clamp(max=1) * self.momentum
            mean, meansqr, _ = torch.split(vec / total_batch.clamp(min=1), C)

        var = meansqr - mean * mean
        scale = self.weight * torch.rsqrt(var + self.eps)
        bias = self.bias - mean * scale

        self.running_mean += momentum * (mean.detach() - self.running_mean)
        self.running_var += momentum * (var.detach() - self.running_var)
        ret = input * scale.reshape(1, -1, 1, 1) + bias.reshape(1, -1, 1, 1)
        if half_input:
            ret = ret.half()
        return ret


class CycleBatchNormList(nn.ModuleList):
    """
    `length` BN layers that share one affine transform and are used in turn by successive
    forward() calls, which therefore have to come in multiples of `length`.
    """

    def __init__(self, length: int, bn_class=nn.BatchNorm2d, **kwargs):
        """kwargs are those of `bn_class`, such as num_features."""
        self._affine = kwargs.pop("affine", True)
        super().__init__([bn_class(**kwargs, affine=False) for k in range(length)])
        if self._affine:
            channels = self[0].num_features
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
        self._pos = 0

    def forward(self, x):
        ret = self[self._pos](x)
        self._pos = (self._pos + 1) % len(self)

        if self._affine:
            return ret * self.weight.reshape(1, -1, 1, 1) + self.bias.reshape(1, -1, 1, 1)
        return ret

    def extra_repr(self):
        return f"affine={self._affine}"


class LayerNorm(nn.Module):
    """LayerNorm over the channel dimension of (N, C, H, W) inputs."""

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]
