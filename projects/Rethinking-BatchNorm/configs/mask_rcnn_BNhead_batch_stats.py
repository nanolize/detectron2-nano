from torch.nn import BatchNorm2d
from torch.nn import functional as F


class BatchNormBatchStat(BatchNorm2d):
    """BN that normalizes with the statistics of the batch in inference too."""

    def forward(self, input):
        if self.training:
            return super().forward(input)
        return F.batch_norm(input, None, None, self.weight, self.bias, True, 1.0, self.eps)


# Training is that of the base config: load its model with this config for inference only.
from .mask_rcnn_BNhead import model, dataloader, lr_multiplier, optimizer, train

model.roi_heads.box_head.conv_norm = model.roi_heads.mask_head.conv_norm = BatchNormBatchStat
