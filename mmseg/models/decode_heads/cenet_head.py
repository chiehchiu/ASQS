# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from .decode_head import BaseDecodeHead


@MODELS.register_module()
class CEHead(BaseDecodeHead):
    def __init__(self,
                 **kwargs):
        super().__init__(**kwargs)
        # self.conv_seg = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)
    def forward(self, inputs):
        output = inputs
        # output = torch.sigmoid(inputs)
        # output = inputs[-1] #tuple传参;出去的时候需要是3维
        # output = self.conv_seg(output)
        return output
