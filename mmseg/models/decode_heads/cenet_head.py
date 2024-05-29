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
   
    def forward(self, inputs):
        # output = torch.sigmoid(inputs)
        output = inputs
        return output
