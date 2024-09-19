# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
import torch.nn.functional as F

from mmseg.registry import MODELS
from .decode_head import BaseDecodeHead
from functools import partial

nonlinearity = partial(F.relu, inplace=True)

@MODELS.register_module()
class CEHead(BaseDecodeHead):
    def __init__(self,
                #  in_channels,
                #  channels,
                #  num_classes,
                #  in_index,
                 **kwargs): 
        #如果显示调用的话，kwargs中就不会出现in_channels等变量，super().__init__(**kwargs)构造的时候就missing in_channels；
        # super().__init__(in_channels=in_channels, channels=channels, **kwargs) 或者这么调用
        super().__init__(**kwargs)

        # self.in_index = self.in_index
        self.finaldeconv1 = nn.ConvTranspose2d(self.in_channels, self.channels, 4, 2, 1)
        self.finalrelu1 = nonlinearity
        self.finalconv2 = nn.Conv2d(self.channels, self.channels, 3, padding=1)
        self.finalrelu2 = nonlinearity
        self.finalconv3 = nn.Conv2d(self.channels, self.num_classes, 3, padding=1)
    def forward(self, inputs):
        output = inputs
        # output = torch.sigmoid(inputs)
        # output = inputs[-1] #tuple传参;出去的时候需要是3维
        # output = self.conv_seg(output)

        out = self.finaldeconv1(output[self.in_index])  # ->torch.Size([48, 32, 512, 512])
        out = self.finalrelu1(out)
        out = self.finalconv2(out)
        out = self.finalrelu2(out)
        out = self.finalconv3(out)  # ->torch.Size([48, 3, 512, 512])

        return out
