# Copyright (c) OpenMMLab. All rights reserved.
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from mmseg.models.backbones.unet import BasicConvBlock
from mmseg.registry import MODELS
from ..utils import resize
import torch
import torch.nn as nn
from functools import partial

nonlinearity = partial(F.relu, inplace=True)
class DACblock(nn.Module):
    def __init__(self, channel):
        super(DACblock, self).__init__()
        self.dilate1 = nn.Conv2d(channel, channel, kernel_size=3, dilation=1, padding=1)
        self.dilate2 = nn.Conv2d(channel, channel, kernel_size=3, dilation=3, padding=3)
        self.dilate3 = nn.Conv2d(channel, channel, kernel_size=3, dilation=5, padding=5)
        self.conv1x1 = nn.Conv2d(channel, channel, kernel_size=1, dilation=1, padding=0)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x):
        dilate1_out = nonlinearity(self.dilate1(x))
        dilate2_out = nonlinearity(self.conv1x1(self.dilate2(x)))
        dilate3_out = nonlinearity(self.conv1x1(self.dilate2(self.dilate1(x))))
        dilate4_out = nonlinearity(
            self.conv1x1(self.dilate3(self.dilate2(self.dilate1(x))))
        )
        out = x + dilate1_out + dilate2_out + dilate3_out + dilate4_out
        return out
    
class SPPblock(nn.Module):
    def __init__(self, in_channels):
        super(SPPblock, self).__init__()
        self.pool1 = nn.MaxPool2d(kernel_size=[2, 2], stride=2)
        self.pool2 = nn.MaxPool2d(kernel_size=[3, 3], stride=3)
        self.pool3 = nn.MaxPool2d(kernel_size=[5, 5], stride=5)
        self.pool4 = nn.MaxPool2d(kernel_size=[6, 6], stride=6)

        self.conv = nn.Conv2d(
            in_channels=in_channels, out_channels=1, kernel_size=1, padding=0
        )

    def forward(self, x):
        self.in_channels, h, w = x.size(1), x.size(2), x.size(3)
        self.layer1 = F.interpolate(
            self.conv(self.pool1(x)), size=(h, w), mode="bilinear"
        )
        self.layer2 = F.interpolate(
            self.conv(self.pool2(x)), size=(h, w), mode="bilinear"
        )
        self.layer3 = F.interpolate(
            self.conv(self.pool3(x)), size=(h, w), mode="bilinear"
        )
        self.layer4 = F.interpolate(
            self.conv(self.pool4(x)), size=(h, w), mode="bilinear"
        )

        out = torch.cat([self.layer1, self.layer2, self.layer3, self.layer4, x], 1)

        return out
    
# class UpConvBlock(nn.Module):
#     def __init__(self,
#                  conv_block,
#                  in_channels,
#                  skip_channels,
#                  out_channels,
#                  num_convs=2,
#                  stride=1,
#                  dilation=1,
#                  with_cp=False,
#                  conv_cfg=None,
#                  norm_cfg=dict(type='BN'),
#                  act_cfg=dict(type='ReLU'),
#                  upsample_cfg=dict(mode='nearest'),
#                  dcn=None,
#                  plugins=None):
#         super().__init__()
#         assert dcn is None, 'Not implemented yet.'
#         assert plugins is None, 'Not implemented yet.'
#         self.upsample_cfg = upsample_cfg.copy()
#         self.conv_block = conv_block(
#             # in_channels=2 * skip_channels,
#             in_channels=skip_channels,
#             out_channels=out_channels,
#             num_convs=num_convs,
#             stride=stride,
#             dilation=dilation,
#             with_cp=with_cp,
#             conv_cfg=conv_cfg,
#             norm_cfg=norm_cfg,
#             act_cfg=act_cfg,
#             dcn=None,
#             plugins=None)

#     def forward(self, skip, x):
#         """Forward function."""
#         prev_shape = skip.shape[2:]
#         x = resize(skip, size=prev_shape, **self.upsample_cfg)
#         # out = torch.cat([skip, x], dim=1)
#         out = skip + x
#         out = self.conv_block(out)

#         return out
    

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, n_filters):
        super(DecoderBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, 1)
        self.norm1 = nn.BatchNorm2d(in_channels // 4)
        self.relu1 = nonlinearity

        self.deconv2 = nn.ConvTranspose2d(
            in_channels // 4, in_channels // 4, 3, stride=2, padding=1, output_padding=1
        )
        self.norm2 = nn.BatchNorm2d(in_channels // 4)
        self.relu2 = nonlinearity

        self.conv3 = nn.Conv2d(in_channels // 4, n_filters, 1)
        self.norm3 = nn.BatchNorm2d(n_filters)
        self.relu3 = nonlinearity

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.deconv2(x)
        x = self.norm2(x)
        x = self.relu2(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.relu3(x)
        return x
    
@MODELS.register_module()
class CENetNeck(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 channels,
                 num_outs,
                 num_classes,
                 upsample_cfg=dict(mode='nearest'),
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super().__init__(init_cfg)
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()

        self.dblock = DACblock(in_channels[-1])
        self.spp = SPPblock(in_channels[-1])

        self.decoder4 = DecoderBlock(in_channels[-1]+4, in_channels[-2])
        self.decoder3 = DecoderBlock(in_channels[-2], in_channels[-3])
        self.decoder2 = DecoderBlock(in_channels[-3], in_channels[-4])
        self.decoder1 = DecoderBlock(in_channels[-4], in_channels[-4])

        self.finaldeconv1 = nn.ConvTranspose2d(in_channels[0], channels, 4, 2, 1)
        self.finalrelu1 = nonlinearity
        self.finalconv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.finalrelu2 = nonlinearity
        # num_classes = 3
        self.finalconv3 = nn.Conv2d(channels, num_classes, 3, padding=1)



    def forward(self, inputs):
        assert len(inputs) == len(self.in_channels)
                
        e1 = inputs[-4] #e1:torch.Size([32, 64, 128, 128])
        e2 = inputs[-3] #e2:torch.Size([32, 128, 64, 64])
        e3 = inputs[-2] # e3:torch.Size([32, 256, 64, 64])/[32, 256, 32, 32]
        e4 = inputs[-1] # e4:torch.Size([32, 512, 64, 64])/[32, 512, 16, 16]

        # Center
        e4 = self.dblock(e4) #[32, 512, 64, 64])/[32, 512, 16, 16]
        e4 = self.spp(e4) #[32, 516, 64, 64])/[32, 516, 16, 16]

        # Decoder
        d4 = self.decoder4(e4) + e3  # torch.Size([48, 256, 32, 32]) + torch.Size([48, 256, 32, 32])->torch.Size([48, 256, 32, 32])
        d3 = self.decoder3(d4) + e2  # ->torch.Size([48, 128, 64, 64])
        d2 = self.decoder2(d3) + e1  # ->torch.Size([48, 64, 128, 128])
        d1 = self.decoder1(d2)  # ->torch.Size([48, 64, 256, 256])

        # outs = []
        out = self.finaldeconv1(d1)  # ->torch.Size([48, 32, 512, 512])
        out = self.finalrelu1(out)
        out = self.finalconv2(out)
        out = self.finalrelu2(out)
        out = self.finalconv3(out)  # ->torch.Size([48, 3, 512, 512])
        # outs.append(out)

        return out
