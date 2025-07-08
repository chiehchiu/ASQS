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
from mmcv.cnn import ConvModule, build_upsample_layer

class UpConvBlock(nn.Module):
    def __init__(self,
                 conv_block,
                 in_channels,
                 skip_channels,
                 out_channels,
                 num_convs=2,
                 stride=1,
                 dilation=1,
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 upsample_cfg=dict(mode='nearest'),
                 dcn=None,
                 plugins=None):
        super().__init__()
        assert dcn is None, 'Not implemented yet.'
        assert plugins is None, 'Not implemented yet.'
        self.upsample_cfg = upsample_cfg.copy()
        self.conv_block = conv_block(
            # in_channels=2 * skip_channels,
            in_channels=skip_channels,
            out_channels=out_channels,
            num_convs=num_convs,
            stride=stride,
            dilation=dilation,
            with_cp=with_cp,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            dcn=None,
            plugins=None)

    def forward(self, skip, x):
        """Forward function."""
        prev_shape = skip.shape[2:]
        x = resize(skip, size=prev_shape, **self.upsample_cfg)
        # out = torch.cat([skip, x], dim=1)
        out = skip + x
        out = self.conv_block(out)

        return out

@MODELS.register_module()
class UNetNeck(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs,
                 start_level=0,
                 end_level=-1,
                 add_extra_convs=False,
                 relu_before_extra_convs=False,
                 no_norm_on_lateral=False,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=None,
                 upsample_cfg=dict(mode='nearest'),
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super().__init__(init_cfg)
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.relu_before_extra_convs = relu_before_extra_convs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()

        if end_level == -1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            # if end_level < inputs, no extra level is allowed
            self.backbone_end_level = end_level
            assert end_level <= len(in_channels)
            assert num_outs == end_level - start_level
        self.start_level = start_level
        self.end_level = end_level
        self.add_extra_convs = add_extra_convs
        assert isinstance(add_extra_convs, (str, bool))

        self.decoder = nn.ModuleList()
        for i in range(len(self.in_channels)):
            if i != 0: # decoder block number = num_stages - 1
                self.decoder.append(
                    UpConvBlock(conv_block=BasicConvBlock,
                                in_channels=in_channels[i],
                                skip_channels=in_channels[i - 1],
                                out_channels=in_channels[i - 1]))


    def forward(self, inputs):
        assert len(inputs) == len(self.in_channels)

        x = inputs[-1]
        dec_outs = [inputs[-1]]
        for i in reversed(range(len(self.decoder))):
            x = self.decoder[i](inputs[i], x)
            dec_outs.append(x)
        return tuple(dec_outs)
