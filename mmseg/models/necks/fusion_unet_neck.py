import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcv.cnn import (UPSAMPLE_LAYERS, ConvModule, build_activation_layer,
                      build_norm_layer, constant_init, kaiming_init)
from mmcv.runner import load_checkpoint
from mmcv.utils.parrots_wrapper import _BatchNorm
from functools import reduce

from mmseg.utils import get_root_logger
from ..builder import NECKS
from ..utils import UpConvBlock
from mmseg.models.backbones.unet import BasicConvBlock, DeconvModule
from mmseg.models.necks.unet_neck import InterpConv3D, UNetNeck


@NECKS.register_module()
class FusionUNetNeck(UNetNeck):
    """UNetNeck neck.
    U-Net: Convolutional Networks for Biomedical Image Segmentation.
    https://arxiv.org/pdf/1505.04597.pdf

    Args:
        num_views: fuse N(num_views * num_samples) * C to num_samples * C

    """

    def __init__(self, num_views=3, *args, **kwargs):

        super(FusionUNetNeck, self).__init__( *args, **kwargs)
        self.num_views = num_views

    def fuse_multi_views(self, input):
        if len(input.shape) == 4:
            n, c, h, w = input.shape
            input = input.view(n//self.num_views, self.num_views*c, h, w)
            input_array = []
            for i in range(self.num_views):
                input_array.append(input[:, c*i:c*(i+1), :, :])
            out = reduce(lambda x,y:x+y, input_array)
        elif len(input.shape) == 5:
            n, c, d, h, w = input.shape
            input = input.view(n//self.num_views, self.num_views*c, d, h, w)
            input_array = []
            for i in range(self.num_views):
                input_array.append(input[:, c*i:c*(i+1), :, :, :])
            out = reduce(lambda x,y:x+y, input_array)
        return out

    def forward(self, inputs):
        inputs = [self.fuse_multi_views(input) for input in inputs]
        assert len(inputs) == len(self.in_channels)
        x = inputs[-1]
        dec_outs = [inputs[-1]]
        for i in reversed(range(len(self.decoder))):
            x = self.decoder[i](inputs[i], x)
            dec_outs.append(x)
        return tuple(dec_outs)

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(FusionUNetNeck, self).train(mode)
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


    def init_weights(self, pretrained=None):
        """Initialize the weights in backbone.

        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """
        if isinstance(pretrained, str):
            logger = get_root_logger()
            load_checkpoint(self, pretrained, strict=False, logger=logger)
        elif pretrained is None:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    kaiming_init(m)
                elif isinstance(m, (_BatchNorm, nn.GroupNorm)):
                    constant_init(m, 1)
                # add 3d conv init_weights and 3d norm init_weights
                elif isinstance(m, nn.Conv3d):
                    nn.init.xavier_uniform(m.weight)
                elif isinstance(m, nn.BatchNorm3d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()
        else:
            raise TypeError('pretrained must be a str or None')
