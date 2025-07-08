# Copyright (c) OpenMMLab. All rights reserved.
from .featurepyramid import Feature2Pyramid
from .fpn import FPN
from .ic_neck import ICNeck
from .jpu import JPU
from .mla_neck import MLANeck
from .multilevel_neck import MultiLevelNeck
from .unet_neck import UNetNeck
from .ceneck import CENetNeck
from .nonlocal_neck import CENLNetNeck
#from .fusion_unet_neck import FusionUNetNeck
from .gap import GlobalAveragePooling

__all__ = [
    'FPN', 'MultiLevelNeck', 'MLANeck', 'ICNeck', 'JPU', 'Feature2Pyramid','UNetNeck','CENetNeck','CENLNetNeck','GlobalAveragePooling'
 #   'UNetNeck', 'GlobalAveragePooling', 'FusionUNetNeck'
]
