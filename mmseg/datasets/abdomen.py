# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from typing import List
import mmengine.fileio as fileio
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class AbdDataset(BaseSegDataset):
    """AbdDataset dataset. The file structure should be.
    """
    METAINFO = dict(
        classes=('Background','Spleen','RightKidney','LeftKidney','GallBladder','Esophagus','Liver','Stomach','Aorta','Postcava','PortalVeinandSplenicVein','Pancreas',
'RightAdrenalGland',
'LeftAdrenalGland',
'Duodenum',
'HepaticVessel',
'RightLung',
'LeftLung',
'Colon',
'Intestine',
'Rectum',
'Bladder',
'Prostate',
'LeftHeadofFemur',
'RightHeadofFemur',
'CeliacTrunk',
'KidneyTumor',
'LiverTumor',
'PancreasTumor',
'HepaticVesselTumor',
'LungTumor',
'ColonTumor',
'KidneyCyst'))

    def __init__(self,
                 data_prefix=dict(
                     img_path='', depth_map_path=''),
                 img_suffix='',
                 depth_map_suffix='',
                 reduce_zero_label=False,
                 ignore_index=-1,
                 **kwargs) -> None:
        super().__init__(
            data_prefix=data_prefix,
            img_suffix=img_suffix,
            seg_map_suffix=depth_map_suffix,
            reduce_zero_label=reduce_zero_label,
            ignore_index=ignore_index,
            **kwargs)

    def load_data_list(self) -> List[dict]:
        data_list = []
        with open(self.ann_file,'r') as f:
            for line in f:
                pid = line.strip()
                data_info = dict(img_path=osp.join(self.data_root, pid,'ct.nii.gz'))
                data_info['seg_fields'] = osp.join(self.data_root, pid,'combined_labels.nii.gz')
                data_info['seg_map_path'] = osp.join(self.data_root, pid,'combined_labels.nii.gz')
                data_info['reduce_zero_label'] = self.reduce_zero_label
                data_list.append(data_info)
        data_list = sorted(data_list, key=lambda x: x['img_path'])
        return data_list
