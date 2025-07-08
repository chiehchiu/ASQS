import os
from metrics import SegmentationMetrics3D
import SimpleITK as sitk
from skimage.transform import resize
import numpy as np


# pred_3d_dir = '/home/irises/Project/segmentation/data/crc/val_pred_oneslice/nifti'
pred_3d_dir = '/home/mjc/code/medseg_dev/debug_val_onlymask_nii'
gt_3d_dir = '/media/majiechao/CRC_hrt2_nii/mask'

res_list = []
for pred_name in os.listdir(pred_3d_dir):
    id = pred_name.split('_')[0]
    gt_name = f'CRC_{id}.nii.gz'
    pred_file = os.path.join(pred_3d_dir, pred_name)
    gt_file = os.path.join(gt_3d_dir, gt_name)
    if not os.path.exists(gt_file):
        continue

    pred_array = sitk.GetArrayFromImage(sitk.ReadImage(pred_file))
    gt_array = sitk.GetArrayFromImage(sitk.ReadImage(gt_file))
    if pred_array.shape != gt_array.shape:
        # print(pred_array.shape, gt_array.shape)
        pred_array = resize(pred_array, gt_array.shape, order=0, preserve_range=True, anti_aliasing=False)
        sitk.WriteImage(sitk.GetImageFromArray(pred_array), pred_file)
    metrics_tool = SegmentationMetrics3D([pred_array], [gt_array])

    res_list.append({
        'id': id,
        'metrics': metrics_tool.get_average_metrics()
    })


# 初始化一个字典来存储所有的累积和
metric_sums = {}
n = len(res_list)  # 数据的个数

# 遍历所有字典，累加metrics中的每个指标
for entry in res_list:
    metrics = entry['metrics']
    for key, value in metrics.items():
        if key not in metric_sums:
            metric_sums[key] = 0
        metric_sums[key] += value

# 计算每个指标的平均值
metric_avgs = {key: value / n for key, value in metric_sums.items()}

print("平均值:", metric_avgs)