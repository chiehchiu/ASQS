import numpy as np
from scipy.ndimage import label, distance_transform_edt
from numba import jit

@jit(nopython=True)
def update_merged_array(merged, i, j):
    """用 Numba 加速合并映射更新"""
    target = merged[i]
    for k in range(len(merged)):
        if merged[k] == merged[j]:
            merged[k] = target

def merge_nearby_regions(labeled_array, distance_threshold=50):
    """优化合并连通区域，使用距离变换"""
    # 获取非背景标签
    labels, counts = np.unique(labeled_array, return_counts=True)
    valid_labels = labels[(counts > 0) & (labels > 0)]
    
    if len(valid_labels) <= 1:
        return labeled_array

    # 初始化合并映射
    merged = np.arange(len(valid_labels), dtype=np.int32)
    new_labels = labeled_array.copy()

    # 计算每个区域的距离场并检查距离
    for i in range(len(valid_labels)):
        for j in range(i + 1, len(valid_labels)):
            # 只对未合并的区域对进行计算
            if merged[i] != merged[j]:
                # 创建区域 i 和 j 的掩码
                region_i = (labeled_array == valid_labels[i])
                region_j = (labeled_array == valid_labels[j])

                # 计算区域 i 到 j 的最近距离
                dist_map = distance_transform_edt(~region_i)  # 距离场
                min_dist = np.min(dist_map[region_j])  # j 区域内的最小距离

                if min_dist < distance_threshold:
                    update_merged_array(merged, i, j)

    # 应用合并结果
    for i, lbl in enumerate(valid_labels):
        new_labels[labeled_array == lbl] = merged[i] + 1

    return new_labels

# 原有的其他函数保持不变
def calculate_iou(mask_region, infer_region):
    intersection = np.sum(mask_region & infer_region)
    union = np.sum(mask_region | infer_region)
    iou = intersection / union if union > 0 else 0.0
    return iou

def lesions_calculate(mask_array, infer_array, iou_threshold=0.5, min_size=50, distance_threshold=50):
    mask_array = (mask_array > 0).astype(np.bool_)
    infer_array = (infer_array > 0).astype(np.bool_)

    structure = np.ones((3, 3, 3), dtype=np.bool_)
    labeled_mask, _ = label(mask_array, structure=structure)
    labeled_infer, _ = label(infer_array, structure=structure)

    labeled_mask = merge_nearby_regions(labeled_mask, distance_threshold)
    labeled_infer = merge_nearby_regions(labeled_infer, distance_threshold)

    mask_labels, counts = np.unique(labeled_mask, return_counts=True)
    valid_mask_labels = mask_labels[(counts >= min_size) & (mask_labels > 0)]
    
    infer_labels, infer_counts = np.unique(labeled_infer, return_counts=True)
    valid_infer_labels = infer_labels[(infer_counts >= min_size) & (infer_labels > 0)]

    # 处理边界情况
    if len(valid_mask_labels) == 0 and len(valid_infer_labels) == 0:
        return 0, 0, 0, []  # 没有 GT 和预测，返回全 0
    elif len(valid_mask_labels) == 0:  # 没有 GT，但有预测
        return 0, len(valid_infer_labels), 0, []  # FP = 预测区域数
    elif len(valid_infer_labels) == 0:  # 有 GT，但没有预测
        return 0, 0, len(valid_mask_labels), []  # FN = GT 区域数

    TP, FP, FN = 0, 0, 0
    ious = []

    mask_matched = np.zeros(len(valid_mask_labels), dtype=bool)
    infer_matched = np.zeros(len(valid_infer_labels), dtype=bool)

    for i, mask_label in enumerate(valid_mask_labels):
        mask_region = (labeled_mask == mask_label)
        for j, infer_label in enumerate(valid_infer_labels):
            infer_region = (labeled_infer == infer_label)
            iou = calculate_iou(mask_region, infer_region)
            ious.append(iou)
            if iou >= iou_threshold:
                TP += 1
                mask_matched[i] = True
                infer_matched[j] = True
                break

    FN = np.sum(~mask_matched)
    FP = np.sum(~infer_matched)

    return TP, FP, FN, ious

