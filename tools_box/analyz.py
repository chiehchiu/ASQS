import os
from metrics import SegmentationMetrics3D
import SimpleITK as sitk
from skimage.transform import resize
import numpy as np
from scipy.ndimage import label



def inhibition(mask_array, threshold):
    """
    输入mask数组，将其中小于Threshold的连通区域全部抑制为0，数组中只包含012三个值。
    """
    # 将结果数组初始化为原始mask数组的副本
    result = np.copy(mask_array)
    
    # 获取所有非0的连通区域
    for value in [1, 2]:  # 假设mask数组中只有012三个值
        # 对每个前景值进行连通区域标记
        labeled_array, num_features = label(mask_array == value)
        
        for region_num in range(1, num_features + 1):
            # 计算该连通区域的大小
            region_size = np.sum(labeled_array == region_num)
            
            # 如果连通区域的大小小于50，则将其抑制为0
            if region_size < threshold:
                result[labeled_array == region_num] = 0
    
    return result


# 根据nifti的pre和gt计算指标
def indicator_calculation(pred_3d_dir, gt_3d_dir, inhibi_thr=200):
    res_list = []
    # 如果没有对应gt的标注文件视为阴性数据
    negative = []
    for pred_name in os.listdir(pred_3d_dir):
        id = pred_name.split('_')[0]
        # print(id)
        gt_name = f'CRC_{id}.nii.gz'
        pred_file = os.path.join(pred_3d_dir, pred_name)
        gt_file = os.path.join(gt_3d_dir, gt_name)
        pred_array = sitk.GetArrayFromImage(sitk.ReadImage(pred_file))
        if not os.path.exists(gt_file):
            # 如果没有对应gt的mask即为阴性
            negative.append(id)
            gt_array = np.zeros_like(pred_array)
        else:
            gt_array = sitk.GetArrayFromImage(sitk.ReadImage(gt_file))

        if pred_array.shape != gt_array.shape:
            # print(pred_array.shape, gt_array.shape)
            pred_array = resize(pred_array, gt_array.shape, order=0, preserve_range=True, anti_aliasing=False)
            sitk.WriteImage(sitk.GetImageFromArray(pred_array), pred_file)

        pred_array = inhibition(pred_array, inhibi_thr)

        metrics_tool = SegmentationMetrics3D([pred_array], [gt_array])

        res_list.append({
            'id': id,
            'metrics': metrics_tool.get_average_metrics()
        })
        # if metrics_tool.get_average_metrics()['Dice'] < 0.4:
        #     print(id)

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

    return res_list, metric_avgs, negative




def compute_confusion_matrix(res_list, negative, threshold=0.1, key = 'dice'):
    # 初始化混淆矩阵
    wrong_case_FN = []
    wrong_case_FP = []
    TP = FP = TN = FN = 0

    for result in res_list:
        case_id = result['id']
        if key == 'dice':
            dice = result['metrics']['Dice']
            if dice >= threshold:
                if case_id in negative:
                    TN += 1  
                else:
                    TP += 1  
            else:
                if case_id in negative:
                    FP += 1  # 阴性样本被正确检测为阴性
                    wrong_case_FP.append([case_id, dice])
                else:
                    FN += 1  # 阳性样本被错误检测为阴性
                    wrong_case_FN.append([case_id, dice])
        elif key == 'iou':
            iou = result['metrics']['IoU']
            if iou >= threshold:
                if case_id in negative:
                    TN += 1  
                else:
                    TP += 1  
            else:
                if case_id in negative:
                    FP += 1
        else:
            print("key error")
            return
    confusion_matrix = {
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN
    }

    # 返回混淆矩阵
    return wrong_case_FN, wrong_case_FP, confusion_matrix

