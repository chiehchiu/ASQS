import os
from mmseg.apis.inferencer_multiview import MultiViewInferencer
from mmseg.apis.mmseg_inferencer import MMSegInferencer
import cv2
import numpy as np
from scipy.ndimage import label
from Analytical_Loader import predLoader

def visualization_2d(image, mask, save_path, gt_path=None):
    """
    Args:
        image: 原始2D图像，np数组
        mask: 推理结果，np数组 (0: 背景, 1: 标签1, 2: 标签2)
        save_path: 可视化文件保存路径
        gt_path: 真实标签路径（可选）
    """

    # 检查 mask 是否全为0
    mask_has_value = not np.all(mask == 0)
    
    # 如果提供了 gt_path，则检查 gt 是否全为0
    gt_has_value = False
    if gt_path is not None:
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        gt_has_value = not np.all(gt == 0)
    
    # 如果 mask 和 gt 都全为0，则不进行可视化
    if not (mask_has_value or gt_has_value):
        return

    # 检查 mask 的尺寸是否与图像一致，如果不一致则调整尺寸
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    # 将原始图像转换为三通道，以便进行颜色叠加
    image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # 创建一个用于叠加的彩色 mask
    overlay = np.zeros_like(image_color)
    
    # 标签1的像素为红色 (BGR通道: [0, 0, 255])
    overlay[mask == 1] = [0, 0, 255]
    
    # 标签2的像素为绿色 (BGR通道: [0, 255, 0])
    overlay[mask == 2] = [0, 255, 0]
    
    # 将彩色的 mask 叠加到原图像上（使用透明度）
    alpha = 0.5
    combined = cv2.addWeighted(image_color, 1, overlay, alpha, 0)

    # 如果提供了 GT 路径且 gt 有值，则将 GT 叠加到可视化结果上
    if gt_path is not None and gt_has_value:
        if gt.shape[:2] != image.shape[:2]:
            gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        overlay_gt = np.zeros_like(image_color)
        overlay_gt[gt == 1] = [0, 0, 255]
        overlay_gt[gt == 2] = [0, 255, 0]
        alpha = 0.5
        combined_gt = cv2.addWeighted(image_color, 1, overlay_gt, alpha, 0)
        combined = np.concatenate([combined, combined_gt], axis=1)
    
    # 保存结果为 PNG 文件
    cv2.imwrite(save_path, combined)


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



# 调用推理器推理
def infer_seg(config, check_point, val_path, save_path, device, threshold):

    # threshold设置为-1才能调用原本的推理器推理肠壁

    inferencer = MultiViewInferencer(
                model=config, 
                weights=check_point,
                device=device
            )


    image_list = []
    basename_list = []
    for image_name in os.listdir(val_path):
        full_path = os.path.join(val_path, image_name)
        image_list.append(full_path)
        basename_list.append(image_name)


    os.makedirs(save_path, exist_ok=True)

    res = inferencer(image_list, out_dir=save_path, threshold=threshold)
 

# 可视化，如果有GT就拼接在边上

def vis_seg(img_path, pred_path, vis_path, gt_path = None):
    print(f"starting visiualization...., save to {vis_path}")
    os.makedirs(vis_path, exist_ok=True)

    for name in os.listdir(img_path):
        try:
            # print(f"vis image {name}...")
            image = os.path.join(img_path, name)
            pred = os.path.join(pred_path, name)
            gt = os.path.join(gt_path, name)

            image_array = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
            pred_array = cv2.imread(pred, cv2.IMREAD_GRAYSCALE)

            if gt_path == None:
                vis = os.path.join(vis_path, name)
                visualization_2d(image_array, pred_array, vis, gt_path=None)
            else:
                vis = os.path.join(vis_path, name)
                visualization_2d(image_array, pred_array, vis, gt_path=gt)
        except Exception as e:
            print(e)
            print(f"process image {name}")



def get_path_list(path):
    res = []
    for filename in os.listdir(path):
        full_path = os.path.join(path, filename)
        res.append(full_path)
    return res


# 调用工具保存到nifti
def save_to_nifti(pred_dir, save_path):
    pred_list = get_path_list(pred_dir)

    loader = predLoader(pred_list=pred_list)
    loader.save_as_nifti(save_path)



# 调用推理器推理
def infer_seg_with_wall(config, check_point, val_path, save_path, device):

    inferencer = MMSegInferencer(
                model=config, 
                weights=check_point,
                device=device
            )


    image_list = []
    basename_list = []
    for image_name in os.listdir(val_path):
        full_path = os.path.join(val_path, image_name)
        image_list.append(full_path)
        basename_list.append(image_name)


    os.makedirs(save_path, exist_ok=True)

    res = inferencer(image_list, out_dir=save_path)