from infer_seg_mm import *
from infer_det_mm import *
from analyz import *


# 推理，可视化，保存到nifti
def infer_only_seg(config_seg, check_point_seg, val_path, pred_path, nifti_path, vis_path = None, gt_path = None, threshold=0.5):
    '''
    config_seg: 分割模型config文件
    check_point_seg: 分割模型权重
    val_path: 待推理的验证集png
    vis_path: 可视化路径（这里是应用检测后的结果）
    gt_path: 验证集的gt png格式
    pred_path: 分割推理结果2D png路径
    nifti_path: 分割推理结果nifti格式保存路径
    '''
    device = 'cuda:2'
    infer_seg(config_seg, check_point_seg, val_path, pred_path, device, threshold=threshold)
    if vis_path is not None:
        vis_seg(val_path, pred_path, vis_path, gt_path = gt_path)
    print(f"save to nifti")
    save_to_nifti(pred_path, nifti_path)


# 推理，可视化，保存到nifti，合并seg和det结果
def infer_seg_det(val_path, vis_path, gt_path, pred_path, nifti_path, config_det, weights_det, output_json, det_seg_nifti):
    '''
    val_path: 待推理的验证集png
    vis_path: 可视化路径（这里是应用检测后的结果）
    gt_path: 验证集的gt png格式
    pred_path: 分割推理结果2D png路径
    nifti_path: 分割推理结果nifti格式保存路径
    config_det: 检测模型config文件
    weights_det: 检测模型权重
    output_json: 检测推理结果保存路径
    det_seg_nifti: 在分割上应用检测后结果nifti保存路径
    '''
    
    print(f"infer detection")
    infer_det(config_det, weights_det, val_path, output_json)
    print(f"visulization det and seg")
    vis_det_seg(output_json, val_path, pred_path, vis_path, gt_path)
    print(f"Apply detection results on segmentation")
    concate_det_to_seg(output_json, nifti_path, det_seg_nifti)



# 对两个已有的nifti结果做验证，如果gt中没有对应的，即认为全阴
def validation_seg(nifti_pred, nifti_gt, key='dice'):
    res_list, metric_avgs, negative = indicator_calculation(nifti_pred, nifti_gt, inhibi_thr=500)
    wrong_case_FN, wrong_case_FP, confusion_matrix = compute_confusion_matrix(res_list, negative, threshold=0.2, key='dice')

    return metric_avgs, confusion_matrix, wrong_case_FN, wrong_case_FP




if __name__ == "__main__":
    # 1. 推理分割（可视化，保存nifti等等）,不需要哪一步注释即可
    config = '/home/irises/Project/segmentation/mmsegmentation/configs/mri_seg/resnet50_ceneck_auxfcn_multiview3zscore_dropout0.5_ce1dice3_onlyTumor_2025.py'
    check_point= '/home/irises/Project/segmentation/mmsegmentation/work_dirs/resnet50_ceneck_auxfcn_multiview3zscore_dropout0.5_ce1dice3_onlyTumor_2025/iter_20000.pth'
    # 待验证的图像png路径
    val_path = '/media/Projects_data_share/CRC_2025/dataset2025/val/image'
    # 保存png的路径
    pred_path = '/media/yw/CRC/result_2025/exp1/png_seg/pred_0.1'
    os.makedirs(pred_path, exist_ok=True)

    # 以下二者做可视化作用
    vis_path = '/media/yw/CRC/result_2025/exp1/png_seg/vis_0.1'
    # os.makedirs(vis_path, exist_ok=True)
    gt_path = '/media/Projects_data_share/CRC_2025/dataset2025/val/mask'

    # 指标计算等等是仅支持nifti格式的
    nifti_path = '/media/yw/CRC/result_2025/exp1/nifti_seg_0.1'
    gt_3d = '/media/Projects_data_share/CRC_2025/dataset2025/mask'
    os.makedirs(nifti_path, exist_ok=True)

    # 有检测的时候后面的可视化会拼接分割和检测结果
    infer_only_seg(config, check_point, val_path, pred_path, nifti_path, vis_path = vis_path, gt_path = gt_path, threshold=0.1)
    metric_avgs_seg, confusion_matrix_seg, FN_seg, FP_seg = validation_seg(nifti_path, gt_3d, key='dice')



    # # 2. 推理检测（若有）
    config_det = '/home/irises/Project/detection/mmdetection/configs/CRC/faster-rcnn_r50_fpn_1x_coco_rpn_weight_test.py'
    weights_det = '/home/irises/Project/detection/mmdetection/work_dirs/faster-rcnn_r50_fpn_1x_coco_rpn_weight/epoch_12.pth'

    output_json = '/media/yw/CRC/result_2025/exp1/detection_0.3.json'
    vis_det = '/media/yw/CRC/result_2025/exp1/png_seg/vis_seg_0.1_det_0.3'
    os.makedirs(vis_det, exist_ok=True)

    det_seg_nifti = '/media/yw/CRC/result_2025/exp1/nifti_seg_0.1_det_0.3'
    os.makedirs(det_seg_nifti, exist_ok=True)
    # 不会重复推理分割，放心使用
    # infer_seg_det(val_path, vis_det, gt_path, pred_path, nifti_path, config_det, weights_det, output_json, det_seg_nifti)
    metric_avgs_det, confusion_matrix_det, FN_det, FP_det = validation_seg(det_seg_nifti, gt_3d, key='dice')

    print("only segmentation.....................................")
    print("平均值:", metric_avgs_seg)
    print(confusion_matrix_seg)
    print(FN_seg, FP_seg)

    print("Apply detection.....................................")
    print(FN_det, FP_det)
    print("平均值:", metric_avgs_det)
    print(confusion_matrix_det)