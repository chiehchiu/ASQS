import os
import json
from mmdet.apis import DetInferencer
from tqdm import tqdm
import cv2
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt


def infer_det(model_config, model_weights, input_folder, output_json):
    # 初始化模型
    inferencer = DetInferencer(model=model_config, weights=model_weights)

    # COCO格式的基本结构
    coco_format = {
        "images": [],
        "annotations": [],
        "categories": []
    }

    # 添加类别信息（假设类别从0开始）
    categories = [{'id': i, 'name': f'class_{i}'} for i in range(1, 2)]  # 修改为实际类别信息
    coco_format['categories'].extend(categories)

    # 循环处理文件夹中的图片
    annotation_id = 1
    image_id = 1

    for filename in tqdm(os.listdir(input_folder), desc="Processing images"):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            image_path = os.path.join(input_folder, filename)
            
            # 推理
            res = inferencer(image_path)
            predictions = res['predictions']
            # visualizations = res['visualization']
            
            # 保存图片信息
            img = cv2.imread(image_path)
            original_height, original_width = img.shape[:2]
            coco_format["images"].append({
                "id": image_id,
                "file_name": filename,
                "height": original_height,
                "width": original_width
            })


            # 保存预测信息
            for pre in predictions:
                for label, score, bbox in zip(pre['labels'], pre['scores'], pre['bboxes']):

                    x_min = bbox[0]
                    y_min = bbox[1]
                    width = bbox[2] - bbox[0]
                    height = bbox[3] - bbox[1]

                    coco_format["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": int(label),
                        "bbox": [x_min, y_min, width, height],
                        "score": float(score),
                        "area": width * height,
                        "iscrowd": 0
                    })
                    annotation_id += 1

                # # 保存可视化结果
                # output_vis_path = os.path.join(visualization_folder, f"vis_{filename}")
                # cv2.imwrite(output_vis_path, visualizations)

                image_id += 1

    # 保存到JSON文件
    with open(output_json, 'w') as f:
        json.dump(coco_format, f, indent=4)






def concate_det_to_seg(coco_instance_path, nifti_folder, output_folder):
    # 配置路径
    os.makedirs(output_folder, exist_ok=True)


    # 加载 COCO Instance 标注
    with open(coco_instance_path, 'r') as f:
        coco_instance = json.load(f)

    # 构建切片对应的 bbox 索引
    bbox_dict = {}
    for annotation in coco_instance['annotations']:
        image_id = annotation['image_id']
        bbox = annotation['bbox']  # [x_min, y_min, width, height]
        if image_id not in bbox_dict:
            bbox_dict[image_id] = []
        bbox_dict[image_id].append(bbox)

    # 处理每个 NIfTI 文件
    for filename in tqdm(os.listdir(nifti_folder), desc="Processing NIfTI files"):
        if filename.endswith('_pred.nii.gz'):
            file_id = filename.split('_pred.nii.gz')[0]
            nifti_path = os.path.join(nifti_folder, filename)

            # 读取 NIfTI 文件
            nifti_img = sitk.ReadImage(nifti_path)
            nifti_data = sitk.GetArrayFromImage(nifti_img)  # 获取 3D 数组 (depth, height, width)

            # 获取原始图像尺寸
            depth, height, width = nifti_data.shape
            # print(depth, height, width)

            # 遍历每个切片
            for slice_id in range(depth):
                image_filename = f"{file_id}_{slice_id}.png"

                # 检查该切片是否有 bbox 标注
                if image_filename in [img['file_name'] for img in coco_instance['images']]:
                    image_id = next(img['id'] for img in coco_instance['images'] if img['file_name'] == image_filename)
                    if image_id in bbox_dict:
                        # 考虑一张切片多个框的情况
                        mask = np.zeros_like(nifti_data[slice_id], dtype=bool)
                        for bbox in bbox_dict[image_id]:
                            x_min, y_min, box_width, box_height = bbox
                            # 缩放边界框坐标
                            x_min_scale = int(x_min)
                            y_min_scale = int(y_min)
                            x_max_scale = int(x_min_scale + box_width)
                            y_max_scale = int(y_min_scale + box_height)
                            
                            mask[y_min_scale:y_max_scale, x_min_scale:x_max_scale] = True
                            
                        nifti_data[slice_id][~mask & (nifti_data[slice_id] == 1)] = 0
                            
                    else:
                        nifti_data[slice_id][nifti_data[slice_id] == 1] = 0

            # 保存处理后的 NIfTI 文件
            output_path = os.path.join(output_folder, filename)
            output_img = sitk.GetImageFromArray(nifti_data)
            output_img.CopyInformation(nifti_img)  # 复制原图的仿射和元信息
            sitk.WriteImage(output_img, output_path)

    print("Processing completed!")


def vis_det_seg(json_file, image_2d, pred_2d, save_vis, gt_2d):

    # 创建保存目录（如果不存在）
    os.makedirs(save_vis, exist_ok=True)

    # 加载 COCO 格式的预测文件
    with open(json_file, 'r') as f:
        coco_data = json.load(f)

    # 提取 COCO 标注信息
    images_info = {image['id']: image['file_name'] for image in coco_data['images']}
    annotations = coco_data['annotations']

    def draw_bounding_boxes(image, boxes, color=(0, 255, 0), thickness=2):
        # 获取原图尺寸
        h, w = image.shape[:2]

        for box in boxes:
            x_min, y_min, width, height = box

            x_min = x_min
            y_min = y_min
            x_max = x_min + width
            y_max = y_min + height 
            # 绘制边界框
            cv2.rectangle(image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), color, thickness)
        return image

    # 功能：应用彩色掩码
    def apply_mask_color(mask, image):
        colored_mask = np.zeros_like(image)
        colored_mask[mask == 1] = [0, 0, 255]  # 红色
        colored_mask[mask == 2] = [0, 255, 0]  # 绿色
        return cv2.addWeighted(image, 1, colored_mask, 0.5, 0)

    if os.path.exists(json_file):
        with open(json_file, 'r') as f:
            coco_data = json.load(f)
        annotations = coco_data['annotations']
        # 修复 annotations_by_image 初始化
        annotations_by_image = {image['id']: [] for image in coco_data['images']}
        for annotation in annotations:
            annotations_by_image[annotation['image_id']].append(annotation)
        images_info = {image['file_name']: image['id'] for image in coco_data['images']}
    else:
        annotations_by_image = {}
        images_info = {}


    # 遍历标注信息
    # 遍历所有图像文件
    for image_name in os.listdir(image_2d):
        original_image_path = os.path.join(image_2d, image_name)
        mask_path = os.path.join(pred_2d, image_name)
        gt_path = os.path.join(gt_2d, image_name)
        
        # 读取原图
        original_image = cv2.imread(original_image_path)
        if original_image is None:
            continue

        result_images = []
        bbox_exit = 0
        mask_exit = 0
        gt_exit = 0

        if image_name in images_info:
            image_id = images_info[image_name]
            if image_id in annotations_by_image:
                bboxes = [ann['bbox'] for ann in annotations_by_image[image_id]]
                if bboxes:
                    image_with_boxes = draw_bounding_boxes(original_image.copy(), bboxes)
                    result_images.append(image_with_boxes)
                    bbox_exit = 1
                else:
                    result_images.append(original_image)


        # 处理推理掩码
        if os.path.exists(mask_path):
            mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if np.any(mask_image):
                mask_resized = cv2.resize(mask_image, (original_image.shape[1], original_image.shape[0]))
                image_with_mask = apply_mask_color(mask_resized, original_image)
                result_images.append(image_with_mask)
                mask_exit = 1
            else:
                result_images.append(original_image)

        # 处理GT掩码
        if os.path.exists(gt_path):
            gt_image = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            if np.any(gt_image):
                gt_resized = cv2.resize(gt_image, (original_image.shape[1], original_image.shape[0]))
                image_with_gt = apply_mask_color(gt_resized, original_image)
                result_images.append(image_with_gt)
                gt_exit = 1
            else:
                result_images.append(original_image)

        # 如果有任何有效的可视化图像
        if bbox_exit == 1 or mask_exit == 1 or gt_exit == 1:
            concatenated_image = np.hstack(result_images)
            output_path = os.path.join(save_vis, image_name)
            cv2.imwrite(output_path, concatenated_image)