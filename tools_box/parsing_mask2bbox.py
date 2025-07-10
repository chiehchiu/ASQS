import cv2
import numpy as np
import os
import json 

def bbox_area(bbox):
    _, _, w, h = bbox
    return w * h

def bbox_intersection(bbox1, bbox2):
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    y_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    return x_overlap * y_overlap

def adjust_bbox_to_image(bbox, image_width, image_height):
    x, y, w, h = bbox
    if x < 0:
        x = 0
    if y < 0:
        y = 0

    if x + w > image_width:
        w = image_width - x
    if y + h > image_height:
        h = image_height - y

    return (x, y, w, h)

def mask_to_bbox(mask,is_tumor=False):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_height,image_width,  = mask.shape[0], mask.shape[1]
    bboxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # 将外接矩形坐标转化为(x, y, width, height)格式
        if is_tumor:
            x_bias = int(0.2 * w)
            y_bias = int(0.2 * h)
        else:
            x_bias = int(0.1 * w)
            y_bias = int(0.1 * h)
        bbox = (x-x_bias, y-y_bias, w+2*x_bias, h+2*y_bias)
        bbox = adjust_bbox_to_image(bbox, image_width, image_height)
        if w * h > 400:
            bboxes.append(bbox)
    return bboxes

def draw_bboxes(image, bboxes, color=(0, 255, 0), thickness=2):
    for bbox in bboxes:
        x, y, w, h = bbox
        cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)
    return image

def merge_bboxes(merge_bboxes_list):
    min_x = float('inf')
    min_y = float('inf')
    max_x = float('-inf')
    max_y = float('-inf')
    for bbox in merge_bboxes_list:
        x, y, w, h = bbox
        min_x = min(min_x, x)
        min_y = min(min_y, y)
        max_x = max(max_x, x + w)
        max_y = max(max_y, y + h)
    merged_bbox = [(min_x, min_y, max_x - min_x, max_y - min_y)]
    return merged_bbox

def calculate_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Calculate the (x, y) coordinates of the intersection rectangle
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    # Calculate the area of the intersection rectangle
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    # Calculate the area of both bounding boxes
    box1_area = w1 * h1
    box2_area = w2 * h2

    # Calculate the area of the union
    union_area = box1_area + box2_area - inter_area

    # Calculate the IoU
    iou = inter_area / union_area if union_area != 0 else 0

    return iou

def mask_to_image(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(image, contours, -1, 255, -1)
    return image

def overlay_mask(image, mask):
    result = cv2.addWeighted(image, 1.0, mask*255, 0.5, 0)
    result = (result).astype(np.uint8)  # 转换回uint8范围
    return result

# output_json_path='/home/mjc/code/mmdetection/coco_annotations.json'
# data_path = '/home/mjc/code/mmdetection/data/crc/new_train/'
# image_path = os.path.join(data_path,'image')
# mask_path = os.path.join(data_path,'label')

# output_json_path='/home/mjc/code/mmdetection/data/CRC/anno/new_val_annotations_1225.json'
# data_path = '/home/mjc/code/mmdetection/data/CRC/new_val/'
# image_path = os.path.join(data_path,'image')
# mask_path = os.path.join(data_path,'label')

# output_json_path='/home/mjc/code/mmdetection/data/CRC/anno/negative_annotations_1225.json'
# data_path = '/home/mjc/code/mmdetection/data/CRC/'
# image_path = os.path.join(data_path,'negative')
# mask_path = ''

output_json_path='/home/mjc/code/mmdetection/data/CRC/anno/test_val_Adenoma.json'
data_path = '/media/Projects_data_share/CRC/test_val_Adenoma/'
image_path = os.path.join(data_path,'image')
mask_path = os.path.join(data_path,'label')


coco_format = {
    "images": [],
    "annotations": [],
    "categories": [{'supercategory': 'tumor', "id": 1, "name": "tumor"},{'supercategory': 'wall', "id": 2, "name": "wall"}]  # 假设1代表肿瘤
}
draw = False
draw_path = '/home/mjc/code/mmdetection/test_data_bbox/'
image_id = 1
annotation_id = 1

# w * h > 400


for i in os.listdir(image_path):
    # i = '139374_16.png'
    image_file = os.path.join(image_path,i)
    mask_file = os.path.join(mask_path,i)
    if os.path.exists(image_file):
        image = cv2.imread(image_file)  # 读取原始图像
        coco_format["images"].append({
            "id": image_id,
            "file_name": image_file,
            "height": image.shape[0],
            "width": image.shape[1]
        })
        if os.path.exists(mask_file):
            mask = cv2.imread(mask_file, 0)  # 读取灰度图像
            bboxes_wall = mask_to_bbox((mask==2) * mask) #只包含wall (x, y, width, height)；删掉了小于400的  
            bboxes_tumor = mask_to_bbox((mask==1) * mask) #只包含tumor (x, y, width, height)；删掉了小于400的 
            bboxes_tumor_ori = bboxes_tumor.copy()
            #合并所有距离较小的存在多个的tumor bbox；红框之间即使重合，中心点远离，也不会合并
            if len(bboxes_tumor)>1 and (abs(bboxes_tumor[0][0]-bboxes_tumor[1][0])<100 or calculate_iou(bboxes_tumor[0],bboxes_tumor[1])>0.1):#TODO:或者A和B有包含关系；
                bboxes_tumor = merge_bboxes(bboxes_tumor)

            bboxes_wall_to_keep = []
            bboxes_tumor_to_keep = []
            flags = [0]*len(bboxes_wall)
            for bbox_tumor in bboxes_tumor:
                bbox_tumor_to_keep = []
                bbox_tumor_to_keep.append(bbox_tumor) #原始的tumor
                for bbox_id in range(len(bboxes_wall)):
                    bbox_wall = bboxes_wall[bbox_id]
                    intersection_area = bbox_intersection(bbox_wall, bbox_tumor)
                    tumor_area = bbox_area(bbox_tumor)
                    wall_area = bbox_area(bbox_wall)
                    # 红色合并情况：红框之间距离较小
                    # 绿色合并情况：1.红框在该绿框之内（90%）2.重合占绿框的50%以上 
                    # 不合并的情况：1.不重合 2.重合的占比小于50%的绿色 
                    if intersection_area >= 0.5 * wall_area:#红色被占80%并且小于绿色的50%；将其加入到原始tumor bbox的list中，后期合并
                        # 合并属于同一个位置的tumor和wall
                        bbox_tumor_to_keep.append(bbox_wall)
                        flags[bbox_id] = 1
                    elif not ((intersection_area <= 0.3 * wall_area) and (intersection_area <= 0.9 * tumor_area) and flags[bbox_id]==0 and (bbox_wall not in bboxes_wall_to_keep)):# 绿色框只要不在红框内部，就进行保留
                        flags[bbox_id] = 1
                        #被合并了的bbox，在下一轮的时候不再添加
                bboxes_tumor_to_keep.append(bbox_tumor_to_keep)
            for flag in range(len(flags)):
                    if flags[flag]==0:bboxes_wall_to_keep.append(bboxes_wall[flag])

            bboxes_wall =  bboxes_wall_to_keep
            #合并所有的tumor bbox；只要有两个以上的tumor bbox，就进行合并，不看距离 
            bboxes_tumors = []
            # if len(bboxes_tumor_to_keep)>1:
            for box in range(len(bboxes_tumor_to_keep)):
                bboxes_tumors+=(merge_bboxes(bboxes_tumor_to_keep[box]))

            # 生成coco格式的标注
            for bbox in bboxes_wall:
                coco_format['annotations'].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 2,  # 标注类别ID
                    "segmentation": [],
                    "bbox": list(bbox),
                    "area": bbox_area(bbox),
                    "iscrowd": 0
                })
                annotation_id += 1

            for bbox in bboxes_tumors:
                coco_format['annotations'].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,  # 标注类别ID
                    "segmentation": [],
                    "bbox": list(bbox),
                    "area": bbox_area(bbox),
                    "iscrowd": 0
                })
                annotation_id += 1


            if draw:
                mask_color = cv2.imread(mask_file) 
                mask_color_tumor = (mask_color==1) * mask_color #只包含tumor
                images_with_bbox = overlay_mask(image, mask_color_tumor)
                images_with_bbox = draw_bboxes(images_with_bbox, bboxes_tumors,color=(0, 0, 255))
                images_with_bbox = draw_bboxes(images_with_bbox, bboxes_wall,color=(0, 255, 0))
                cv2.imwrite(os.path.join(draw_path,i), images_with_bbox)
    
    image_id += 1

with open(output_json_path, 'w') as json_file:
    json.dump(coco_format, json_file)


