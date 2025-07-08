from typing import Optional
import pandas as pd
import numpy as np
import cv2
import os
import SimpleITK as sitk

class predLoader():
    # 用于将推理的png按照id处理成3D影像供保存与后续计算使用
    # 可以按照csv中临床信息进行筛选
    def __init__(self,
                 pred_list: list,
                 clinical_info_csv: Optional[str] = None
                ) -> None:
        # 初始化字典
        self.dict_1 = {}  # 保存2D数组
        self.dict_2 = {}  # 保存3D数组
        self.dict_3 = {}  # 临床信息按字段分组
        
        # 加载临床信息
        if clinical_info_csv:
            self.clinical_info = pd.read_csv(clinical_info_csv, encoding='GBK')
        
        # 初始化数据
        self._initialize_data(pred_list)
        if clinical_info_csv:
            self._initialize_clinical_info()

    def _initialize_data(self, pred_list):
        for pred_file in pred_list:
            basename = os.path.basename(pred_file)
            # 加载每个 PNG 为 2D 数组 (示例代码)
            pred_2d = self._load_png_as_array(pred_file)
            self.dict_1[basename] = pred_2d
            
        # 读取2D的字典，根据patient id组合成3D的数组
        self.dict_2 = self._combine_slices_to_3d(self.dict_1)


    def _initialize_clinical_info(self):
        # 初始化临床信息按字段分类
        for field in ['Plane', 'Gender', 'Study Date', 'Manufacturer', 'Institution Name']:
            self.dict_3[field] = {}
            for idx, row in self.clinical_info.iterrows():
                value = row[field]
                patient_id = row['PatientID']
                if value not in self.dict_3[field]:
                    self.dict_3[field][value] = []
                self.dict_3[field][value].append(str(patient_id))

    def _load_png_as_array(self, png_file):
        png_array = cv2.imread(png_file, cv2.IMREAD_GRAYSCALE)
        return png_array
    
    def _combine_slices_to_3d(self, slice_dict):
        combined_dict = {}

        for key, value in slice_dict.items():
            # 解析ID和切片编号
            id_, slice_num = key.split('_')
            slice_num = int(slice_num.split('.')[0])

            # 获取pred的2D切片
            pred_2d = value

            # 如果这个ID还不存在于combined_dict中，初始化
            if id_ not in combined_dict:
                combined_dict[id_] = []

            # 将 (slice_num, pred_2d) 加入列表
            combined_dict[id_].append((slice_num, pred_2d))

        # 将所有的2D切片按照slice_num排序并转换为3D数组
        for id_ in combined_dict:
            # 按slice_num排序
            combined_dict[id_].sort(key=lambda x: x[0])

            # 分别获取排序后的pred 列表
            pred_slices = [item[1] for item in combined_dict[id_]]

            # 将pred切片列表分别堆叠成3D数组
            combined_dict[id_] = np.stack(pred_slices, axis=0)

        # 返回格式为 {ID: [gt_3d, pred_3d]} 的字典
        return combined_dict


    def save_as_nifti(self, output_dir):
        # 方法1：按照ID保存为Nifti格式
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        combined_dict = self.dict_2
        for id_, arrays in combined_dict.items():
            # 获取 pred_3d 数组
            pred_3d = arrays

            # 将 numpy 数组转换为 SimpleITK 的 Image 对象
            pred_sitk_image = sitk.GetImageFromArray(pred_3d)

            # 生成保存文件的路径
            nifti_file_path = os.path.join(output_dir, f'{id_}_pred.nii.gz')

            # 使用 SimpleITK 保存为 Nifti 格式
            sitk.WriteImage(pred_sitk_image, nifti_file_path)
            print(f"Saved {nifti_file_path}")


    def get_3d_arrays(self, fields=None):
        # 如果fields为None则直接出dict的value列表
        if not fields:
            res_dict = self.dict_2
        else:
            # 先遍历fields的字典，按照字典里的key数量组成若干list的dict返回
            fields_dict = self.dict_3[fields]
            res_dict = {}
            for sub_filed in fields_dict.keys():
                array_dict = {}
                id_list = fields[sub_filed]
                for id in id_list:
                    array = self.dict_2.get(id, None)
                    if isinstance(array, np.ndarray):
                        array_dict[id] = array
                res_dict[sub_filed] = array_dict

        return res_dict

    def get_2d_arrays(self):
        return self.dict_1

    def add_clinical_info(self, field_name):
        # 方法4：扩展临床信息
        self.dict_3[field_name] = {}
        for idx, row in self.clinical_info.iterrows():
            value = row[field_name]
            patient_id = row['PatientID']
            if value not in self.dict_3[field_name]:
                self.dict_3[field_name][value] = []
            self.dict_3[field_name][value].append(patient_id)

def get_path_list(path):
    res = []
    for filename in os.listdir(path):
        full_path = os.path.join(path, filename)
        res.append(full_path)
    return res


with open('/home/mjc/code/medseg_dev/only.txt')as f:
    cc = f.readlines()
xx =[]
for i in cc:
    xx.append('/home/mjc/code/medseg_dev/debug_val_onlymask/'+i[:-1])
pre = predLoader(xx)
pre.save_as_nifti('/home/mjc/code/medseg_dev/debug_val_onlymask_nii/')