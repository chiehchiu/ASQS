import os
import re
import shutil
from os.path import join

def check_path(path):
    """
    check path if it is exist. otherwise create this path.
    """
    if not os.path.lexists(path):
        os.makedirs(path)

patient_path = '/media/majiechao/CRC_hrt2/image/'
patient_mask = '/media/majiechao/CRC_hrt2/mask/'
# save_path = '/home/dell/Project/upload/20240509-3/image/'


def re_images():
    number_counts = {}
    new_list= []

    for i in os.listdir(patient_path):
        # match = re.search(r'\[(\d+)', i)
        match = re.search(r'(\d+)', i)
        if match:
            number = match.group(1).zfill(6)
            #如果数字已经在字典中，增加其计数
            if number in number_counts:
                number_counts[number] += 1
            else:
                number_counts[number] = 1
            # 根据数字的计数来命名文件
            if number_counts[number] == 1:
                # new_file_name = f"{number}.nii.gz"
                new_file_name = f"CRC_{number}_0000.nii.gz"
            else:
                suffix = chr(96 + number_counts[number])
                new_file_name = f"{number}{suffix}.nii.gz"
                new_list.append(new_file_name)
            os.rename(os.path.join(patient_path,i),os.path.join(patient_path,new_file_name))
            # 保存文件
            # full_save_path = save_path +'/'+ new_file_name
            # shutil.copy(os.path.join(patient_path,i), full_save_path)
            
        else:
            print(i, "未找到匹配的数字")

def re_mask():
    number_counts = {}
    pattern_with_underscore = r'_(\d+)_'
    pattern_without_underscore = r'^(\d+)_' 
    for i in os.listdir(patient_mask):
        # match = re.search(pattern_with_underscore, i)
        match = re.search(r'(\d+)', i)
        if match:
            number = match.group(1).zfill(6)
        else:
            match = re.search(pattern_without_underscore, i)
            if match:
                number = match.group(1).zfill(6)
            else:
                print(i, "未找到匹配的数字")
                continue
        if number in number_counts:
            number_counts[number] += 1
        else:
            number_counts[number] = 1
        if number_counts[number] == 1:
            # new_file_name = f"{number}.nii.gz"
            new_file_name = f"CRC_{number}.nii.gz"
        os.rename(os.path.join(patient_mask,i),os.path.join(patient_mask,new_file_name))

re_mask()