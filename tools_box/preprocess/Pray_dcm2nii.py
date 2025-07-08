import numpy as np
import click
import os
from os.path import join, basename, dirname
import SimpleITK as sitk
from sys import argv
import pandas as pd
import re
import glob

def check_path(path):
    """
    check path if it is exist. otherwise create this path.
    """
    if not os.path.lexists(path):
        os.makedirs(path)

def get_folders_with_files(root_folder):
    folders_with_files = []

    for foldername, subfolders, filenames in os.walk(root_folder):
        if filenames:
            folders_with_files.append(foldername)

    return folders_with_files

def read_sort_dicom(path, need_sort=0):
    if need_sort:
        file_name_and_position = []
        file_reader = sitk.ImageFileReader()
        for f in glob.glob(join(path, "*.dcm")):
            file_reader.SetFileName(f)
            file_reader.ReadImageInformation()
            file_name_and_position.append(
                (f, float(file_reader.GetMetaData("0020|0032").split("\\")[2]))
            )
        file_name_and_position.sort(key=lambda x: x[1])
        z_sorted_file_names, _ = zip(*file_name_and_position)
        image = sitk.ReadImage(z_sorted_file_names)
        img_arr = image.GetArrayFromImage(image)
    else:
        reader = sitk.ImageSeriesReader()
        img_names = reader.GetGDCMSeriesFileNames(path)
        reader.SetFileNames(img_names)
        image = reader.Execute()
        img_arr = sitk.GetArrayFromImage(image)

    print("Get DICOM files with shape", img_arr.shape)
    return image

def get_dcm_file(directory):
    # 遍历当前目录下的所有文件和文件夹
    path_list = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            # 检查文件名是否以 .dcm 结尾
            if file.endswith('.dcm'):
                # 输出文件路径
                path_list.append(os.path.join(root, file))
    return path_list

def get_dwi_value_file(dicom_folder):
    
    # 获取 DICOM 文件名列表
    dicom_files = get_dcm_file(dicom_folder)
    
    # 创建两个空列表，用于存储高 b 值和低 b 值 DICOM 文件路径
    high_b_files = []
    low_b_files = []
    
    # 遍历 DICOM 文件
    for filename in dicom_files:
        # 读取 DICOM 文件的元数据
        dicom_reader = sitk.ImageFileReader()
        dicom_reader.SetFileName(os.path.join(dicom_folder, filename))
        dicom_reader.ReadImageInformation()

        # 获取 DICOM 文件中的 b 值
        b_value = dicom_reader.GetMetaData("0018|0024")  # 使用正确的 DICOM 标签来获取 b 值
        b_value = b_value.split('_')[-1]
    
        # 根据 b 值将文件分组
        if b_value =='b0' :  # 根据具体情况设置高 b 值的阈值
            low_b_files.append(os.path.join(dicom_folder, filename))
        else:
            high_b_files.append(os.path.join(dicom_folder, filename))
    
    # 输出分组结果
    print("High b-value DICOM files:", len(high_b_files))
    #print("Low b-value DICOM files:", low_b_files)


def main(dcmdir):  
    # patient_path = "/home/dell/Project/upload/2024-02-02/withwall/"
    # save_path = join("/home/dell/Project/ZZN/CENET/CRC_MRI/Test_2024_02_02_withwall/nii")
    #patient_path ='/home/dell/Project/ZZN/Radiomics/LJL/Data/dcm'
    #save_path = join("/home/dell/Project/ZZN/Radiomics/LJL/Data/nii")
    patient_path = "/media/fabian/hrt2_seg_validation_set_200/ori_data/"
    save_path = join("/home/mjc/code/medseg_dev/data/ColorectalDataset/")

    check_path(save_path)
    path_list = get_folders_with_files(patient_path)
    #path_list = ['/home/dell/Project/upload/SRRSH_Sag_200/sag200/3995975/1001390/0008+t2_tse_sag_p2_320']
    # print(path_list)
    filtered_paths = [path for path in path_list if path.endswith("/H") or path.endswith("/_ep_b800t")]
    path_list = filtered_paths
    print(len(path_list))
    

    save_name = ""
    bad_list = []
    path_list = ['/home/dell/Project/ZZN/Radiomics/LJL/Data/dcm/86140/4609845/[29242][DWI]ep2d_diff_tra_b0_800_p2_TRACEW/_ep_b800t']
    #path_list = ['/home/dell/Project/upload/2024-01-29/2747437/3814786/[31314][DWI]Ax DWI B=800']

    for i in path_list:
        ## IF HAVE 2 ID 
        # id1 = i.split('/')[-3]
        # id2 = i.split('/')[-2].split('_')[0]
        # ID = id1 + '_'+ id2
        filename = i.split('/')[-2]
        #match = re.search(r'\[(.*?)\]', filename)
        ID = i.split('/')[-4]      
        match = re.search(r'\[(.*?)\]\[(.*?)\]', filename)
        mod = match.group(2)
        print(mod)
        #print(match.group())

        # if match:
        #     ID = match.group(1)
        #     mod = match.group(2)
        #     try: 
        #         mod = mod.split(' ')[1]
        #         print(mod)      
        #     except:
        #         print(mod)

        ##ID = match.group(1)

        full_path = i
        if mod =='DWI':
            try:
                print(full_path)
                #get_dwi_value_file(full_path)
                dcm = read_sort_dicom(full_path)
                # # save_name = join(save_path, f"{path0}.nii.gz") #CT
                save_name = join(save_path,mod, f"{ID}.nii.gz")
                #save_name = join(save_path, f"{ID}_{mod}.nii.gz")
                print(save_name)
                print('=============================================')
                sitk.WriteImage(dcm, save_name)
            except:
                print(f"[WARNING] ID:{ID} Process Faild!")
                bad_list.append(ID)
    print("Process Faild Count: ", len(bad_list), bad_list)

if __name__ == "__main__":
    main(argv[0])
