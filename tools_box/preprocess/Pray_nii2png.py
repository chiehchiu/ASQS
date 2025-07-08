# -*- coding: utf-8 -*-
"""
@author: HuangyjSJTU
"""
from enum import EnumMeta
import SimpleITK as sitk
import numpy as np
import sys
import os
from os.path import join, dirname, basename
from skimage import data, exposure
import matplotlib.pyplot as plt
import glob
#import h5py
from skimage.transform import resize
from scipy.ndimage import zoom
import imageio
from scipy.ndimage import zoom

sys.path.append(dirname(dirname(__file__)))
import matplotlib.pyplot as pl
from PIL import Image as Img
import cv2

# from lib.FindFiles import findfiles
# from matplot_utill import (
#     readnii,
#     save2nii,
#     check_path,
#     get_encode,
#     read_sort_dicom,
#     draw_copyright,
# )
from skimage.restoration import denoise_nl_means, estimate_sigma
from matplotlib.backends.backend_pdf import PdfPages
#import skimage.morphology as sm

# import pretty_errors
from sys import argv

# import dicom
import cv2
from skimage import filters
from skimage.measure import label, regionprops
from skimage.measure import find_contours
import click

# For intensity normalization
DataRoot = "Synapse/"
# ModelName='/t2-fov/'
# ManualNormalize=True
# Raw Resolution: [0.3, 0.3, 3.3]mm
ResRate = ["HighRes", "MidRes", "LowRes"]
ToSpacing = {
    "HighRes": [0.3125, 0.3125, 3.0],
    "MidRes": [0.66796875, 0.66796875, 3.0],
    "LowRes": [1.35, 1.35, 3.0],
}
ToShape = {"HighRes": [512, 512], "MidRes": [224, 224], "LowRes": [128, 128]}


def readtif(name):
    reader = sitk.ImageFileReader()
    reader.SetFileName(name)
    img = reader.Execute()
    # img.GetDepth()  # 0
    # arr = sitk.GetArrayFromImage(img)
    return img  #  (512, 512, 4)


def findfiles(dirname, pattern):
    cwd = os.getcwd()  # 保存当前工作目录
    if dirname:
        os.chdir(dirname)

    result = []
    for filename in glob.iglob(pattern):  # 此处可以用glob.glob(pattern) 返回所有结果
        result.append(filename)
    # 恢复工作目录
    os.chdir(cwd)
    return result

def check_path(path):
    """
    check path if it is exist. otherwise create this path.
    """
    if not os.path.lexists(path):
        os.makedirs(path)

def draw_copyright(pdf):
    # Draw Copyright information
    # -------------------------------------
    figtxt00 = plt.figure(figsize=(12, 10))
    plt.text(0.15, 0.6, r"General Quality Assurance", fontsize=40)
    plt.text(0.42, 0.5, r"Long Zhou", fontsize=20)
    plt.text(0.42, 0.4, r"%s" % (datetime.date.today()), fontsize=20)
    plt.xticks([])
    plt.yticks([])
    # plt.savefig(save_img_dir + sep + "Sim_info.png")
    plt.tight_layout()
    remove_spines(plt.gca())
    pdf.savefig(figtxt00)
    plt.close()

def ReadImageAndLabel(CasePath, labelPath, inverted=False):
    # Image = read_sort_dicom(CasePath)
    # Image = sitk.ReadImage(CasePath)
    Image = readnii(CasePath)
    Spacing = Image.GetSpacing()
    Origin = Image.GetOrigin()
    Direction = Image.GetDirection()

    Label = readnii(labelPath)
    # LabelArray = ((255 - LabelArray[:, :, :, 1])).astype(np.uint8) / 255

    # Merge Tumor and Trans area
    # LabelArray[LabelArray == 4] = 2

    # 仅保留9个lass
    # LabelArray[LabelArray > 8] = 0
    # print(LabelArray.shape)

    # # 去除误点的mask
    # for iz in range(LabelArray.shape[0]):
    #     LabelArray[iz] = sm.opening(LabelArray[iz], sm.disk(1)) # 用边长为1的圆形滤波器进行膨胀滤波

    # Label = sitk.GetImageFromArray(LabelArray)
    # Label.SetSpacing(Spacing)
    # Label.SetOrigin(Origin)
    # Label.SetDirection(Direction)
    return Image, Label

def readnii(path, array=0):
    img = sitk.ReadImage(path)
    if array:
        img = sitk.GetArrayFromImage(img)
    return img

def QA(rawPath=r"data/raw/dcmData"):
    # PatientNames = os.listdir(rawPath)
    dcm_path = rawPath
    base_path = dirname(dcm_path)
    label_path = join(base_path, "label")
    save_path = dirname(base_path)
    PatientNames = os.listdir(label_path)
    PatientNames = sorted(PatientNames)
    pp = PdfPages(join(save_path, f"Data_QA.pdf"))
    draw_copyright(pp)
    space_x = []
    space_z = []
    tumor_v = []
    coron_v = []
    for ip in PatientNames:
        print("Processing Patient Name:", ip)
        patient_dcm_path = join(dcm_path, ip.replace("label", "img"))
        patient_label_path = join(label_path, ip)

        Image = sitk.ReadImage(patient_dcm_path)
        Spacing = Image.GetSpacing()
        Origin = Image.GetOrigin()
        Direction = Image.GetDirection()
        LabelArray = readnii(patient_label_path)

        Label = sitk.GetImageFromArray(LabelArray)
        Label.SetSpacing(Spacing)
        Label.SetOrigin(Origin)
        Label.SetDirection(Direction)

        img_arr = sitk.GetArrayFromImage(Image)
        lab_arr = sitk.GetArrayFromImage(Label)

        # # 仅保留直肠和肿瘤
        # LabelArray[LabelArray > 2] = 0

        Spacing = Image.GetSpacing()
        space_x.append(Spacing[0])
        space_z.append(Spacing[2])
        # tumor = np.sum(lab_arr == 1)
        # coron = np.sum(lab_arr == 2)
        # tumor_v.append(tumor)
        # coron_v.append(coron)

    # plot spacing hist
    fig1 = plt.figure(figsize=(12, 10))
    plt.subplot(121)
    plt.hist(space_x)
    plt.yscale("log")
    plt.title("X Spacing")
    plt.subplot(122)
    plt.hist(space_z)
    plt.yscale("log")
    plt.title("Z Spacing")
    pp.savefig(fig1)
    plt.close()




    pp.close()


def Resampling(Image, Label, fix_xy=0):
    Size = Image.GetSize()
    Spacing = Image.GetSpacing()
    Origin = Image.GetOrigin()
    Direction = Image.GetDirection()
    ImagePyramid = []
    LabelPyramid = []
    for i in range(3):
        NewSpacing = ToSpacing[ResRate[i]]
        NewSize = [
            int(Size[0] * Spacing[0] / NewSpacing[0]),
            int(Size[1] * Spacing[1] / NewSpacing[1]),
            int(Size[2] * Spacing[2] / NewSpacing[2]),
        ]
        # if fix_xy:
        #    NewSize = [
        #        512,
        #        512,
        #        int(Size[2] * Spacing[2] / NewSpacing[2]),
        #    ]
        Resample = sitk.ResampleImageFilter()
        Resample.SetOutputDirection(Direction)
        Resample.SetOutputOrigin(Origin)
        Resample.SetSize(NewSize)
        Resample.SetInterpolator(sitk.sitkLinear)
        Resample.SetOutputSpacing(NewSpacing)
        NewImage = Resample.Execute(Image)
        ImagePyramid.append(NewImage)

        Resample = sitk.ResampleImageFilter()
        Resample.SetOutputDirection(Direction)
        Resample.SetOutputOrigin(Origin)
        Resample.SetSize(NewSize)
        Resample.SetOutputSpacing(NewSpacing)
        Resample.SetInterpolator(sitk.sitkNearestNeighbor)
        NewLabel = Resample.Execute(Label)
        LabelPyramid.append(NewLabel)
    return ImagePyramid, LabelPyramid


# We shift the mean value to enhance the darker side
UpperBound = 0  # 275
LowerBound = -1000  # -125


def nlm(img):
    """
    https://scikit-image.org/docs/dev/auto_examples/filters/plot_nonlocal_means.html
    """
    # estimate the noise standard deviation from the noisy image
    sigma_est = np.mean(estimate_sigma(img))
    # print(f"estimated noise standard deviation = {sigma_est}")

    patch_kw = dict(
        patch_size=5,  # 5x5 patches
        patch_distance=6,  # 13x13 search area
    )

    # fast algorithm, sigma provided
    denoise2_fast = denoise_nl_means(
        img, h=0.6 * sigma_est, sigma=sigma_est, fast_mode=True, **patch_kw
    )
    return denoise2_fast


def clahe_equalized(imgs, size=(8, 8)):
    assert len(imgs.shape) == 3  # 3D arrays
    # #create a CLAHE object (Arguments are optional).
    clahe = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(1, 1)
    )  # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(50, 50))
    imgs_equalized = np.empty(imgs.shape)
    for i in range(len(imgs)):
        imgs_equalized[i, :, :] = clahe.apply(np.array(imgs[i, :, :], dtype=np.uint8))
    return imgs_equalized


def Normalization(Image, hist=0, denoise=0):
    Spacing = Image.GetSpacing()
    Origin = Image.GetOrigin()
    Direction = Image.GetDirection()
    Array = sitk.GetArrayFromImage(Image)

    # Image denosing
    # -----------------------------------------
    if denoise:
        print("[INFO] Do NLM...")
        Array = nlm(Array)

    # 直方图归一化
    # -----------------------------------------
    if hist:
        # Array = clahe_equalized(Array, size)
        print("[INFO] Do CLAHE...")
        Array = exposure.equalize_adapthist(Array)  # 进行自适应直方图均衡化

    Image = Array

    # 添加Z-Score normalization
    # -----------------------------------------
    # Avg = Array.mean()
    # Std = Array.std()
    # Array = (Array.astype(np.float32) - Avg) / Std

    # CT
    #if mod == 'CT':
    #   Window_level = (1000, -500)
    #   img_norm = sitk.Cast(
    #       sitk.IntensityWidowing(
    #           Image, 
    #           windowMinum = Window_level[1] - Window_level[0]/2.0,
    #           windowMinum = Window_level[1] + Window_level[0]/2.0,
    #       ), sitk.sitkUInt8,)
    #   Array = sitk.GetArrayFromImage(img_norm)

    # # image shift to [0-1]
    # # -----------------------------------------
    # Array[Array > UpperBound] = UpperBound
    # Array[Array < LowerBound] = LowerBound
    # Array = (
    #     (Array.astype(np.float32) - LowerBound) / (UpperBound - LowerBound)
    # ).astype(np.float32)

    # Image = sitk.GetImageFromArray(Array)
    # Image.SetDirection(Direction)
    # Image.SetOrigin(Origin)
    # Image.SetSpacing(Spacing)
    # return Image, MaskSave
    return Image


def plot_qa(img, label, name):
    contours = find_contours(label, 0.1)
    plt.figure(figsize=(8, 8))
    plt.imshow(img, cmap=plt.cm.gray)
    plt.axis("off")
    color = ["r", "g", "b", "c"] * 10
    for n, contour in enumerate(contours):
        plt.plot(contour[:, 1], contour[:, 0], linewidth=2, color=color[n], alpha=0.5)

    plt.tight_layout()
    plt.savefig(name)
    plt.close()


@click.command()
@click.option("--sample", default=1, help="Run test..")
@click.option("--flag", default=0, help="Keep Valid slice only.")
@click.option("--ds", default="2024_05_17", help="Dataset name")
@click.option("--mod", default="HRT2", help="Image modility.")
def main(ds, sample, flag, mod):
    nii_path = f'/media/fabian/hrt2_seg_validation_set_200/nii/'
    mask_path = f'/media/fabian/hrt2_seg_validation_set_200/mask/'
    save_png_path = f'/home/mjc/code/medseg_dev/data/hrt2_seg_validation_set_200/img/'
    save_label_path = f'/home/mjc/code/medseg_dev/data/hrt2_seg_validation_set_200/ann/'

    ALL_PatientNames = sorted(os.listdir(mask_path))
    pngs = os.listdir(save_png_path)
    pid = []
    for i in pngs:pid.append(i.split('_')[0]+'.nii.gz')
    pid = set(pid)

    bad_PatientNames = ['139477.nii.gz','144955.nii.gz']
    PatientNames = list(set(ALL_PatientNames) - set(pid) - set(bad_PatientNames))
    count = 0
    images = []
    masks = []
    bad_list = []

    for i, ipname in enumerate(PatientNames):
        print('PROCESSING:',ipname)
        if not (os.path.exists(mask_path+ipname) and os.path.exists(nii_path+ipname)):
            bad_list.append(ipname)
        PatientName = PatientNames[i]
        Patientid = PatientName.split('.')[0]
        # print(PatientName)
        #break
        i = Patientid
        patient_msk_path = join(mask_path, f"{i}.nii.gz")
        patient_img_path = join(nii_path, f"{i}.nii.gz")
        MSK_arr = readnii(patient_msk_path, 1)#.astype(np.uint16)
        maskz = []
        
        if flag:
            for slice in range(MSK_arr.shape[0]):
                if MSK_arr[slice,:,:].max() > 0: 
                    maskz.append(slice)
            pos_mask_idx = maskz
      
        count = 0

        for pidx in pos_mask_idx:
            IMG_arr = readnii(patient_img_path, 1)
            MSK_arr = readnii(patient_msk_path, 1)
            img = IMG_arr[pidx]
            msk = MSK_arr[pidx]
            # print("img", img.shape, img.dtype, img.mean(), img.min(),img.max())
            # print("msk", msk.shape, msk.dtype, msk.mean(), msk.min(),msk.max())
            # 直方图归一化:将CT/MR的像素值转换到0-255
            img = img.astype(np.uint16)
            img = exposure.equalize_adapthist(img) # [0:1]
            img = (img * 255)#.astype(np.uint8) [0:255]
            # nlm降噪
            img = nlm(img)

            img_path = join(save_png_path, f"{Patientid}_{count}.png")
            cv2.imwrite(img_path, img)#*255)
            msk_path = join(save_label_path, f"{Patientid}_{count}.png")
            cv2.imwrite(msk_path, msk.astype(np.float16))
            count += 1


        

    return images, masks



if __name__ == "__main__":
    main()
    # QA(argv[1])
