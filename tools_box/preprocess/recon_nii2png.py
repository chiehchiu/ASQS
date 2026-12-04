# -*- coding: utf-8 -*-
"""
@author: jasonma
"""
import SimpleITK as sitk
import numpy as np
import os
from os.path import join
from skimage import exposure
import cv2
import nibabel as nib
from skimage.restoration import denoise_nl_means, estimate_sigma
from concurrent.futures import ThreadPoolExecutor, as_completed


def readnii(path, array=0):
    img = sitk.ReadImage(path)
    if array:
        img = sitk.GetArrayFromImage(img)
    return img

def nlm(img):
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

def apply_window(image, window_width, window_level):
    min_value = window_level - window_width / 2
    max_value = window_level + window_width / 2
    windowed = np.clip(image, min_value, max_value)
    windowed = (windowed - min_value) / (max_value - min_value) * 255.0
    return windowed.astype(np.uint8)


ABDOMEN_WINDOW_WIDTH = 400
ABDOMEN_WINDOW_LEVEL = 40

def process_patient(PatientName, nii_path, save_png_path, save_label_path):
    if 'BDMAP' not in PatientName:
        return
    print('PROCESSING:', PatientName)
    Patientid = PatientName.split('_')[1]
    patient_img_nii = join(nii_path, str(PatientName), f"ct.nii.gz")
    patient_mask_nii = join(nii_path, str(PatientName), f"combined_labels.nii.gz")
    try:
        IMG_arr = readnii(patient_img_nii, 1)
        MSK_arr = readnii(patient_mask_nii, 1)
    except Exception as e:
        print(f"Error reading {PatientName}: {e}")
        return
    if IMG_arr.shape != MSK_arr.shape:
        return
    count = 0
    print(IMG_arr.shape)
    for idx in range(IMG_arr.shape[0]):
        img = IMG_arr[idx]
        msk = MSK_arr[idx]
        img = apply_window(img, ABDOMEN_WINDOW_WIDTH, ABDOMEN_WINDOW_LEVEL)
        img = np.flipud(img)
        msk = np.flipud(msk)
        img_path = join(save_png_path, f"{Patientid}_{count:03d}.png")
        cv2.imwrite(img_path, img)
        msk_path = join(save_label_path, f"{Patientid}_{count:03d}.png")
        cv2.imwrite(msk_path, msk.astype(np.float16))
        count += 1

def main():
    nii_path = f'/home/mjc/code/MMedSeg/data/AbdomenAtlas/'
    save_png_path = f'/home/mjc/code/MMedSeg/data/AbdomenAtlas_images/train/image/'
    save_label_path = f'/home/mjc/code/MMedSeg/data/AbdomenAtlas_images/train/label/'
    PatientNames = sorted(os.listdir(nii_path))
    with ThreadPoolExecutor(max_workers=96) as executor:
        futures = []
        for PatientName in PatientNames:
            futures.append(
                executor.submit(process_patient, PatientName, nii_path, save_png_path, save_label_path)
            )
        for future in as_completed(futures):
            future.result()

if __name__ == "__main__":
    main()
