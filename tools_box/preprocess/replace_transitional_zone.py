import nibabel as nib
import numpy as np
import os

file_path = '/media/majiechao/CRC_hrt2_nii/mask_transzone/'
save_path = '/media/majiechao/CRC_hrt2_nii/mask/'
image_path = '/media/majiechao/CRC_hrt2_nii/image/'


no_match = 0
for i in os.listdir(file_path):
    img = nib.load(os.path.join(file_path,i))
    head_cp = nib.load(os.path.join(image_path,i.replace('.nii.gz','_0000.nii.gz')))

    data = img.get_fdata()
    h_img = head_cp.get_fdata()

    if data.shape != h_img.shape:
        print('Error: Shape mismatch between segmentation and corresponding images.')
        print('Shape images:',h_img.shape)
        print('Shape seg:',data.shape)
        no_match+=1
        continue
    else:
        # 获取图像数据为一个 NumPy 数组
        # data = img.get_fdata()
        # 修改像素值：将所有的4的像素值设置为 1
        modified_data = np.where(data==4, 1, data)
        # 修改像素值：将所有的>2的像素值设置为 
        modified_data = np.where(modified_data>2, 0, modified_data).astype(np.int16)

        # 创建一个新的 NIfTI 图像 会出现image和mask的spceing等不一样
        # modified_img = nib.Nifti1Image(modified_data, img.affine, img.header)
        modified_img = nib.Nifti1Image(modified_data, head_cp.affine, head_cp.header)

        # 保存修改后的 NIfTI 文件
        nib.save(modified_img, os.path.join(save_path,i))
print()

