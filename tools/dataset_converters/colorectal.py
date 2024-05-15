# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os.path as osp
import os
import nibabel as nib
import numpy as np
from mmengine.utils import mkdir_or_exist
from PIL import Image
import subprocess


def read_files_from_txt(txt_path):
    with open(txt_path) as f:
        files = f.readlines()
    files = [file.strip() for file in files]
    return files


def read_nii_file(nii_path):
    img = nib.load(nii_path).get_fdata()
    return img


def split_3d_image(img):
    c, _, _ = img.shape
    res = []
    for i in range(c):
        res.append(img[i, :, :])
    return res


def label_mapping(label):
    """Label mapping from TransUNet paper setting. It only has 9 classes, which
    are 'background', 'aorta', 'gallbladder', 'left_kidney', 'right_kidney',
    'liver', 'pancreas', 'spleen', 'stomach', respectively. Other foreground
    classes in original dataset are all set to background.

    More details could be found here: https://arxiv.org/abs/2102.04306
    """
    maped_label = np.zeros_like(label)
    maped_label[label == 8] = 1
    maped_label[label == 4] = 2
    maped_label[label == 3] = 3
    maped_label[label == 2] = 4
    maped_label[label == 6] = 5
    maped_label[label == 11] = 6
    maped_label[label == 1] = 7
    maped_label[label == 7] = 8
    return maped_label


def pares_args():
    parser = argparse.ArgumentParser(
        description='Convert synapse dataset to mmsegmentation format')
    parser.add_argument(
        '--dataset-path', type=str, help='synapse dataset path.')
    parser.add_argument(
        '--save-path',
        default='data/synapse',
        type=str,
        help='save path of the dataset.')
    args = parser.parse_args()
    return args


def main():
    args = pares_args()
    dataset_path = args.dataset_path
    save_path = args.save_path

    dataset_path = '/home/mjc/code/medseg_dev/data/ColorectalDataset'
    save_path = '/home/mjc/code/medseg_dev/data/processed_colorectal_data'


    if not osp.exists(dataset_path):
        raise ValueError('The dataset path does not exist. '
                         'Please enter a correct dataset path.')
    if not osp.exists(osp.join(dataset_path, 'img')) \
            or not osp.exists(osp.join(dataset_path, 'label')):
        raise FileNotFoundError('The dataset structure is incorrect. '
                                'Please check your dataset.')

    train_id = read_files_from_txt(osp.join(dataset_path, 'train.txt'))
    test_id = read_files_from_txt(osp.join(dataset_path, 'val.txt'))

    mkdir_or_exist(osp.join(save_path, 'img_dir/train'))
    mkdir_or_exist(osp.join(save_path, 'img_dir/val'))
    mkdir_or_exist(osp.join(save_path, 'ann_dir/train'))
    mkdir_or_exist(osp.join(save_path, 'ann_dir/val'))

    # dst_train_img = osp.join(save_path, 'img_dir/train')
    # dst_train_label = osp.join(save_path, 'ann_dir/train')
    # for i in train_id:
    #     # make links from dataset_path to save_path
    #     train_img = osp.join(dataset_path, 'img', i)
    #     train_label = osp.join(dataset_path, 'label', i)
    #     cmd1 = 'ln -s ' + train_img + ' ' + dst_train_img
    #     cmd2 = 'ln -s ' + train_label + ' ' + dst_train_label
    #     subprocess.run(cmd1, shell=True)
    #     subprocess.run(cmd2, shell=True)
    

    dst_test_img = osp.join(save_path, 'img_dir/val')
    dst_test_label = osp.join(save_path, 'ann_dir/val')
    for i in test_id:
        # make links from dataset_path to save_path
        test_img = osp.join(dataset_path, 'img', i)
        test_label = osp.join(dataset_path, 'label', i)
        cmd1 = 'ln -s ' + test_img + ' ' + dst_test_img
        cmd2 = 'ln -s ' + test_label + ' ' + dst_test_label
        subprocess.run(cmd1, shell=True)
        subprocess.run(cmd2, shell=True)




if __name__ == '__main__':
    main()
