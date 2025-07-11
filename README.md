<div align="center">
  <img src="resources/pray.png" width="600"/>
</div>

## Introduction

<div align="center">
  <img src="resources/seg_demo.gif" alt="demo image">
</div>

<details open>
<summary>Major features</summary>

- **Unified Benchmark**

  We provide a unified benchmark toolbox for various semantic segmentation methods.

- **Modular Design**

  We decompose the semantic segmentation framework into different components and one can easily construct a customized semantic segmentation framework by combining different modules.

- **Support of multiple methods out of box**

  The toolbox directly supports popular and contemporary semantic segmentation frameworks, *e.g.* PSPNet, DeepLabV3, PSANet, DeepLabV3+, etc.

- **High efficiency**

  The training speed is faster than or comparable to other codebases.

</details>

## TODO

- Support different backbones (SwinUNETR, Unet, DiNTS, Unet++)
- Pesudo label release
- CLIP？？
- Toolbox里面的计算DSC；NSC；Dice/Per CT

## Installation

Please refer to [get_started.md](docs/en/get_started.md#installation) for installation and [dataset_prepare.md](docs/en/dataset_prepare.md#prepare-datasets) for dataset preparation.

## Get Started

```
conda activate t21p311
pip install -v -e .
```



## Benchmark and model zoo

**CRC_HRT2 Cohort**

### 基于2D Image的数据集：
#### 病人中没有全阴性的数据 
`数据路径:/home/mjc/code/MMedSeg/data/new_crc/` 
- new_crc_train:
  - image：原图切片 39247 slices (1578 patients)
  - label：包含012的标注
  - label2：只有01的标注
- new_crc_val:
  - image：原图切片 9584 slices(394 patients)
  - label：包含012的标注
  - label2：只有01的标注

weight:resnet50_ceneck_auxfcn_multiview3zscore_dropout0.5_ce1dice3tumorloss.py

```
  +------------+-------+-------+
|   Class    |  Dice |  Acc  |
+------------+-------+-------+
| background | 99.51 | 99.52 |
|   tumor    | 75.42 | 77.78 |
|    wall    | 71.29 | 69.67 |
+------------+-------+-------+
```
#### 病人中加入全阴性的数据(only_tumor)
导致数据的label只有bg和tumor

`数据路径:/home/mjc/code/MMedSeg/data/only_tumor/`
  - train：
    - image 45089 slices (1825 patients)
    - label
  - val：
    - image 11958 slices (494 patients)
    - label
    <!-- - infer_model_new：仅肿瘤模型推理png
    - Infer_model_old：原012模型推理png
    - nifti_new：仅肿瘤模型推理nifti
    - nifti_old：原012模型推理nifti
    - nifti_new_det：叠加detection的nifti
    - nifti_old_det：叠加detection的nifti -->

#### 病人中加入多批全阴性的数据(only_tumor_2025:2947个数据，其中2047个阳性；重新分train/val)
相对来说，对于第一批数据，只多了75个腺瘤阳性，以及900个阴性
`数据路径:/media/Projects_data_share/CRC_2025/dataset2025/`
  - train：
    - image 57344 slices 
    - label
  - val：
    - image 11825 slices 
    - label

```
+------------+-------+-------+
|   Class    |  Dice |  Acc  |
+------------+-------+-------+
| background | 99.89 | 99.91 |
|   tumor    | 81.63 |  79.1 |
+------------+-------+-------+
```

### 基于3D Nii的数据集：
`数据路径:/media/yw/CRC/dataset2025/`
数据量：2947个nii（包括阳性和阴性；其中阴性无nii mask）
有msk的阳性为2047个nii数据









```TODO: jpg模型
nii模型
2D模型
2.5D模型
3D模型
MR模型
CT模型
领域自适应即Domain Adaptation
```

```colorectal cancer dataset. The file structure should be.
        ├── data
        │   ├── ColorectalDataset
        │   │   ├── train.txt 
        │   │   ├── test.txt        
        │   │   ├── img
        │   │   │   │   ├── xxx_001.jpg
        │   │   │   │   ├── xxx_002.jpg
        │   │   │   │   ├── ...
        │   │   ├── label
        │   │   │   │   ├── xxx_001.jpg
        │   │   │   │   ├── xxx_002.jpg
        │   │   │   │   ├── ...
```

## Model
模型的参数/链接【link/download】


**AbdomenAtlas Cohort**

`数据路径: /media/majiechao/AbdomenAtlas`

|  Index   | Organ  | Index | Organ |
|  ----  | ----  |  ----  | ----  |
| 1  | Spleen | 17 | Left Lung |
| 2  | Right Kidney | 18  | Colon |
| 3  | Left Kidney | 19  | Intestine |
| 4  | Gall Bladder | 20  | Rectum |
| 5  | Esophagus | 21  | Bladder |
| 6  | Liver | 22  | Prostate |
| 7  | Stomach | 23  | Left Head of Femur |
| 8  | Aorta | 24  | Right Head of Femur |
| 9  | Postcava | 25  | Celiac Trunk |
| 10  | Portal Vein and Splenic Vein | 26  | Kidney Tumor |
| 11  | Pancreas | 27  | Liver Tumor |
| 12  | Right Adrenal Gland | 28  | Pancreas Tumor |
| 13  | Left Adrenal Gland | 29  | Hepatic Vessel Tumor |
| 14  | Duodenum | 30  | Lung Tumor |
| 15  | Hepatic Vessel | 31  | Colon Tumor |
| 16  | Right Lung | 32  | Kidney Cyst |


TODO:在该数据集上的一些methods的效果。
```
#3D模型 nii.gz
step1:修改config[这次直接在project当中修改]
step2:data_root->对于train/val的split，有两种分法：
      1.直接以文件夹的形式划分
        dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='val/image', depth_map_path='val/label'),
        pipeline=test_pipeline)
      2.以anno.txt的形式划分
      #直接加一个ann_file就行
        dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='train.txt', #要写到具体的数据nii.gz
        data_prefix=dict(img_path='images/', seg_map_path='masks/'),
        pipeline=train_pipeline)
step2:修改dataset_type = 'ColorectalMultiViewDatas'【其实就是注册建立一个新的数据表示】
@DATASETS.register_module()
class BaseSegDataset(BaseDataset)

step3:TODO 目前还不支持3D模型
```

Pray_nii2png.py
2D Images Models

