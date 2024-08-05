_base_ = [
    '../_base_/default_runtime.py',
]

# model settings
conv_cfg = dict(type='Conv3d')
norm_cfg = dict(type='SyncBN', requires_grad=True)

model = dict(
    type='EncoderDecoder',
    is_3d_pred=True,
    backbone=dict(
        type='ResNet3D',
        depth=18,
        in_channels=3,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 1, 1),
        strides=(1, 2, 2, 2),
        conv_cfg=conv_cfg,
        norm_cfg=norm_cfg,
        norm_eval=False,
        frozen_stages=-1,
        style='pytorch',
        contract_dilation=True,
        kinetics_resnet=False,
        force_downsample=False,
        pretrained='/mnt/LungGeneralDataNFS/lizihao/pretrained_model/res3d18_imagenet_BN_cos_smoo_73.74-967b5578.pth',
        unet_mode=True,
        stdunet_mode=True),
    neck=dict(
        type='UNetNeck',
        in_channels=[64, 64, 128, 256, 512],
        norm_cfg=norm_cfg,
        conv_cfg=conv_cfg),
    decode_head=dict(
        type='FCNHead',
        in_channels=64,
        in_index=4,
        channels=16,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        conv_cfg=conv_cfg,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='ComboLoss', use_sigmoid=False, loss_weight=(1.0, 1.0), num_classes=2, smooth=0.001)),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=64,
        in_index=3,
        channels=16,
        num_convs=2,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        conv_cfg=conv_cfg,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='ComboLoss', use_sigmoid=False, loss_weight=(1.0, 1.0), num_classes=2, smooth=0.001)),
            # type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='slide3d', multi_view=True, crop_size=(16, 256, 256), stride=(8, 128, 128)))

# model training and testing settings
# train_cfg = dict()
# test_cfg = dict(mode='slide3d', crop_size=(16, 256, 256), stride=(8, 128, 128))
# test_cfg = dict(mode='slide3d', crop_size=(32, 512, 512), stride=(12, 512, 512))

# dataset settings
dataset_type = 'NiiMri3dDataset'
# data_root = 'data/iselsseg'
data_root = '/mnt/data/ISLES/ISLES22/dataset-ISLES22'
# data_root = '/dev/shm/dataset-ISLES22'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = [256, 256, 16]
input_depth = 16
target_slice_spacings = None
samples_per_gpu = 3

train_pipeline = [
    dict(type='LoadMriVolumeFromNiiFile', multi_view=True, mview_mode='whole', flair_name='flair_ANTs'),
    dict(type='LoadAnnotationsFromNii'),
    # dict(type='RandomZFlip', prob=0.5),
    dict(type='Resize', img_scale=(512, 512), ratio_range=(0.8, 1.2)),
    # dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=1.),
    dict(type='RandomCropByLabel', spatial_size=crop_size, num_views=3),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=0),  # 255 may incur error
    dict(type='DefaultFormatBundle', is_3d_input=True, is_3d_seg=True, num_views=3),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

test_pipeline = [
    dict(type='LoadMriVolumeFromNiiFile', multi_view=True, mview_mode='whole', flair_name='flair_ANTs'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(512, 512),
        target_slice_spacings=target_slice_spacings,
        zflip=False,
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            dict(type='NormZData'),
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomZFlip'),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img'], is_3d_input=True, num_views=3),
            dict(type='Collect', keys=['img']),
        ])
]
data = dict(
    samples_per_gpu=samples_per_gpu,
    workers_per_gpu=16,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        num_slices=input_depth,
        split='train_3d.txt',
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        split='val_3d.txt',
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        split='val_3d.txt',
        pipeline=test_pipeline))

##Runtime

optimizer_config = dict(type='Fp16OptimizerHook', loss_scale=512.)
# optimizer_config = dict()
num_epochs = 2000
num_gpu = 4
total_samples = 215
save_times = 20
# TODO Neet to Redefine in liver_448x448.py
optimizer = dict(type='SGD', lr=0.03, momentum=0.9, weight_decay=0.0005)
# optimizer = dict(type='Adam', lr=0.0001, weight_decay=0.0001)
lr_config = dict(policy='poly', power=0.9, min_lr=1e-6, by_epoch=False)
# lr_config = dict(
#    policy='step',
#    step=[int((total_samples * step1_epochs) / (samples_per_gpu * num_gpu)), int((total_samples * step2_epochs) / (samples_per_gpu * num_gpu))])
max_iters = int((total_samples * num_epochs) / (samples_per_gpu * num_gpu))
runner = dict(type='IterBasedRunner', max_iters=max_iters)
checkpoint_config = dict(by_epoch=False, interval=max_iters // save_times)
# checkpoint_config = dict(by_epoch=False, interval=100)
evaluation = dict(interval=max_iters // save_times, metric='mDice3D')
