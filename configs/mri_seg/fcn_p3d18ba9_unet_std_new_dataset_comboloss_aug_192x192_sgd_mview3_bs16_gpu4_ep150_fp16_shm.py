_base_ = [
    '../_base_/default_runtime.py',
]

# PART-I: model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
pretrained="pretrained_model/mp3d/mp3d18ba_ms640_34.3-62f7bd57.pth"
model = dict(
    type='EncoderDecoder',
    backbone=dict(
        type='P3D',
        depth='18ba',
        in_channels=3,
        ST_struc=('A','B','C'),
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=-1,
        style='pytorch',
        conv_cfg = dict(type='Conv3d'),
        norm_cfg = dict(type='GN', num_groups=32, requires_grad=True),
        unet_mode=True,
        stdunet_mode=True,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)),
    neck=dict(
        type='UNetNeck',
        in_channels=[64, 64, 128, 256, 512],
        norm_cfg=norm_cfg,
        upsample_cfg=dict(type='InterpConv')),
    decode_head=dict(
        type='FCNHead',
        in_channels=64,
        in_index=4,
        channels=16,
        num_convs=2,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='ComboLoss', use_sigmoid=False, loss_weight=(1.0, 0.5), num_classes=2)))
            #type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)))
# model training and testing settings
train_cfg = dict()
test_cfg = dict(mode='whole')
# test_cfg = dict(mode='slide', crop_size=(480, 480), stride=(320, 320))

# PART-II: Dataset setting
dataset_type = 'MriDataset'
data_root = '/dev/shm/slice_npy'

mean = [123.675, 116.28, 103.53]
std = [58.395, 57.12, 57.375]
img_norm_cfg = dict(mean=mean, std=std, num_slice=9, to_rgb=False)

crop_size = (192, 192)
samples_per_gpu = 16

train_pipeline = [
    dict(type='LoadImageFromFile', slice_input=True, num_slice=9, multi_view=True, file_name_len=3, is_mri=True, data_format='npy', use_prefeatch=False),
    dict(type='LoadAnnotations', file_name_len=3, data_format='npy'),
    dict(type='Resize', img_scale=(256, 256), ratio_range=(0.8, 1.2)),
    dict(type='RandomRotate', prob=0.5, degree=8, pad_val=0, seg_pad_val=0),
    dict(type='ElasticDeformation', alpha=1, sigma=7, alpha_affine=7, pad_val=0, seg_pad_val=0, p=0.5),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=1.0),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    #dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=0),
    dict(type='DefaultFormatBundle', is_3d_input=True, num_slice=9),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]
test_pipeline = [
    dict(type='LoadImageFromFile', slice_input=True, num_slice=9, multi_view=True, file_name_len=3, is_mri=True, data_format='npy', use_prefeatch=False),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(256, 256),
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img'], is_3d_input=True, num_slice=9),
            dict(type='Collect', keys=['img']),
        ])
]
data = dict(
    samples_per_gpu=samples_per_gpu,
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        split='train_with_pos_with_mask.txt',
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        split='val_with_mask.txt',
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        split='val_with_mask.txt',
        pipeline=test_pipeline))

## PART-III: Runtime setting

optimizer = dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0005)
optimizer_config = dict(type='Fp16OptimizerHook', loss_scale=512.)
# optimizer_config = dict()
# learning policy
lr_config = dict(policy='poly', power=0.9, min_lr=1e-4, by_epoch=False,
        warmup='linear', warmup_iters=500)

total_samples = 17557
num_epochs = 150
num_gpu = 4
max_iters = int((total_samples * num_epochs) / (samples_per_gpu * num_gpu))
save_times = 10
# runtime settings
runner = dict(type='IterBasedRunner', max_iters=max_iters)
checkpoint_config = dict(by_epoch=False, interval=int(max_iters//10))
dice_per_ct_cfg = dict(dice_per_ct=True, save_pred=True)
evaluation = dict(interval=int(max_iters//10), metric='mDice3D', **dice_per_ct_cfg)
