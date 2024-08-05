_base_ = [
    '../_base_/default_runtime.py',
]

# PART-I: model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    pretrained='torchvision://resnet18',
    backbone=dict(
        type='ResNet',
        depth=18,
        in_channels=3,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 1, 1),
        strides=(1, 2, 2, 2),
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
        # unet_mode=True,
        # stdunet_mode=True,
        # use_own_pretrained=False),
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
        num_classes=3,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False,class_weight=[1, 80, 40])))
# model training and testing settings
train_cfg = dict()
test_cfg = dict(mode='whole')

# PART-II: Dataset setting
dataset_type = 'ColorectalDataset'
data_root = 'data/processed_colorectal_data'

# mean = [123.675, 116.28, 103.53, 123.675, 116.28, 103.53, 123.675, 116.28, 103.53]
# std = [58.395, 57.12, 57.375, 58.395, 57.12, 57.375, 58.395, 57.12, 57.375]
# img_norm_cfg = dict(mean=mean, std=std, num_slice=9, to_rgb=False)

samples_per_gpu = 32
reduce_zero_label = False
img_scale = (512, 512)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=img_scale),
    dict(type='RandomFlip', direction=['horizontal', 'vertical'],prob=[0.5, 0.5]),
    dict(type='RandomRotFlip', rotate_prob=0.0, flip_prob=0.5), #CUDA Error
    dict(type='PackSegInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=img_scale), #EncoderDecoder->postprocess_result->img_meta['img_shape']
    dict(type='PackSegInputs')
]
train_dataloader = dict(
    batch_size=96,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(
            img_path='img_dir/train', depth_map_path='ann_dir/train'),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=96,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(img_path='img_dir/val', depth_map_path='ann_dir/val'),
        #data_prefix=dict(img_path='img', depth_map_path='ann'),
        pipeline=test_pipeline))
test_dataloader = val_dataloader
val_evaluator = dict(type='CEMetric', iou_metrics=['mDice'])#,ignore_index = 0)
test_evaluator = val_evaluator
## PART-III: Runtime setting

# optimizer
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer, clip_grad=None)
# learning policy
param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-4,
        power=0.9,
        begin=0,
        end=40000,
        by_epoch=False)
]
# training schedule for 40k
train_cfg = dict(type='IterBasedTrainLoop', max_iters=40000, val_interval=100)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False), #train里面的log现实50iter显示一次
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=4000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))