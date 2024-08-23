_base_ = ['../_base_/default_runtime.py']

img_scale = (512, 512)
crop_size = (256, 256)
reduce_zero_label=False

# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    size=crop_size,
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained='torchvision://resnet18',
    backbone=dict(
        type='ResNet',
        depth=18,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    neck=dict(
        type='FPN',
        in_channels=[64, 128, 256, 512],
        out_channels=512,
        num_outs=4),
    decode_head=dict(
        type='FPNHead',
        in_channels=[512, 512, 512, 512],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=128, #这个是这个head输出的channel
        dropout_ratio=0.1,
        num_classes=3, #然后在经过conv变成channel=3
        norm_cfg=norm_cfg,
        align_corners=False,
        # loss_decode=dict(
        #     type='CrossEntropyLoss', use_sigmoid=False,class_weight=[0.1, 80, 40], loss_weight=1.0)),
        loss_decode=[
        dict(type='CrossEntropyLoss', use_sigmoid=False,class_weight=[0.1, 80, 40],loss_weight=1.0),
        dict(type='DiceLoss', loss_name='loss_dice', loss_weight=5.0,ignore_index=0)]),
    # auxiliary_head=dict(
    #     type='FCNHead',
    #     in_channels=256,
    #     in_index=2,
    #     channels=64,
    #     num_convs=1,
    #     concat_input=False,
    #     dropout_ratio=0.1,
    #     num_classes=3,
    #     norm_cfg=norm_cfg,
    #     align_corners=False,
    #     # loss_decode=dict(
    #     #     type='CrossEntropyLoss', use_sigmoid=False,class_weight=[0.1, 80, 40], loss_weight=1)),
    #     loss_decode=[
    #     dict(type='CrossEntropyLoss', use_sigmoid=False,class_weight=[0.1, 80, 40],loss_weight=1.0),
    #     dict(type='DiceLoss', loss_name='loss_dice', loss_weight=5.0,ignore_index=0)]),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'ColorectalDataset'
data_root = 'data/crc'
# data_root = 'data/processed_colorectal_data'
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=img_scale),
    dict(type='RandomFlip', direction=['horizontal', 'vertical'],prob=[0.5, 0.5]),
    dict(type='RandomRotFlip', rotate_prob=0.0, flip_prob=0.5), 
    dict(type='PackSegInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=img_scale), #EncoderDecoder->postprocess_result->img_meta['img_shape']
    dict(type='PackSegInputs')
]
train_dataloader = dict(
    batch_size=24,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(
            img_path='train/image', depth_map_path='train/label'),
        # img_path='img_dir/train', depth_map_path='ann_dir/train'),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=24,
    num_workers=8,

    
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(
            img_path='train/image', depth_map_path='train/label'),
            # img_path='img_dir/val', depth_map_path='ann_dir/val'),
        pipeline=test_pipeline))
test_dataloader = val_dataloader

val_evaluator = dict(type='CEMetric', iou_metrics=['mDice'])#,ignore_index = 0)
# val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator

# optimizer
optimizer = dict(type='SGD', lr=0.01, momentum=0.95, weight_decay=0.0005)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer, clip_grad=None)
# learning policy
param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-4,
        power=0.9,
        begin=0,
        end=20000,
        by_epoch=False)
]
# training schedule for 20k
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=100)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False), #train里面的log现实50iter显示一次
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))