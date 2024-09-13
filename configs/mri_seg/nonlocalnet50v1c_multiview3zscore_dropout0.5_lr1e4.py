_base_ = ['../_base_/default_runtime.py']
img_scale = (512, 512)
reduce_zero_label=False 
find_unused_parameters = True
data_preprocessor = dict(
    type='CEDataPreProcessor',
    bgr_to_rgb=False,
    pad_val=0,
    mean =  [67.59,67.59,67.59],
    std =  [36.29,36.29,36.29],
    size=img_scale,
    seg_pad_val=255)
norm_cfg = dict(type='SyncBN', requires_grad=True)

# model = dict(
#     type='EncoderDecoder',
#     data_preprocessor=data_preprocessor,
#     pretrained='open-mmlab://resnet50_v1c',
#     backbone=dict(
#         type='ResNetV1c',
#         depth=50,
#         num_stages=4,
#         out_indices=(0, 1, 2, 3),
#         # dilations=(1, 1, 2, 4),
#         # strides=(1, 2, 1, 1),
#         dilations=(1, 1, 1, 1),
#         strides=(1, 2, 2, 2),
#         norm_cfg=norm_cfg,
#         norm_eval=False,
#         style='pytorch',
#         contract_dilation=True),
#     neck=dict(
#         type='CENetNeck',
#         in_channels=[256, 512, 1024, 2048],
#         out_channels=64, #大小和第一层是一样的:64,128,128
#         channels=32,
#         num_classes=3,
#         num_outs=4),
#    decode_head=dict(
#         type='CEHead',
#         in_channels=0,
#         channels=0,
#         num_classes=0,
#         dropout_ratio=0.5,
#         loss_decode=[
#         dict(type='CrossEntropyLoss', use_sigmoid=False,loss_weight=1.0),
#         dict(type='DiceLoss', loss_name='loss_dice', loss_weight=1.0)]),
    



#     train_cfg=dict(),
#     test_cfg=dict(mode='whole')
#     )
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained='open-mmlab://resnet50_v1c',
    backbone=dict(
        type='ResNetV1c',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    decode_head=dict(
        type='NLHead',
        in_channels=2048,
        in_index=3,
        channels=512,
        dropout_ratio=0.1,
        reduction=2,
        use_scale=True,
        mode='embedded_gaussian',
        num_classes=19,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=1024,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=19,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'ColorectalMultiViewDataset'
data_root = 'data/crc'
train_pipeline = [
    dict(type='LoadImageFromMultiSlices'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=img_scale),
    dict(type='RandomFlip', direction=['horizontal', 'vertical'],prob=[0.5, 0.5]),
    dict(type='RandomRotFlip', rotate_prob=0.0, flip_prob=0.5), #CUDA Error
    dict(type='PackSegInputs')
]
test_pipeline = [
    dict(type='LoadImageFromMultiSlices'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=img_scale), #EncoderDecoder->postprocess_result->img_meta['img_shape']
    dict(type='PackSegInputs')
]
train_dataloader = dict(
    batch_size=12,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(
            img_path='new_train/image', depth_map_path='new_train/label'),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=12,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(
            img_path='val/image', depth_map_path='val/label'),
        pipeline=test_pipeline))
test_dataloader = val_dataloader

val_evaluator = dict(type='CEMetric', iou_metrics=['mDice'])#,ignore_index = 0)
test_evaluator = val_evaluator


# optimizer
optimizer = dict(
    type='AdamW', lr=0.00001, betas=(0.9, 0.999), weight_decay=0.0001)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer, clip_grad=None)
# learning policy
param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=0,
        power=0.9,
        begin=0,
        end=20000,
        by_epoch=False)
]
# training schedule for 40k
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=200)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False), #train里面的log现实50iter显示一次
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
