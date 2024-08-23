_base_ = [
    '../_base_/models/fcn_unet_s5-d16.py', 
    '../_base_/default_runtime.py'
]
img_scale = (512, 512)
reduce_zero_label=False # bug
find_unused_parameters = True
data_preprocessor = dict(size=img_scale)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(
        num_classes=3,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False,class_weight=[0.1, 80, 40],loss_weight=1.0),
            dict(type='DiceLoss', loss_name='loss_dice', loss_weight=5.0)]),
    auxiliary_head=dict(
        num_classes=3,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False,class_weight=[0.1, 80, 40],loss_weight=1.0),
            dict(type='DiceLoss', loss_name='loss_dice', loss_weight=5.0)]),
    )

dataset_type = 'ColorectalDataset'
data_root = '/home/irises/Project/segmentation/data/crc'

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
    dict(type='Resize', scale=img_scale),
    dict(type='PackSegInputs')
]
train_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(
            img_path='train/image', depth_map_path='train/label'),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(img_path='val/image', depth_map_path='val/label'),
        pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(img_path='test/image', depth_map_path='test/label'),
        pipeline=test_pipeline))

val_evaluator = dict(type='CEMetric', iou_metrics=['mDice'])#,ignore_index = 0)
test_evaluator = val_evaluator


# optimizer
optimizer = dict(type='SGD', lr=0.001, momentum=0.95, weight_decay=0.0005)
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
test_cfg=dict(mode='whole')
# training schedule for 40k
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=2000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=4000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))