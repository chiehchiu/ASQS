dataset_type = 'ColorectalDataset'
data_root = 'data/processed_colorectal_data'
img_scale = (352, 352)

reduce_zero_label=True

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
    dict(type='Resize', scale=img_scale),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]
train_dataloader = dict(
    batch_size=1,
    num_workers=1,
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
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=reduce_zero_label,
        data_prefix=dict(img_path='img_dir/val', depth_map_path='ann_dir/val'),
        pipeline=test_pipeline))
test_dataloader = val_dataloader

val_evaluator = dict(type='IoUMetric', iou_metrics=['mDice'])
test_evaluator = val_evaluator




# # dataset settings
# dataset_type = 'ColorectalDataset'
# data_root = 'data/processed_colorectal_data'

# img_scale = (512, 512)
# crop_size = (224, 224)

# train_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(type='LoadAnnotations'),
#     dict(type='Resize', scale=img_scale),
#     dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
#     dict(type='RandomRotFlip', rotate_prob=0.5, flip_prob=0.5, degree=20),
#     dict(type='PackSegInputs')
# ]

# test_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(dict(type='LoadAnnotations')),
#     dict(type='Resize', scale=img_scale),
#     dict(type='PackSegInputs')
# ]

# train_dataloader = dict(
#     batch_size=1,
#     num_workers=1,
#     persistent_workers=True,
#     sampler=dict(type='DefaultSampler', shuffle=True),
#     dataset=dict(
#         type=dataset_type,
#         data_root=data_root,
#         data_prefix=dict(
#             img_path='img_dir/train', depth_map_path='ann_dir/train'),
#         pipeline=train_pipeline))

# val_dataloader = dict(
#     batch_size=1,
#     num_workers=1,
#     persistent_workers=True,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type=dataset_type,
#         data_root=data_root,
#         test_mode=True,
#         data_prefix=dict(
#             img_path='img_dir/val', depth_map_path='ann_dir/val'),
#         pipeline=test_pipeline))
# test_dataloader = val_dataloader

# val_evaluator = dict(type='IoUMetric', iou_metrics=['mDice'])
# test_evaluator = val_evaluator
