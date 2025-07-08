# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
# pretrained_param = 'pretrained_model/best_model_tmp3.pth'
data_preprocessor = dict(
    type='CEDataPreProcessor',
    # mean=[123.675, 116.28, 103.53],
    # std=[58.395, 57.12, 57.375],
    bgr_to_rgb=False,
    pad_val=0,
    seg_pad_val=256)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    # pretrained=pretrained_param,
    backbone=dict(
        type='CE_Net_UNet',
        in_channels=3,
        num_classes=3),
    decode_head=dict(
        type='CEHead',
        in_channels=64,
        channels=64,
        num_classes=3,
        # ignore_index=0,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False,class_weight=[0.1, 1.5, 0.8])),
        # loss_decode=dict(
        #     type='dice_bce_loss')),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
