# Configurable HuBMAP Mask R-CNN / Cascade Mask R-CNN experiment.
#
# This template is intentionally self-contained and is patched by
# tools/train_maskrcnn_experiment.py. Defaults are lightweight enough for an
# 8GB GPU: Mask R-CNN R50-FPN, 1024px, AMP, batch size 1.

model_type = 'mask_rcnn'  # 'mask_rcnn' or 'cascade_mask_rcnn'
backbone_type = 'resnet'  # 'resnet' or 'swin_s'
backbone_depth = 50  # 50 or 101
pretrained = 'none'  # 'none', 'imagenet', or 'strongest'
pretrained_checkpoint = None
image_size = 1024
batch_size = 1
num_workers = 2
amp = True
fold = 0
seed = 3407
max_iters = 22400
val_interval = 5000
save_interval = 5000
work_dir = './work_dirs/exp03_maskrcnn_configurable'
data_root = '../data/'
use_dataset2 = True
dataset1_ratio = 3
dataset2_ratio = 5
score_thr = 0.001
max_per_img = 300

dataset_type = 'CocoDataset'
metainfo = dict(classes=('blood_vessel', 'glomerulus', 'unsure'))
num_classes = 3
backend_args = None
img_scale = (image_size, image_size)
img_prefix = data_root + 'train'

norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    type='DetDataPreprocessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_mask=True,
    pad_size_divisor=32)

backbone = dict(
    type='ResNet',
    depth=backbone_depth,
    num_stages=4,
    out_indices=(0, 1, 2, 3),
    frozen_stages=1,
    norm_cfg=norm_cfg,
    norm_eval=True,
    style='pytorch',
    init_cfg=None)

neck = dict(
    type='FPN',
    in_channels=[256, 512, 1024, 2048],
    out_channels=256,
    num_outs=5)

rpn_head = dict(
    type='RPNHead',
    in_channels=256,
    feat_channels=256,
    anchor_generator=dict(
        type='AnchorGenerator',
        scales=[8],
        ratios=[0.5, 1.0, 2.0],
        strides=[4, 8, 16, 32, 64]),
    bbox_coder=dict(
        type='DeltaXYWHBBoxCoder',
        target_means=[0.0, 0.0, 0.0, 0.0],
        target_stds=[1.0, 1.0, 1.0, 1.0]),
    loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
    loss_bbox=dict(type='L1Loss', loss_weight=1.0))

bbox_roi_extractor = dict(
    type='SingleRoIExtractor',
    roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
    out_channels=256,
    featmap_strides=[4, 8, 16, 32])

mask_roi_extractor = dict(
    type='SingleRoIExtractor',
    roi_layer=dict(type='RoIAlign', output_size=14, sampling_ratio=0),
    out_channels=256,
    featmap_strides=[4, 8, 16, 32])

mask_head = dict(
    type='FCNMaskHead',
    num_convs=4,
    in_channels=256,
    conv_out_channels=256,
    num_classes=num_classes,
    loss_mask=dict(type='CrossEntropyLoss', use_mask=True, loss_weight=1.0))

mask_rcnn_bbox_head = dict(
    type='Shared2FCBBoxHead',
    in_channels=256,
    fc_out_channels=1024,
    roi_feat_size=7,
    num_classes=num_classes,
    bbox_coder=dict(
        type='DeltaXYWHBBoxCoder',
        target_means=[0.0, 0.0, 0.0, 0.0],
        target_stds=[0.1, 0.1, 0.2, 0.2]),
    reg_class_agnostic=False,
    loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    loss_bbox=dict(type='L1Loss', loss_weight=1.0))

cascade_bbox_head = [
    dict(
        type='Shared2FCBBoxHead',
        in_channels=256,
        fc_out_channels=1024,
        roi_feat_size=7,
        num_classes=num_classes,
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[0.1, 0.1, 0.2, 0.2]),
        reg_class_agnostic=True,
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
    dict(
        type='Shared2FCBBoxHead',
        in_channels=256,
        fc_out_channels=1024,
        roi_feat_size=7,
        num_classes=num_classes,
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[0.05, 0.05, 0.1, 0.1]),
        reg_class_agnostic=True,
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
    dict(
        type='Shared2FCBBoxHead',
        in_channels=256,
        fc_out_channels=1024,
        roi_feat_size=7,
        num_classes=num_classes,
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[0.033, 0.033, 0.067, 0.067]),
        reg_class_agnostic=True,
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
]

rpn_train_cfg = dict(
    assigner=dict(
        type='MaxIoUAssigner',
        pos_iou_thr=0.7,
        neg_iou_thr=0.3,
        min_pos_iou=0.3,
        match_low_quality=True,
        ignore_iof_thr=-1),
    sampler=dict(
        type='RandomSampler',
        num=256,
        pos_fraction=0.5,
        neg_pos_ub=-1,
        add_gt_as_proposals=False),
    allowed_border=-1,
    pos_weight=-1,
    debug=False)

rpn_proposal_train_cfg = dict(
    nms_pre=2000,
    max_per_img=1000,
    nms=dict(type='nms', iou_threshold=0.7),
    min_bbox_size=0)

mask_rcnn_rcnn_train_cfg = dict(
    assigner=dict(
        type='MaxIoUAssigner',
        pos_iou_thr=0.5,
        neg_iou_thr=0.5,
        min_pos_iou=0.5,
        match_low_quality=True,
        ignore_iof_thr=-1),
    sampler=dict(
        type='RandomSampler',
        num=512,
        pos_fraction=0.25,
        neg_pos_ub=-1,
        add_gt_as_proposals=True),
    mask_size=28,
    pos_weight=-1,
    debug=False)

cascade_rcnn_train_cfg = [
    dict(
        assigner=dict(
            type='MaxIoUAssigner',
            pos_iou_thr=0.5,
            neg_iou_thr=0.5,
            min_pos_iou=0.5,
            match_low_quality=False,
            ignore_iof_thr=-1),
        sampler=dict(
            type='RandomSampler',
            num=512,
            pos_fraction=0.25,
            neg_pos_ub=-1,
            add_gt_as_proposals=True),
        mask_size=28,
        pos_weight=-1,
        debug=False),
    dict(
        assigner=dict(
            type='MaxIoUAssigner',
            pos_iou_thr=0.6,
            neg_iou_thr=0.6,
            min_pos_iou=0.6,
            match_low_quality=False,
            ignore_iof_thr=-1),
        sampler=dict(
            type='RandomSampler',
            num=512,
            pos_fraction=0.25,
            neg_pos_ub=-1,
            add_gt_as_proposals=True),
        mask_size=28,
        pos_weight=-1,
        debug=False),
    dict(
        assigner=dict(
            type='MaxIoUAssigner',
            pos_iou_thr=0.7,
            neg_iou_thr=0.7,
            min_pos_iou=0.7,
            match_low_quality=False,
            ignore_iof_thr=-1),
        sampler=dict(
            type='RandomSampler',
            num=512,
            pos_fraction=0.25,
            neg_pos_ub=-1,
            add_gt_as_proposals=True),
        mask_size=28,
        pos_weight=-1,
        debug=False),
]

test_cfg = dict(
    rpn=dict(
        nms_pre=1000,
        max_per_img=1000,
        nms=dict(type='nms', iou_threshold=0.7),
        min_bbox_size=0),
    rcnn=dict(
        score_thr=score_thr,
        nms=dict(type='nms', iou_threshold=0.5),
        max_per_img=max_per_img,
        mask_thr_binary=0.5))

if model_type == 'cascade_mask_rcnn':
    model = dict(
        type='CascadeRCNN',
        data_preprocessor=data_preprocessor,
        backbone=backbone,
        neck=neck,
        rpn_head=rpn_head,
        roi_head=dict(
            type='CascadeRoIHead',
            num_stages=3,
            stage_loss_weights=[1.0, 0.5, 0.25],
            bbox_roi_extractor=bbox_roi_extractor,
            bbox_head=cascade_bbox_head,
            mask_roi_extractor=mask_roi_extractor,
            mask_head=mask_head),
        train_cfg=dict(
            rpn=rpn_train_cfg,
            rpn_proposal=rpn_proposal_train_cfg,
            rcnn=cascade_rcnn_train_cfg),
        test_cfg=test_cfg,
        init_cfg=None)
else:
    model = dict(
        type='MaskRCNN',
        data_preprocessor=data_preprocessor,
        backbone=backbone,
        neck=neck,
        rpn_head=rpn_head,
        roi_head=dict(
            type='StandardRoIHead',
            bbox_roi_extractor=bbox_roi_extractor,
            bbox_head=mask_rcnn_bbox_head,
            mask_roi_extractor=mask_roi_extractor,
            mask_head=mask_head),
        train_cfg=dict(
            rpn=rpn_train_cfg,
            rpn_proposal=rpn_proposal_train_cfg,
            rcnn=mask_rcnn_rcnn_train_cfg),
        test_cfg=test_cfg,
        init_cfg=None)

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    # Repo custom transform. It preserves COCO bitmap masks and recomputes boxes.
    dict(
        type='RandomRotateScaleCrop',
        img_scale=img_scale,
        angle_range=(-180, 180),
        scale_range=(0.5, 1.8),
        border_value=(114, 114, 114),
        rotate_prob=0.5,
        scale_prob=1.0,
        hflip_prob=0.5,
        rot90_prob=1.0,
        mask_dtype='u1'),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

train_dataset1 = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file=f'dtrain{fold}i.json',
    data_prefix=dict(img=img_prefix),
    metainfo=metainfo,
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    pipeline=train_pipeline,
    backend_args=backend_args)

train_dataset2 = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='dtrain_dataset2_dropdup.json',
    data_prefix=dict(img=img_prefix),
    metainfo=metainfo,
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    pipeline=train_pipeline,
    backend_args=backend_args)

if use_dataset2:
    train_dataset = dict(
        type='ConcatDataset',
        datasets=[train_dataset1, train_dataset2])
    source_ratio = [dataset1_ratio, dataset2_ratio]
    source_ratio_sum = sum(source_ratio)
    if batch_size >= source_ratio_sum and batch_size % source_ratio_sum == 0:
        train_sampler = dict(
            type='GroupMultiSourceSampler',
            batch_size=batch_size,
            source_ratio=source_ratio)
    else:
        # GroupMultiSourceSampler needs a batch large enough to represent the
        # requested source ratio. For the 8GB-friendly batch_size=1 default,
        # use normal shuffling over the concatenated datasets instead.
        train_sampler = dict(type='DefaultSampler', shuffle=True)
else:
    train_dataset = train_dataset1
    train_sampler = dict(type='DefaultSampler', shuffle=True)

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=num_workers,
    persistent_workers=num_workers > 0,
    sampler=train_sampler,
    dataset=train_dataset)

val_dataloader = dict(
    batch_size=1,
    num_workers=num_workers,
    persistent_workers=num_workers > 0,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=f'dval{fold}i.json',
        data_prefix=dict(img=img_prefix),
        metainfo=metainfo,
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))

test_dataloader = val_dataloader

val_evaluator = [
    dict(
        type='FastCocoMetric',
        ann_file=data_root + f'dval{fold}i.json',
        metric=['bbox', 'segm'],
        classwise=True,
        format_only=False,
        backend_args=backend_args)
]
test_evaluator = val_evaluator

train_cfg = dict(
    type='IterBasedTrainLoop',
    max_iters=max_iters,
    val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    type='AmpOptimWrapper' if amp else 'OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.05),
    paramwise_cfg=dict(norm_decay_mult=0.0, bias_decay_mult=0.0))
if amp:
    optim_wrapper.update(loss_scale='dynamic')

auto_scale_lr = dict(enable=False, base_batch_size=16)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=100)
]

default_scope = 'mmdet'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=save_interval,
        save_optimizer=False),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))

custom_hooks = [dict(type='TqdmProgressHook')]

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=False)
log_level = 'INFO'
resume = False
launcher = 'none'
randomness = dict(seed=seed, deterministic=False)

custom_imports = dict(imports=['custom_modules'], allow_failed_imports=False)
