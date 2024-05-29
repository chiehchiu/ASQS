# Copyright (c) OpenMMLab. All rights reserved.
from typing import Union
import torch
import torch.nn as nn

from mmseg.registry import MODELS


def _expand_onehot_labels_dice(pred: torch.Tensor,
                               target: torch.Tensor) -> torch.Tensor:
    """Expand onehot labels to match the size of prediction.

    Args:
        pred (torch.Tensor): The prediction, has a shape (N, num_class, H, W).
        target (torch.Tensor): The learning label of the prediction,
            has a shape (N, H, W).

    Returns:
        torch.Tensor: The target after one-hot encoding,
            has a shape (N, num_class, H, W).
    """
    num_classes = pred.shape[1]
    one_hot_target = torch.clamp(target, min=0, max=num_classes)
    one_hot_target = torch.nn.functional.one_hot(one_hot_target,
                                                 num_classes + 1)
    one_hot_target = one_hot_target[..., :num_classes].permute(0, 3, 1, 2)
    return one_hot_target

@MODELS.register_module()
class dice_bce_loss(nn.Module):
    def __init__(self,
                 loss_name='dice_bce_loss'):
        
        super(dice_bce_loss, self).__init__()
        # self.batch = batch
        self.bce_loss = nn.BCELoss().cuda()
        self.loss_name = loss_name

    def forward(self,
                pred,
                target,
                **kwargs):

        one_hot_target = target
        if (pred.shape != target.shape):
            one_hot_target = _expand_onehot_labels_dice(pred, target)
        loss = self.bce_loss(pred.float(), one_hot_target.float())

        return loss

    # def soft_dice_coeff(self, y_true, y_pred):
    #     smooth = 0.000001  # may change
    #     N = y_true.size(0)
    #     pred_flat = y_pred.view(-1)
    #     gt_flat = y_true.view(-1)

    #     intersection = (pred_flat * gt_flat).sum(0)
    #     unionset = pred_flat.sum(0) + gt_flat.sum(0)
    #     score = (2 * intersection + smooth) / (unionset + smooth)

    #     return score.sum()

    # def soft_dice_loss(self, y_true, y_pred):
    #     loss = 1 - self.soft_dice_coeff(y_true, y_pred)
    #     return loss

    # def __call__(self, y_true, y_pred, weights=None):
    #     a = self.bce_loss(y_pred, y_true)
    #     return a

