import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

try:
    from LovaszSoftmax.pytorch.lovasz_losses import lovasz_hinge
except ImportError:
    pass


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super(BCEDiceLoss, self).__init__()

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target)
        smooth = 1e-5
        input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice


class WeightedBCEDiceLoss(nn.Module):
    def __init__(self, weights=(1.0, 1.5, 2.0)):
        super(WeightedBCEDiceLoss, self).__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))

    def forward(self, input, target):
        smooth = 1e-5
        weights = self.weights.to(input.device).view(1, -1)
        bce = F.binary_cross_entropy_with_logits(input, target, reduction='none')
        bce = bce.mean(dim=(0, 2, 3))
        input = torch.sigmoid(input)
        intersection = (input * target).sum(dim=(0, 2, 3))
        denominator = input.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
        dice = 1 - (2.0 * intersection + smooth) / (denominator + smooth)
        weighted_bce = (bce * weights.view(-1)).sum() / weights.sum()
        weighted_dice = (dice * weights.view(-1)).sum() / weights.sum()
        return 0.5 * weighted_bce + weighted_dice


class WeightedFocalTverskyLoss(nn.Module):
    def __init__(self, weights=(1.0, 1.5, 2.5), alpha=0.3, beta=0.7, gamma=0.75):
        super(WeightedFocalTverskyLoss, self).__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, input, target):
        smooth = 1e-5
        weights = self.weights.to(input.device)
        prob = torch.sigmoid(input)
        dims = (0, 2, 3)
        tp = (prob * target).sum(dim=dims)
        fp = (prob * (1.0 - target)).sum(dim=dims)
        fn = ((1.0 - prob) * target).sum(dim=dims)
        tversky = (tp + smooth) / (tp + self.alpha * fp + self.beta * fn + smooth)
        focal_tversky = torch.pow(1.0 - tversky, self.gamma)
        bce = F.binary_cross_entropy_with_logits(input, target, reduction='none').mean(dim=dims)
        weighted_bce = (bce * weights).sum() / weights.sum()
        weighted_tversky = (focal_tversky * weights).sum() / weights.sum()
        return 0.5 * weighted_bce + weighted_tversky


class LovaszHingeLoss(nn.Module):
    def __init__(self):
        super(LovaszHingeLoss, self).__init__()

    def forward(self, input, target):
        input = input.squeeze(1)
        target = target.squeeze(1)
        loss = lovasz_hinge(input, target, per_image=True)

        return loss
