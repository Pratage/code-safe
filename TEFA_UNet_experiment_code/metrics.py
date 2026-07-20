import numpy as np
import torch


def _to_numpy(x, threshold_logits=True):
    if isinstance(x, torch.Tensor):
        x = x.detach()
        if threshold_logits and x.dtype.is_floating_point:
            x = torch.sigmoid(x)
        return x.cpu().numpy()
    return np.asarray(x)


def _binarize(x, threshold_logits=True):
    x = _to_numpy(x, threshold_logits=threshold_logits)
    if x.dtype == np.bool_:
        return x
    return x > 0.5


def dice_coef(output, target, smooth=1e-5):
    pred = _binarize(output)
    gt = _binarize(target, threshold_logits=False)
    intersection = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return float((2.0 * intersection + smooth) / (denom + smooth))


def iou_score(output, target, smooth=1e-5):
    pred = _binarize(output)
    gt = _binarize(target, threshold_logits=False)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float((intersection + smooth) / (union + smooth))


def batch_iou(output, target):
    return iou_score(output, target)


def mean_iou(output, target):
    return iou_score(output, target)


def ppv(pred, target, smooth=1e-5):
    pred = _binarize(pred, threshold_logits=False)
    gt = _binarize(target, threshold_logits=False)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    return float((tp + smooth) / (tp + fp + smooth))


def sensitivity(pred, target, smooth=1e-5):
    pred = _binarize(pred, threshold_logits=False)
    gt = _binarize(target, threshold_logits=False)
    tp = np.logical_and(pred, gt).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()
    return float((tp + smooth) / (tp + fn + smooth))
