"""原图空间 foreground 分割指标及空预测策略。"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def masked_bce_dice_loss(logits: Any, target: Any, valid_pixel_mask: Any, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-6) -> tuple[Any, Any, Any]:
    """返回总损失、BCE、Dice loss；padding 和旋转填充均被 valid mask 排除。"""
    import torch
    import torch.nn.functional as F

    logits32 = logits.float()
    target32 = target.float()
    valid32 = valid_pixel_mask.float()
    valid_count = valid32.sum(dim=(1, 2, 3)).clamp_min(1.0)
    bce_map = F.binary_cross_entropy_with_logits(logits32, target32, reduction="none")
    bce = ((bce_map * valid32).sum(dim=(1, 2, 3)) / valid_count).mean()
    probability = torch.sigmoid(logits32) * valid32
    target_valid = target32 * valid32
    intersection = (probability * target_valid).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + target_valid.sum(dim=(1, 2, 3))
    dice_loss = (1.0 - (2.0 * intersection + smooth) / (denominator + smooth)).mean()
    return bce_weight * bce + dice_weight * dice_loss, bce, dice_loss


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = generate_binary_structure(2, 2)
    return mask ^ binary_erosion(mask, structure=structure, border_value=0)


def calculate_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """在已还原的原图像素空间计算指标，不静默忽略空预测。"""
    ref = np.asarray(reference, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    if ref.ndim != 2 or pred.ndim != 2 or ref.shape != pred.shape:
        raise ValueError("reference 和 prediction 必须是同形状二维 mask")
    tp = int(np.logical_and(ref, pred).sum())
    fp = int(np.logical_and(~ref, pred).sum())
    fn = int(np.logical_and(ref, ~pred).sum())
    ref_count, pred_count = int(ref.sum()), int(pred.sum())
    union = ref_count + pred_count - tp
    both_empty = ref_count == 0 and pred_count == 0
    dice = 1.0 if both_empty else (2.0 * tp / (ref_count + pred_count) if ref_count + pred_count else 0.0)
    iou = 1.0 if both_empty else (tp / union if union else 0.0)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else (None if ref_count == 0 else 0.0)
    empty_failure = ref_count > 0 and pred_count == 0
    result: dict[str, Any] = {
        "dice": float(dice),
        "iou": float(iou),
        "precision": None if precision is None else float(precision),
        "recall": None if recall is None else float(recall),
        "precision_status": "UNDEFINED_NO_PREDICTIONS" if precision is None else "DEFINED",
        "empty_prediction_failure": bool(empty_failure),
        "both_empty": bool(both_empty),
        "assd_px": None,
        "hd95_px": None,
        "assd_normalized_diagonal": None,
        "hd95_normalized_diagonal": None,
        "boundary_status": "NA_EMPTY_REFERENCE_OR_PREDICTION" if not ref_count or not pred_count else "DEFINED",
    }
    if ref_count and pred_count:
        ref_surface, pred_surface = _surface(ref), _surface(pred)
        ref_distance = distance_transform_edt(~ref_surface)[pred_surface]
        pred_distance = distance_transform_edt(~pred_surface)[ref_surface]
        assd = float((ref_distance.sum() + pred_distance.sum()) / (len(ref_distance) + len(pred_distance)))
        hd95 = float(max(np.percentile(ref_distance, 95), np.percentile(pred_distance, 95)))
        diagonal = float(np.hypot(ref.shape[0], ref.shape[1]))
        result.update({
            "assd_px": assd,
            "hd95_px": hd95,
            "assd_normalized_diagonal": assd / diagonal,
            "hd95_normalized_diagonal": hd95 / diagonal,
        })
    return result
