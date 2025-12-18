# sam2_pipeline/evaluate.py
import numpy as np

def mask_iou(pred: np.ndarray, gt: np.ndarray, eps=1e-6) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / (union + eps))

def dice(pred: np.ndarray, gt: np.ndarray, eps=1e-6) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    return float((2 * inter) / (pred.sum() + gt.sum() + eps))

def evaluate_video_masks(pred_masks_by_frame, gt_masks_by_frame):
    """
    pred_masks_by_frame: list[dict[obj_id]->mask(H,W)]
    gt_masks_by_frame:   list[dict[obj_id]->mask(H,W)]
    """
    ious = []
    dices = []
    n = min(len(pred_masks_by_frame), len(gt_masks_by_frame))
    for t in range(n):
        pred_map = pred_masks_by_frame[t]
        gt_map = gt_masks_by_frame[t]
        for obj_id, gt_mask in gt_map.items():
            if obj_id not in pred_map:
                continue
            ious.append(mask_iou(pred_map[obj_id], gt_mask))
            dices.append(dice(pred_map[obj_id], gt_mask))
    return {
        "mean_iou": float(np.mean(ious)) if ious else None,
        "mean_dice": float(np.mean(dices)) if dices else None,
        "num_pairs": int(len(ious)),
    }
