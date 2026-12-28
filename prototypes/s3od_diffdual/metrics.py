"""Offline evaluation metrics for S3OD candidate mask selection."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

EPS = 1e-8


def _to_float01(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.max(initial=0.0) > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, thresh: float = 0.5) -> float:
    """Compute binary IoU between predicted mask/prob and ground truth mask."""
    p = _to_float01(pred_mask) > thresh
    g = _to_float01(gt_mask) > 0.5
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    inter = np.logical_and(p, g).sum()
    return float(inter / (union + EPS))


def compute_mae(pred_prob: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute Mean Absolute Error (MAE)."""
    p = _to_float01(pred_prob)
    g = (_to_float01(gt_mask) > 0.5).astype(np.float64)
    return float(np.mean(np.abs(p - g)))


def compute_maxf(
    pred_prob: np.ndarray,
    gt_mask: np.ndarray,
    beta2: float = 0.3,
    num_thresh: int = 255,
) -> float:
    """Compute maximum F-beta measure across thresholds (standard beta^2=0.3)."""
    p = _to_float01(pred_prob).ravel()
    g = (_to_float01(gt_mask) > 0.5).ravel()
    total_gt = float(g.sum())
    if total_gt == 0.0:
        return 1.0 if float(p.max(initial=0.0)) < 0.5 else 0.0

    # Histogram-based exact threshold sweep (fast on CPU)
    bins = np.linspace(0.0, 1.0, num_thresh + 2)
    fg_hist, _ = np.histogram(p[g], bins=bins)
    bg_hist, _ = np.histogram(p[~g], bins=bins)

    tp = np.cumsum(fg_hist[::-1])[::-1]
    fp = np.cumsum(bg_hist[::-1])[::-1]

    prec = tp / np.maximum(tp + fp, EPS)
    rec = tp / (total_gt + EPS)
    f_vals = (1.0 + beta2) * prec * rec / np.maximum(beta2 * prec + rec, EPS)
    return float(np.max(f_vals))


def compute_wf(pred_prob: np.ndarray, gt_mask: np.ndarray, beta2: float = 1.0) -> float:
    """Compute weighted F-measure (Margolin et al., CVPR 2014).

    Handles all-zero and all-one GT edge cases safely without NaN.
    """
    p = _to_float01(pred_prob)
    g = _to_float01(gt_mask) > 0.5

    if not np.any(g):
        return float(1.0 - np.mean(p))
    if np.all(g):
        return float(np.mean(p))

    e = np.abs(p - g.astype(np.float64))

    # Distance to nearest foreground pixel for background locations
    dist, indices = distance_transform_edt(~g, return_indices=True)

    # Pixel dependency via 7x7 Gaussian kernel (sigma=5.0 as in original paper)
    ea = e.copy()
    bg_mask = ~g
    ea[bg_mask] = e[indices[0][bg_mask], indices[1][bg_mask]]
    et = np.where(g, e, ea)
    et_filtered = gaussian_filter(et, sigma=5.0, truncate=0.6)
    ea = np.where(g, et_filtered, e)

    # Importance weighting matrix B
    b = np.ones_like(e, dtype=np.float64)
    b[bg_mask] = 2.0 - np.exp(np.log(0.5) / 5.0 * dist[bg_mask])

    ew = ea * b
    tpw = float(np.sum(g) - np.sum(ew[g]))
    fpw = float(np.sum(ew[bg_mask]))

    r = 1.0 - float(np.mean(ew[g]))
    pr = tpw / (tpw + fpw + EPS)
    wf = (1.0 + beta2) * r * pr / (r + beta2 * pr + EPS)
    return float(np.clip(wf, 0.0, 1.0))


def evaluate_selection(
    samples: Sequence,
    selected_indices: Sequence[int],
    elapsed_ms_list: Optional[Iterable[float]] = None,
    orig_indices: Optional[Sequence[int]] = None,
) -> dict:
    """Compute aggregate offline selection & segmentation metrics across samples.

    Each sample must provide:
      - candidates: array of shape [K, H, W]
      - pred_ious: array of shape [K]
      - gt: optional array of shape [H, W]
    """
    n = len(samples)
    if n == 0:
        raise ValueError("Cannot evaluate empty sample list.")
    if len(selected_indices) != n:
        raise ValueError("selected_indices length must match samples length.")

    if orig_indices is None:
        orig_indices = [int(np.argmax(s.pred_ious)) for s in samples]

    reranked_count = 0
    improved_count = 0
    degraded_count = 0

    top1_hits = []
    regrets = []
    maes = []
    maxfs = []
    wfs = []

    for s, sel_idx, orig_idx in zip(samples, selected_indices, orig_indices):
        sel_idx = int(sel_idx)
        orig_idx = int(orig_idx)
        if sel_idx != orig_idx:
            reranked_count += 1

        if s.gt is not None:
            ious = np.array([compute_iou(s.candidates[k], s.gt) for k in range(len(s.candidates))])
            best_iou = float(np.max(ious))
            sel_iou = float(ious[sel_idx])
            orig_iou = float(ious[orig_idx])

            if sel_idx != orig_idx:
                if sel_iou > orig_iou + 1e-9:
                    improved_count += 1
                elif sel_iou < orig_iou - 1e-9:
                    degraded_count += 1

            # Tie-safe oracle hit check
            top1_hits.append(1.0 if sel_iou >= best_iou - 1e-9 else 0.0)
            regrets.append(max(0.0, best_iou - sel_iou))
            pred = s.candidates[sel_idx]
            maes.append(compute_mae(pred, s.gt))
            maxfs.append(compute_maxf(pred, s.gt))
            wfs.append(compute_wf(pred, s.gt))

    avg_ms = None
    if elapsed_ms_list is not None:
        vals = list(elapsed_ms_list)
        if vals:
            avg_ms = float(np.mean(vals))

    return {
        "num_samples": n,
        "top1_oracle_acc": float(np.mean(top1_hits)) if top1_hits else None,
        "mean_regret": float(np.mean(regrets)) if regrets else None,
        "mae": float(np.mean(maes)) if maes else None,
        "maxf": float(np.mean(maxfs)) if maxfs else None,
        "wf": float(np.mean(wfs)) if wfs else None,
        "rerank_rate": float(reranked_count / n),
        "reranked_count": reranked_count,
        "improved_count": improved_count,
        "degraded_count": degraded_count,
        "avg_ms_per_img": avg_ms,
    }
