"""Data adapters for real S3OD candidate caches (.npz / JSON manifest) and synthetic dry-run demo."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

from .evidence import compute_ease_g2l_bg_score, compute_ease_sr_refinement, l2_normalize, resize_map


@dataclass
class S3ODSample:
    """Standardized 3-candidate S3OD sample representation."""

    sample_id: str
    candidates: np.ndarray  # [K, H, W] float32 in [0, 1]
    pred_ious: np.ndarray  # [K] float32
    gt: Optional[np.ndarray] = None  # [H, W] float32 in {0, 1}
    image: Optional[np.ndarray] = None  # [H, W, 3] float32 in [0, 1]
    fg_map: Optional[np.ndarray] = None  # [H, W] (e.g., UnionSeg M010)
    bg_map: Optional[np.ndarray] = None  # [H, W] (e.g., EASE G2L M013)
    bg_sr_map: Optional[np.ndarray] = None  # [H, W] (e.g., EASE G2L+SR M013+M014)
    feat_lr: Optional[np.ndarray] = None  # [C, h, w] (e.g., DINOv2 coarse patch features)
    bg_global_bank: Optional[np.ndarray] = None  # [N_bank, C]
    bg_local_bank: Optional[np.ndarray] = None  # [N_bank, M, C] or [N_local, C]


def _pick_key(data: Any, aliases: Tuple[str, ...]) -> Optional[np.ndarray]:
    for key in aliases:
        if key in data:
            return np.asarray(data[key], dtype=np.float32)
    return None


def _norm01_if_needed(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    x = np.asarray(arr, dtype=np.float32)
    if x.max(initial=0.0) > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def load_npz_cache(cache_dir: str | Path) -> List[S3ODSample]:
    """Load all .npz files in cache_dir with flexible key aliases."""
    p = Path(cache_dir)
    if not p.exists():
        raise FileNotFoundError(f"Cache directory not found: {p}")

    files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
    samples: List[S3ODSample] = []

    for f in files:
        with np.load(f, allow_pickle=False) as d:
            cands = _pick_key(d, ("candidates", "masks", "pred_masks"))
            ious = _pick_key(d, ("pred_ious", "ious", "scores"))
            if cands is None or ious is None:
                raise KeyError(
                    f"{f.name} must contain candidates/masks and pred_ious/ious/scores."
                )
            gt = _norm01_if_needed(_pick_key(d, ("gt", "gt_mask", "label")))
            img = _norm01_if_needed(_pick_key(d, ("image", "img", "rgb")))
            fg = _pick_key(d, ("fg_map", "fg_prob", "unionseg", "fg"))
            bg = _pick_key(d, ("bg_map", "bg_score", "ease_g2l", "bg"))
            bg_sr = _pick_key(d, ("bg_sr_map", "ease_sr", "bg_sr"))
            feat_lr = _pick_key(d, ("feat_lr", "dino_feat", "features"))
            bg_gb = _pick_key(d, ("bg_global_bank", "global_bank"))
            bg_lb = _pick_key(d, ("bg_local_bank", "local_bank"))

            samples.append(
                S3ODSample(
                    sample_id=f.stem,
                    candidates=_norm01_if_needed(cands),
                    pred_ious=ious.astype(np.float32),
                    gt=gt,
                    image=img,
                    fg_map=fg,
                    bg_map=bg,
                    bg_sr_map=bg_sr,
                    feat_lr=feat_lr,
                    bg_global_bank=bg_gb,
                    bg_local_bank=bg_lb,
                )
            )
    return samples


def _load_any_array(path_str: Optional[str], base_dir: Path) -> Optional[np.ndarray]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        p = base_dir / p
    if not p.exists():
        raise FileNotFoundError(f"Referenced file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.load(p).astype(np.float32)
    if suf == ".pt":
        import torch

        t = torch.load(p, map_location="cpu")
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy().astype(np.float32)
        return np.asarray(t, dtype=np.float32)
    # Image / PNG mask
    img = Image.open(p)
    arr = np.asarray(img, dtype=np.float32)
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def load_manifest_json(manifest_path: str | Path) -> List[S3ODSample]:
    """Load samples from a JSON list or JSONL manifest pointing to PNG/.npy/.pt files."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")

    raw_text = p.read_text(encoding="utf-8").strip()
    if p.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        items = parsed if isinstance(parsed, list) else parsed["samples"]

    base = p.parent
    samples: List[S3ODSample] = []
    for i, item in enumerate(items):
        cand_paths = item["candidates"]
        cands = []
        for cp in cand_paths:
            arr = _load_any_array(cp, base)
            if arr.ndim == 3:
                arr = arr.mean(axis=-1)
            cands.append(arr)
        cand_arr = np.stack(cands, axis=0).astype(np.float32)

        gt = _load_any_array(item.get("gt"), base)
        if gt is not None and gt.ndim == 3:
            gt = gt.mean(axis=-1)
        fg = _load_any_array(item.get("fg_map"), base)
        if fg is not None and fg.ndim == 3:
            fg = fg.mean(axis=-1)
        bg = _load_any_array(item.get("bg_map"), base)
        if bg is not None and bg.ndim == 3:
            bg = bg.mean(axis=-1)
        bg_sr = _load_any_array(item.get("bg_sr_map"), base)
        if bg_sr is not None and bg_sr.ndim == 3:
            bg_sr = bg_sr.mean(axis=-1)

        samples.append(
            S3ODSample(
                sample_id=str(item.get("id", f"sample_{i:04d}")),
                candidates=cand_arr,
                pred_ious=np.asarray(item["pred_ious"], dtype=np.float32),
                gt=gt,
                image=_load_any_array(item.get("image"), base),
                fg_map=fg,
                bg_map=bg,
                bg_sr_map=bg_sr,
                feat_lr=_load_any_array(item.get("feat_lr"), base),
                bg_global_bank=_load_any_array(item.get("bg_global_bank"), base),
                bg_local_bank=_load_any_array(item.get("bg_local_bank"), base),
            )
        )
    return samples


def _make_blob_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cy = rng.uniform(0.32 * h, 0.68 * h)
    cx = rng.uniform(0.32 * w, 0.68 * w)
    ry = rng.uniform(0.18 * h, 0.30 * h)
    rx = rng.uniform(0.18 * w, 0.30 * w)
    ang = rng.uniform(0, np.pi)
    dy = yy - cy
    dx = xx - cx
    u = dx * np.cos(ang) + dy * np.sin(ang)
    v = -dx * np.sin(ang) + dy * np.cos(ang)
    dist = (u / rx) ** 2 + (v / ry) ** 2
    return (dist <= 1.0).astype(np.float32)


def _make_single_sample(
    sample_id: str,
    case_type: str,
    h: int,
    w: int,
    c_dim: int,
    lr_grid: int,
    fg_proto: np.ndarray,
    bg_proto: np.ndarray,
    global_bank: np.ndarray,
    local_bank: np.ndarray,
    rng: np.random.Generator,
) -> S3ODSample:
    gt = _make_blob_mask(h, w, rng)
    # Construct RGB guidance image with sharp foreground-background color contrast
    fg_col = np.array([0.85, 0.30, 0.25], dtype=np.float32) + rng.normal(0, 0.05, 3).astype(np.float32)
    bg_col = np.array([0.20, 0.38, 0.28], dtype=np.float32) + rng.normal(0, 0.05, 3).astype(np.float32)
    img = (
        gt[:, :, None] * fg_col[None, None, :]
        + (1.0 - gt[:, :, None]) * bg_col[None, None, :]
        + rng.normal(0, 0.03, (h, w, 3)).astype(np.float32)
    )
    img = np.clip(img, 0.0, 1.0)

    # True dense feature field (sharp at image resolution)
    noise_hr = rng.normal(0, 0.22, (c_dim, h, w)).astype(np.float32)
    feat_gt = (
        gt[None, :, :] * fg_proto[:, None, None]
        + (1.0 - gt[None, :, :]) * bg_proto[:, None, None]
        + noise_hr
    )
    feat_gt = l2_normalize(feat_gt, axis=0)

    # Coarse LR patch grid [C, lr_grid, lr_grid] simulating 14x/16x DINO downsampling
    feat_lr = np.stack(
        [resize_map(feat_gt[ch], (lr_grid, lr_grid), order=1) for ch in range(c_dim)],
        axis=0,
    )
    feat_lr = l2_normalize(feat_lr, axis=0)

    # Coarse EASE G2L background similarity (raw cosine scale ~ [0.1, 0.9], NOT [0,1] prob!)
    bg_g2l_lr, bg_coarse_lr = compute_ease_g2l_bg_score(
        feat_lr, global_bank, local_bank, top_n=12, top_k=6
    )
    sr_lr = compute_ease_sr_refinement(feat_lr, bg_coarse_lr)
    # Intentionally distort scale of bg_map to verify M006 Z-score calibration!
    bg_map_raw = resize_map(bg_g2l_lr, (h, w), order=1) * 4.5 + 1.2
    bg_sr_raw = resize_map(0.5 * (bg_g2l_lr + sr_lr), (h, w), order=1) * 4.5 + 1.2

    # Foreground UnionSeg-like continuous probability map in [0, 1]
    fg_prob = np.clip(
        gaussian_filter(gt, sigma=1.2) + rng.normal(0, 0.06, (h, w)),
        0.0,
        1.0,
    ).astype(np.float32)

    # Build 3 candidates according to realistic S3OD failure regimes
    if case_type == "keep_good":
        # Candidate 0 is already GT-best; 1 and 2 are worse
        m0 = np.clip(gt + rng.normal(0, 0.02, (h, w)), 0.0, 1.0)
        m1 = binary_dilation(gt > 0.5, iterations=4).astype(np.float32)
        m2 = binary_erosion(gt > 0.5, iterations=4).astype(np.float32)
        pred_ious = np.array([0.88, 0.72, 0.65], dtype=np.float32)
    elif case_type == "v1_blob_error":
        # S3OD wrongly ranks a mask with a large background blob first; m1 is clean GT
        blob = np.zeros((h, w), dtype=np.float32)
        by0 = int(rng.integers(2, max(3, h // 4)))
        bx0 = int(rng.integers(2, max(3, w // 4)))
        blob[by0 : by0 + 18, bx0 : bx0 + 18] = 1.0
        m0 = np.clip(np.maximum(gt, blob), 0.0, 1.0)
        m1 = gt.copy()
        m2 = binary_erosion(gt > 0.5, iterations=5).astype(np.float32)
        pred_ious = np.array([0.82, 0.78, 0.60], dtype=np.float32)
    else:  # "v2_thin_boundary"
        # S3OD wrongly ranks a slightly over-dilated thin halo (2px border) first.
        # Coarse FG/BG maps are blurred slightly across the halo, simulating patch aliasing,
        # while the RGB guidance image preserves the crisp edge for v2 upsampling.
        halo = binary_dilation(gt > 0.5, iterations=2).astype(np.float32)
        m0 = halo
        m1 = gt.copy()
        m2 = binary_erosion(gt > 0.5, iterations=5).astype(np.float32)
        pred_ious = np.array([0.81, 0.79, 0.62], dtype=np.float32)
        fg_prob = np.clip(
            gaussian_filter(gt, sigma=3.5) + rng.normal(0, 0.08, (h, w)),
            0.0,
            1.0,
        ).astype(np.float32)

    candidates = np.stack([m0, m1, m2], axis=0).astype(np.float32)
    return S3ODSample(
        sample_id=sample_id,
        candidates=candidates,
        pred_ious=pred_ious,
        gt=gt,
        image=img,
        fg_map=fg_prob,
        bg_map=bg_map_raw.astype(np.float32),
        bg_sr_map=bg_sr_raw.astype(np.float32),
        feat_lr=feat_lr,
        bg_global_bank=global_bank,
        bg_local_bank=local_bank,
    )


def generate_synthetic_s3od_dataset(
    n_dev: int = 60,
    n_test: int = 120,
    height: int = 80,
    width: int = 80,
    seed: int = 42,
) -> Tuple[List[S3ODSample], List[S3ODSample], Tuple[np.ndarray, np.ndarray]]:
    """Generate a reproducible synthetic S3OD dev/test benchmark exercising both v1 and v2."""
    rng = np.random.default_rng(seed)
    c_dim = 16
    lr_grid = 10  # coarse patch grid to accentuate aliasing vs 48x48 HR grid

    # Orthogonal foreground & background prototypes in feature space
    fg_proto = np.zeros(c_dim, dtype=np.float32)
    fg_proto[: c_dim // 2] = 1.0
    fg_proto = l2_normalize(fg_proto, axis=0)

    bg_proto = np.zeros(c_dim, dtype=np.float32)
    bg_proto[c_dim // 2 :] = 1.0
    bg_proto = l2_normalize(bg_proto, axis=0)

    # Synthetic EASE environment prototype bank
    n_bank = 24
    global_bank = l2_normalize(
        bg_proto[None, :] + rng.normal(0, 0.25, (n_bank, c_dim)).astype(np.float32),
        axis=-1,
    )
    local_bank = l2_normalize(
        global_bank[:, None, :] + rng.normal(0, 0.15, (n_bank, 8, c_dim)).astype(np.float32),
        axis=-1,
    )

    def _build_split(prefix: str, count: int) -> List[S3ODSample]:
        samples = []
        n_blob = int(round(0.18 * count))
        n_thin = int(round(0.14 * count))
        for i in range(count):
            if i < n_blob:
                ctype = "v1_blob_error"
            elif i < n_blob + n_thin:
                ctype = "v2_thin_boundary"
            else:
                ctype = "keep_good"
            samples.append(
                _make_single_sample(
                    sample_id=f"{prefix}_{i:04d}",
                    case_type=ctype,
                    h=height,
                    w=width,
                    c_dim=c_dim,
                    lr_grid=lr_grid,
                    fg_proto=fg_proto,
                    bg_proto=bg_proto,
                    global_bank=global_bank,
                    local_bank=local_bank,
                    rng=rng,
                )
            )
        rng.shuffle(samples)
        return samples

    dev_samples = _build_split("dev", n_dev)
    test_samples = _build_split("test", n_test)
    return dev_samples, test_samples, (global_bank, local_bank)
