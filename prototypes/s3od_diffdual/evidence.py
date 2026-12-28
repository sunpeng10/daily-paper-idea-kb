"""Evidence extraction, feature upsampling (v2), and zero-SAM region coherence (M017)."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.ndimage import zoom
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.image import grid_to_graph

EPS = 1e-8


@dataclass
class EvidenceBundle:
    """Container for per-sample foreground/background maps and optional DINO features."""

    fg_map: np.ndarray
    bg_map: np.ndarray
    bg_sr_map: Optional[np.ndarray] = None
    feat_lr: Optional[np.ndarray] = None
    feat_hr: Optional[np.ndarray] = None


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = EPS) -> np.ndarray:
    """L2-normalize numpy array along the specified axis."""
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(norm, eps)


def resize_map(arr: np.ndarray, target_hw: Tuple[int, int], order: int = 1) -> np.ndarray:
    """Resize a 2D map [h, w] to target_hw [H, W] using scipy zoom."""
    x = np.asarray(arr, dtype=np.float32)
    th, tw = target_hw
    if x.shape == (th, tw):
        return x.copy()
    zh = th / float(x.shape[0])
    zw = tw / float(x.shape[1])
    out = zoom(x, (zh, zw), order=order)
    # Guard minor rounding differences
    if out.shape != (th, tw):
        out = out[:th, :tw]
        if out.shape != (th, tw):
            pad_h = max(0, th - out.shape[0])
            pad_w = max(0, tw - out.shape[1])
            out = np.pad(out, ((0, pad_h), (0, pad_w)), mode="edge")
    return out.astype(np.float32)


def compute_boundary_contact(mask: np.ndarray, thresh: float = 0.5) -> float:
    """Compute Boundary Contact (BC) fraction of image border pixels occupied by mask (P005 M012)."""
    m = np.asarray(mask, dtype=np.float32) > thresh
    if m.ndim != 2 or m.size == 0:
        return 0.0
    h, w = m.shape
    if h == 1 or w == 1:
        return float(m.mean())
    top = m[0, :]
    bottom = m[-1, :]
    left = m[1:-1, 0]
    right = m[1:-1, -1]
    border = np.concatenate([top, bottom, left, right], axis=0)
    return float(border.mean()) if border.size > 0 else 0.0


def compute_ease_g2l_bg_score(
    patch_feats: np.ndarray,
    global_bank: np.ndarray,
    local_bank: np.ndarray,
    top_n: int = 1024,
    top_k: int = 64,
    coarse_thresh: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute EASE G2L background similarity map (P006 M013, Eqs. 2-4).

    Args:
        patch_feats: Query image patch features of shape [C, h, w].
        global_bank: Global environment prototype bank of shape [N_bank, C].
        local_bank: Per-image local patch bank of shape [N_bank, M_patches, C]
            OR flat patch bank [N_local, C] (if 2D, skips per-image selection).
        top_n: Number of global prototypes for coarse background similarity.
        top_k: Number of style-matched environment images for local refinement.
        coarse_thresh: Threshold for coarse background pooling (defaults to median).

    Returns:
        (bg_g2l_map, bg_coarse_map) each of shape [h, w].
    """
    c, h, w = patch_feats.shape
    flat = patch_feats.reshape(c, h * w).T  # [hw, C]
    flat_n = l2_normalize(flat, axis=-1)

    g_bank = l2_normalize(global_bank, axis=-1)
    n_bank = g_bank.shape[0]
    if n_bank == 0:
        raise ValueError("global_bank must be non-empty.")

    # Stage 1: Global prototype Top-N similarity -> coarse background map M_c
    sim_g = flat_n @ g_bank.T  # [hw, n_bank]
    eff_n = min(max(1, top_n), n_bank)
    if eff_n < n_bank:
        top_idx = np.argpartition(sim_g, -eff_n, axis=1)[:, -eff_n:]
        top_vals = np.take_along_axis(sim_g, top_idx, axis=1)
        s_coarse = top_vals.mean(axis=1)
    else:
        s_coarse = sim_g.mean(axis=1)

    bg_coarse = s_coarse.reshape(h, w).astype(np.float32)
    thr = float(np.median(s_coarse)) if coarse_thresh is None else float(coarse_thresh)
    coarse_mask = s_coarse >= thr
    if not np.any(coarse_mask):
        coarse_mask = np.ones_like(s_coarse, dtype=bool)

    # Stage 2: Mask-pooled query retrieves Top-K style-matched local sub-bank
    f_map = l2_normalize(flat_n[coarse_mask].mean(axis=0, keepdims=True), axis=-1)  # [1, C]
    img_sims = (f_map @ g_bank.T).ravel()  # [n_bank]

    if local_bank.ndim == 3:
        eff_k = min(max(1, top_k), n_bank, local_bank.shape[0])
        sub_ids = np.argpartition(img_sims, -eff_k)[-eff_k:]
        sub_patches = local_bank[sub_ids].reshape(-1, c)
    elif local_bank.ndim == 2:
        sub_patches = local_bank
    else:
        raise ValueError("local_bank must have shape [N_bank, M, C] or [N_local, C].")

    l_bank = l2_normalize(sub_patches, axis=-1)
    sim_l = flat_n @ l_bank.T  # [hw, n_sub]
    eff_top_p = min(max(1, top_k), l_bank.shape[0])
    if eff_top_p < l_bank.shape[0]:
        top_p_idx = np.argpartition(sim_l, -eff_top_p, axis=1)[:, -eff_top_p:]
        top_p_vals = np.take_along_axis(sim_l, top_p_idx, axis=1)
        s_fine = top_p_vals.mean(axis=1)
    else:
        s_fine = sim_l.mean(axis=1)

    bg_fine = s_fine.reshape(h, w).astype(np.float32)
    bg_g2l = 0.5 * (bg_coarse + bg_fine)
    return bg_g2l.astype(np.float32), bg_coarse.astype(np.float32)


def compute_ease_sr_refinement(
    patch_feats: np.ndarray,
    coarse_bg_mask: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    """Compute EASE contrastive self-retrieval refinement S^s = S^b - S^f (P006 M014, Eqs. 5-9).

    Returns normalized [0, 1] background score map of shape [h, w].
    """
    c, h, w = patch_feats.shape
    flat = l2_normalize(patch_feats.reshape(c, h * w).T, axis=-1)  # [hw, C]

    m_bg = np.asarray(coarse_bg_mask, dtype=np.float32)
    if m_bg.shape != (h, w):
        m_bg = resize_map(m_bg, (h, w), order=1)
    m_bg = np.clip(m_bg.ravel(), 0.0, 1.0)
    m_fg = 1.0 - m_bg

    # Fallback if degenerate mask (avoid zero division)
    if m_bg.sum() < eps or m_fg.sum() < eps:
        thr = float(np.median(m_bg))
        m_bg = (m_bg >= thr).astype(np.float32)
        m_fg = 1.0 - m_bg
        if m_bg.sum() < eps or m_fg.sum() < eps:
            return np.full((h, w), 0.5, dtype=np.float32)

    p_b = l2_normalize((m_bg[:, None] * flat).sum(axis=0, keepdims=True), axis=-1)
    p_f = l2_normalize((m_fg[:, None] * flat).sum(axis=0, keepdims=True), axis=-1)

    s_b = (flat @ p_b.T).ravel()
    s_f = (flat @ p_f.T).ravel()
    diff = s_b - s_f

    d_min = float(diff.min())
    d_max = float(diff.max())
    if d_max - d_min < eps:
        return np.full((h, w), 0.5, dtype=np.float32)
    norm_diff = (diff - d_min) / (d_max - d_min)
    return norm_diff.reshape(h, w).astype(np.float32)


def bilinear_upsample_features(
    feat_lr: np.ndarray,
    target_hw: Tuple[int, int] = (48, 48),
) -> np.ndarray:
    """Control baseline: standard bilinear upsampling of [C, h, w] features."""
    x = np.asarray(feat_lr, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected feat_lr [C, h, w], got shape {x.shape}.")
    c, h, w = x.shape
    th, tw = target_hw
    if (h, w) == (th, tw):
        return x.copy()
    zh, zw = th / float(h), tw / float(w)
    out = zoom(x, (1.0, zh, zw), order=1)
    if out.shape[1:] != (th, tw):
        fixed = np.empty((c, th, tw), dtype=np.float32)
        ch = min(th, out.shape[1])
        cw = min(tw, out.shape[2])
        fixed[:, :ch, :cw] = out[:, :ch, :cw]
        if ch < th:
            fixed[:, ch:, :cw] = fixed[:, ch - 1 : ch, :cw]
        if cw < tw:
            fixed[:, :, cw:] = fixed[:, :, cw - 1 : cw]
        out = fixed
    return out.astype(np.float32)


def edge_guided_proxy_upsample(
    feat_lr: np.ndarray,
    image: Optional[np.ndarray],
    target_hw: Tuple[int, int] = (48, 48),
    sigma_color: float = 0.12,
) -> np.ndarray:
    """Lightweight CPU edge-guided feature upsampling proxy for DEMO DRY-RUNS ONLY.

    WARNING: This is NOT the pretrained JAFAR neural upsampler (P008 M018).
    It uses local 2x2/3x3 bilinear neighbor color affinity from the high-res image
    solely so `--mode demo` can exercise the v2 pipeline end-to-end without weights.
    """
    x = np.asarray(feat_lr, dtype=np.float32)
    c, h_lr, w_lr = x.shape
    th, tw = target_hw

    if image is None:
        return bilinear_upsample_features(x, target_hw)

    img = np.asarray(image, dtype=np.float32)
    if img.max(initial=0.0) > 1.0:
        img = img / 255.0
    if img.ndim == 2:
        img = img[:, :, None]

    # Resize guidance image to target_hw and coarse grid to compute color affinity
    hr_img = np.stack(
        [resize_map(img[:, :, ch], (th, tw), order=1) for ch in range(img.shape[2])],
        axis=-1,
    )  # [th, tw, C_img]
    lr_img = np.stack(
        [resize_map(img[:, :, ch], (h_lr, w_lr), order=1) for ch in range(img.shape[2])],
        axis=-1,
    )  # [h_lr, w_lr, C_img]

    # Map each HR pixel to its 4 nearest LR grid nodes (bilinear stencil) with color affinity
    ys = np.linspace(0.0, h_lr - 1.0, th)
    xs = np.linspace(0.0, w_lr - 1.0, tw)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    y0 = np.floor(yy).astype(np.int64)
    x0 = np.floor(xx).astype(np.int64)
    y1 = np.clip(y0 + 1, 0, h_lr - 1)
    x1 = np.clip(x0 + 1, 0, w_lr - 1)
    wy = (yy - y0).astype(np.float32)
    wx = (xx - x0).astype(np.float32)

    corners = [
        (y0, x0, (1.0 - wy) * (1.0 - wx)),
        (y0, x1, (1.0 - wy) * wx),
        (y1, x0, wy * (1.0 - wx)),
        (y1, x1, wy * wx),
    ]

    denom = np.zeros((th, tw), dtype=np.float32)
    num = np.zeros((c, th, tw), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * max(sigma_color, 1e-4) ** 2)

    for cy, cx, spatial_w in corners:
        diff = hr_img - lr_img[cy, cx]  # [th, tw, C_img]
        dist2 = np.sum(diff * diff, axis=-1)
        w_aff = spatial_w * np.exp(-dist2 * inv_2s2) + 1e-8
        denom += w_aff
        # Gather features: feat_lr[:, cy, cx] -> [c, th, tw]
        num += x[:, cy, cx] * w_aff[None, :, :]

    return (num / np.maximum(denom[None, :, :], EPS)).astype(np.float32)


class JAFARUpsampler:
    """Wrapper for official pretrained JAFAR upsampler (P008 M018, ~0.7M params).

    Supports injecting any loaded callable `jafar_callable(image_tensor, feat_lr_tensor, target_hw)`
    or attempting to load via official `jafar` / `torch.hub` if installed locally.
    """

    def __init__(
        self,
        target_hw: Tuple[int, int] = (48, 48),
        backbone: str = "dinov2_vits14",
        ckpt_path: Optional[str] = None,
        device: str = "cpu",
        jafar_callable: Optional[Callable] = None,
    ) -> None:
        self.target_hw = target_hw
        self.backbone = backbone
        self.ckpt_path = ckpt_path
        self.device = device
        self._callable = jafar_callable
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._callable is not None or self._model is not None:
            return
        try:
            import torch

            if self.ckpt_path is None:
                raise ImportError(
                    "No --jafar-ckpt supplied and no callable injected."
                )
            # Users with https://github.com/PaulCouairon/JAFAR cloned can load via torch.hub
            # or inject a custom callable directly into JAFARUpsampler(jafar_callable=...).
            loaded = torch.load(self.ckpt_path, map_location=self.device)
            if callable(loaded):
                self._model = loaded
            else:
                raise ImportError(
                    "Checkpoint is a state_dict, not a scripted callable. "
                    "Instantiate the official JAFAR module from https://github.com/PaulCouairon/JAFAR "
                    "and pass it via JAFARUpsampler(jafar_callable=model)."
                )
        except Exception as exc:
            raise ImportError(
                "Real JAFAR upsampler (P008 M018) is not yet configured.\n"
                "Setup steps:\n"
                "  1. Clone https://github.com/PaulCouairon/JAFAR and download pretrained weights\n"
                "     matching your backbone (e.g., DINOv2-S/14 or DINOv2-B/14).\n"
                "  2. Pass your loaded callable to JAFARUpsampler(jafar_callable=fn),\n"
                "     where fn(image_chw_tensor, feat_lr_chw_tensor, target_hw) -> feat_hr_chw_tensor.\n"
                "  3. For dry-run testing without weights, use --mode demo (edge-guided proxy) "
                "or v2_upsampler='bilinear'.\n"
                f"Original error: {exc}"
            ) from exc

    def __call__(self, feat_lr: np.ndarray, image: Optional[np.ndarray]) -> np.ndarray:
        self._ensure_loaded()
        import torch

        f_t = torch.from_numpy(np.asarray(feat_lr, dtype=np.float32)).to(self.device)
        if image is not None:
            img = np.asarray(image, dtype=np.float32)
            if img.max(initial=0.0) > 1.0:
                img = img / 255.0
            if img.ndim == 2:
                img = np.repeat(img[:, :, None], 3, axis=2)
            img_t = torch.from_numpy(img.transpose(2, 0, 1)).to(self.device)
        else:
            raise ValueError("JAFARUpsampler requires the high-resolution guidance image.")

        with torch.no_grad():
            if self._callable is not None:
                out = self._callable(img_t, f_t, self.target_hw)
            else:
                out = self._model(img_t.unsqueeze(0), f_t.unsqueeze(0), self.target_hw).squeeze(0)

        if isinstance(out, torch.Tensor):
            return out.detach().cpu().numpy().astype(np.float32)
        return np.asarray(out, dtype=np.float32)


def _make_agglom_clustering(distance_threshold: float, connectivity) -> AgglomerativeClustering:
    """Create cosine AgglomerativeClustering compatible with both sklearn>=1.2 and older."""
    params = inspect.signature(AgglomerativeClustering.__init__).parameters
    kwargs = dict(
        n_clusters=None,
        distance_threshold=distance_threshold,
        linkage="average",
        connectivity=connectivity,
    )
    if "metric" in params:
        kwargs["metric"] = "cosine"
    else:
        kwargs["affinity"] = "cosine"
    return AgglomerativeClustering(**kwargs)


def agglomerative_region_coherence(
    feat_hr: np.ndarray,
    score_map: np.ndarray,
    tau: float = 0.6,
    alpha: float = 0.5,
    max_cluster_side: int = 32,
) -> np.ndarray:
    """Zero-SAM spatial agglomerative region coherence smoothing (P007 M017).

    Clusters spatially adjacent patches on the (h, w) feature grid whose cosine
    similarity >= tau (distance <= 1 - tau), then blends each pixel's score with
    its cluster mean: (1 - alpha) * score + alpha * cluster_mean.
    """
    c, h, w = feat_hr.shape
    out_hw = score_map.shape

    # Keep CPU clustering responsive if caller provides a very dense grid
    if max(h, w) > max_cluster_side:
        scale = max_cluster_side / float(max(h, w))
        gh = max(2, int(round(h * scale)))
        gw = max(2, int(round(w * scale)))
        feat_grid = bilinear_upsample_features(feat_hr, (gh, gw))
    else:
        gh, gw = h, w
        feat_grid = np.asarray(feat_hr, dtype=np.float32)

    s_grid = resize_map(score_map, (gh, gw), order=1)
    n_nodes = gh * gw
    if n_nodes < 2:
        return np.asarray(score_map, dtype=np.float32).copy()

    vecs = feat_grid.reshape(c, n_nodes).T  # [N, C]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    # Guard constant / zero features
    if float(norms.min()) < EPS or float(np.std(vecs)) < EPS:
        return np.asarray(score_map, dtype=np.float32).copy()
    vecs_n = vecs / np.maximum(norms, EPS)

    conn = grid_to_graph(n_x=gh, n_y=gw)
    dist_thr = float(np.clip(1.0 - tau, 0.0, 2.0))
    model = _make_agglom_clustering(distance_threshold=dist_thr, connectivity=conn)
    labels = model.fit_predict(vecs_n)

    s_flat = s_grid.ravel()
    coh_flat = s_flat.copy()
    for lab in np.unique(labels):
        mask = labels == lab
        coh_flat[mask] = float(s_flat[mask].mean())

    coh_map = resize_map(coh_flat.reshape(gh, gw), out_hw, order=1)
    blended = (1.0 - alpha) * np.asarray(score_map, dtype=np.float32) + alpha * coh_map
    return blended.astype(np.float32)
