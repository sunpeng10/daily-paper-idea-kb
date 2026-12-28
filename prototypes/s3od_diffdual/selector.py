"""Core v1 (DiffDual-Select) and v2 (JAFAR-DiffDual) tournament selector and M006 calibrator."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .evidence import (
    agglomerative_region_coherence,
    bilinear_upsample_features,
    compute_boundary_contact,
    compute_ease_g2l_bg_score,
    compute_ease_sr_refinement,
    edge_guided_proxy_upsample,
    resize_map,
)

EPS = 1e-6


@dataclass
class SelectorConfig:
    """Hyperparameters controlling progressive v1 -> v2 ablation flags."""

    name: str = "diffdual_select"
    use_fg: bool = True
    use_bg: bool = True
    use_sr: bool = False
    use_zscore: bool = True
    use_conflict_gate: bool = True
    use_bc_penalty: bool = False
    w_fg: float = 0.5
    w_bg: float = 0.5
    w_bc: float = 0.15
    gamma: float = 0.0
    min_diff_frac: float = 0.002
    # v2 extensions (P008 M018 + P007 M017)
    v2_upsampler: str = "none"  # "none" | "bilinear" | "jafar" | "demo_proxy"
    v2_target_grid: int = 48
    v2_use_m017: bool = False
    v2_m017_tau: float = 0.6
    v2_m017_alpha: float = 0.5
    v2_selective_trigger: bool = False
    v2_narrow_strip_ratio: float = 0.06
    v2_borderline_band: Tuple[float, float] = (0.5, 1.5)


@dataclass
class PairDecision:
    """Detailed score breakdown for a pairwise comparison (m1=incumbent, m2=challenger)."""

    delta: float
    delta_fg: float
    delta_bg: float
    delta_bc: float
    agreed: bool
    diff_frac: float
    narrow_strip: bool
    winner_is_m2: bool


def _resolve_raw_maps(sample, use_sr: bool) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Retrieve (fg_map, bg_map) from sample, falling back cleanly if bg_map is absent."""
    fg_map = sample.fg_map
    if use_sr:
        if sample.bg_sr_map is not None:
            bg_map = sample.bg_sr_map
        elif sample.bg_map is not None and sample.feat_lr is not None:
            sr = compute_ease_sr_refinement(sample.feat_lr, sample.bg_map)
            sr_hr = resize_map(sr, sample.bg_map.shape, order=1)
            bg_map = 0.5 * (sample.bg_map + sr_hr)
        else:
            bg_map = sample.bg_map
    else:
        bg_map = sample.bg_map
    return fg_map, bg_map


class ZScoreCalibrator:
    """Validation-statistics Z-score calibrator (P002 M006).

    Strictly fitted on dev split; never reads test labels or test score distributions.
    """

    def __init__(self, enabled: bool = True, eps: float = EPS) -> None:
        self.enabled = enabled
        self.eps = eps
        self.mu_fg: float = 0.0
        self.std_fg: float = 1.0
        self.mu_bg: float = 0.0
        self.std_bg: float = 1.0
        self.fitted: bool = False

    def fit(self, dev_samples: Sequence, use_sr: bool = False) -> "ZScoreCalibrator":
        if not self.enabled:
            self.fitted = True
            return self

        fg_vals = []
        bg_vals = []
        for s in dev_samples:
            fg_m, bg_m = _resolve_raw_maps(s, use_sr=use_sr)
            if fg_m is not None:
                fg_vals.append(np.asarray(fg_m, dtype=np.float64).ravel())
            if bg_m is not None:
                bg_vals.append(np.asarray(bg_m, dtype=np.float64).ravel())

        if fg_vals:
            all_fg = np.concatenate(fg_vals)
            self.mu_fg = float(all_fg.mean())
            self.std_fg = float(max(all_fg.std(), self.eps))
        if bg_vals:
            all_bg = np.concatenate(bg_vals)
            self.mu_bg = float(all_bg.mean())
            self.std_bg = float(max(all_bg.std(), self.eps))
        self.fitted = True
        return self

    def fit_from_maps(
        self,
        fg_maps: Sequence[Optional[np.ndarray]],
        bg_maps: Sequence[Optional[np.ndarray]],
    ) -> "ZScoreCalibrator":
        """Fit (mu, std) from precomputed dev-set maps (e.g., after v2 feature upsampling)."""
        if not self.enabled:
            self.fitted = True
            return self
        fg_vals = [np.asarray(m, dtype=np.float64).ravel() for m in fg_maps if m is not None]
        bg_vals = [np.asarray(m, dtype=np.float64).ravel() for m in bg_maps if m is not None]
        if fg_vals:
            all_fg = np.concatenate(fg_vals)
            self.mu_fg = float(all_fg.mean())
            self.std_fg = float(max(all_fg.std(), self.eps))
        if bg_vals:
            all_bg = np.concatenate(bg_vals)
            self.mu_bg = float(all_bg.mean())
            self.std_bg = float(max(all_bg.std(), self.eps))
        self.fitted = True
        return self

    def transform_fg(self, fg_map: np.ndarray) -> np.ndarray:
        x = np.asarray(fg_map, dtype=np.float32)
        if not self.enabled:
            return x
        return ((x - self.mu_fg) / max(self.std_fg, self.eps)).astype(np.float32)

    def transform_bg(self, bg_map: np.ndarray) -> np.ndarray:
        x = np.asarray(bg_map, dtype=np.float32)
        if not self.enabled:
            return x
        return ((x - self.mu_bg) / max(self.std_bg, self.eps)).astype(np.float32)


def _compute_diff_perimeter(diff_mask: np.ndarray) -> int:
    """Count 4-connected boundary edges of a binary mask as perimeter proxy."""
    if diff_mask.size == 0:
        return 0
    perim = 0
    perim += int(np.sum(diff_mask[:-1, :] != diff_mask[1:, :]))
    perim += int(np.sum(diff_mask[:, :-1] != diff_mask[:, 1:]))
    perim += int(np.sum(diff_mask[0, :]))
    perim += int(np.sum(diff_mask[-1, :]))
    perim += int(np.sum(diff_mask[:, 0]))
    perim += int(np.sum(diff_mask[:, -1]))
    return perim


def score_pair_on_diff(
    m1: np.ndarray,
    m2: np.ndarray,
    z_fg: Optional[np.ndarray],
    z_bg: Optional[np.ndarray],
    cfg: SelectorConfig,
) -> PairDecision:
    """Score challenger m2 against incumbent m1 strictly on their symmetric difference.

    R+ = M2 \ M1 (pixels added by M2): high FG & low BG favors M2.
    R- = M1 \ M2 (pixels removed by M2): low FG & high BG favors M2.
    """
    b1 = np.asarray(m1, dtype=np.float32) > 0.5
    b2 = np.asarray(m2, dtype=np.float32) > 0.5
    h, w = b1.shape
    total_px = float(h * w)

    r_plus = b2 & (~b1)
    r_minus = b1 & (~b2)
    n_plus = int(r_plus.sum())
    n_minus = int(r_minus.sum())
    n_diff = n_plus + n_minus
    diff_frac = float(n_diff / max(total_px, 1.0))

    if diff_frac < cfg.min_diff_frac or n_diff == 0:
        return PairDecision(
            delta=0.0,
            delta_fg=0.0,
            delta_bg=0.0,
            delta_bc=0.0,
            agreed=False,
            diff_frac=diff_frac,
            narrow_strip=True,
            winner_is_m2=False,
        )

    w_plus = float(n_plus / n_diff)
    w_minus = float(n_minus / n_diff)

    delta_fg = 0.0
    if cfg.use_fg and z_fg is not None:
        fg_p = float(z_fg[r_plus].mean()) if n_plus > 0 else 0.0
        fg_m = float(z_fg[r_minus].mean()) if n_minus > 0 else 0.0
        delta_fg = w_plus * fg_p - w_minus * fg_m

    delta_bg = 0.0
    if cfg.use_bg and z_bg is not None:
        bg_p = float(z_bg[r_plus].mean()) if n_plus > 0 else 0.0
        bg_m = float(z_bg[r_minus].mean()) if n_minus > 0 else 0.0
        delta_bg = -w_plus * bg_p + w_minus * bg_m

    delta_bc = 0.0
    if cfg.use_bc_penalty:
        delta_bc = compute_boundary_contact(b1) - compute_boundary_contact(b2)

    if cfg.use_fg and cfg.use_bg and z_fg is not None and z_bg is not None:
        delta = cfg.w_fg * delta_fg + cfg.w_bg * delta_bg
        agreed = (delta_fg * delta_bg) > 0.0 if cfg.use_conflict_gate else True
    elif cfg.use_fg and z_fg is not None:
        delta = delta_fg
        agreed = True
    elif cfg.use_bg and z_bg is not None:
        delta = delta_bg
        agreed = True
    else:
        delta = 0.0
        agreed = False

    if cfg.use_bc_penalty:
        delta += cfg.w_bc * delta_bc

    diff_mask = r_plus | r_minus
    perim = _compute_diff_perimeter(diff_mask)
    thickness = float(n_diff / (perim + 1e-6))
    # Narrow boundary strip heuristic: thin average width OR tiny diff fraction
    narrow_strip = (diff_frac <= cfg.v2_narrow_strip_ratio) or (thickness <= 2.5)

    return PairDecision(
        delta=float(delta),
        delta_fg=float(delta_fg),
        delta_bg=float(delta_bg),
        delta_bc=float(delta_bc),
        agreed=bool(agreed),
        diff_frac=diff_frac,
        narrow_strip=bool(narrow_strip),
        winner_is_m2=bool(delta > 0.0 and agreed),
    )


def _compute_v2_maps(
    sample,
    cfg: SelectorConfig,
    bg_bank: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    jafar_upsampler: Optional[Callable] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Run v2 feature upsampling (bilinear / jafar / demo_proxy) + optional M017 smoothing."""
    fg_raw, bg_raw = _resolve_raw_maps(sample, use_sr=cfg.use_sr)
    if sample.feat_lr is None or cfg.v2_upsampler == "none":
        return fg_raw, bg_raw

    th = tw = int(cfg.v2_target_grid)
    target_hw = (th, tw)
    if cfg.v2_upsampler == "bilinear":
        feat_hr = bilinear_upsample_features(sample.feat_lr, target_hw)
    elif cfg.v2_upsampler == "demo_proxy":
        feat_hr = edge_guided_proxy_upsample(sample.feat_lr, sample.image, target_hw)
    elif cfg.v2_upsampler == "jafar":
        if jafar_upsampler is None:
            raise ImportError(
                "v2_upsampler='jafar' requires passing a JAFARUpsampler instance."
            )
        feat_hr = jafar_upsampler(sample.feat_lr, sample.image)
    else:
        raise ValueError(f"Unknown v2_upsampler: {cfg.v2_upsampler}")

    out_hw = sample.candidates[0].shape
    fg_out = fg_raw
    bg_out = bg_raw

    # Recompute HR EASE G2L background map when bank is available
    g_bank = sample.bg_global_bank if sample.bg_global_bank is not None else (bg_bank[0] if bg_bank else None)
    l_bank = sample.bg_local_bank if sample.bg_local_bank is not None else (bg_bank[1] if bg_bank else None)
    if g_bank is not None and l_bank is not None:
        bg_g2l_hr, bg_coarse_hr = compute_ease_g2l_bg_score(
            feat_hr, g_bank, l_bank, top_n=1024, top_k=64
        )
        if cfg.use_sr:
            sr_hr = compute_ease_sr_refinement(feat_hr, bg_coarse_hr)
            bg_hr_grid = 0.5 * (bg_g2l_hr + sr_hr)
        else:
            bg_hr_grid = bg_g2l_hr
        bg_out = resize_map(bg_hr_grid, out_hw, order=1)

    # Optional M017 zero-SAM agglomerative region coherence smoothing
    if cfg.v2_use_m017:
        if bg_out is not None:
            bg_out = agglomerative_region_coherence(
                feat_hr, bg_out, tau=cfg.v2_m017_tau, alpha=cfg.v2_m017_alpha
            )
        if fg_out is not None:
            fg_out = agglomerative_region_coherence(
                feat_hr, fg_out, tau=cfg.v2_m017_tau, alpha=cfg.v2_m017_alpha
            )

    return fg_out, bg_out


class DiffDualSelector:
    """Bottom-up 3-candidate tournament selector (P005 M012) with abstention & optional v2 upgrade."""

    def __init__(self, jafar_upsampler: Optional[Callable] = None) -> None:
        self.jafar_upsampler = jafar_upsampler

    def _run_tournament(
        self,
        sample,
        z_fg: Optional[np.ndarray],
        z_bg: Optional[np.ndarray],
        cfg: SelectorConfig,
    ) -> Tuple[int, PairDecision, int]:
        """Run bottom-up tournament: (c1 vs c2) -> challenger, then (incumbent vs challenger)."""
        order = np.argsort(-np.asarray(sample.pred_ious, dtype=np.float64))
        incumbent = int(order[0])
        if len(order) == 1:
            dummy = PairDecision(0.0, 0.0, 0.0, 0.0, False, 0.0, False, False)
            return incumbent, dummy, incumbent

        if len(order) == 2:
            challenger = int(order[1])
        else:
            c1, c2 = int(order[1]), int(order[2])
            dec_sub = score_pair_on_diff(
                sample.candidates[c1], sample.candidates[c2], z_fg, z_bg, cfg
            )
            challenger = c2 if dec_sub.delta > 0.0 else c1

        dec_final = score_pair_on_diff(
            sample.candidates[incumbent], sample.candidates[challenger], z_fg, z_bg, cfg
        )

        threshold = cfg.gamma if cfg.use_conflict_gate else 0.0
        if dec_final.agreed and dec_final.delta > threshold + 1e-12:
            return challenger, dec_final, challenger
        return incumbent, dec_final, challenger

    def select_one(
        self,
        sample,
        cfg: SelectorConfig,
        calibrator: ZScoreCalibrator,
        bg_bank: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        v2_calibrator: Optional[ZScoreCalibrator] = None,
    ) -> Tuple[int, dict]:
        t0 = time.perf_counter()
        v2_triggered = False
        hr_cal = v2_calibrator if v2_calibrator is not None else calibrator

        # Fast v1 pass (or full v2 pass when selective trigger is off)
        fg_v1, bg_v1 = _resolve_raw_maps(sample, use_sr=cfg.use_sr)
        if cfg.v2_upsampler != "none" and not cfg.v2_selective_trigger:
            fg_use, bg_use = _compute_v2_maps(
                sample, cfg, bg_bank=bg_bank, jafar_upsampler=self.jafar_upsampler
            )
            v2_triggered = True
            z_fg = hr_cal.transform_fg(fg_use) if fg_use is not None else None
            z_bg = hr_cal.transform_bg(bg_use) if bg_use is not None else None
            sel_idx, dec, challenger = self._run_tournament(sample, z_fg, z_bg, cfg)
        else:
            z_fg = calibrator.transform_fg(fg_v1) if fg_v1 is not None else None
            z_bg = calibrator.transform_bg(bg_v1) if bg_v1 is not None else None
            sel_idx, dec, challenger = self._run_tournament(sample, z_fg, z_bg, cfg)

            # CPU-friendly selective v2 trigger only on narrow strips or borderline v1 margins
            if cfg.v2_upsampler != "none" and cfg.v2_selective_trigger:
                lo, hi = cfg.v2_borderline_band
                ref_g = max(cfg.gamma, 0.05)
                borderline = (lo * ref_g) <= abs(dec.delta) <= (hi * ref_g)
                if dec.narrow_strip or borderline:
                    v2_triggered = True
                    fg_hr, bg_hr = _compute_v2_maps(
                        sample, cfg, bg_bank=bg_bank, jafar_upsampler=self.jafar_upsampler
                    )
                    z_fg_hr = hr_cal.transform_fg(fg_hr) if fg_hr is not None else None
                    z_bg_hr = hr_cal.transform_bg(bg_hr) if bg_hr is not None else None
                    sel_idx, dec, challenger = self._run_tournament(sample, z_fg_hr, z_bg_hr, cfg)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return sel_idx, {
            "selected_idx": sel_idx,
            "challenger_idx": challenger,
            "delta": dec.delta,
            "delta_fg": dec.delta_fg,
            "delta_bg": dec.delta_bg,
            "agreed": dec.agreed,
            "diff_frac": dec.diff_frac,
            "narrow_strip": dec.narrow_strip,
            "v2_triggered": v2_triggered,
            "elapsed_ms": elapsed_ms,
        }

    def select_batch(
        self,
        samples: Sequence,
        cfg: SelectorConfig,
        calibrator: ZScoreCalibrator,
        bg_bank: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        v2_calibrator: Optional[ZScoreCalibrator] = None,
    ) -> Tuple[list[int], list[dict]]:
        selected = []
        infos = []
        for s in samples:
            idx, info = self.select_one(
                s, cfg, calibrator, bg_bank=bg_bank, v2_calibrator=v2_calibrator
            )
            selected.append(idx)
            infos.append(info)
        return selected, infos

    def fit_gamma_on_dev(
        self,
        dev_samples: Sequence,
        cfg: SelectorConfig,
        calibrator: ZScoreCalibrator,
        target_rerank_rate: float = 0.10,
        bg_bank: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        v2_calibrator: Optional[ZScoreCalibrator] = None,
    ) -> float:
        """Select abstention threshold gamma strictly on dev split so rerank rate <= target."""
        if not dev_samples:
            return 0.0
        probe_cfg = replace(cfg, gamma=0.0, v2_selective_trigger=False)
        margins = []
        for s in dev_samples:
            _, info = self.select_one(
                s, probe_cfg, calibrator, bg_bank=bg_bank, v2_calibrator=v2_calibrator
            )
            if info["agreed"] and info["delta"] > 0.0:
                margins.append(float(info["delta"]))

        k_allow = int(np.floor(target_rerank_rate * len(dev_samples)))
        if k_allow <= 0:
            return float("inf")
        if len(margins) <= k_allow:
            return 0.0

        margins.sort(reverse=True)
        # Strict `>` comparison in _run_tournament ensures at most k_allow swaps
        return float(margins[k_allow])
