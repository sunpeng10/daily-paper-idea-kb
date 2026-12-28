"""Unit tests for the progressive v1 (DiffDual-Select) -> v2 (JAFAR-DiffDual) framework."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Ensure prototypes/ is importable when invoked via unittest discover
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s3od_diffdual.adapters import S3ODSample, generate_synthetic_s3od_dataset
from s3od_diffdual.evidence import (
    JAFARUpsampler,
    agglomerative_region_coherence,
    bilinear_upsample_features,
    compute_boundary_contact,
    compute_ease_g2l_bg_score,
    compute_ease_sr_refinement,
    edge_guided_proxy_upsample,
)
from s3od_diffdual.metrics import compute_iou, compute_mae, compute_maxf, compute_wf
from s3od_diffdual.run_ablation import run_ablation
from s3od_diffdual.selector import (
    DiffDualSelector,
    SelectorConfig,
    ZScoreCalibrator,
    score_pair_on_diff,
)


class TestMetrics(unittest.TestCase):
    def test_perfect_and_edge_cases(self) -> None:
        gt = np.zeros((32, 32), dtype=np.float32)
        gt[8:24, 8:24] = 1.0
        self.assertAlmostEqual(compute_iou(gt, gt), 1.0, places=5)
        self.assertAlmostEqual(compute_mae(gt, gt), 0.0, places=5)
        self.assertAlmostEqual(compute_maxf(gt, gt), 1.0, places=5)
        self.assertAlmostEqual(compute_wf(gt, gt), 1.0, places=4)

        zeros = np.zeros((32, 32), dtype=np.float32)
        wf_zero = compute_wf(zeros, zeros)
        self.assertFalse(math.isnan(wf_zero))
        self.assertAlmostEqual(wf_zero, 1.0, places=5)
        self.assertAlmostEqual(compute_maxf(zeros, zeros), 1.0, places=5)

    def test_boundary_contact(self) -> None:
        inner = np.zeros((16, 16), dtype=np.float32)
        inner[4:12, 4:12] = 1.0
        self.assertAlmostEqual(compute_boundary_contact(inner), 0.0, places=6)
        full = np.ones((16, 16), dtype=np.float32)
        self.assertAlmostEqual(compute_boundary_contact(full), 1.0, places=6)


class TestSelectorCore(unittest.TestCase):
    def test_symmetric_diff_sign_and_empty_diff(self) -> None:
        m1 = np.zeros((20, 20), dtype=np.float32)
        m1[4:12, 4:12] = 1.0
        m2 = np.zeros((20, 20), dtype=np.float32)
        m2[4:12, 4:16] = 1.0  # Adds columns 12:16 (R+)

        # Added region has high FG (+2) and low BG (-2) -> favors M2
        fg = np.zeros((20, 20), dtype=np.float32)
        fg[4:12, 12:16] = 2.0
        bg = np.zeros((20, 20), dtype=np.float32)
        bg[4:12, 12:16] = -2.0
        cfg = SelectorConfig(use_fg=True, use_bg=True, use_conflict_gate=True)

        dec = score_pair_on_diff(m1, m2, fg, bg, cfg)
        self.assertGreater(dec.delta_fg, 0.0)
        self.assertGreater(dec.delta_bg, 0.0)
        self.assertGreater(dec.delta, 0.0)
        self.assertTrue(dec.agreed)
        self.assertTrue(dec.winner_is_m2)

        # Identical masks -> abstains cleanly
        dec_same = score_pair_on_diff(m1, m1, fg, bg, cfg)
        self.assertEqual(dec_same.delta, 0.0)
        self.assertFalse(dec_same.agreed)

    def test_conflict_gate_rejects_opposite_signs(self) -> None:
        m1 = np.zeros((20, 20), dtype=np.float32)
        m1[4:12, 4:12] = 1.0
        m2 = np.zeros((20, 20), dtype=np.float32)
        m2[4:12, 4:16] = 1.0

        # FG strongly supports M2 (+5), BG mildly opposes M2 (+0.5 means BG is high on R+ -> -0.5)
        fg = np.full((20, 20), 5.0, dtype=np.float32)
        bg = np.full((20, 20), 0.5, dtype=np.float32)
        cfg = SelectorConfig(use_fg=True, use_bg=True, use_conflict_gate=True)
        dec = score_pair_on_diff(m1, m2, fg, bg, cfg)
        self.assertGreater(dec.delta_fg, 0.0)
        self.assertLess(dec.delta_bg, 0.0)
        self.assertFalse(dec.agreed)
        self.assertFalse(dec.winner_is_m2)

    def test_zscore_scale_invariance_100x(self) -> None:
        rng = np.random.default_rng(7)
        fg_base = rng.normal(0.5, 0.2, (16, 16)).astype(np.float32)
        bg_base = rng.normal(0.3, 0.1, (16, 16)).astype(np.float32)
        cands = np.zeros((3, 16, 16), dtype=np.float32)
        cands[0, 2:10, 2:10] = 1.0
        cands[1, 2:10, 2:14] = 1.0
        cands[2, 2:8, 2:8] = 1.0
        ious = np.array([0.8, 0.7, 0.6], dtype=np.float32)

        s_normal = S3ODSample("n", cands, ious, fg_map=fg_base, bg_map=bg_base)
        s_scaled = S3ODSample("s", cands, ious, fg_map=fg_base, bg_map=bg_base * 100.0 + 42.0)

        cal_n = ZScoreCalibrator(enabled=True).fit([s_normal])
        cal_s = ZScoreCalibrator(enabled=True).fit([s_scaled])
        cfg = SelectorConfig(use_fg=True, use_bg=True, use_zscore=True, use_conflict_gate=True)

        dec_n = score_pair_on_diff(
            cands[0], cands[1], cal_n.transform_fg(fg_base), cal_n.transform_bg(bg_base), cfg
        )
        dec_s = score_pair_on_diff(
            cands[0],
            cands[1],
            cal_s.transform_fg(fg_base),
            cal_s.transform_bg(bg_base * 100.0 + 42.0),
            cfg,
        )
        self.assertAlmostEqual(dec_n.delta, dec_s.delta, places=4)

    def test_dev_gamma_budget_respected(self) -> None:
        dev_samples, _, bg_bank = generate_synthetic_s3od_dataset(n_dev=40, n_test=20, height=48, width=48, seed=1)
        cal = ZScoreCalibrator(enabled=True).fit(dev_samples)
        cfg = SelectorConfig(use_fg=True, use_bg=True, use_zscore=True, use_conflict_gate=True)
        selector = DiffDualSelector()
        gamma = selector.fit_gamma_on_dev(dev_samples, cfg, cal, target_rerank_rate=0.10, bg_bank=bg_bank)
        cfg.gamma = gamma
        sel, _ = selector.select_batch(dev_samples, cfg, cal, bg_bank=bg_bank)
        orig = [int(np.argmax(s.pred_ious)) for s in dev_samples]
        rate = sum(a != b for a, b in zip(sel, orig)) / len(dev_samples)
        self.assertLessEqual(rate, 0.10 + 1e-9)


class TestEvidenceAndV2(unittest.TestCase):
    def test_ease_g2l_sr_and_m017_and_upsamplers(self) -> None:
        rng = np.random.default_rng(123)
        feat = rng.normal(0, 1, (8, 12, 12)).astype(np.float32)
        g_bank = rng.normal(0, 1, (10, 8)).astype(np.float32)
        l_bank = rng.normal(0, 1, (10, 4, 8)).astype(np.float32)
        bg_g2l, bg_coarse = compute_ease_g2l_bg_score(feat, g_bank, l_bank, top_n=5, top_k=3)
        self.assertEqual(bg_g2l.shape, (12, 12))
        self.assertEqual(bg_coarse.shape, (12, 12))

        sr = compute_ease_sr_refinement(feat, bg_coarse)
        self.assertEqual(sr.shape, (12, 12))
        self.assertGreaterEqual(float(sr.min()), -1e-5)
        self.assertLessEqual(float(sr.max()), 1.0 + 1e-5)

        img = rng.uniform(0, 1, (48, 48, 3)).astype(np.float32)
        f_bi = bilinear_upsample_features(feat, (24, 24))
        f_px = edge_guided_proxy_upsample(feat, img, (24, 24))
        self.assertEqual(f_bi.shape, (8, 24, 24))
        self.assertEqual(f_px.shape, (8, 24, 24))

        score = rng.uniform(0, 1, (48, 48)).astype(np.float32)
        coh = agglomerative_region_coherence(f_px, score, tau=0.6, alpha=0.5)
        self.assertEqual(coh.shape, (48, 48))
        self.assertFalse(np.isnan(coh).any())

    def test_jafar_missing_weights_raises_actionable_error(self) -> None:
        up = JAFARUpsampler(target_hw=(48, 48))
        feat = np.ones((8, 12, 12), dtype=np.float32)
        img = np.ones((48, 48, 3), dtype=np.float32)
        with self.assertRaises(ImportError):
            up(feat, img)

    def test_end_to_end_ablation_smoke(self) -> None:
        dev_samples, test_samples, bg_bank = generate_synthetic_s3od_dataset(
            n_dev=25, n_test=30, height=48, width=48, seed=3
        )
        with tempfile.TemporaryDirectory() as tmp:
            results = run_ablation(
                dev_samples=dev_samples,
                test_samples=test_samples,
                bg_bank=bg_bank,
                rerank_budget=0.10,
                target_grid=24,
                v2_hr_backend="demo_proxy",
                output_dir=Path(tmp),
            )
            self.assertEqual(len(results), 11)
            self.assertTrue((Path(tmp) / "ablation_results.json").exists())
            self.assertTrue((Path(tmp) / "ablation_results.csv").exists())
            for r in results:
                for key in ("top1_oracle_acc", "mean_regret", "mae", "maxf", "wf"):
                    self.assertIsNotNone(r[key])
                    self.assertFalse(math.isnan(r[key]))


if __name__ == "__main__":
    unittest.main()
