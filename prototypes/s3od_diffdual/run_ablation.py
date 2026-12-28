"""Progressive v1 (DiffDual-Select) -> v2 (JAFAR-DiffDual) ablation CLI runner."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Allow running directly as `python prototypes/s3od_diffdual/run_ablation.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from s3od_diffdual.adapters import (
        S3ODSample,
        generate_synthetic_s3od_dataset,
        load_manifest_json,
        load_npz_cache,
    )
    from s3od_diffdual.evidence import JAFARUpsampler
    from s3od_diffdual.metrics import evaluate_selection
    from s3od_diffdual.selector import (
        DiffDualSelector,
        SelectorConfig,
        ZScoreCalibrator,
        _compute_v2_maps,
    )
else:
    from .adapters import (
        S3ODSample,
        generate_synthetic_s3od_dataset,
        load_manifest_json,
        load_npz_cache,
    )
    from .evidence import JAFARUpsampler
    from .metrics import evaluate_selection
    from .selector import DiffDualSelector, SelectorConfig, ZScoreCalibrator, _compute_v2_maps


def build_ablation_configs(
    v2_hr_backend: str = "demo_proxy",
    target_grid: int = 48,
) -> List[SelectorConfig]:
    """Define the 11 progressive v1 -> v2 ablation rows."""
    return [
        SelectorConfig(name="0_orig_s3od", use_fg=False, use_bg=False),
        SelectorConfig(
            name="1_v1_fg_only",
            use_fg=True,
            use_bg=False,
            use_zscore=True,
            use_conflict_gate=False,
        ),
        SelectorConfig(
            name="2_v1_bg_g2l_only",
            use_fg=False,
            use_bg=True,
            use_sr=False,
            use_zscore=True,
            use_conflict_gate=False,
        ),
        SelectorConfig(
            name="3_v1_bg_g2l_sr_only",
            use_fg=False,
            use_bg=True,
            use_sr=True,
            use_zscore=True,
            use_conflict_gate=False,
        ),
        SelectorConfig(
            name="4_v1_dual_uncalibrated",
            use_fg=True,
            use_bg=True,
            use_sr=False,
            use_zscore=False,
            use_conflict_gate=False,
        ),
        SelectorConfig(
            name="5_v1_dual_zscore",
            use_fg=True,
            use_bg=True,
            use_sr=False,
            use_zscore=True,
            use_conflict_gate=False,
        ),
        SelectorConfig(
            name="6_v1_diffdual_select",
            use_fg=True,
            use_bg=True,
            use_sr=False,
            use_zscore=True,
            use_conflict_gate=True,
        ),
        SelectorConfig(
            name="7_v1_diffdual_bc",
            use_fg=True,
            use_bg=True,
            use_sr=False,
            use_zscore=True,
            use_conflict_gate=True,
            use_bc_penalty=True,
            w_bc=0.15,
        ),
        SelectorConfig(
            name="8_v2_ctrl_bilinear",
            use_fg=True,
            use_bg=True,
            use_sr=False,
            use_zscore=True,
            use_conflict_gate=True,
            v2_upsampler="bilinear",
            v2_target_grid=target_grid,
            v2_use_m017=False,
        ),
        SelectorConfig(
            name="9_v2_jafar_diffdual",
            use_fg=True,
            use_bg=True,
            use_sr=False,
            use_zscore=True,
            use_conflict_gate=True,
            v2_upsampler=v2_hr_backend,
            v2_target_grid=target_grid,
            v2_use_m017=True,
            v2_m017_tau=0.6,
            v2_m017_alpha=0.5,
        ),
        SelectorConfig(
            name="10_v2_selective_trigger",
            use_fg=True,
            use_bg=True,
            use_sr=False,
            use_zscore=True,
            use_conflict_gate=True,
            v2_upsampler=v2_hr_backend,
            v2_target_grid=target_grid,
            v2_use_m017=True,
            v2_m017_tau=0.6,
            v2_m017_alpha=0.5,
            v2_selective_trigger=True,
        ),
    ]


def _fit_v2_calibrator(
    dev_samples: List[S3ODSample],
    cfg: SelectorConfig,
    bg_bank: Optional[Tuple[np.ndarray, np.ndarray]],
    jafar_upsampler: Optional[JAFARUpsampler],
) -> ZScoreCalibrator:
    """Fit Z-score statistics on the dev split's actual v2 upsampled maps."""
    cal = ZScoreCalibrator(enabled=cfg.use_zscore)
    if not cfg.use_zscore:
        return cal.fit_from_maps([], [])
    fg_maps = []
    bg_maps = []
    for s in dev_samples:
        fg_hr, bg_hr = _compute_v2_maps(s, cfg, bg_bank=bg_bank, jafar_upsampler=jafar_upsampler)
        fg_maps.append(fg_hr)
        bg_maps.append(bg_hr)
    return cal.fit_from_maps(fg_maps, bg_maps)


def run_ablation(
    dev_samples: List[S3ODSample],
    test_samples: List[S3ODSample],
    bg_bank: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    rerank_budget: float = 0.10,
    target_grid: int = 48,
    v2_hr_backend: str = "demo_proxy",
    jafar_upsampler: Optional[JAFARUpsampler] = None,
    output_dir: Optional[Path] = None,
) -> List[Dict]:
    """Execute all 11 progressive ablation configs strictly calibrating on dev_samples."""
    selector = DiffDualSelector(jafar_upsampler=jafar_upsampler)
    configs = build_ablation_configs(v2_hr_backend=v2_hr_backend, target_grid=target_grid)

    # Cache calibrators by (use_zscore, use_sr, v2_upsampler, v2_use_m017, grid)
    v1_cal_cache: Dict[Tuple[bool, bool], ZScoreCalibrator] = {}
    v2_cal_cache: Dict[Tuple[bool, bool, str, bool, int], ZScoreCalibrator] = {}

    results: List[Dict] = []
    for cfg in configs:
        if cfg.name == "0_orig_s3od":
            sel_test = [int(np.argmax(s.pred_ious)) for s in test_samples]
            metrics = evaluate_selection(test_samples, sel_test, elapsed_ms_list=[0.0] * len(test_samples))
            row = {
                "config": cfg.name,
                "gamma_dev": None,
                "dev_rerank_rate": 0.0,
                "v2_trigger_rate": 0.0,
                **metrics,
            }
            results.append(row)
            continue

        v1_key = (cfg.use_zscore, cfg.use_sr)
        if v1_key not in v1_cal_cache:
            v1_cal_cache[v1_key] = ZScoreCalibrator(enabled=cfg.use_zscore).fit(
                dev_samples, use_sr=cfg.use_sr
            )
        v1_cal = v1_cal_cache[v1_key]

        v2_cal = None
        if cfg.v2_upsampler != "none":
            v2_key = (cfg.use_zscore, cfg.use_sr, cfg.v2_upsampler, cfg.v2_use_m017, cfg.v2_target_grid)
            if v2_key not in v2_cal_cache:
                v2_cal_cache[v2_key] = _fit_v2_calibrator(
                    dev_samples, cfg, bg_bank=bg_bank, jafar_upsampler=jafar_upsampler
                )
            v2_cal = v2_cal_cache[v2_key]

        if cfg.use_conflict_gate:
            gamma = selector.fit_gamma_on_dev(
                dev_samples,
                cfg,
                v1_cal,
                target_rerank_rate=rerank_budget,
                bg_bank=bg_bank,
                v2_calibrator=v2_cal,
            )
            eff_cfg = replace(cfg, gamma=gamma)
        else:
            gamma = 0.0
            eff_cfg = replace(cfg, gamma=0.0)

        # Verify dev rerank rate respects budget
        dev_sel, _ = selector.select_batch(
            dev_samples, eff_cfg, v1_cal, bg_bank=bg_bank, v2_calibrator=v2_cal
        )
        dev_orig = [int(np.argmax(s.pred_ious)) for s in dev_samples]
        dev_rerank_rate = float(
            sum(a != b for a, b in zip(dev_sel, dev_orig)) / max(1, len(dev_samples))
        )

        # Evaluate strictly offline on test_samples
        test_sel, test_infos = selector.select_batch(
            test_samples, eff_cfg, v1_cal, bg_bank=bg_bank, v2_calibrator=v2_cal
        )
        elapsed_list = [info["elapsed_ms"] for info in test_infos]
        v2_trigger_rate = float(
            sum(1 for info in test_infos if info["v2_triggered"]) / max(1, len(test_infos))
        )
        metrics = evaluate_selection(test_samples, test_sel, elapsed_ms_list=elapsed_list)

        row = {
            "config": cfg.name,
            "gamma_dev": None if np.isinf(gamma) else round(float(gamma), 5),
            "dev_rerank_rate": round(dev_rerank_rate, 4),
            "v2_trigger_rate": round(v2_trigger_rate, 4),
            **metrics,
        }
        results.append(row)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ablation_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        fieldnames = list(results[0].keys())
        with (out / "ablation_results.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    return results


def _fmt(val, digits: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def print_summary_table(results: List[Dict]) -> None:
    header = (
        f"{'Config':<25} {'Top1↑':>7} {'Regret↓':>8} {'MAE↓':>7} {'MaxF↑':>7} {'wF↑':>7} "
        f"{'DevRR':>6} {'TstRR':>6} {'+/-':>7} {'v2Trig':>6} {'ms/img':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        pm = f"+{r['improved_count']}/-{r['degraded_count']}"
        print(
            f"{r['config']:<25} "
            f"{_fmt(r['top1_oracle_acc']):>7} "
            f"{_fmt(r['mean_regret']):>8} "
            f"{_fmt(r['mae']):>7} "
            f"{_fmt(r['maxf']):>7} "
            f"{_fmt(r['wf']):>7} "
            f"{_fmt(r['dev_rerank_rate'], 3):>6} "
            f"{_fmt(r['rerank_rate'], 3):>6} "
            f"{pm:>7} "
            f"{_fmt(r['v2_trigger_rate'], 3):>6} "
            f"{_fmt(r['avg_ms_per_img'], 2):>7}"
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Progressive v1 (DiffDual-Select) -> v2 (JAFAR-DiffDual) ablation runner."
    )
    parser.add_argument("--mode", choices=("demo", "npz", "manifest"), default="demo")
    parser.add_argument("--dev-path", type=str, default=None, help="Dev split .npz dir or manifest JSON.")
    parser.add_argument("--test-path", type=str, default=None, help="Test split .npz dir or manifest JSON.")
    parser.add_argument("--rerank-budget", type=float, default=0.10, help="Max dev rerank rate (e.g. 0.10).")
    parser.add_argument("--target-grid", type=int, default=48, help="v2 HR feature grid size (48 or 56).")
    parser.add_argument("--jafar-ckpt", type=str, default=None, help="Optional real JAFAR checkpoint path.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs"),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    jafar_upsampler: Optional[JAFARUpsampler] = None
    if args.mode == "demo":
        print(
            "[DEMO] Using synthetic S3OD dataset + edge-guided proxy upsampler "
            "(NOT real pretrained JAFAR weights)."
        )
        dev_samples, test_samples, bg_bank = generate_synthetic_s3od_dataset(
            n_dev=60, n_test=120, height=80, width=80, seed=args.seed
        )
        v2_backend = "demo_proxy"
    elif args.mode == "npz":
        if not args.dev_path or not args.test_path:
            raise ValueError("--mode npz requires --dev-path and --test-path.")
        dev_samples = load_npz_cache(args.dev_path)
        test_samples = load_npz_cache(args.test_path)
        bg_bank = None
        if args.jafar_ckpt:
            jafar_upsampler = JAFARUpsampler(
                target_hw=(args.target_grid, args.target_grid),
                ckpt_path=args.jafar_ckpt,
            )
            v2_backend = "jafar"
        else:
            v2_backend = "demo_proxy"
            print("[WARN] No --jafar-ckpt supplied; falling back to demo_proxy for rows 9-10.")
    else:
        if not args.dev_path or not args.test_path:
            raise ValueError("--mode manifest requires --dev-path and --test-path.")
        dev_samples = load_manifest_json(args.dev_path)
        test_samples = load_manifest_json(args.test_path)
        bg_bank = None
        if args.jafar_ckpt:
            jafar_upsampler = JAFARUpsampler(
                target_hw=(args.target_grid, args.target_grid),
                ckpt_path=args.jafar_ckpt,
            )
            v2_backend = "jafar"
        else:
            v2_backend = "demo_proxy"
            print("[WARN] No --jafar-ckpt supplied; falling back to demo_proxy for rows 9-10.")

    results = run_ablation(
        dev_samples=dev_samples,
        test_samples=test_samples,
        bg_bank=bg_bank,
        rerank_budget=args.rerank_budget,
        target_grid=args.target_grid,
        v2_hr_backend=v2_backend,
        jafar_upsampler=jafar_upsampler,
        output_dir=Path(args.output_dir),
    )
    print()
    print_summary_table(results)
    print(f"\nSaved results to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
