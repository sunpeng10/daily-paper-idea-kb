"""Path A: Zero-training feature-space DiffDual-Select ablation on real S3OD-DMV `synth` caches.

Reads strictly from `D:\SOD-TF\S3OD-DMV\local_artifacts\caches\synth\*.npz` (read-only).
Zero GT leakage:
  - DUTS-TR (N=10,553) is split into dev (1,000) and bank_pool (9,553) with seed=42.
  - Prototype banks (bg_bank, fg_bank) are sampled from bank_pool using ONLY argmax(pred_ious).
  - M006 Z-score stats (mu, std) and conflict-gate thresholds gamma are fitted strictly on dev.
  - Precomputed official target metrics are used ONLY for offline evaluation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

EPS = 1e-6
SOD_BENCHMARKS = ["DAVIS-S", "HRSOD-TE", "UHRSD-TE", "DUTS-TE", "DUT-OMRON"]


def l2_norm_rows(x: np.ndarray, eps: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    """L2-normalize along the last axis; returns (unit_vec, valid_mask)."""
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    valid = (norms.squeeze(-1) > eps)
    unit = arr / np.maximum(norms, eps)
    unit[~valid] = 0.0
    return unit, valid


def _g2l_region_sims(
    cons_vec: np.ndarray,        # [N, C] unit vectors
    u_pos: np.ndarray,           # [N, 3, C] unit vectors
    u_neg: np.ndarray,           # [N, 3, C] unit vectors
    bank: np.ndarray,            # [B, C] unit vectors
    top_k: int = 64,
    top_m: int = 16,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chunked G2L style-matched similarity from (pos, neg) disagreement vectors to bank.

    For each image i:
      1. Select top_k style-matched bank prototypes using cons_vec[i].
      2. For each candidate k in {0,1,2}, compute cosine sims of u_pos[i,k] and u_neg[i,k]
         to that image's top_k sub-bank and average the top_m highest matches.
    Returns (sim_pos [N, 3], sim_neg [N, 3]) float32.
    """
    n, _, c = u_pos.shape
    b = bank.shape[0]
    eff_k = min(max(1, top_k), b)
    eff_m = min(max(1, top_m), eff_k)

    sim_pos = np.zeros((n, 3), dtype=np.float32)
    sim_neg = np.zeros((n, 3), dtype=np.float32)
    bank_t = bank.T  # [C, B]

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bs = end - start

        # Stage 1: per-image style-matched Top-K sub-bank indices
        img_sims = cons_vec[start:end] @ bank_t  # [bs, B]
        if eff_k < b:
            sub_idx = np.argpartition(img_sims, -eff_k, axis=1)[:, -eff_k:]  # [bs, eff_k]
        else:
            sub_idx = np.broadcast_to(np.arange(b)[None, :], (bs, b))

        row_ids = np.arange(bs)[:, None]

        # Stage 2: candidate pos/neg sims to full bank, gathered on Top-K sub-bank
        for out_arr, vec_arr in ((sim_pos, u_pos), (sim_neg, u_neg)):
            flat_v = vec_arr[start:end].reshape(bs * 3, c)
            all_s = (flat_v @ bank_t).reshape(bs, 3, b)
            # Gather [bs, 3, eff_k]
            sub_s = np.take_along_axis(all_s, sub_idx[:, None, :], axis=2)
            if eff_m < eff_k:
                top_s = np.partition(sub_s, -eff_m, axis=2)[:, :, -eff_m:]
                out_arr[start:end] = top_s.mean(axis=2)
            else:
                out_arr[start:end] = sub_s.mean(axis=2)

    return sim_pos, sim_neg


def compute_dataset_evidences(
    npz_data: dict,
    bg_bank: np.ndarray,
    fg_bank: np.ndarray,
    rand_bank: np.ndarray,
    indices: Optional[np.ndarray] = None,
    top_k: int = 64,
    top_m: int = 16,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """Compute all zero-training feature-space evidence arrays for one dataset split."""
    srf = npz_data["shared_region_feats"]
    ssc = npz_data["shared_scalars"]
    if indices is not None:
        srf = srf[indices]
        ssc = ssc[indices]

    # Region axis: 0=fg, 1=bg, 2=pos_dis, 3=neg_dis, 4=boundary
    u_fg, valid_fg = l2_norm_rows(srf[:, :, 0, :])
    u_bg, valid_bg = l2_norm_rows(srf[:, :, 1, :])
    u_pos, valid_pos = l2_norm_rows(srf[:, :, 2, :])
    u_neg, valid_neg = l2_norm_rows(srf[:, :, 3, :])

    # Relative disagreement masses from shared_scalars (4=rel_pos_mass, 5=rel_neg_mass)
    m_pos = np.where(valid_pos, np.maximum(ssc[:, :, 4].astype(np.float32), 0.0), 0.0)
    m_neg = np.where(valid_neg, np.maximum(ssc[:, :, 5].astype(np.float32), 0.0), 0.0)
    m_sum = m_pos + m_neg
    has_dis = m_sum > EPS
    w_pos = np.where(has_dis, m_pos / np.maximum(m_sum, EPS), 0.0).astype(np.float32)
    w_neg = np.where(has_dis, m_neg / np.maximum(m_sum, EPS), 0.0).astype(np.float32)

    # Per-image consensus FG / BG vectors across the 3 candidates
    cons_fg, _ = l2_norm_rows(u_fg.mean(axis=1))
    cons_bg, _ = l2_norm_rows(u_bg.mean(axis=1))

    # 1) External EASE G2L Background score (higher = better candidate)
    sim_pos_bg, sim_neg_bg = _g2l_region_sims(
        cons_bg, u_pos, u_neg, bg_bank, top_k=top_k, top_m=top_m, batch_size=batch_size
    )
    s_bg_g2l = np.where(has_dis, -w_pos * sim_pos_bg + w_neg * sim_neg_bg, 0.0).astype(np.float32)

    # 2) External G2L Foreground prototype score (higher = better candidate)
    sim_pos_fg, sim_neg_fg = _g2l_region_sims(
        cons_fg, u_pos, u_neg, fg_bank, top_k=top_k, top_m=top_m, batch_size=batch_size
    )
    s_fg_g2l = np.where(has_dis, w_pos * sim_pos_fg - w_neg * sim_neg_fg, 0.0).astype(np.float32)

    # 3) Intra-image contrastive self-retrieval score (P006 M014, zero external bank)
    cos_pos_fg = np.sum(u_pos * u_fg, axis=-1)
    cos_pos_bg = np.sum(u_pos * u_bg, axis=-1)
    cos_neg_bg = np.sum(u_neg * u_bg, axis=-1)
    cos_neg_fg = np.sum(u_neg * u_fg, axis=-1)
    pos_contrast = np.where(valid_pos & valid_fg & valid_bg, cos_pos_fg - cos_pos_bg, 0.0)
    neg_contrast = np.where(valid_neg & valid_fg & valid_bg, cos_neg_bg - cos_neg_fg, 0.0)
    s_intra_sr = np.where(has_dis, w_pos * pos_contrast + w_neg * neg_contrast, 0.0).astype(np.float32)

    # 4) Equal-size random Gaussian bank controls
    r_pos_bg, r_neg_bg = _g2l_region_sims(
        cons_bg, u_pos, u_neg, rand_bank, top_k=top_k, top_m=top_m, batch_size=batch_size
    )
    s_bg_rand = np.where(has_dis, -w_pos * r_pos_bg + w_neg * r_neg_bg, 0.0).astype(np.float32)

    r_pos_fg, r_neg_fg = _g2l_region_sims(
        cons_fg, u_pos, u_neg, rand_bank, top_k=top_k, top_m=top_m, batch_size=batch_size
    )
    s_fg_rand = np.where(has_dis, w_pos * r_pos_fg - w_neg * r_neg_fg, 0.0).astype(np.float32)

    return {
        "s_fg_g2l": s_fg_g2l,
        "s_bg_g2l": s_bg_g2l,
        "s_intra_sr": s_intra_sr,
        "s_fg_rand": s_fg_rand,
        "s_bg_rand": s_bg_rand,
    }


def _fit_zscore(dev_arr: np.ndarray) -> Tuple[float, float]:
    mu = float(np.mean(dev_arr))
    std = float(max(np.std(dev_arr), EPS))
    return mu, std


def _run_tournament(
    pred_ious: np.ndarray,
    z1: np.ndarray,
    z2: Optional[np.ndarray],
    use_conflict_gate: bool,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized bottom-up 3-candidate tournament (P005 M012) with optional conflict gate.

    Returns (selected_idx [N], delta [N], agreed [N]).
    """
    n = pred_ious.shape[0]
    order = np.argsort(-pred_ious, axis=1)  # descending
    inc = order[:, 0]
    c1 = order[:, 1]
    c2 = order[:, 2]
    rows = np.arange(n)

    if z2 is None:
        comb = z1
        chal = np.where(comb[rows, c2] > comb[rows, c1], c2, c1)
        d1 = z1[rows, chal] - z1[rows, inc]
        delta = d1
        agreed = np.ones(n, dtype=bool)
    else:
        comb = 0.5 * (z1 + z2)
        chal = np.where(comb[rows, c2] > comb[rows, c1], c2, c1)
        d1 = z1[rows, chal] - z1[rows, inc]
        d2 = z2[rows, chal] - z2[rows, inc]
        delta = 0.5 * (d1 + d2)
        agreed = (d1 > 0.0) & (d2 > 0.0) if use_conflict_gate else np.ones(n, dtype=bool)

    thresh = gamma if use_conflict_gate else 0.0
    swap = agreed & (delta > thresh + 1e-12)
    sel = np.where(swap, chal, inc)
    return sel.astype(np.int64), delta.astype(np.float32), agreed


def _fit_gamma_on_dev(
    dev_pred_ious: np.ndarray,
    z1_dev: np.ndarray,
    z2_dev: Optional[np.ndarray],
    target_rerank_rate: float,
) -> float:
    _, delta, agreed = _run_tournament(
        dev_pred_ious, z1_dev, z2_dev, use_conflict_gate=True, gamma=0.0
    )
    pos_margins = np.sort(delta[agreed & (delta > 0.0)])[::-1]
    k_allow = int(np.floor(target_rerank_rate * dev_pred_ious.shape[0]))
    if k_allow <= 0:
        return float("inf")
    if pos_margins.size <= k_allow:
        return 0.0
    return float(pos_margins[k_allow])


def _evaluate_official(
    target_dict: Dict[str, np.ndarray],
    pred_ious: np.ndarray,
    sel_idx: np.ndarray,
    tie_tol: float = 1e-6,
) -> Dict[str, float]:
    n = pred_ious.shape[0]
    rows = np.arange(n)
    orig_idx = np.argmax(pred_ious, axis=1)

    t_iou = target_dict["target_native_iou"]
    orig_iou = t_iou[rows, orig_idx]
    best_iou = np.max(t_iou, axis=1)
    sel_iou = t_iou[rows, sel_idx]

    denom_ogrr = float(np.mean(best_iou - orig_iou))
    gain_iou = float(np.mean(sel_iou - orig_iou))
    ogrr = 100.0 * gain_iou / denom_ogrr if denom_ogrr > 1e-12 else 0.0

    rerank_mask = sel_idx != orig_idx
    w_to_r = int(np.sum(rerank_mask & (sel_iou > orig_iou + tie_tol)))
    r_to_w = int(np.sum(rerank_mask & (sel_iou < orig_iou - tie_tol)))

    return {
        "n": int(n),
        "maxf": float(np.mean(target_dict["target_orig_maxf"][rows, sel_idx])),
        "sm": float(np.mean(target_dict["target_orig_sm"][rows, sel_idx])),
        "em": float(np.mean(target_dict["target_orig_em"][rows, sel_idx])),
        "mae": float(np.mean(target_dict["target_orig_mae"][rows, sel_idx])),
        "acc": float(np.mean(sel_iou >= best_iou - tie_tol)),
        "regret": float(np.mean(best_iou - sel_iou)),
        "mean_iou": float(np.mean(sel_iou)),
        "ogrr": float(ogrr),
        "rerank_rate": float(np.mean(rerank_mask)),
        "w_to_r": w_to_r,
        "r_to_w": r_to_w,
    }


def _aggregate_macro_and_pooled(
    per_ds_results: Dict[str, Dict[str, Dict[str, float]]],
    methods: List[str],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    macro: Dict[str, Dict[str, float]] = {}
    pooled: Dict[str, Dict[str, float]] = {}
    keys_avg = ("maxf", "sm", "em", "mae", "acc", "regret", "mean_iou", "ogrr", "rerank_rate")

    for m in methods:
        rows = [per_ds_results[ds][m] for ds in SOD_BENCHMARKS]
        total_n = sum(r["n"] for r in rows)
        macro[m] = {
            "n": len(rows),
            **{k: float(np.mean([r[k] for r in rows])) for k in keys_avg},
            "w_to_r": int(sum(r["w_to_r"] for r in rows)),
            "r_to_w": int(sum(r["r_to_w"] for r in rows)),
        }
        pooled[m] = {
            "n": int(total_n),
            **{k: float(sum(r[k] * r["n"] for r in rows) / total_n) for k in keys_avg},
            "w_to_r": int(sum(r["w_to_r"] for r in rows)),
            "r_to_w": int(sum(r["r_to_w"] for r in rows)),
        }
    return macro, pooled


def _format_table_md(title: str, table_dict: Dict[str, Dict[str, float]], methods: List[str]) -> str:
    lines = [
        f"### {title}",
        "",
        "| Method | MaxF ↑ | Sm ↑ | Em ↑ | MAE ↓ | Acc ↑ | Regret ↓ | OGRR ↑ | RR | W→R / R→W |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        r = table_dict[m]
        lines.append(
            f"| {m} | {r['maxf']:.4f} | {r['sm']:.4f} | {r['em']:.4f} | {r['mae']:.4f} | "
            f"{r['acc']:.4f} | {r['regret']:.5f} | {r['ogrr']:+.1f}% | "
            f"{r['rerank_rate']*100:.1f}% | {r['w_to_r']}/{r['r_to_w']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _print_table(title: str, table_dict: Dict[str, Dict[str, float]], methods: List[str]) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Method':<25} {'MaxF↑':>7} {'Sm↑':>7} {'Em↑':>7} {'MAE↓':>7} {'Acc↑':>7} {'Regret↓':>8} {'OGRR↑':>8} {'RR':>6} {'W→R/R→W':>11}"
    print(hdr)
    print("-" * len(hdr))
    for m in methods:
        r = table_dict[m]
        wr = f"{r['w_to_r']}/{r['r_to_w']}"
        print(
            f"{m:<25} {r['maxf']:>7.4f} {r['sm']:>7.4f} {r['em']:>7.4f} {r['mae']:>7.4f} "
            f"{r['acc']:>7.4f} {r['regret']:>8.5f} {r['ogrr']:>+7.1f}% {r['rerank_rate']*100:>5.1f}% {wr:>11}"
        )


def run(
    cache_dir: Path,
    output_dir: Path,
    dev_size: int = 1000,
    bank_size: int = 2048,
    top_k: int = 64,
    top_m: int = 16,
    seed: int = 42,
) -> Dict:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    print(f"[Path A] Loading DUTS-TR from {cache_dir} ...")
    tr_path = cache_dir / "DUTS-TR.npz"
    tr_npz = dict(np.load(tr_path, allow_pickle=True))
    n_tr = len(tr_npz["image_id"])

    perm = rng.permutation(n_tr)
    dev_idx = perm[:dev_size]
    bank_pool_idx = perm[dev_size:]
    chosen_bank = bank_pool_idx[rng.choice(len(bank_pool_idx), size=min(bank_size, len(bank_pool_idx)), replace=False)]

    # GT-free bank construction using ONLY argmax(pred_ious)
    tr_top1 = np.argmax(tr_npz["pred_ious"][chosen_bank], axis=1)
    tr_srf_bank = tr_npz["shared_region_feats"][chosen_bank]
    b_rows = np.arange(len(chosen_bank))
    fg_bank, _ = l2_norm_rows(tr_srf_bank[b_rows, tr_top1, 0, :])
    bg_bank, _ = l2_norm_rows(tr_srf_bank[b_rows, tr_top1, 1, :])
    rand_bank, _ = l2_norm_rows(rng.standard_normal(bg_bank.shape).astype(np.float32))
    print(f"[Path A] Split DUTS-TR ({n_tr}) -> dev={len(dev_idx)}, bank={bg_bank.shape[0]} (dim={bg_bank.shape[1]}, GT-free)")

    t_ev0 = time.perf_counter()
    dev_ev = compute_dataset_evidences(
        tr_npz, bg_bank, fg_bank, rand_bank, indices=dev_idx, top_k=top_k, top_m=top_m
    )
    dev_pred_ious = tr_npz["pred_ious"][dev_idx]
    # Free large DUTS-TR memory early
    del tr_npz

    test_data: Dict[str, dict] = {}
    test_ev: Dict[str, Dict[str, np.ndarray]] = {}
    for ds in SOD_BENCHMARKS:
        ds_npz = dict(np.load(cache_dir / f"{ds}.npz", allow_pickle=True))
        test_data[ds] = {
            "pred_ious": ds_npz["pred_ious"],
            "target_native_iou": ds_npz["target_native_iou"],
            "target_orig_maxf": ds_npz["target_orig_maxf"],
            "target_orig_sm": ds_npz["target_orig_sm"],
            "target_orig_em": ds_npz["target_orig_em"],
            "target_orig_mae": ds_npz["target_orig_mae"],
        }
        test_ev[ds] = compute_dataset_evidences(
            ds_npz, bg_bank, fg_bank, rand_bank, top_k=top_k, top_m=top_m
        )
        print(f"  - Processed {ds:<10s} (N={len(ds_npz['image_id'])})")
    ev_sec = time.perf_counter() - t_ev0
    print(f"[Path A] Evidence extraction finished in {ev_sec:.2f}s")

    # Fit M006 Z-score stats strictly on dev split
    z_stats = {k: _fit_zscore(dev_ev[k]) for k in dev_ev}
    dev_z = {k: (dev_ev[k] - z_stats[k][0]) / z_stats[k][1] for k in dev_ev}

    method_specs = [
        ("0_Official_Argmax", None, None, False, None),
        ("1_FG_Proto_Only", "s_fg_g2l", None, False, None),
        ("2_BG_EASE_G2L_Only", "s_bg_g2l", None, False, None),
        ("3_Intra_SR_Only", "s_intra_sr", None, False, None),
        ("4_Dual_FG_BG_ZScore", "s_fg_g2l", "s_bg_g2l", False, None),
        ("5_DiffDual_FG_BG_Gate10", "s_fg_g2l", "s_bg_g2l", True, 0.10),
        ("6_DiffDual_FG_BG_Gate20", "s_fg_g2l", "s_bg_g2l", True, 0.20),
        ("7_DiffDual_BG_SR_Gate10", "s_bg_g2l", "s_intra_sr", True, 0.10),
        ("8_DiffDual_BG_SR_Gate20", "s_bg_g2l", "s_intra_sr", True, 0.20),
        ("9_Ctrl_RandBank_Gate10", "s_fg_rand", "s_bg_rand", True, 0.10),
        ("10_Oracle_UpperBound", None, None, False, None),
    ]
    method_names = [s[0] for s in method_specs]
    gammas: Dict[str, Optional[float]] = {}
    dev_rerank_rates: Dict[str, float] = {}

    per_ds_results: Dict[str, Dict[str, Dict[str, float]]] = {ds: {} for ds in SOD_BENCHMARKS}

    for name, k1, k2, use_gate, budget in method_specs:
        if name == "0_Official_Argmax":
            gammas[name] = None
            dev_rerank_rates[name] = 0.0
            for ds in SOD_BENCHMARKS:
                sel = np.argmax(test_data[ds]["pred_ious"], axis=1)
                per_ds_results[ds][name] = _evaluate_official(test_data[ds], test_data[ds]["pred_ious"], sel)
            continue

        if name == "10_Oracle_UpperBound":
            gammas[name] = None
            dev_rerank_rates[name] = 0.0
            for ds in SOD_BENCHMARKS:
                sel = np.argmax(test_data[ds]["target_native_iou"], axis=1)
                per_ds_results[ds][name] = _evaluate_official(test_data[ds], test_data[ds]["pred_ious"], sel)
            continue

        z1_d = dev_z[k1]
        z2_d = dev_z[k2] if k2 is not None else None
        if use_gate and budget is not None:
            gamma = _fit_gamma_on_dev(dev_pred_ious, z1_d, z2_d, target_rerank_rate=budget)
        else:
            gamma = 0.0
        gammas[name] = None if np.isinf(gamma) else round(float(gamma), 5)

        dev_sel, _, _ = _run_tournament(dev_pred_ious, z1_d, z2_d, use_gate, gamma)
        dev_orig = np.argmax(dev_pred_ious, axis=1)
        dev_rerank_rates[name] = float(np.mean(dev_sel != dev_orig))

        for ds in SOD_BENCHMARKS:
            z1_t = (test_ev[ds][k1] - z_stats[k1][0]) / z_stats[k1][1]
            z2_t = (test_ev[ds][k2] - z_stats[k2][0]) / z_stats[k2][1] if k2 is not None else None
            sel, _, _ = _run_tournament(test_data[ds]["pred_ious"], z1_t, z2_t, use_gate, gamma)
            per_ds_results[ds][name] = _evaluate_official(test_data[ds], test_data[ds]["pred_ious"], sel)

    macro, pooled = _aggregate_macro_and_pooled(per_ds_results, method_names)
    total_sec = time.perf_counter() - t_start

    # Save JSON and Markdown reports
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "cache_dir": str(cache_dir),
            "dev_size": int(dev_size),
            "bank_size": int(bg_bank.shape[0]),
            "top_k": int(top_k),
            "top_m": int(top_m),
            "seed": int(seed),
            "benchmarks": SOD_BENCHMARKS,
            "evidence_sec": round(ev_sec, 3),
            "total_sec": round(total_sec, 3),
        },
        "z_stats": {k: {"mu": round(v[0], 6), "std": round(v[1], 6)} for k, v in z_stats.items()},
        "gammas": gammas,
        "dev_rerank_rates": {k: round(v, 4) for k, v in dev_rerank_rates.items()},
        "macro_avg": macro,
        "pooled_avg": pooled,
        "per_dataset": per_ds_results,
    }
    json_path = output_dir / "synth_pathA_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_parts = [
        "# Path A：特征空间版 `DiffDual-Select`（`okupyn/s3od-synth` 全 5 个 SOD 基准）",
        "",
        f"- 缓存目录：`{cache_dir}`（只读）",
        f"- 零泄漏切分：`DUTS-TR` (10,553) → `dev={dev_size}`（仅用于 `M006` Z-Score 与 `gamma` 标定）+ `bank={bg_bank.shape[0]}`（GT-free，仅取 `argmax(pred_ious)`）",
        f"- 检索参数：G2L `top_k={top_k}`、`top_m={top_m}`；总耗时：`{total_sec:.2f}s`（特征证据 `{ev_sec:.2f}s`）",
        "",
        _format_table_md("Macro Average (5 SOD Benchmarks)", macro, method_names),
        _format_table_md("Pooled Average (All 11,667 Images)", pooled, method_names),
    ]
    for ds in SOD_BENCHMARKS:
        n_ds = per_ds_results[ds]["0_Official_Argmax"]["n"]
        md_parts.append(_format_table_md(f"{ds} (N={n_ds})", per_ds_results[ds], method_names))

    md_path = output_dir / "synth_pathA_summary.md"
    md_path.write_text("\n".join(md_parts), encoding="utf-8")

    _print_table("Macro Average (5 SOD Benchmarks)", macro, method_names)
    _print_table("Pooled Average (11,667 Images)", pooled, method_names)
    print("\n--- Dev calibration check ---")
    for name, _, _, use_gate, budget in method_specs:
        if budget is not None:
            print(f"  {name:<25} gamma={gammas[name]} dev_rr={dev_rerank_rates[name]:.4f} (budget={budget:.2f})")
    print(f"\nSaved JSON: {json_path.resolve()}")
    print(f"Saved MD:   {md_path.resolve()}")
    print(f"Total runtime: {total_sec:.2f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Path A feature-space DiffDual-Select on synth caches.")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=r"D:\SOD-TF\S3OD-DMV\local_artifacts\caches\synth",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs"),
    )
    parser.add_argument("--dev-size", type=int, default=1000)
    parser.add_argument("--bank-size", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(
        cache_dir=Path(args.cache_dir),
        output_dir=Path(args.output_dir),
        dev_size=args.dev_size,
        bank_size=args.bank_size,
        top_k=args.top_k,
        top_m=args.top_m,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
