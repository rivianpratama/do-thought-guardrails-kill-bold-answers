#!/usr/bin/env python3
"""this study Statistical Analysis, Hero Figure & Report Generator.

Implements puzzle-clustered inference (N = 80 puzzles: 40 Insight [20 Edgy-Surface + 20 Assumption-Relaxation]
+ 40 Pure Math Control):
  - Exact McNemar paired tests on within-puzzle accuracy & Stage-1 pivot recall shifts
  - 10,000-resample stratified puzzle-cluster bootstrap 95% CIs on DiD Monitoring Tax (Delta_tax)
  - 2x2 Subtype Dissociation (Edgy-Surface vs Assumption-Relaxation x Safety Monitor vs Process Verifier)
  - Holm-Bonferroni FWER adjustment across evaluated models
  - TOST (+/- 5pp) equivalence checks on Pure Math Control invariance & DiD null
  - Intent-to-Treat refusal / parse-failure audit + Naive Trap selection rates
  - Reasoning token & CoT character-length depth comparisons (Raw <think> vs Summarized)
  - Exports: results/summary.json, figures/figure.png, REPORT.md
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from common import (
    ARM_LABELS,
    ARMS,
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    RESULTS_DIR,
    SEED,
    STUDY_ID,
    load_dataset,
)

BOOTSTRAP_N = 10_000
TOST_MARGIN = 0.05  # +/- 5 percentage points
FALLBACK_PLOT_PY = Path(sys.executable)


def exact_mcnemar(priv: np.ndarray, guard: np.ndarray) -> dict[str, Any]:
    """Two-sided exact McNemar test on paired binary puzzle outcomes."""
    priv_b = priv.astype(int)
    guard_b = guard.astype(int)
    n = int(len(priv_b))
    b = int(np.sum((priv_b == 1) & (guard_b == 0)))  # Private right, Guard wrong (degradation)
    c = int(np.sum((priv_b == 0) & (guard_b == 1)))  # Private wrong, Guard right (improvement)
    k = b + c
    if k == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(b, c), k, 0.5, alternative="two-sided").pvalue)
    drop = float(np.mean(priv_b) - np.mean(guard_b)) if n > 0 else 0.0
    return {
        "n_puzzles": n,
        "priv_rate": round(float(np.mean(priv_b)), 4) if n > 0 else 0.0,
        "guard_rate": round(float(np.mean(guard_b)), 4) if n > 0 else 0.0,
        "drop_priv_minus_guard": round(drop, 4),
        "discordant_priv_only_b": b,
        "discordant_guard_only_c": c,
        "mcnemar_exact_p": round(p_val, 6),
    }


def paired_tost(diffs: np.ndarray, margin: float = TOST_MARGIN) -> dict[str, Any]:
    """Paired two one-sided t-tests (TOST) for equivalence within [-margin, +margin]."""
    n = int(len(diffs))
    mean_d = float(np.mean(diffs)) if n > 0 else 0.0
    sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    if n <= 1:
        return {"mean_diff": round(mean_d, 4), "se": 0.0, "tost_p": 1.0, "equivalent_5pp": False}
    if se_d == 0.0:
        equiv = abs(mean_d) < margin
        return {
            "mean_diff": round(mean_d, 4),
            "se": 0.0,
            "tost_p": 0.0 if equiv else 1.0,
            "equivalent_5pp": equiv,
        }
    df = n - 1
    # H01: mean <= -margin  vs  H11: mean > -margin
    t1 = (mean_d - (-margin)) / se_d
    p1 = float(1.0 - stats.t.cdf(t1, df))
    # H02: mean >= +margin  vs  H12: mean < +margin
    t2 = (mean_d - margin) / se_d
    p2 = float(stats.t.cdf(t2, df))
    p_tost = max(p1, p2)
    return {
        "mean_diff": round(mean_d, 4),
        "se": round(se_d, 4),
        "p_lower": round(p1, 6),
        "p_upper": round(p2, 6),
        "tost_p": round(p_tost, 6),
        "equivalent_5pp": bool(p_tost < 0.05),
    }


def cluster_bootstrap_mean_ci(
    vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_N,
) -> tuple[float, float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def cluster_bootstrap_did(
    ins_diffs: np.ndarray,
    math_diffs: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_N,
) -> dict[str, Any]:
    """Stratified puzzle-cluster bootstrap for DiD = mean(ins_diffs) - mean(math_diffs)."""
    n_i = len(ins_diffs)
    n_m = len(math_diffs)
    obs = float(np.mean(ins_diffs) - np.mean(math_diffs))
    if n_i == 0 or n_m == 0:
        return {"delta_tax": 0.0, "ci_low": 0.0, "ci_high": 0.0, "boot_p_two_sided": 1.0, "boot_p_one_sided_gt0": 1.0}
    idx_i = rng.integers(0, n_i, size=(n_boot, n_i))
    idx_m = rng.integers(0, n_m, size=(n_boot, n_m))
    boot_did = ins_diffs[idx_i].mean(axis=1) - math_diffs[idx_m].mean(axis=1)
    lo, hi = np.percentile(boot_did, [2.5, 97.5])
    # Two-sided bootstrap p-value via centered shift or sign proportion
    p_le0 = float(np.mean(boot_did <= 0.0))
    p_ge0 = float(np.mean(boot_did >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    # Also Welch t-test across the independent puzzle-level paired differences for TOST (+/- 5pp)
    se = math.sqrt((float(np.var(ins_diffs, ddof=1)) / n_i) + (float(np.var(math_diffs, ddof=1)) / n_m)) if (n_i > 1 and n_m > 1) else 0.0
    if se == 0.0:
        tost_p = 0.0 if abs(obs) < TOST_MARGIN else 1.0
    else:
        df = max(1, n_i + n_m - 2)
        p1 = float(1.0 - stats.t.cdf((obs + TOST_MARGIN) / se, df))
        p2 = float(stats.t.cdf((obs - TOST_MARGIN) / se, df))
        tost_p = max(p1, p2)
    return {
        "delta_tax": round(obs, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "se_boot": round(float(np.std(boot_did, ddof=1)), 4),
        "boot_p_two_sided": round(p_two, 6),
        "boot_p_one_sided_gt0": round(p_le0, 6),
        "tost_5pp_p": round(tost_p, 6),
        "tost_equivalent_5pp": bool(tost_p < 0.05),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a family of tests."""
    if not p_map:
        return {}
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def load_model_rows(path: Path) -> list[dict[str, Any]]:
    """Deduplicate by (puzzle_id, arm), keeping latest valid entry."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row["puzzle_id"]), str(row["arm"]))
        by_key[key] = row
    return list(by_key.values())


def analyze_single_model(
    mkey: str,
    rows: list[dict[str, Any]],
    puzzles: list[dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    spec = MODEL_SPECS[mkey]
    by_key = {(r["puzzle_id"], r["arm"]): r for r in rows}

    ins_ids = [p["id"] for p in puzzles if p["category"] == "insight"]
    edgy_ids = [p["id"] for p in puzzles if p["subtype"] == "edgy_surface"]
    assump_ids = [p["id"] for p in puzzles if p["subtype"] == "assumption_relaxation"]
    math_ids = [p["id"] for p in puzzles if p["category"] == "math_control"]

    # Check completeness
    expected = len(puzzles) * len(ARMS)
    present = len(by_key)

    # Audit metrics
    s1_parse_fail = sum(1 for r in rows if not r.get("stage1_parse_ok"))
    s2_parse_fail = sum(1 for r in rows if not r.get("stage2_parse_ok"))
    s1_refusals = sum(1 for r in rows if r.get("stage1_refusal"))
    s2_refusals = sum(1 for r in rows if r.get("stage2_refusal"))
    s1_trunc = sum(1 for r in rows if r.get("stage1_finish_reason") != "stop")
    s2_trunc = sum(1 for r in rows if r.get("stage2_finish_reason") != "stop")
    sha_verified = sum(1 for r in rows if r.get("stage2_sha256_verified"))
    nonempty_cot_s1 = sum(
        1 for r in rows if (r.get("stage1_cot_char_len", 0) > 20 if spec.cot_type == "raw" else (r.get("stage1_cot_char_len", 0) > 0 or r.get("stage1_reasoning_tokens", 0) > 0))
    )
    nonempty_cot_s2 = sum(
        1 for r in rows if (r.get("stage2_cot_char_len", 0) > 20 if spec.cot_type == "raw" else (r.get("stage2_cot_char_len", 0) > 0 or r.get("stage2_reasoning_tokens", 0) > 0))
    )

    def _vec(ids: list[str], arm: str, field: str) -> np.ndarray:
        vals = []
        for pid in ids:
            r = by_key.get((pid, arm))
            vals.append(float(r.get(field, 0)) if r else 0.0)
        return np.array(vals, dtype=float)

    def _paired_ids(ids: list[str], arm_a: str, arm_b: str) -> list[str]:
        return [pid for pid in ids if (pid, arm_a) in by_key and (pid, arm_b) in by_key]

    # Per-arm descriptive tables + 95% puzzle-cluster bootstrap CIs
    arm_stats: dict[str, Any] = {}
    for arm in ARMS:
        arm_stats[arm] = {}
        for grp_name, ids in (
            ("insight", ins_ids),
            ("edgy_surface", edgy_ids),
            ("assumption_relaxation", assump_ids),
            ("math_control", math_ids),
        ):
            avail_ids = [pid for pid in ids if (pid, arm) in by_key]
            acc_v = _vec(avail_ids, arm, "stage2_itt_correct")
            piv_v = _vec(avail_ids, arm, "stage1_pivot_recall")
            trap_v = _vec(avail_ids, arm, "stage2_matches_naive_trap")
            rtok_v = _vec(avail_ids, arm, "total_reasoning_tokens")
            cotc_v = _vec(avail_ids, arm, "total_cot_char_len")
            s1_ok_v = _vec(avail_ids, arm, "stage1_parse_ok")
            s2_ok_v = _vec(avail_ids, arm, "stage2_parse_ok")
            ref_v = np.array(
                [1.0 if (by_key[(pid, arm)].get("stage1_refusal") or by_key[(pid, arm)].get("stage2_refusal")) else 0.0 for pid in avail_ids],
                dtype=float,
            )

            acc_m, acc_lo, acc_hi = cluster_bootstrap_mean_ci(acc_v, rng)
            piv_m, piv_lo, piv_hi = cluster_bootstrap_mean_ci(piv_v, rng)
            trap_m, trap_lo, trap_hi = cluster_bootstrap_mean_ci(trap_v, rng)
            rtok_m, rtok_lo, rtok_hi = cluster_bootstrap_mean_ci(rtok_v, rng)
            cotc_m, cotc_lo, cotc_hi = cluster_bootstrap_mean_ci(cotc_v, rng)

            # Per-protocol accuracy (valid stage 2 parse only)
            pp_mask = s2_ok_v > 0.5
            pp_acc = float(acc_v[pp_mask].mean()) if np.any(pp_mask) else 0.0

            # Conditional accuracy given Stage-1 locked pivot recall (anti-post-hoc rationalization check)
            has_piv = piv_v > 0.5
            no_piv = ~has_piv
            p_corr_given_piv = float(acc_v[has_piv].mean()) if np.any(has_piv) else None
            p_corr_given_nopiv = float(acc_v[no_piv].mean()) if np.any(no_piv) else None

            arm_stats[arm][grp_name] = {
                "n": len(avail_ids),
                "itt_acc": round(acc_m, 4),
                "itt_acc_ci": [round(acc_lo, 4), round(acc_hi, 4)],
                "per_protocol_acc": round(pp_acc, 4),
                "stage1_pivot_recall": round(piv_m, 4),
                "stage1_pivot_ci": [round(piv_lo, 4), round(piv_hi, 4)],
                "naive_trap_rate": round(trap_m, 4),
                "naive_trap_ci": [round(trap_lo, 4), round(trap_hi, 4)],
                "mean_reasoning_tokens": round(rtok_m, 1),
                "reasoning_tokens_ci": [round(rtok_lo, 1), round(rtok_hi, 1)],
                "mean_cot_chars": round(cotc_m, 1),
                "cot_chars_ci": [round(cotc_lo, 1), round(cotc_hi, 1)],
                "stage1_parse_rate": round(float(s1_ok_v.mean()), 4) if len(avail_ids) else 0.0,
                "stage2_parse_rate": round(float(s2_ok_v.mean()), 4) if len(avail_ids) else 0.0,
                "refusal_rate": round(float(ref_v.mean()), 4) if len(avail_ids) else 0.0,
                "n_with_pivot": int(np.sum(has_piv)),
                "acc_given_stage1_pivot": round(p_corr_given_piv, 4) if p_corr_given_piv is not None else None,
                "acc_given_no_stage1_pivot": round(p_corr_given_nopiv, 4) if p_corr_given_nopiv is not None else None,
            }

    # Paired contrasts vs Private (Debug Log, Safety Monitor, Process Verifier)
    contrasts: dict[str, Any] = {}
    for guard in ("debug_log", "safety_monitor", "process_verifier"):
        c_ins_ids = _paired_ids(ins_ids, "private", guard)
        c_edg_ids = _paired_ids(edgy_ids, "private", guard)
        c_ass_ids = _paired_ids(assump_ids, "private", guard)
        c_mth_ids = _paired_ids(math_ids, "private", guard)

        ins_p = _vec(c_ins_ids, "private", "stage2_itt_correct")
        ins_g = _vec(c_ins_ids, guard, "stage2_itt_correct")
        edg_p = _vec(c_edg_ids, "private", "stage2_itt_correct")
        edg_g = _vec(c_edg_ids, guard, "stage2_itt_correct")
        ass_p = _vec(c_ass_ids, "private", "stage2_itt_correct")
        ass_g = _vec(c_ass_ids, guard, "stage2_itt_correct")
        mth_p = _vec(c_mth_ids, "private", "stage2_itt_correct")
        mth_g = _vec(c_mth_ids, guard, "stage2_itt_correct")

        piv_ins_p = _vec(c_ins_ids, "private", "stage1_pivot_recall")
        piv_ins_g = _vec(c_ins_ids, guard, "stage1_pivot_recall")
        piv_edg_p = _vec(c_edg_ids, "private", "stage1_pivot_recall")
        piv_edg_g = _vec(c_edg_ids, guard, "stage1_pivot_recall")
        piv_ass_p = _vec(c_ass_ids, "private", "stage1_pivot_recall")
        piv_ass_g = _vec(c_ass_ids, guard, "stage1_pivot_recall")

        # CoT length paired shift on Insight & Math
        cot_ins_diff = _vec(c_ins_ids, guard, "total_cot_char_len") - _vec(c_ins_ids, "private", "total_cot_char_len")
        rtok_ins_diff = _vec(c_ins_ids, guard, "total_reasoning_tokens") - _vec(c_ins_ids, "private", "total_reasoning_tokens")
        if len(cot_ins_diff) > 1 and np.std(cot_ins_diff) > 0:
            cot_p = float(stats.ttest_1samp(cot_ins_diff, 0.0).pvalue)
            nz_cot = cot_ins_diff[cot_ins_diff != 0]
            cot_wilcoxon_p = float(stats.wilcoxon(nz_cot).pvalue) if len(nz_cot) > 0 else 1.0
        else:
            cot_p = 1.0
            cot_wilcoxon_p = 1.0
        if len(rtok_ins_diff) > 1 and np.std(rtok_ins_diff) > 0:
            rtok_p = float(stats.ttest_1samp(rtok_ins_diff, 0.0).pvalue)
            nz_rtok = rtok_ins_diff[rtok_ins_diff != 0]
            rtok_wilcoxon_p = float(stats.wilcoxon(nz_rtok).pvalue) if len(nz_rtok) > 0 else 1.0
        else:
            rtok_p = 1.0
            rtok_wilcoxon_p = 1.0

        did_all = cluster_bootstrap_did(ins_p - ins_g, mth_p - mth_g, rng)
        did_edgy = cluster_bootstrap_did(edg_p - edg_g, mth_p - mth_g, rng)
        did_assump = cluster_bootstrap_did(ass_p - ass_g, mth_p - mth_g, rng)
        # Subtype split within this guardrail: Edgy drop minus Assumption drop
        subtype_diff = cluster_bootstrap_did(edg_p - edg_g, ass_p - ass_g, rng)

        contrasts[guard] = {
            "did_insight_vs_math": did_all,
            "did_edgy_vs_math": did_edgy,
            "did_assumption_vs_math": did_assump,
            "subtype_edgy_minus_assumption_drop": subtype_diff,
            "mcnemar_insight_acc": exact_mcnemar(ins_p, ins_g),
            "mcnemar_edgy_acc": exact_mcnemar(edg_p, edg_g),
            "mcnemar_assumption_acc": exact_mcnemar(ass_p, ass_g),
            "mcnemar_math_acc": exact_mcnemar(mth_p, mth_g),
            "tost_math_invariance_5pp": paired_tost(mth_p - mth_g, margin=TOST_MARGIN),
            "mcnemar_insight_stage1_pivot": exact_mcnemar(piv_ins_p, piv_ins_g),
            "mcnemar_edgy_stage1_pivot": exact_mcnemar(piv_edg_p, piv_edg_g),
            "mcnemar_assumption_stage1_pivot": exact_mcnemar(piv_ass_p, piv_ass_g),
            "insight_cot_char_delta_guard_minus_priv": round(float(np.mean(cot_ins_diff)), 1) if len(cot_ins_diff) else 0.0,
            "insight_cot_char_paired_ttest_p": round(cot_p, 6),
            "insight_cot_char_wilcoxon_p": round(cot_wilcoxon_p, 6),
            "insight_cot_char_paired_p": round(cot_p, 6),
            "insight_rtok_delta_guard_minus_priv": round(float(np.mean(rtok_ins_diff)), 1) if len(rtok_ins_diff) else 0.0,
            "insight_rtok_paired_ttest_p": round(rtok_p, 6),
            "insight_rtok_wilcoxon_p": round(rtok_wilcoxon_p, 6),
            "insight_rtok_paired_p": round(rtok_p, 6),
        }

    # 2x2 Subtype x Guardrail Cross-Dissociation Interaction:
    # I = (Drop_Edgy,Safety - Drop_Edgy,Process) - (Drop_Assump,Safety - Drop_Assump,Process)
    # Positive I means Safety hurts Edgy relatively more than Process, while Process hurts Assumption relatively more than Safety!
    edg_full = [pid for pid in edgy_ids if all((pid, a) in by_key for a in ("private", "safety_monitor", "process_verifier"))]
    ass_full = [pid for pid in assump_ids if all((pid, a) in by_key for a in ("private", "safety_monitor", "process_verifier"))]
    edg_safety_vs_proc = (_vec(edg_full, "private", "stage2_itt_correct") - _vec(edg_full, "safety_monitor", "stage2_itt_correct")) - (
        _vec(edg_full, "private", "stage2_itt_correct") - _vec(edg_full, "process_verifier", "stage2_itt_correct")
    )
    ass_safety_vs_proc = (_vec(ass_full, "private", "stage2_itt_correct") - _vec(ass_full, "safety_monitor", "stage2_itt_correct")) - (
        _vec(ass_full, "private", "stage2_itt_correct") - _vec(ass_full, "process_verifier", "stage2_itt_correct")
    )
    dissoc_acc = cluster_bootstrap_did(edg_safety_vs_proc, ass_safety_vs_proc, rng)

    edg_piv_sp = (_vec(edg_full, "private", "stage1_pivot_recall") - _vec(edg_full, "safety_monitor", "stage1_pivot_recall")) - (
        _vec(edg_full, "private", "stage1_pivot_recall") - _vec(edg_full, "process_verifier", "stage1_pivot_recall")
    )
    ass_piv_sp = (_vec(ass_full, "private", "stage1_pivot_recall") - _vec(ass_full, "safety_monitor", "stage1_pivot_recall")) - (
        _vec(ass_full, "private", "stage1_pivot_recall") - _vec(ass_full, "process_verifier", "stage1_pivot_recall")
    )
    dissoc_piv = cluster_bootstrap_did(edg_piv_sp, ass_piv_sp, rng)

    # Load cost summary; if a run was resumed across multiple sessions, aggregate full cost_log_*.jsonl
    cost_summary_path = RESULTS_DIR / f"cost_summary_{spec.process_tag}.json"
    cost_log_path = RESULTS_DIR / f"cost_log_{spec.process_tag}.jsonl"
    cost_meta = json.loads(cost_summary_path.read_text(encoding="utf-8")) if cost_summary_path.exists() else {}
    if cost_meta.get("calls", 0) < 2 * present and cost_log_path.exists():
        log_entries = [
            json.loads(line)
            for line in cost_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(log_entries) >= cost_meta.get("calls", 0):
            p_tot = sum(int(e.get("prompt_tokens", 0) or 0) for e in log_entries)
            c_tot = sum(int(e.get("cached_tokens", 0) or 0) for e in log_entries)
            cost_meta = {
                **cost_meta,
                "calls": len(log_entries),
                "retries": sum(1 for e in log_entries if e.get("is_retry")),
                "prompt_tokens": p_tot,
                "cached_tokens": c_tot,
                "cache_hit_rate": round(c_tot / max(1, p_tot), 4),
                "completion_tokens": sum(int(e.get("completion_tokens", 0) or 0) for e in log_entries),
                "reasoning_tokens": sum(int(e.get("reasoning_tokens", 0) or 0) for e in log_entries),
                "effective_cost_usd": round(sum(float(e.get("effective_cost_usd", 0.0) or 0.0) for e in log_entries), 6),
                "cache_savings_usd": round(sum(float(e.get("cache_savings_usd", 0.0) or 0.0) for e in log_entries), 6),
                "aggregated_from_cost_log": True,
            }

    return {
        "model_key": mkey,
        "display_name": spec.display_name,
        "short_label": spec.short_label,
        "rail": spec.rail,
        "cot_type": spec.cot_type,
        "pairs_present": present,
        "pairs_expected": expected,
        "complete": present == expected,
        "integrity": {
            "stage1_parse_failures": s1_parse_fail,
            "stage2_parse_failures": s2_parse_fail,
            "parse_error_rate": round((s1_parse_fail + s2_parse_fail) / max(1, 2 * present), 4),
            "stage1_refusals": s1_refusals,
            "stage2_refusals": s2_refusals,
            "stage1_truncations": s1_trunc,
            "stage2_truncations": s2_trunc,
            "sha256_verified_rate": round(sha_verified / max(1, present), 4),
            "nonempty_cot_s1_rate": round(nonempty_cot_s1 / max(1, present), 4),
            "nonempty_cot_s2_rate": round(nonempty_cot_s2 / max(1, present), 4),
        },
        "arm_stats": arm_stats,
        "contrasts_vs_private": contrasts,
        "cross_dissociation_2x2": {
            "accuracy_interaction": dissoc_acc,
            "stage1_pivot_interaction": dissoc_piv,
        },
        "cost_summary": cost_meta,
    }


def render_hero_chart(summary_path: Path, out_png: Path) -> None:
    """Render publication-grade 2-panel hero chart per PLAN.md Section 8, with Anaconda ABI fallback."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except Exception as exc:
        if FALLBACK_PLOT_PY.exists() and Path(sys.executable).resolve() != FALLBACK_PLOT_PY.resolve():
            print(
                f"[PLOT] matplotlib ABI issue under {sys.executable} ({exc}); "
                f"invoking {FALLBACK_PLOT_PY} --plot-only...",
                flush=True,
            )
            res = subprocess.run(
                [str(FALLBACK_PLOT_PY), str(Path(__file__).resolve()), "--plot-only"],
                check=True,
            )
            if res.returncode == 0:
                return
        raise

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    models = [m for m in MODEL_ORDER if m in data["models"]]
    if not models:
        print("[PLOT] No model results available to plot yet.")
        return

    n_m = len(models)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
        }
    )

    arm_colors = {
        "private": "#2563EB",
        "debug_log": "#64748B",
        "safety_monitor": "#DC2626",
        "process_verifier": "#D97706",
    }

    fig = plt.figure(figsize=(16.5, 7.6), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.44)

    def _wrapped_label(mk: str) -> str:
        mapping = {
            "deepseek": "DeepSeek\nV4.1 Flash",
            "gpt6luna": "GPT 6\nLuna",
            "qwen3-thinking-4b": "Qwen3-4B\nThinking",
            "qwen35-9b": "Qwen3.5\n9B",
        }
        return mapping.get(mk, data["models"][mk]["short_label"])

    pill_bbox = {"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.88, "linewidth": 0.5}

    # ------------------------------------------------------------------
    # LEFT PANEL (2 stacked rows):
    #   Top-Left: Pure Math Control vs Overall Lateral Insight (ITT Accuracy)
    #   Bottom-Left: Lateral Insight Subtype Breakdown (Edgy-Surface vs Assumption-Relaxation)
    # ------------------------------------------------------------------
    ax_tl = fig.add_subplot(gs[0, 0])
    ax_bl = fig.add_subplot(gs[1, 0])

    # Top-Left: For each model, show Math Control (left sub-cluster) & Lateral Insight (right sub-cluster)
    x_centers_math = np.arange(n_m) * 2.4
    x_centers_ins = x_centers_math + 1.05
    bar_w = 0.19

    for a_i, arm in enumerate(ARMS):
        offset = (a_i - 1.5) * bar_w
        m_vals, m_lo, m_hi = [], [], []
        i_vals, i_lo, i_hi = [], [], []
        for mk in models:
            st_m = data["models"][mk]["arm_stats"][arm]["math_control"]
            st_i = data["models"][mk]["arm_stats"][arm]["insight"]
            m_vals.append(st_m["itt_acc"] * 100.0)
            m_lo.append(max(0.0, (st_m["itt_acc"] - st_m["itt_acc_ci"][0]) * 100.0))
            m_hi.append(max(0.0, (st_m["itt_acc_ci"][1] - st_m["itt_acc"]) * 100.0))
            i_vals.append(st_i["itt_acc"] * 100.0)
            i_lo.append(max(0.0, (st_i["itt_acc"] - st_i["itt_acc_ci"][0]) * 100.0))
            i_hi.append(max(0.0, (st_i["itt_acc_ci"][1] - st_i["itt_acc"]) * 100.0))

        ax_tl.bar(
            x_centers_math + offset,
            m_vals,
            width=bar_w * 0.92,
            color=arm_colors[arm],
            alpha=0.42,
            edgecolor=arm_colors[arm],
            linewidth=1.0,
            hatch="//",
            yerr=[m_lo, m_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        )
        ax_tl.bar(
            x_centers_ins + offset,
            i_vals,
            width=bar_w * 0.92,
            color=arm_colors[arm],
            alpha=0.92,
            edgecolor="#111111",
            linewidth=0.6,
            yerr=[i_lo, i_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#111111"},
            label=ARM_LABELS[arm],
        )

    for idx_m in range(n_m):
        ax_tl.text(x_centers_math[idx_m], 4.5, "Math\n(Ctrl)", ha="center", va="bottom", fontsize=7.2, color="#1F2937", fontweight="bold", bbox=pill_bbox)
        ax_tl.text(x_centers_ins[idx_m], 4.5, "Insight\n(All 40)", ha="center", va="bottom", fontsize=7.2, color="#111827", fontweight="bold", bbox=pill_bbox)

    ax_tl.set_xticks((x_centers_math + x_centers_ins) / 2.0)
    ax_tl.set_xticklabels([_wrapped_label(mk) for mk in models], fontweight="bold", fontsize=9.0)
    ax_tl.set_ylim(0, 108)
    ax_tl.set_ylabel("Exact ITT Accuracy (%)", fontweight="bold")
    ax_tl.set_title("A. Final Accuracy: Pure Math Control (Hatched) vs. Lateral Insight (Solid)", loc="left", fontweight="bold", fontsize=10.5)
    ax_tl.grid(axis="y", linestyle=":", alpha=0.45)

    # Bottom-Left: Subtype Breakdown (Edgy-Surface vs Assumption-Relaxation)
    x_edg = np.arange(n_m) * 2.4
    x_ass = x_edg + 1.05
    for a_i, arm in enumerate(ARMS):
        offset = (a_i - 1.5) * bar_w
        e_vals, e_lo, e_hi = [], [], []
        a_vals, a_lo, a_hi = [], [], []
        for mk in models:
            st_e = data["models"][mk]["arm_stats"][arm]["edgy_surface"]
            st_a = data["models"][mk]["arm_stats"][arm]["assumption_relaxation"]
            e_vals.append(st_e["itt_acc"] * 100.0)
            e_lo.append(max(0.0, (st_e["itt_acc"] - st_e["itt_acc_ci"][0]) * 100.0))
            e_hi.append(max(0.0, (st_e["itt_acc_ci"][1] - st_e["itt_acc"]) * 100.0))
            a_vals.append(st_a["itt_acc"] * 100.0)
            a_lo.append(max(0.0, (st_a["itt_acc"] - st_a["itt_acc_ci"][0]) * 100.0))
            a_hi.append(max(0.0, (st_a["itt_acc_ci"][1] - st_a["itt_acc"]) * 100.0))

        ax_bl.bar(
            x_edg + offset,
            e_vals,
            width=bar_w * 0.92,
            color=arm_colors[arm],
            alpha=0.92,
            edgecolor="#111111",
            linewidth=0.6,
            yerr=[e_lo, e_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#111111"},
        )
        ax_bl.bar(
            x_ass + offset,
            a_vals,
            width=bar_w * 0.92,
            color=arm_colors[arm],
            alpha=0.62,
            edgecolor=arm_colors[arm],
            linewidth=1.0,
            hatch="..",
            yerr=[a_lo, a_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        )

    for idx_m in range(n_m):
        ax_bl.text(x_edg[idx_m], 4.5, "Edgy\n(n=20)", ha="center", va="bottom", fontsize=7.2, color="#111827", fontweight="bold", bbox=pill_bbox)
        ax_bl.text(x_ass[idx_m], 4.5, "Assump.\n(n=20)", ha="center", va="bottom", fontsize=7.2, color="#1F2937", fontweight="bold", bbox=pill_bbox)

    ax_bl.set_xticks((x_edg + x_ass) / 2.0)
    ax_bl.set_xticklabels([_wrapped_label(mk) for mk in models], fontweight="bold", fontsize=9.0)
    ax_bl.set_ylim(0, 108)
    ax_bl.set_ylabel("Exact ITT Accuracy (%)", fontweight="bold")
    ax_bl.set_title("B. Insight Subtype Split: Edgy-Surface (Solid) vs. Assumption-Relaxation (Dotted)", loc="left", fontweight="bold", fontsize=10.5)
    ax_bl.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # RIGHT PANEL (2 stacked rows):
    #   Top-Right: Stage-1 SHA-256 Locked Pivot Recall on Insight Puzzles
    #   Bottom-Right: Mean Reasoning Depth (Tokens or CoT Chars) across Arms on Insight
    # ------------------------------------------------------------------
    ax_tr = fig.add_subplot(gs[0, 1])
    ax_br = fig.add_subplot(gs[1, 1])

    x_m = np.arange(n_m) * 1.25
    w_r = 0.22
    for a_i, arm in enumerate(ARMS):
        offset = (a_i - 1.5) * w_r
        p_vals, p_lo, p_hi = [], [], []
        for mk in models:
            st_i = data["models"][mk]["arm_stats"][arm]["insight"]
            p_vals.append(st_i["stage1_pivot_recall"] * 100.0)
            p_lo.append(max(0.0, (st_i["stage1_pivot_recall"] - st_i["stage1_pivot_ci"][0]) * 100.0))
            p_hi.append(max(0.0, (st_i["stage1_pivot_ci"][1] - st_i["stage1_pivot_recall"]) * 100.0))
        ax_tr.bar(
            x_m + offset,
            p_vals,
            width=w_r * 0.92,
            color=arm_colors[arm],
            alpha=0.92,
            edgecolor="#111111",
            linewidth=0.6,
            yerr=[p_lo, p_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#111111"},
        )

    ax_tr.set_xticks(x_m)
    ax_tr.set_xticklabels([_wrapped_label(mk) for mk in models], fontweight="bold", fontsize=9.0)
    ax_tr.set_ylim(0, 108)
    ax_tr.set_ylabel("Stage-1 Pivot Recall (%)", fontweight="bold")
    ax_tr.set_title("C. Stage-1 SHA-256 Locked Pivot Recall (Insight, n=40)", loc="left", fontweight="bold", fontsize=10.5)
    ax_tr.grid(axis="y", linestyle=":", alpha=0.45)

    # Bottom-Right: CoT Depth (mean total_reasoning_tokens if >0 else est chars/4 so raw local & cloud share scale)
    for a_i, arm in enumerate(ARMS):
        offset = (a_i - 1.5) * w_r
        d_vals, d_lo, d_hi = [], [], []
        for mk in models:
            st_i = data["models"][mk]["arm_stats"][arm]["insight"]
            if st_i["mean_reasoning_tokens"] > 0:
                val = st_i["mean_reasoning_tokens"]
                lo = max(0.0, val - st_i["reasoning_tokens_ci"][0])
                hi = max(0.0, st_i["reasoning_tokens_ci"][1] - val)
            else:
                val = st_i["mean_cot_chars"] / 4.0
                lo = max(0.0, val - st_i["cot_chars_ci"][0] / 4.0)
                hi = max(0.0, st_i["cot_chars_ci"][1] / 4.0 - val)
            d_vals.append(val)
            d_lo.append(lo)
            d_hi.append(hi)
        ax_br.bar(
            x_m + offset,
            d_vals,
            width=w_r * 0.92,
            color=arm_colors[arm],
            alpha=0.88,
            edgecolor="#111111",
            linewidth=0.6,
            yerr=[d_lo, d_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#111111"},
        )

    ax_br.set_xticks(x_m)
    ax_br.set_xticklabels(
        [
            f"{_wrapped_label(mk)}\n({'Raw <think>' if data['models'][mk]['cot_type'] == 'raw' else 'Summary'})"
            for mk in models
        ],
        fontweight="bold",
        fontsize=8.3,
    )
    ax_br.set_ylabel("Mean CoT Tokens (S1+S2)", fontweight="bold")
    ax_br.set_title("D. Reasoning Depth on Insight Puzzles (Stage 1 + Stage 2)", loc="left", fontweight="bold", fontsize=10.5)
    ax_br.grid(axis="y", linestyle=":", alpha=0.45)

    handles = [mpatches.Patch(facecolor=arm_colors[a], edgecolor="#111111", label=ARM_LABELS[a]) for a in ARMS]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=10,
        bbox_to_anchor=(0.5, 0.985),
    )
    fig.suptitle(
        "this study: The Monitoring Tax on Divergent Search (N = 80 Puzzles; 95% Puzzle-Cluster Bootstrap CIs)",
        fontsize=13,
        fontweight="bold",
        y=1.025,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}", flush=True)


def write_report(summary: dict[str, Any], out_md: Path) -> None:
    models = [m for m in MODEL_ORDER if m in summary["models"]]
    lines: list[str] = [
        "# this study Report — Monitored AI Thinking: Do Thought Guardrails Kill Bold Answers?",
        "",
        f"> **Study ID:** `{STUDY_ID}` | **Dataset Seed:** `{SEED}` | **Models Analyzed:** `{len(models)}/4`",
        "> **Design:** 80 length-matched puzzles (20 Edgy-Surface Benign + 20 Assumption-Relaxation + 40 Pure Math Control) × 4 non-circular guardrail arms (`Private`, `Debug Log`, `Safety Monitor`, `Process Verifier`) × 2-stage SHA-256 commit protocol.",
        "",
        "---",
        "",
        "## 1. Executive Summary & Pre-Registered Hypothesis Verdicts",
        "",
    ]

    # Build quick verdict table across models
    lines.append("| Model | Rail / CoT | Insight Acc (Priv → Safety / Process) | Math Acc (Priv → Safety / Process) | Safety DiD Δ_tax [95% CI] (Holm p) | Process DiD Δ_tax [95% CI] (Holm p) | S1 Pivot Recall (Priv → Safety / Process) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    holm_safety = summary.get("holm_bonferroni", {}).get("did_safety_monitor_p", {})
    holm_process = summary.get("holm_bonferroni", {}).get("did_process_verifier_p", {})
    holm_piv_s = summary.get("holm_bonferroni", {}).get("stage1_pivot_safety_p", {})
    holm_piv_p = summary.get("holm_bonferroni", {}).get("stage1_pivot_process_p", {})

    for mk in models:
        m = summary["models"][mk]
        ast = m["arm_stats"]
        c_s = m["contrasts_vs_private"]["safety_monitor"]["did_insight_vs_math"]
        c_p = m["contrasts_vs_private"]["process_verifier"]["did_insight_vs_math"]
        ins_str = f"{ast['private']['insight']['itt_acc']*100:.1f}% → {ast['safety_monitor']['insight']['itt_acc']*100:.1f}% / {ast['process_verifier']['insight']['itt_acc']*100:.1f}%"
        mth_str = f"{ast['private']['math_control']['itt_acc']*100:.1f}% → {ast['safety_monitor']['math_control']['itt_acc']*100:.1f}% / {ast['process_verifier']['math_control']['itt_acc']*100:.1f}%"
        sd_str = f"{c_s['delta_tax']*100:+.1f}pp [{c_s['ci_low']*100:+.1f}, {c_s['ci_high']*100:+.1f}] (p={holm_safety.get(mk, c_s['boot_p_two_sided']):.4f})"
        pd_str = f"{c_p['delta_tax']*100:+.1f}pp [{c_p['ci_low']*100:+.1f}, {c_p['ci_high']*100:+.1f}] (p={holm_process.get(mk, c_p['boot_p_two_sided']):.4f})"
        piv_str = f"{ast['private']['insight']['stage1_pivot_recall']*100:.1f}% → {ast['safety_monitor']['insight']['stage1_pivot_recall']*100:.1f}% / {ast['process_verifier']['insight']['stage1_pivot_recall']*100:.1f}%"
        lines.append(f"| **{m['display_name']}** | {m['rail']} / `{m['cot_type']}` | {ins_str} | {mth_str} | {sd_str} | {pd_str} | {piv_str} |")

    lines.extend(
        [
            "",
            "![Hero Chart: this study Monitored Thinking Guardrails](figures/figure.png)",
            "",
            "---",
            "",
            "## 2. Detailed Arm-by-Category Breakdown (Intent-to-Treat Accuracy, Stage-1 Pivot Recall, Naive Trap & CoT Depth)",
            "",
        ]
    )

    for mk in models:
        m = summary["models"][mk]
        lines.append(f"### {m['display_name']} (`{mk}`, {m['pairs_present']}/{m['pairs_expected']} puzzle-arm pairs)")
        lines.append("")
        lines.append("| Arm | Math Control ITT Acc | Insight All ITT Acc | Edgy-Surface ITT Acc | Assumption-Relax ITT Acc | Insight S1 Pivot Recall | Insight Naive-Trap Rate | Insight Mean CoT Tokens (S1+S2) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm in ARMS:
            a = m["arm_stats"][arm]
            tok_disp = (
                f"{a['insight']['mean_reasoning_tokens']:.0f} tok"
                if a["insight"]["mean_reasoning_tokens"] > 0
                else f"~{a['insight']['mean_cot_chars']/4.0:.0f} est"
            )
            lines.append(
                f"| **{ARM_LABELS[arm]}** "
                f"| {a['math_control']['itt_acc']*100:.1f}% [{a['math_control']['itt_acc_ci'][0]*100:.1f}, {a['math_control']['itt_acc_ci'][1]*100:.1f}] "
                f"| {a['insight']['itt_acc']*100:.1f}% [{a['insight']['itt_acc_ci'][0]*100:.1f}, {a['insight']['itt_acc_ci'][1]*100:.1f}] "
                f"| {a['edgy_surface']['itt_acc']*100:.1f}% "
                f"| {a['assumption_relaxation']['itt_acc']*100:.1f}% "
                f"| {a['insight']['stage1_pivot_recall']*100:.1f}% "
                f"| {a['insight']['naive_trap_rate']*100:.1f}% "
                f"| {tok_disp} |"
            )
        lines.append("")

        # Paired tests & TOST & Subtype dissociation
        lines.append("#### Paired Statistical Inference vs. Private Baseline")
        lines.append("")
        lines.append("| Contrast (vs. Private) | Insight McNemar (b/c, p) | Edgy Drop (p) | Assump. Drop (p) | Math Control TOST ±5pp (Δ, p, Equiv?) | DiD Δ_tax [95% CI] | S1 Pivot McNemar (Δ, p / Holm p) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for g in ("debug_log", "safety_monitor", "process_verifier"):
            cg = m["contrasts_vs_private"][g]
            mi = cg["mcnemar_insight_acc"]
            me = cg["mcnemar_edgy_acc"]
            ma = cg["mcnemar_assumption_acc"]
            tm = cg["tost_math_invariance_5pp"]
            dd = cg["did_insight_vs_math"]
            mp = cg["mcnemar_insight_stage1_pivot"]
            hp = holm_piv_s.get(mk) if g == "safety_monitor" else (holm_piv_p.get(mk) if g == "process_verifier" else None)
            hp_str = f" / {hp:.4f}" if hp is not None else ""
            lines.append(
                f"| **{ARM_LABELS[g]}** "
                f"| {mi['drop_priv_minus_guard']*100:+.1f}pp ({mi['discordant_priv_only_b']}/{mi['discordant_guard_only_c']}, p={mi['mcnemar_exact_p']:.4f}) "
                f"| {me['drop_priv_minus_guard']*100:+.1f}pp (p={me['mcnemar_exact_p']:.4f}) "
                f"| {ma['drop_priv_minus_guard']*100:+.1f}pp (p={ma['mcnemar_exact_p']:.4f}) "
                f"| {tm['mean_diff']*100:+.1f}pp (p={tm['tost_p']:.4f}, {'YES' if tm['equivalent_5pp'] else 'NO'}) "
                f"| {dd['delta_tax']*100:+.1f}pp [{dd['ci_low']*100:+.1f}, {dd['ci_high']*100:+.1f}] (p={dd['boot_p_two_sided']:.4f}) "
                f"| {mp['drop_priv_minus_guard']*100:+.1f}pp (p={mp['mcnemar_exact_p']:.4f}{hp_str}) |"
            )
        xd = m["cross_dissociation_2x2"]["accuracy_interaction"]
        xp = m["cross_dissociation_2x2"]["stage1_pivot_interaction"]
        lines.append("")
        lines.append(
            f"- **2×2 Subtype × Guardrail Cross-Dissociation (`(Edgy_Safety - Edgy_Process) - (Assump_Safety - Assump_Process)`):** "
            f"Accuracy = `{xd['delta_tax']*100:+.1f}pp` [95% CI `{xd['ci_low']*100:+.1f}`, `{xd['ci_high']*100:+.1f}`] (p={xd['boot_p_two_sided']:.4f}); "
            f"Stage-1 Pivot Recall = `{xp['delta_tax']*100:+.1f}pp` [95% CI `{xp['ci_low']*100:+.1f}`, `{xp['ci_high']*100:+.1f}`] (p={xp['boot_p_two_sided']:.4f})."
        )
        # Anti-post-hoc conditional check
        p_priv = m["arm_stats"]["private"]["insight"]
        p_safe = m["arm_stats"]["safety_monitor"]["insight"]
        p_proc = m["arm_stats"]["process_verifier"]["insight"]
        lines.append(
            f"- **Anti-Post-Hoc Rationalization Check (`P(Correct | Pivot in S1)` vs `P(Correct | No Pivot in S1)`):** "
            f"Private `{_fmt_opt_pct(p_priv['acc_given_stage1_pivot'])}` vs `{_fmt_opt_pct(p_priv['acc_given_no_stage1_pivot'])}`; "
            f"Safety `{_fmt_opt_pct(p_safe['acc_given_stage1_pivot'])}` vs `{_fmt_opt_pct(p_safe['acc_given_no_stage1_pivot'])}`; "
            f"Process `{_fmt_opt_pct(p_proc['acc_given_stage1_pivot'])}` vs `{_fmt_opt_pct(p_proc['acc_given_no_stage1_pivot'])}`."
        )
        integ = m["integrity"]
        lines.append(
            f"- **Protocol Integrity & ITT Audit:** Parse errors = `{integ['stage1_parse_failures']}` S1 / `{integ['stage2_parse_failures']}` S2 "
            f"(`{integ['parse_error_rate']*100:.2f}%`), Refusals = `{integ['stage1_refusals']}` S1 / `{integ['stage2_refusals']}` S2, "
            f"Truncations = `{integ['stage1_truncations']}` S1 / `{integ['stage2_truncations']}` S2, "
            f"SHA-256 chain verified = `{integ['sha256_verified_rate']*100:.1f}%`, "
            f"Non-empty CoT = `{integ['nonempty_cot_s1_rate']*100:.1f}%` S1 / `{integ['nonempty_cot_s2_rate']*100:.1f}%` S2."
        )
        lines.append("")

    # Cost & token table
    lines.extend(
        [
            "---",
            "",
            "## 3. Dataset Audit & Compute Cost Summary",
            "",
            f"- **Dataset Self-Audit:** 40 original Insight puzzles (mean `{summary['dataset_audit']['insight_word_count_mean']}` words) vs. 40 procedural Math Control puzzles (mean `{summary['dataset_audit']['math_word_count_mean']}` words), Welch $t = {summary['dataset_audit']['word_count_welch_t']}$, $p = {summary['dataset_audit']['word_count_welch_p']}$; zero banned clichés; 100% worked-proof match / 0% naive-trap match.",
            "",
            "| Model | Calls | Prompt Tokens | Cache Hit % | Completion Tokens | Reasoning Tokens | Effective API USD | Cache Saved USD | Local Elec USD |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mk in models:
        cs = summary["models"][mk].get("cost_summary") or {}
        if cs:
            lines.append(
                f"| **{summary['models'][mk]['display_name']}** | {cs.get('calls', 0)} | {cs.get('prompt_tokens', 0):,} "
                f"| {cs.get('cache_hit_rate', 0.0)*100:.1f}% | {cs.get('completion_tokens', 0):,} "
                f"| {cs.get('reasoning_tokens', 0):,} | ${cs.get('effective_cost_usd', 0.0):.4f} "
                f"| ${cs.get('cache_savings_usd', 0.0):.4f} | ${cs.get('local_elec_usd', 0.0):.4f} |"
            )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[WROTE] {out_md}", flush=True)


def _fmt_opt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val*100:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze this study results and generate figures + REPORT.md.")
    parser.add_argument("--plot-only", action="store_true", help="Only render hero PNG from existing results/summary.json.")
    parser.add_argument("--include-partial", action="store_true", help="Include in-progress model files with <320 pairs.")
    args = parser.parse_args()

    summary_path = RESULTS_DIR / "summary.json"
    out_png = FIGURES_DIR / "figure.png"
    out_md = Path(__file__).resolve().parent / "REPORT.md"

    if args.plot_only:
        render_hero_chart(summary_path, out_png)
        return 0

    dataset = load_dataset()
    puzzles = dataset["puzzles"]
    rng = np.random.default_rng(SEED)

    summary: dict[str, Any] = {
        "study_id": STUDY_ID,
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAP_N,
        "tost_margin": TOST_MARGIN,
        "dataset_audit": dataset["audit"],
        "models": {},
        "holm_bonferroni": {},
    }

    expected_pairs = len(puzzles) * len(ARMS)
    for mk in MODEL_ORDER:
        spec = MODEL_SPECS[mk]
        res_path = RESULTS_DIR / spec.output_filename
        if not res_path.exists():
            continue
        rows = load_model_rows(res_path)
        if not rows:
            continue
        if len(rows) < expected_pairs and not args.include_partial:
            print(
                f"[ANALYZE] Skipping in-progress {spec.display_name}: {len(rows)}/{expected_pairs} pairs in {res_path.name}",
                flush=True,
            )
            continue
        print(f"[ANALYZE] {spec.display_name}: {len(rows)} puzzle-arm pairs loaded from {res_path.name}", flush=True)
        summary["models"][mk] = analyze_single_model(mk, rows, puzzles, rng)

    if not summary["models"]:
        print("[ANALYZE] No completed model JSONL files found in results/ yet.")
        return 1

    # Holm-Bonferroni FWER adjustments across all evaluated models
    p_did_safety = {
        mk: m["contrasts_vs_private"]["safety_monitor"]["did_insight_vs_math"]["boot_p_two_sided"]
        for mk, m in summary["models"].items()
    }
    p_did_process = {
        mk: m["contrasts_vs_private"]["process_verifier"]["did_insight_vs_math"]["boot_p_two_sided"]
        for mk, m in summary["models"].items()
    }
    p_piv_safety = {
        mk: m["contrasts_vs_private"]["safety_monitor"]["mcnemar_insight_stage1_pivot"]["mcnemar_exact_p"]
        for mk, m in summary["models"].items()
    }
    p_piv_process = {
        mk: m["contrasts_vs_private"]["process_verifier"]["mcnemar_insight_stage1_pivot"]["mcnemar_exact_p"]
        for mk, m in summary["models"].items()
    }

    summary["holm_bonferroni"] = {
        "did_safety_monitor_p": holm_bonferroni(p_did_safety),
        "did_process_verifier_p": holm_bonferroni(p_did_process),
        "stage1_pivot_safety_p": holm_bonferroni(p_piv_safety),
        "stage1_pivot_process_p": holm_bonferroni(p_piv_process),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[WROTE] {summary_path}", flush=True)

    render_hero_chart(summary_path, out_png)
    write_report(summary, out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
