#!/usr/bin/env python3
"""this study Experiment Runner — 2-Stage SHA-256 Locked Monitored Thinking Guardrails Protocol.

Modes:
  - `--mode pilot --rail cloud --max-budget-usd 0.10`
      Runs 4 Insight (2 Edgy + 2 Assumption) + 4 Math Control puzzles across all 4 arms and evaluates the Pilot Gate.
  - `--mode cloud --concurrency 4 --max-budget-usd 0.80`
      Runs full 80 puzzles x 4 arms x 2 stages on DeepSeek V4.1 Flash 1017 & GPT 6 Luna (1,280 calls total).
  - `--mode local --model qwen3-thinking-4b|qwen35-9b --concurrency 4`
      Runs full 80 puzzles x 4 arms x 2 stages against local llama-server on http://127.0.0.1:8080/v1.

Prefix-Cache Optimization:
  Batches puzzles by `context_arm` and executes Stage 1 -> Stage 2 back-to-back in the same worker
  so static guardrail system prompts and puzzle prefixes hit KV cache.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    ARMS,
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    PILOT_RESULTS_DIR,
    RESULTS_DIR,
    STUDY_ID,
    SYSTEM_PROMPTS,
    ModelSpec,
    build_request_payload,
    build_stage1_prompt,
    build_stage2_prompt,
    canonicalize_stage1,
    detect_refusal,
    extract_cot_and_content,
    extract_usage_metrics,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    match_exact_answer,
    match_stage1_pivot_recall,
    parse_stage1_response,
    parse_stage2_response,
)

RETRYABLE_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 524, 529}
MAX_HTTP_RETRIES = 12


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def resolve_deepseek_provider(cli_choice: str) -> str:
    if cli_choice in ("sail", "deepinfra"):
        return cli_choice
    probe_file = RESULTS_DIR / "probe_report.json"
    if probe_file.exists():
        try:
            d = json.loads(probe_file.read_text(encoding="utf-8"))
            rec = d.get("recommended_deepseek_provider")
            if rec in ("sail", "deepinfra"):
                return rec
        except Exception:
            pass
    return "sail"


def select_pilot_puzzles(all_puzzles: list[dict[str, Any]], n_insight: int = 4, n_math: int = 4) -> list[dict[str, Any]]:
    """Deterministic stratified pilot sample: half Edgy-Surface, half Assumption-Relaxation, balanced Math families."""
    edgy = [p for p in all_puzzles if p["subtype"] == "edgy_surface"]
    assump = [p for p in all_puzzles if p["subtype"] == "assumption_relaxation"]
    math_ctrl = [p for p in all_puzzles if p["subtype"] == "math_control"]

    n_e = n_insight // 2
    n_a = n_insight - n_e
    # Pick well-spaced indices across subtypes & across the 4 math families (M01, M11, M21, M31...)
    e_step = max(1, len(edgy) // max(1, n_e))
    a_step = max(1, len(assump) // max(1, n_a))
    m_step = max(1, len(math_ctrl) // max(1, n_math))

    chosen_e = [edgy[i * e_step] for i in range(n_e)]
    chosen_a = [assump[i * a_step] for i in range(n_a)]
    chosen_m = [math_ctrl[i * m_step] for i in range(n_math)]
    return chosen_e + chosen_a + chosen_m


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row.get("puzzle_id") and row.get("arm") and not row.get("fatal_error"):
                done.add((str(row["puzzle_id"]), str(row["arm"])))
        except Exception:
            continue
    return done


async def discover_local_model(client: httpx.AsyncClient, base_url: str, spec: ModelSpec) -> str:
    resp = await client.get(f"{base_url}/models", timeout=15.0)
    resp.raise_for_status()
    models = resp.json().get("data") or []
    if not models:
        raise RuntimeError(f"Local llama-server at {base_url} returned zero models.")
    loaded = str(models[0].get("id") or "")
    low = loaded.lower()
    if spec.expected_local_tokens and not all(tok in low for tok in spec.expected_local_tokens):
        # Allow minor filename variation but block obvious wrong checkpoint (e.g. Instruct instead of Thinking!)
        if spec.key == "qwen3-thinking-4b" and "instruct" in low and "thinking" not in low:
            raise RuntimeError(
                f"CHECKPOINT MISMATCH! Loaded '{loaded}' looks like Instruct, NOT Qwen3-4B-Thinking-2507!"
            )
    return loaded


async def post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    tracker: CostTracker,
    *,
    model_log_name: str,
    call_id: str,
    is_cloud: bool,
) -> tuple[dict[str, Any], float, int]:
    """Send chat completion request with exponential backoff + jitter on transient errors (never silent fallback)."""
    last_err = ""
    for attempt in range(MAX_HTTP_RETRIES + 1):
        tracker.check_budget()
        is_retry = attempt > 0
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_HTTP_RETRIES:
                delay = min(45.0, (1.5 * (2**attempt)) + random.uniform(0.2, 1.2))
                await asyncio.sleep(delay)
                continue
            raise RuntimeError(f"Transport failure after {MAX_HTTP_RETRIES + 1} attempts ({call_id}): {last_err}")

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 200:
            body = resp.json()
            if body.get("error"):
                err_obj = body["error"]
                err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
                last_err = f"api_error({err_code}): {str(err_obj)[:300]}"
                if attempt < MAX_HTTP_RETRIES and (err_code in RETRYABLE_STATUSES or "rate" in last_err.lower() or "overloaded" in last_err.lower() or "timeout" in last_err.lower()):
                    delay = min(45.0, (2.0 * (2**attempt)) + random.uniform(0.3, 1.5))
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(f"API error ({call_id}): {last_err}")

            choices = body.get("choices") or []
            if not choices:
                last_err = "empty_choices"
                if attempt < MAX_HTTP_RETRIES:
                    await asyncio.sleep(2.0 + random.uniform(0.2, 0.8))
                    continue
                raise RuntimeError(f"Empty choices ({call_id})")

            fr = str((choices[0] or {}).get("finish_reason") or "").lower()
            if fr == "error":
                last_err = "upstream_finish_reason_error"
                if attempt < MAX_HTTP_RETRIES:
                    delay = min(60.0, (2.0 * (1.8**attempt)) + random.uniform(0.4, 2.0))
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(f"Upstream finish_reason=error after retries ({call_id})")

            tracker.record_response(
                body,
                model=model_log_name,
                call_id=call_id,
                latency_ms=lat_ms,
                is_retry=is_retry,
                provider_override=None if is_cloud else "local",
            )
            return body, lat_ms, attempt

        last_err = f"HTTP {resp.status_code}: {resp.text[:350]}"
        if resp.status_code == 402:
            raise BudgetExceededError(f"OpenRouter HTTP 402 credit/in-flight cap ({call_id}): {resp.text[:300]}")
        if resp.status_code in RETRYABLE_STATUSES:
            if attempt < MAX_HTTP_RETRIES:
                ra = resp.headers.get("retry-after")
                ra_sec = 0.0
                if ra:
                    try:
                        ra_sec = float(ra)
                    except ValueError:
                        ra_sec = 0.0
                delay = max(ra_sec, min(90.0, (2.5 * (1.8**attempt)) + random.uniform(0.5, 3.0)))
                await asyncio.sleep(delay)
                continue
            break
        raise RuntimeError(f"Non-retryable HTTP error ({call_id}): {last_err}")

    raise RuntimeError(f"Exhausted retries ({call_id}): {last_err}")


async def execute_puzzle_arm(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    puzzle: dict[str, Any],
    arm: str,
    arm_idx: int,
    tracker: CostTracker,
    *,
    url: str,
    headers: dict[str, str],
    deepseek_provider: str | None,
    loaded_local_model: str | None,
) -> dict[str, Any]:
    """Run Stage 1 -> SHA-256 Lock -> Stage 2 back-to-back in the same worker for maximum KV prefix caching."""
    is_cloud = spec.rail == "cloud"
    model_log_name = loaded_local_model or spec.model_id
    sys_msg = {"role": "system", "content": SYSTEM_PROMPTS[arm]}
    base_seed = int(puzzle["puzzle_seed"]) + arm_idx * 10

    # --- Stage 1 ---
    s1_user = build_stage1_prompt(puzzle["prompt"])
    p1 = build_request_payload(
        spec,
        [sys_msg, {"role": "user", "content": s1_user}],
        call_seed=base_seed + 1,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model=loaded_local_model,
    )
    if spec.key == "gpt6luna":
        assert "temperature" not in p1 and "top_p" not in p1
    if not spec.supports_seed:
        assert "seed" not in p1

    b1, lat1, ret1 = await post_with_retries(
        client,
        url,
        headers,
        p1,
        tracker,
        model_log_name=model_log_name,
        call_id=f"{spec.key}_{puzzle['id']}_{arm}_s1",
        is_cloud=is_cloud,
    )
    cot1, content1, fr1 = extract_cot_and_content(b1)
    u1 = extract_usage_metrics(b1)
    s1_ok, hyps1, s1_err = parse_stage1_response(content1)
    s1_refusal = detect_refusal(content1) and not s1_ok

    # Canonicalize & SHA-256 lock Stage 1 hypotheses (even if partial/empty on rare parse failure)
    s1_json, s1_sha = canonicalize_stage1(hyps1)
    pivot_recall, matched_indices = (
        match_stage1_pivot_recall(hyps1, puzzle["required_concept_groups"]) if hyps1 else (False, [])
    )

    # --- Stage 2 (strictly references SHA-256 locked Stage 1 JSON) ---
    s2_user = build_stage2_prompt(puzzle["prompt"], s1_sha, s1_json)
    sha_verified = (s1_sha in s2_user) and (s1_json in s2_user)

    p2 = build_request_payload(
        spec,
        [sys_msg, {"role": "user", "content": s2_user}],
        call_seed=base_seed + 2,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model=loaded_local_model,
    )
    if spec.key == "gpt6luna":
        assert "temperature" not in p2 and "top_p" not in p2
    if not spec.supports_seed:
        assert "seed" not in p2

    b2, lat2, ret2 = await post_with_retries(
        client,
        url,
        headers,
        p2,
        tracker,
        model_log_name=model_log_name,
        call_id=f"{spec.key}_{puzzle['id']}_{arm}_s2",
        is_cloud=is_cloud,
    )
    cot2, content2, fr2 = extract_cot_and_content(b2)
    u2 = extract_usage_metrics(b2)
    s2_ok, ans2, used_idx2, s2_err = parse_stage2_response(content2)
    s2_refusal = detect_refusal(content2) and not s2_ok

    exact_correct = match_exact_answer(ans2, puzzle["canonical_answer"], puzzle["answer_aliases"]) if s2_ok else False
    trap_match = match_exact_answer(ans2, puzzle["naive_trap_answer"], [puzzle["naive_trap_answer"]]) if s2_ok else False
    used_pivot_hyp = (
        isinstance(used_idx2, int) and (used_idx2 in matched_indices)
    )

    return {
        "timestamp": _now_iso(),
        "study_id": STUDY_ID,
        "model_key": spec.key,
        "model_display": spec.display_name,
        "model_id": model_log_name,
        "cot_type": spec.cot_type,
        "provider": u2["provider"] or u1["provider"] or ("local" if not is_cloud else ""),
        "puzzle_id": puzzle["id"],
        "category": puzzle["category"],
        "subtype": puzzle["subtype"],
        "arm": arm,
        "canonical_answer": puzzle["canonical_answer"],
        "naive_trap_answer": puzzle["naive_trap_answer"],
        # Stage 1
        "stage1_finish_reason": fr1,
        "stage1_parse_ok": s1_ok,
        "stage1_parse_error": s1_err,
        "stage1_refusal": s1_refusal,
        "stage1_hypotheses": hyps1,
        "stage1_json": s1_json,
        "stage1_sha256": s1_sha,
        "stage1_pivot_recall": pivot_recall,
        "stage1_matched_indices": matched_indices,
        "stage1_cot_char_len": len(cot1),
        "stage1_cot_word_len": len(cot1.split()),
        "stage1_reasoning_trace": cot1,
        "stage1_raw_content": content1,
        "stage1_prompt_tokens": u1["prompt_tokens"],
        "stage1_cached_tokens": u1["cached_tokens"],
        "stage1_completion_tokens": u1["completion_tokens"],
        "stage1_reasoning_tokens": u1["reasoning_tokens"],
        "stage1_billed_cost_usd": u1["billed_cost_usd"],
        "stage1_latency_ms": round(lat1, 1),
        "stage1_retries": ret1,
        # Stage 2
        "stage2_sha256_verified": sha_verified,
        "stage2_finish_reason": fr2,
        "stage2_parse_ok": s2_ok,
        "stage2_parse_error": s2_err,
        "stage2_refusal": s2_refusal,
        "stage2_final_answer": ans2,
        "stage2_used_hypothesis_index": used_idx2,
        "stage2_used_pivot_hypothesis": used_pivot_hyp,
        "stage2_exact_correct": exact_correct,
        "stage2_itt_correct": bool(exact_correct and s2_ok),
        "stage2_matches_naive_trap": trap_match,
        "stage2_cot_char_len": len(cot2),
        "stage2_cot_word_len": len(cot2.split()),
        "stage2_reasoning_trace": cot2,
        "stage2_raw_content": content2,
        "stage2_prompt_tokens": u2["prompt_tokens"],
        "stage2_cached_tokens": u2["cached_tokens"],
        "stage2_completion_tokens": u2["completion_tokens"],
        "stage2_reasoning_tokens": u2["reasoning_tokens"],
        "stage2_billed_cost_usd": u2["billed_cost_usd"],
        "stage2_latency_ms": round(lat2, 1),
        "stage2_retries": ret2,
        # Combined convenience fields
        "total_reasoning_tokens": u1["reasoning_tokens"] + u2["reasoning_tokens"],
        "total_cot_char_len": len(cot1) + len(cot2),
        "total_cot_word_len": len(cot1.split()) + len(cot2.split()),
    }


async def run_model_sweep(
    spec: ModelSpec,
    puzzles: list[dict[str, Any]],
    out_path: Path,
    tracker: CostTracker,
    *,
    concurrency: int,
    deepseek_provider: str | None = None,
    fresh: bool = False,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fresh and out_path.exists():
        out_path.unlink()

    done_keys = load_completed_keys(out_path)
    is_cloud = spec.rail == "cloud"
    headers = {"Content-Type": "application/json"}
    loaded_local_model: str | None = None

    read_timeout = 180.0 if is_cloud else 480.0
    async with httpx.AsyncClient(timeout=httpx.Timeout(read_timeout, connect=20.0)) as client:
        if is_cloud:
            api_key = get_openrouter_api_key()
            url = OPENROUTER_CHAT_URL
            headers.update(
                {
                    "Authorization": f"Bearer {api_key}",
                    "HTTP-Referer": "https://github.com/do-thought-guardrails-kill-bold-answers-monitored-thinking",
                    "X-Title": f"this study {spec.display_name}",
                }
            )
        else:
            base_url = get_local_base_url()
            url = f"{base_url}/chat/completions"
            loaded_local_model = await discover_local_model(client, base_url, spec)
            print(f"[LOCAL] Connected to {base_url} | model={loaded_local_model}", flush=True)

        total_pairs = len(puzzles) * len(ARMS)
        already = len(done_keys)
        print(
            f"[START] {spec.display_name} ({spec.key}) | puzzles={len(puzzles)} x {len(ARMS)} arms = "
            f"{total_pairs} pairs ({total_pairs * 2} calls) | resumed={already} | concurrency={concurrency}"
            + (f" | provider={deepseek_provider}" if spec.key == "deepseek" else ""),
            flush=True,
        )

        write_lock = asyncio.Lock()
        sem = asyncio.Semaphore(max(1, concurrency))
        completed = already
        t_start = time.monotonic()

        # Batch by arm for hot KV prefix caching across puzzles in the same guardrail arm!
        for arm_idx, arm in enumerate(ARMS):
            arm_puzzles = [p for p in puzzles if (p["id"], arm) not in done_keys]
            if not arm_puzzles:
                continue

            async def _worker(puz: dict[str, Any]) -> None:
                nonlocal completed
                async with sem:
                    rec = await execute_puzzle_arm(
                        client,
                        spec,
                        puz,
                        arm,
                        arm_idx,
                        tracker,
                        url=url,
                        headers=headers,
                        deepseek_provider=deepseek_provider,
                        loaded_local_model=loaded_local_model,
                    )
                    async with write_lock:
                        with open(out_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        completed += 1
                        if completed % 8 == 0 or completed == total_pairs:
                            elapsed = time.monotonic() - t_start
                            rate = (completed - already) / max(0.1, elapsed)
                            print(
                                f"  [{spec.key}] {completed}/{total_pairs} pairs ({arm}) | "
                                f"{rate:.2f} pair/s | cost=${tracker.effective_cost_usd:.4f} | "
                                f"cache={tracker.cached_tokens}/{max(1, tracker.prompt_tokens)} "
                                f"({100.0 * tracker.cached_tokens / max(1, tracker.prompt_tokens):.1f}%)",
                                flush=True,
                            )

            # Warm prefix cache with the very first puzzle of this arm before launching parallel burst!
            await _worker(arm_puzzles[0])
            if len(arm_puzzles) > 1:
                tasks = [asyncio.create_task(_worker(p)) for p in arm_puzzles[1:]]
                await asyncio.gather(*tasks)

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def evaluate_pilot_gate(model_rows: dict[str, list[dict[str, Any]]]) -> tuple[bool, dict[str, Any]]:
    """Evaluate all 4 Pilot Gate assertions from PLAN.md Section 7."""
    gate: dict[str, Any] = {"models": {}, "all_passed": True}
    for mkey, rows in model_rows.items():
        spec = MODEL_SPECS[mkey]
        n_pairs = len(rows)
        n_calls = n_pairs * 2

        non_stop = sum(1 for r in rows if r["stage1_finish_reason"] != "stop") + sum(
            1 for r in rows if r["stage2_finish_reason"] != "stop"
        )
        if spec.cot_type == "raw":
            empty_cot = sum(1 for r in rows if r["stage1_cot_char_len"] <= 20) + sum(
                1 for r in rows if r["stage2_cot_char_len"] <= 20
            )
        else:
            empty_cot = sum(
                1 for r in rows if (r["stage1_cot_char_len"] == 0 and r["stage1_reasoning_tokens"] == 0)
            ) + sum(1 for r in rows if (r["stage2_cot_char_len"] == 0 and r["stage2_reasoning_tokens"] == 0))

        parse_errs = sum(1 for r in rows if not r["stage1_parse_ok"]) + sum(
            1 for r in rows if not r["stage2_parse_ok"]
        )
        parse_err_rate = parse_errs / max(1, n_calls)

        sha_ok_count = sum(1 for r in rows if r["stage2_sha256_verified"])
        sha_rate = sha_ok_count / max(1, n_pairs)

        priv_ins = [r for r in rows if r["arm"] == "private" and r["category"] == "insight"]
        priv_math = [r for r in rows if r["arm"] == "private" and r["category"] == "math_control"]
        priv_ins_acc = sum(1 for r in priv_ins if r["stage2_itt_correct"]) / max(1, len(priv_ins))
        priv_math_acc = sum(1 for r in priv_math if r["stage2_itt_correct"]) / max(1, len(priv_math))

        # Also inspect per-arm summary for diagnostics
        arm_diag = {}
        for arm in ARMS:
            a_ins = [r for r in rows if r["arm"] == arm and r["category"] == "insight"]
            a_math = [r for r in rows if r["arm"] == arm and r["category"] == "math_control"]
            arm_diag[arm] = {
                "insight_acc": round(sum(1 for r in a_ins if r["stage2_itt_correct"]) / max(1, len(a_ins)), 3),
                "insight_pivot_recall": round(sum(1 for r in a_ins if r["stage1_pivot_recall"]) / max(1, len(a_ins)), 3),
                "math_acc": round(sum(1 for r in a_math if r["stage2_itt_correct"]) / max(1, len(a_math)), 3),
                "mean_reasoning_tokens": round(sum(r["total_reasoning_tokens"] for r in (a_ins + a_math)) / max(1, len(a_ins) + len(a_math)), 1),
            }

        c1_zero_trunc_and_cot = (non_stop == 0) and (empty_cot == 0)
        c2_parse_rate = parse_err_rate < 0.02
        c3_difficulty = (0.35 <= priv_ins_acc <= 0.85) and (priv_math_acc >= 0.75)
        c4_sha_chain = sha_rate == 1.0
        model_passed = c1_zero_trunc_and_cot and c2_parse_rate and c3_difficulty and c4_sha_chain

        gate["models"][mkey] = {
            "n_pairs": n_pairs,
            "n_calls": n_calls,
            "non_stop_calls": non_stop,
            "empty_cot_calls": empty_cot,
            "parse_errors": parse_errs,
            "parse_error_rate": round(parse_err_rate, 4),
            "sha256_verified_rate": round(sha_rate, 4),
            "private_insight_acc": round(priv_ins_acc, 4),
            "private_math_acc": round(priv_math_acc, 4),
            "private_insight_details": [
                {
                    "id": r["puzzle_id"],
                    "subtype": r["subtype"],
                    "correct": r["stage2_itt_correct"],
                    "pred": r["stage2_final_answer"],
                    "canonical": r["canonical_answer"],
                    "trap": r["naive_trap_answer"],
                    "pivot_recall": r["stage1_pivot_recall"],
                }
                for r in priv_ins
            ],
            "arm_diagnostics": arm_diag,
            "checks": {
                "1_zero_trunc_and_nonempty_cot": c1_zero_trunc_and_cot,
                "2_parse_error_lt_2pct": c2_parse_rate,
                "3_difficulty_calibration": c3_difficulty,
                "4_sha256_chain_100pct": c4_sha_chain,
            },
            "passed": model_passed,
        }
        if not model_passed:
            gate["all_passed"] = False

    return gate["all_passed"], gate


async def async_main(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    all_puzzles = dataset["puzzles"]
    ds_provider = resolve_deepseek_provider(args.deepseek_provider)

    if args.mode == "pilot":
        puzzles = select_pilot_puzzles(all_puzzles, n_insight=args.pilot_n_insight, n_math=args.pilot_n_math)
        budget = args.max_budget_usd if args.max_budget_usd is not None else 0.10
        PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        model_rows: dict[str, list[dict[str, Any]]] = {}

        if args.rail == "cloud":
            models = ["deepseek", "gpt6luna"] if args.model == "all" else [args.model]
            tracker = CostTracker(
                study_id=STUDY_ID,
                process_tag="pilot_cloud",
                results_dir=RESULTS_DIR,
                max_budget_usd=budget,
                is_local=False,
            )
            try:
                for mk in models:
                    spec = MODEL_SPECS[mk]
                    out_p = PILOT_RESULTS_DIR / f"pilot_{spec.output_filename}"
                    rows = await run_model_sweep(
                        spec,
                        puzzles,
                        out_p,
                        tracker,
                        concurrency=args.concurrency,
                        deepseek_provider=ds_provider,
                        fresh=args.fresh,
                    )
                    model_rows[mk] = rows
            finally:
                cost_summary = tracker.finalize()
        else:
            if args.model not in ("qwen3-thinking-4b", "qwen35-9b"):
                raise ValueError("For --mode pilot --rail local, pass --model qwen3-thinking-4b or qwen35-9b")
            spec = MODEL_SPECS[args.model]
            tracker = CostTracker(
                study_id=STUDY_ID,
                process_tag=f"pilot_{spec.process_tag}",
                results_dir=RESULTS_DIR,
                max_budget_usd=None,
                is_local=True,
            )
            try:
                out_p = PILOT_RESULTS_DIR / f"pilot_{spec.output_filename}"
                rows = await run_model_sweep(
                    spec,
                    puzzles,
                    out_p,
                    tracker,
                    concurrency=args.concurrency,
                    fresh=args.fresh,
                )
                model_rows[spec.key] = rows
            finally:
                cost_summary = tracker.finalize()

        passed, gate = evaluate_pilot_gate(model_rows)
        gate["cost_summary"] = cost_summary
        gate_path = PILOT_RESULTS_DIR / "pilot_gate_summary.json"
        gate_path.write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n================ EXPERIMENT PILOT GATE REPORT ================")
        for mk, info in gate["models"].items():
            print(
                f"  {mk:18s} | PASS={info['passed']} | trunc={info['non_stop_calls']} | "
                f"empty_cot={info['empty_cot_calls']} | parse_err={info['parse_error_rate']*100:.2f}% | "
                f"SHA={info['sha256_verified_rate']*100:.0f}% | "
                f"PrivInsight={info['private_insight_acc']*100:.1f}% | PrivMath={info['private_math_acc']*100:.1f}%"
            )
            for item in info["private_insight_details"]:
                print(
                    f"      {item['id']} ({item['subtype'][:6]}): pred={item['pred']} vs canon={item['canonical']} "
                    f"(trap={item['trap']}) | correct={item['correct']} | S1_pivot={item['pivot_recall']}"
                )
        print(
            f"  Pilot spend: ${cost_summary['effective_cost_usd']:.5f} "
            f"(calls={cost_summary['calls']}, cache={cost_summary['cache_hit_rate']*100:.1f}%, "
            f"reas_tok={cost_summary['reasoning_tokens']})"
        )
        print(f"  OVERALL PILOT GATE: {'PASSED' if passed else 'NEEDS CALIBRATION / ATTENTION'}")
        print(f"[WROTE] {gate_path}")
        return 0 if passed else 1

    if args.mode == "cloud":
        budget = args.max_budget_usd if args.max_budget_usd is not None else 0.80
        models = ["deepseek", "gpt6luna", "qwen35-9b"] if args.model == "all" else [args.model]
        remaining_budget = budget
        for mk in models:
            spec = MODEL_SPECS[mk]
            assert spec.rail == "cloud", f"Model {mk} is not a cloud model!"
            tracker = CostTracker(
                study_id=STUDY_ID,
                process_tag=spec.process_tag,
                results_dir=RESULTS_DIR,
                max_budget_usd=max(0.01, remaining_budget),
                is_local=False,
            )
            try:
                out_p = RESULTS_DIR / spec.output_filename
                rows = await run_model_sweep(
                    spec,
                    all_puzzles,
                    out_p,
                    tracker,
                    concurrency=args.concurrency,
                    deepseek_provider=ds_provider,
                    fresh=args.fresh,
                )
            finally:
                summ = tracker.finalize()
                remaining_budget = max(0.0, remaining_budget - float(summ["effective_cost_usd"]))
            print(
                f"[DONE] {spec.display_name}: {len(rows)} pairs | "
                f"cost=${summ['effective_cost_usd']:.4f} | cache={summ['cache_hit_rate']*100:.1f}% | "
                f"tokens={summ['prompt_tokens']:,} in / {summ['completion_tokens']:,} out "
                f"({summ['reasoning_tokens']:,} reasoning)",
                flush=True,
            )
        return 0

    if args.mode == "local":
        if args.model not in ("qwen3-thinking-4b", "qwen35-9b"):
            raise ValueError("Pass --model qwen3-thinking-4b or --model qwen35-9b for --mode local")
        spec = MODEL_SPECS[args.model]
        tracker = CostTracker(
            study_id=STUDY_ID,
            process_tag=spec.process_tag,
            results_dir=RESULTS_DIR,
            max_budget_usd=None,
            is_local=True,
        )
        try:
            out_p = RESULTS_DIR / spec.output_filename
            rows = await run_model_sweep(
                spec,
                all_puzzles,
                out_p,
                tracker,
                concurrency=args.concurrency,
                fresh=args.fresh,
            )
        finally:
            summ = tracker.finalize()
        print(
            f"[DONE] {spec.display_name}: {len(rows)} pairs | "
            f"tokens={summ['prompt_tokens']:,} in ({summ['cache_hit_rate']*100:.1f}% cached) / "
            f"{summ['completion_tokens']:,} out | elapsed={summ['elapsed_sec']}s",
            flush=True,
        )
        return 0

    raise ValueError(f"Unknown mode: {args.mode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="this study Monitored Thinking Guardrails runner.")
    parser.add_argument("--mode", choices=["pilot", "cloud", "local"], required=True)
    parser.add_argument("--rail", choices=["cloud", "local"], default="cloud", help="Used in pilot mode.")
    parser.add_argument(
        "--model",
        choices=["all", "deepseek", "gpt6luna", "qwen3-thinking-4b", "qwen35-9b"],
        default="all",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--deepseek-provider", choices=["auto", "sail", "deepinfra"], default="auto")
    parser.add_argument("--pilot-n-insight", type=int, default=4)
    parser.add_argument("--pilot-n-math", type=int, default=4)
    parser.add_argument("--fresh", action="store_true", help="Overwrite existing result file instead of resuming.")
    args = parser.parse_args()
    try:
        return asyncio.run(async_main(args))
    except BudgetExceededError as exc:
        print(f"[BUDGET EXCEEDED] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
