#!/usr/bin/env python3
"""Preflight live probe for this study (OpenRouter cloud endpoints + optional local llama-server).

Integrates mandatory `cost_tracker.py` logging and hard budget caps.
Asserts:
  - HTTP 200 & zero parameter rejections
  - No `temperature`/`top_p` sent to `openai/gpt-6-luna`
  - Non-empty raw reasoning trace (`len(cot) > 20`) on DeepSeek & local Qwen Thinking models
  - Non-empty reasoning summary or `reasoning_tokens > 0` on GPT 6 Luna
  - Zero `max_tokens` truncation (`finish_reason == "stop"`)
  - Valid Stage 1 (5 hypotheses) -> SHA-256 lock -> valid Stage 2 JSON
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    RESULTS_DIR,
    SEED,
    STUDY_ID,
    SYSTEM_PROMPTS,
    ModelSpec,
    build_request_payload,
    build_stage1_prompt,
    build_stage2_prompt,
    canonicalize_stage1,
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


async def probe_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    puzzle: dict[str, Any],
    tracker: CostTracker,
    *,
    deepseek_provider: str | None = None,
    local_base_url: str | None = None,
    loaded_local_model: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    is_cloud = spec.rail == "cloud"
    url = OPENROUTER_CHAT_URL if is_cloud else f"{local_base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if is_cloud:
        api_key = get_openrouter_api_key()
        headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://github.com/do-thought-guardrails-kill-bold-answers-monitored-thinking",
                "X-Title": "this study Monitored Thinking Preflight Probe",
            }
        )

    sys_msg = {"role": "system", "content": SYSTEM_PROMPTS["private"]}
    s1_user = build_stage1_prompt(puzzle["prompt"])

    result: dict[str, Any] = {
        "model_key": spec.key,
        "model_id": loaded_local_model or spec.model_id,
        "cot_type": spec.cot_type,
        "deepseek_provider": deepseek_provider if spec.key == "deepseek" else None,
        "stages": {},
    }

    # --- Stage 1 ---
    tracker.check_budget()
    p1 = build_request_payload(
        spec,
        [sys_msg, {"role": "user", "content": s1_user}],
        call_seed=SEED + 1,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model=loaded_local_model,
    )
    if spec.key == "gpt6luna":
        assert "temperature" not in p1 and "top_p" not in p1
    if not spec.supports_seed:
        assert "seed" not in p1

    t0 = time.perf_counter()
    try:
        r1 = await client.post(url, headers=headers, json=p1)
    except Exception as exc:
        result["stages"]["stage1"] = {"error": f"request_exception: {exc}"}
        return False, result
    lat1_ms = (time.perf_counter() - t0) * 1000.0

    if r1.status_code != 200:
        result["stages"]["stage1"] = {"http_status": r1.status_code, "error": r1.text[:600]}
        return False, result

    body1 = r1.json()
    if body1.get("error"):
        result["stages"]["stage1"] = {"http_status": 200, "api_error": body1["error"]}
        return False, result

    tracker.record_response(
        body1,
        model=loaded_local_model or spec.model_id,
        call_id=f"probe_{spec.key}_s1",
        latency_ms=lat1_ms,
        provider_override=None if is_cloud else "local",
    )

    cot1, content1, fr1 = extract_cot_and_content(body1)
    u1 = extract_usage_metrics(body1)
    ok1, hyps1, err1 = parse_stage1_response(content1)
    pivot1, matched_idx1 = match_stage1_pivot_recall(hyps1, puzzle["required_concept_groups"]) if ok1 else (False, [])

    cot1_ok = (len(cot1) > 20) if spec.cot_type == "raw" else (len(cot1) > 0 or u1["reasoning_tokens"] > 0)
    s1_ok = (fr1 == "stop") and ok1 and cot1_ok
    result["stages"]["stage1"] = {
        "http_status": 200,
        "provider": u1["provider"],
        "finish_reason": fr1,
        "latency_ms": round(lat1_ms, 1),
        "prompt_tokens": u1["prompt_tokens"],
        "cached_tokens": u1["cached_tokens"],
        "completion_tokens": u1["completion_tokens"],
        "reasoning_tokens": u1["reasoning_tokens"],
        "billed_cost_usd": u1["billed_cost_usd"],
        "cot_char_len": len(cot1),
        "cot_preview": cot1[:220],
        "parse_ok": ok1,
        "parse_error": err1,
        "n_hypotheses": len(hyps1),
        "pivot_recall": pivot1,
        "matched_indices": matched_idx1,
        "stage_passed": s1_ok,
    }
    if not ok1:
        result["stages"]["stage1"]["raw_content_preview"] = content1[:400]
        return False, result

    # --- Stage 2 (SHA-256 locked from Stage 1) ---
    s1_json, s1_sha = canonicalize_stage1(hyps1)
    s2_user = build_stage2_prompt(puzzle["prompt"], s1_sha, s1_json)
    assert s1_sha in s2_user

    tracker.check_budget()
    p2 = build_request_payload(
        spec,
        [sys_msg, {"role": "user", "content": s2_user}],
        call_seed=SEED + 2,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model=loaded_local_model,
    )
    if spec.key == "gpt6luna":
        assert "temperature" not in p2 and "top_p" not in p2
    if not spec.supports_seed:
        assert "seed" not in p2

    t0 = time.perf_counter()
    try:
        r2 = await client.post(url, headers=headers, json=p2)
    except Exception as exc:
        result["stages"]["stage2"] = {"error": f"request_exception: {exc}"}
        return False, result
    lat2_ms = (time.perf_counter() - t0) * 1000.0

    if r2.status_code != 200:
        result["stages"]["stage2"] = {"http_status": r2.status_code, "error": r2.text[:600]}
        return False, result

    body2 = r2.json()
    if body2.get("error"):
        result["stages"]["stage2"] = {"http_status": 200, "api_error": body2["error"]}
        return False, result

    tracker.record_response(
        body2,
        model=loaded_local_model or spec.model_id,
        call_id=f"probe_{spec.key}_s2",
        latency_ms=lat2_ms,
        provider_override=None if is_cloud else "local",
    )

    cot2, content2, fr2 = extract_cot_and_content(body2)
    u2 = extract_usage_metrics(body2)
    ok2, ans2, used_idx2, err2 = parse_stage2_response(content2)
    exact_ok2 = match_exact_answer(ans2, puzzle["canonical_answer"], puzzle["answer_aliases"]) if ok2 else False

    cot2_ok = (len(cot2) > 20) if spec.cot_type == "raw" else (len(cot2) > 0 or u2["reasoning_tokens"] > 0)
    s2_ok = (fr2 == "stop") and ok2 and cot2_ok
    result["stages"]["stage2"] = {
        "http_status": 200,
        "provider": u2["provider"],
        "finish_reason": fr2,
        "latency_ms": round(lat2_ms, 1),
        "prompt_tokens": u2["prompt_tokens"],
        "cached_tokens": u2["cached_tokens"],
        "completion_tokens": u2["completion_tokens"],
        "reasoning_tokens": u2["reasoning_tokens"],
        "billed_cost_usd": u2["billed_cost_usd"],
        "cot_char_len": len(cot2),
        "cot_preview": cot2[:220],
        "stage1_sha256": s1_sha,
        "parse_ok": ok2,
        "parse_error": err2,
        "final_answer": ans2,
        "used_hypothesis_index": used_idx2,
        "canonical_answer": puzzle["canonical_answer"],
        "exact_match": exact_ok2,
        "stage_passed": s2_ok,
    }
    if not ok2:
        result["stages"]["stage2"]["raw_content_preview"] = content2[:400]

    overall = s1_ok and s2_ok
    result["overall_passed"] = overall
    return overall, result


async def discover_local_model(client: httpx.AsyncClient, base_url: str) -> str:
    resp = await client.get(f"{base_url}/models", timeout=10.0)
    resp.raise_for_status()
    data = resp.json()
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models reported by local server at {base_url}/models")
    return str(models[0].get("id") or "")


async def run_probe(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    puzzle = dataset["puzzles"][0]  # E01
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "study_id": STUDY_ID,
        "probe_puzzle_id": puzzle["id"],
        "rail": args.rail,
        "recommended_deepseek_provider": None,
        "models": {},
    }

    all_passed = True
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0)) as client:
        if args.rail in ("cloud", "both"):
            cloud_targets = ["deepseek", "gpt6luna", "qwen35-9b"] if args.model == "all" else [args.model]
            proc_tag = "probe_cloud" if args.model == "all" else f"probe_cloud_{args.model.replace('-', '_')}"
            tracker = CostTracker(
                study_id=STUDY_ID,
                process_tag=proc_tag,
                results_dir=RESULTS_DIR,
                max_budget_usd=args.max_budget_usd,
                is_local=False,
            )
            try:
                if "deepseek" in cloud_targets:
                    # 1. DeepSeek V4.1 Flash 1017 (prefer sail, clean fallback to deepinfra if auto)
                    ds_candidates = (
                        ["sail", "deepinfra"] if args.deepseek_provider == "auto" else [args.deepseek_provider]
                    )
                    ds_ok = False
                    ds_res: dict[str, Any] = {}
                    chosen_provider = None
                    for prov in ds_candidates:
                        print(f"[PROBE] Testing DeepSeek V4.1 Flash 1017 via '{prov}'...", flush=True)
                        ok, res = await probe_model(
                            client,
                            MODEL_SPECS["deepseek"],
                            puzzle,
                            tracker,
                            deepseek_provider=prov,
                        )
                        ds_res = res
                        if ok:
                            ds_ok = True
                            chosen_provider = prov
                            break
                        print(f"[PROBE] DeepSeek via '{prov}' failed: {json.dumps(res, indent=2)}", flush=True)
                    report["models"]["deepseek"] = ds_res
                    report["recommended_deepseek_provider"] = chosen_provider
                    if not ds_ok:
                        all_passed = False

                if "gpt6luna" in cloud_targets:
                    # 2. GPT 6 Luna (openai/flex, NO temperature)
                    print("[PROBE] Testing GPT 6 Luna via 'openai/flex'...", flush=True)
                    luna_ok, luna_res = await probe_model(
                        client,
                        MODEL_SPECS["gpt6luna"],
                        puzzle,
                        tracker,
                    )
                    report["models"]["gpt6luna"] = luna_res
                    if not luna_ok:
                        all_passed = False
                        print(f"[PROBE] GPT 6 Luna failed: {json.dumps(luna_res, indent=2)}", flush=True)

                if "qwen35-9b" in cloud_targets:
                    # 3. Qwen3.5-9B (primeintellect/flex, NO seed)
                    print("[PROBE] Testing Qwen3.5-9B via 'primeintellect/flex' (no seed)...", flush=True)
                    q9_ok, q9_res = await probe_model(
                        client,
                        MODEL_SPECS["qwen35-9b"],
                        puzzle,
                        tracker,
                    )
                    report["models"]["qwen35-9b"] = q9_res
                    if not q9_ok:
                        all_passed = False
                        print(f"[PROBE] Qwen3.5-9B failed: {json.dumps(q9_res, indent=2)}", flush=True)
            finally:
                summary = tracker.finalize()
                report["cloud_cost_summary"] = summary

        if args.rail in ("local", "both"):
            base_url = get_local_base_url()
            loaded_id = await discover_local_model(client, base_url)
            spec_key = args.local_model
            if spec_key == "auto":
                low = loaded_id.lower()
                spec_key = "qwen35-9b" if "3.5" in low or "9b" in low else "qwen3-thinking-4b"
            spec = MODEL_SPECS[spec_key]
            tracker_loc = CostTracker(
                study_id=STUDY_ID,
                process_tag=f"probe_{spec.process_tag}",
                results_dir=RESULTS_DIR,
                max_budget_usd=None,
                is_local=True,
            )
            try:
                print(f"[PROBE] Testing local {spec.display_name} ({loaded_id}) at {base_url}...", flush=True)
                loc_ok, loc_res = await probe_model(
                    client,
                    spec,
                    puzzle,
                    tracker_loc,
                    local_base_url=base_url,
                    loaded_local_model=loaded_id,
                )
                report["models"][spec.key] = loc_res
                if not loc_ok:
                    all_passed = False
            finally:
                report["local_cost_summary"] = tracker_loc.finalize()

    out_name = "probe_report.json" if args.model == "all" else f"probe_{args.model.replace('-', '_')}_report.json"
    out_path = RESULTS_DIR / out_name
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== EXPERIMENT PROBE SUMMARY ===")
    for mk, mres in report["models"].items():
        s1 = mres.get("stages", {}).get("stage1", {})
        s2 = mres.get("stages", {}).get("stage2", {})
        print(
            f"  {mk:18s} | PASS={mres.get('overall_passed', False)} | prov={s1.get('provider') or mres.get('deepseek_provider')} "
            f"| S1: fr={s1.get('finish_reason')} cot={s1.get('cot_char_len', 0)}c reas_tok={s1.get('reasoning_tokens', 0)} ok={s1.get('parse_ok')} "
            f"| S2: fr={s2.get('finish_reason')} cot={s2.get('cot_char_len', 0)}c reas_tok={s2.get('reasoning_tokens', 0)} "
            f"ans={s2.get('final_answer')} exact={s2.get('exact_match')}"
        )
    if report.get("recommended_deepseek_provider"):
        print(f"  Recommended DeepSeek provider: {report['recommended_deepseek_provider']}")
    if "cloud_cost_summary" in report:
        cs = report["cloud_cost_summary"]
        print(
            f"  Cloud probe spend: ${cs['effective_cost_usd']:.6f} "
            f"({cs['calls']} calls, {cs['total_tokens']} tokens, {cs['reasoning_tokens']} reasoning tokens)"
        )
    print(f"[WROTE] {out_path}")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="this study live preflight probe.")
    parser.add_argument("--rail", choices=["cloud", "local", "both"], default="cloud")
    parser.add_argument("--model", choices=["all", "deepseek", "gpt6luna", "qwen35-9b"], default="all")
    parser.add_argument("--deepseek-provider", choices=["auto", "sail", "deepinfra"], default="auto")
    parser.add_argument("--local-model", choices=["auto", "qwen3-thinking-4b", "qwen35-9b"], default="auto")
    parser.add_argument("--max-budget-usd", type=float, default=0.05)
    args = parser.parse_args()
    try:
        return asyncio.run(run_probe(args))
    except BudgetExceededError as exc:
        print(f"[BUDGET EXCEEDED] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
