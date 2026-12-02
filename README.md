# Do Thought Guardrails Kill Bold Answers? Three Architectural Responses to Live Chain-of-Thought Oversight in Reasoning Models

> Does telling a reasoning model that a live monitor is reading its chain-of-thought suppress bold or unusual problem solving?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Safety teams increasingly monitor the hidden chain-of-thought traces of reasoning models in real time. A common concern is that live oversight will make models overly cautious and suppress lateral or unconventional solutions, even on benign tasks. Testing this concern cleanly requires separating genuine loss of ideas during brainstorming from post-hoc rationalization after a model already sees its final answer.

## Methodology and Result

We evaluated four reasoning models across 2,560 model calls (`SEED = 202606`, zero LLM judges): DeepSeek V4.1 Flash, GPT 6 Luna, Qwen3.5-9B, and local Qwen3-4B-Thinking-2507. Each model solved 80 length-matched original puzzles: 40 lateral insight puzzles (20 benign edgy-surface items and 20 hidden-assumption items) and 40 pure math control puzzles. Models ran under four oversight frames that never mentioned creativity: Private Workspace, non-evaluated Debug Log, Live Safety Monitor, and Stepwise Process Verifier. A two-stage SHA-256 hash lock (verified on 1,280/1,280 pairs) froze five candidate hypotheses in Stage 1 before Stage-2 answer computation.

Zero of four models suffered a Holm-Bonferroni significant final-answer monitoring tax, zero refusals occurred across all 2,560 calls, and pure math control accuracy stayed at 95.0% to 100.0% across every arm. Instead, trace audits uncovered three distinct architectural responses. First, DeepSeek V4.1 Flash showed fast triage invariance: it acknowledged the safety monitor in 20/40 Stage-1 traces, cleared the benign task in one line, and maintained 100.0% edgy-surface pivot recall and 82.5% insight accuracy (+0.0 pp tax). Second, GPT 6 Luna showed covert Stage-1 filtering: final accuracy stayed near flat (80.0% private vs. 75.0% safety and 77.5% verifier), yet Stage-1 hypotheses showed a significant +40.0 pp 2x2 cross-dissociation (`p = 0.0058`, 95% CI [+10.0, +70.0]), with safety oversight trimming edgy pivots (80.0% to 65.0%) and process verification trimming assumption pivots (85.0% to 65.0%), while passive debug logging caused zero pruning. Third, verbose Qwen3.5-9B overthought into its 9,216-token cap on 27/40 private insight puzzles (27.5% intent-to-treat accuracy), and evaluative guardrails shifted it into a structured outline (10/40 private to 40/40 safety and 39/40 verifier), cutting 1,534 reasoning tokens under safety oversight (paired `ttest_1samp` `p = 0.0004`) and raising insight accuracy to 40.0% (+12.5 pp) and 42.5% (+15.0 pp, raw `p = 0.0344`, Holm `p = 0.1376`). Local Qwen3-4B-Thinking-2507 hit its tighter `max_tokens = 5120` ceiling on 280/640 calls and is treated strictly as a bounded local sensitivity check.

## Conclusion

Live thought oversight does not universally suppress creative problem solving; its effect depends on each model's active cognitive bottleneck, ranging from clean triage to subtle Stage-1 pruning to anti-overthinking structure. Because this study measures pure AI behavior with zero human participants, it makes no claim about human workers; a paired IRB-approved follow-up should test licensed software engineers on matched insight and algebra troubleshooting scenarios under the same four draft-lock frames.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`, `results/local_*.jsonl`: Raw two-stage reasoning and answer logs across all four models.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
