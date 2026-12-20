# Drafts on Two Clocks — LLM Inference Engine

An exact-match, low-latency inference engine for **Qwen2.5-1.5B** (FP16 on a single T4 GPU) built around iteration-level scheduling, Sarathi-style mixed prefill+decode batching, persistent KV cache management, selective `lm_head` projection, and lossless n-gram speculative decoding (`spec_k=7`, `ngram_size=4`).

For full design details, cache ownership, and analysis, see [`report.pdf`](report.pdf).

## Key Results (`Qwen/Qwen2.5-1.5B`, FP16, Colab T4)

| Workload | Variant | Exact Match | Makespan (ms) | Speedup | p95 TTFT (ms) | p95 Worst Gap (ms) | Peak MiB |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **burst** | baseline | 12/12 (×3) | 11,926.6 | 1.00× | 7,893.9 | — | 3,071.0 |
| **burst** | **optimized** | 12/12 (×3) | **1,436.2** | **8.30×** | **801.8** | — | 3,084.4 |
| **pressure** | baseline | 12/12 (×3) | 13,572.8 | 1.00× | 12,181.5 | 381.9 | 3,084.4 |
| **pressure** | **optimized** | 12/12 (×3) | **2,228.8** | **6.09×** | **1,608.4** | **58.6** | 3,084.9 |

To check how each individual optimization affects performance, turn off its respective flag (`use_batch_decode`, `use_batch_prefill`, `use_selective_lm_head`, `use_speculative`, `use_persistent_cache`, `use_mixed_batching`, or `use_mixed_cache`) under the `ablation` branch in [`submission.py`](submission.py) and re-run the driver.

## Setup

Use the pinned T4 environment (PyTorch `2.12.0+cu126`, Transformers `5.15.1`):

```bash
pip install -r benchmark/requirements-t4.txt
pip install -r requirements.txt
```

## Reproduce `results/practice.json` (Public Workloads)

From the repository root, run this single command to tokenize `public-workloads.json` into `public-inputs.json` and execute all 3 trials for `baseline`, `optimized`, and `ablation` across both `burst` and `pressure`:

```bash
python benchmark/prepare_inputs.py --out public-inputs.json && python src/driver.py
```

Raw per-trial timestamps, medians, variance, and internal counters are written to [`results/practice.json`](results/practice.json).

## Running Unit Tests & Custom Workloads

* **Canary / Adapter Tests:**
  ```bash
  pytest tests/test_canary.py
  ```
* **Custom Workloads via `src/driver.py`:**
  1. Prepare a JSON file matching `public-workloads.json` with `"burst"` and `"pressure"` request lists (`request_id`, `arrival_ms`, `prompt_ids`, `output_tokens`, plus `"steady": true/false` for `pressure` requests).
  2. Tokenize your custom prompts into `public-inputs.json` using `benchmark/prepare_inputs.py` (or write pre-tokenized `prompt_ids` directly to `public-inputs.json`).
  3. Run `python src/driver.py` to benchmark all three variants and verify exact-match output against the baseline.
* **Direct Python Usage:** Import `make_engine` from `submission.py`, pass a context containing `(target, device, eos_id, max_active)`, and drive generation by calling `eng.step(arrivals, emit)` until every request emits `output_tokens` tokens.

## Project Entry Points

* [`submission.py`](submission.py) — Benchmark adapter exporting `make_engine(context, variant)` for `"optimized"` and `"ablation"`.
* [`src/engine.py`](src/engine.py) — `PrefillDecodeEngine` implementation with toggleable optimization flags (`use_batch_decode`, `use_batch_prefill`, `use_selective_lm_head`, `use_speculative`, `use_persistent_cache`, `use_mixed_batching`, `use_mixed_cache`).
* [`src/baseline.py`](src/baseline.py) — Reference sequential baseline (`chunk_size=128`) used as the exact-match oracle.
* [`src/driver.py`](src/driver.py) — Timing harness that runs warmups, 3-trial medians, peak VRAM tracking, and outputs `results/practice.json`.
* [`report.pdf`](report.pdf) — Full technical report covering hypothesis, architecture, measurements, and analysis.