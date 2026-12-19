from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import gc
import json
import math
import os
import re
import time
from typing import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import submission

OUT_PATH = os.path.join("results", "stress_test_part2.json")
PUBLIC_INPUTS = "public-inputs.json"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class StressContext:
    target: AutoModelForCausalLM
    device: str
    eos_id: int
    max_active: int


class NaiveBaselineEngine:
    """Unbatched greedy baseline implementing the exact Engine protocol."""

    def __init__(self, context: StressContext) -> None:
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = context.max_active
        self.waiting: list[dict] = []
        self.active: list[dict] = []

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.waiting.extend(arrivals)

        if self.waiting and len(self.active) < self.max_active:
            req = self.waiting.pop(0)
            ids = torch.tensor([req["prompt_ids"]], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.target(input_ids=ids, use_cache=True)
            tok = int(torch.argmax(out.logits[0, -1]).item())
            emit(req["request_id"], tok)
            if tok != self.eos_id and req["output_tokens"] > 1:
                self.active.append({
                    "request_id": req["request_id"],
                    "last_tok": tok,
                    "remaining": req["output_tokens"] - 1,
                    "kv": out.past_key_values,
                })
            return

        next_active = []
        for state in self.active:
            ids = torch.tensor([[state["last_tok"]]], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.target(
                    input_ids=ids,
                    past_key_values=state["kv"],
                    use_cache=True,
                )
            tok = int(torch.argmax(out.logits[0, -1]).item())
            emit(state["request_id"], tok)
            state["remaining"] -= 1
            if tok != self.eos_id and state["remaining"] > 0:
                state["last_tok"] = tok
                state["kv"] = out.past_key_values
                next_active.append(state)
        self.active = next_active


def _detect_model_id() -> str:
    if os.path.exists(PUBLIC_INPUTS):
        try:
            with open(PUBLIC_INPUTS, "r", encoding="utf-8") as f:
                data = json.load(f)
            for key in ("model", "model_id", "model_name"):
                if isinstance(data.get(key), str) and data[key]:
                    return data[key]
        except Exception:
            pass
    return DEFAULT_MODEL_ID


def _inspect_driver_dtype() -> str:
    driver_path = os.path.join("src", "driver.py")
    if not os.path.exists(driver_path):
        return "src/driver.py not found"
    with open(driver_path, "r", encoding="utf-8") as f:
        src = f.read()
    hits = sorted(set(re.findall(r"torch\.(?:bfloat16|float16|float32)", src)))
    return ", ".join(hits) if hits else "not explicitly specified"


def _make_prompt_ids(tokenizer, text: str, target_len: int) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        ids = [tokenizer.eos_token_id or 1]
    while len(ids) < target_len:
        ids = ids + ids
    return ids[:target_len]


def _build_scenarios(tokenizer) -> dict[str, tuple[int, list[dict]]]:
    topics = [
        "Explain how TCP congestion control transitions between slow start, congestion avoidance, fast retransmit, and fast recovery using concrete packet loss examples.",
        "Compare B-trees and LSM-trees for write-heavy time-series databases, covering write amplification, compaction strategies, bloom filters, and point lookup latency.",
        "Describe the chemical mechanisms behind Maillard browning in cooking, including the role of reducing sugars, amino acids, pH, moisture, and temperature thresholds.",
        "Outline the history of Indian monsoon forecasting from Gilbert Walker's Southern Oscillation index to modern coupled ocean-atmosphere numerical weather models.",
        "Write a step-by-step analysis of how virtual memory page tables, TLB shootdowns, and huge pages interact under multi-threaded Linux workloads.",
        "Explain how options market makers hedge delta, gamma, and vega exposure when implied volatility shifts abruptly ahead of an earnings release.",
        "Summarize the architectural differences between RISC-V, ARMv9, and x86-64 instruction decoding, out-of-order execution, and branch prediction.",
        "Detail the biology of coral bleaching, focusing on zooxanthellae symbiosis, thermal stress reactive oxygen species, and reef recovery timelines.",
    ]

    # 1. Exact reproduction of long_stream_churn to diagnose churn_07@60
    churn_reqs = []
    for i in range(32):
        base = topics[i % len(topics)] + f" Focus specifically on case study number {i + 1}."
        p_ids = _make_prompt_ids(tokenizer, base, 128 + (i % 4) * 64)
        churn_reqs.append({
            "request_id": f"churn_{i:02d}",
            "arrival_ms": float(i * 120),
            "prompt_ids": p_ids,
            "output_tokens": 48 + (i % 3) * 16,
        })

    # 2. Strict max_active=1 (4 requests, pure speculative floor without batching)
    max1_reqs = []
    for i in range(4):
        p_ids = _make_prompt_ids(tokenizer, topics[i], 128 + i * 32)
        max1_reqs.append({
            "request_id": f"single_{i:02d}",
            "arrival_ms": float(i * 50),
            "prompt_ids": p_ids,
            "output_tokens": 64,
        })

    # 3. All-at-once queue overflow (n=16 at t=0, max_active=8 -> 2 full waves)
    overflow_reqs = []
    for i in range(16):
        base = topics[i % len(topics)] + f" Provide a structured breakdown for section {i + 1}."
        p_ids = _make_prompt_ids(tokenizer, base, 128 + (i % 4) * 64)
        overflow_reqs.append({
            "request_id": f"over_{i:02d}",
            "arrival_ms": 0.0,
            "prompt_ids": p_ids,
            "output_tokens": 48 + (i % 3) * 16,
        })

    return {
        "long_stream_churn_diag": (8, churn_reqs),
        "strict_max_active_1": (1, max1_reqs),
        "queue_overflow_16": (8, overflow_reqs),
    }


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def _run_trace(engine, requests: list[dict], eos_id: int, device: str) -> dict:
    pending = sorted(
        [dict(r) for r in requests],
        key=lambda r: (r["arrival_ms"], r["request_id"]),
    )
    target_lens = {r["request_id"]: r["output_tokens"] for r in pending}
    arrival_map = {r["request_id"]: r["arrival_ms"] for r in pending}
    outputs: dict[str, list[int]] = {r["request_id"]: [] for r in pending}
    token_times: dict[str, list[float]] = {r["request_id"]: [] for r in pending}
    done: set[str] = set()
    admitted: set[str] = set()

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    time_shift_ms = 0.0

    def emit(req_id: str, tok_id: int) -> None:
        if req_id in done:
            return
        outputs[req_id].append(int(tok_id))
        cur = (time.perf_counter() - t0) * 1000.0 + time_shift_ms
        token_times[req_id].append(cur)
        if tok_id == eos_id or len(outputs[req_id]) >= target_lens[req_id]:
            done.add(req_id)

    max_steps = sum(target_lens.values()) * 2 + len(pending) * 32 + 500
    steps = 0

    while len(done) < len(target_lens):
        steps += 1
        if steps > max_steps:
            missing = sorted(set(target_lens) - done)
            raise RuntimeError(f"Engine stalled after {steps} steps; unfinished={missing[:5]}")

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        now_ms = (time.perf_counter() - t0) * 1000.0 + time_shift_ms

        arrivals = []
        while pending and pending[0]["arrival_ms"] <= now_ms:
            req = pending.pop(0)
            admitted.add(req["request_id"])
            arrivals.append(req)

        active_unfinished = len(admitted - done)
        if not arrivals and active_unfinished == 0 and pending:
            gap = pending[0]["arrival_ms"] - now_ms
            if gap > 0:
                time_shift_ms += gap
                now_ms += gap
            while pending and pending[0]["arrival_ms"] <= now_ms:
                req = pending.pop(0)
                admitted.add(req["request_id"])
                arrivals.append(req)

        engine.step(arrivals, emit)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    makespan_ms = (time.perf_counter() - t0) * 1000.0
    peak_mib = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if device.startswith("cuda")
        else 0.0
    )

    ttfts = []
    worst_gaps = []
    for req_id, times in token_times.items():
        if times:
            ttfts.append(max(0.0, times[0] - arrival_map[req_id]))
            if len(times) > 1:
                gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
                worst_gaps.append(max(gaps))

    return {
        "makespan": round(makespan_ms, 1),
        "p95_TTFT": round(_percentile(ttfts, 95.0), 1),
        "p95_worst_gap_ms": round(_percentile(worst_gaps, 95.0), 1),
        "peak_MiB": round(peak_mib, 1),
        "outputs": outputs,
    }


def _diagnose_mismatches(
    model,
    device: str,
    requests: list[dict],
    base_out: dict[str, list[int]],
    opt_out: dict[str, list[int]],
) -> tuple[str, list[dict]]:
    req_map = {r["request_id"]: r for r in requests}
    matched = 0
    diagnostics = []

    for req_id, b_toks in base_out.items():
        o_toks = opt_out.get(req_id, [])
        if b_toks == o_toks:
            matched += 1
            continue

        diff_idx = next(
            (i for i, (a, b) in enumerate(zip(b_toks, o_toks)) if a != b),
            min(len(b_toks), len(o_toks)),
        )
        b_tok = b_toks[diff_idx] if diff_idx < len(b_toks) else None
        o_tok = o_toks[diff_idx] if diff_idx < len(o_toks) else None

        prefix = req_map[req_id]["prompt_ids"] + b_toks[:diff_idx]
        with torch.inference_mode():
            logits = model(
                input_ids=torch.tensor([prefix], dtype=torch.long, device=device)
            ).logits[0, -1]
            vals, idxs = torch.topk(logits, 2)
            top1_id, top2_id = int(idxs[0].item()), int(idxs[1].item())
            top1_v, top2_v = float(vals[0].item()), float(vals[1].item())
            gap = top1_v - top2_v
            opt_v = float(logits[o_tok].item()) if o_tok is not None else float("nan")
            opt_gap = (top1_v - opt_v) if o_tok is not None else float("nan")

        if gap < 0.05 and o_tok == top2_id:
            verdict = "FP16_NEAR_TIE (benign rounding)"
        elif opt_gap < 0.05:
            verdict = "FP16_NEAR_TIE (benign rounding)"
        else:
            verdict = "LIKELY_BUG (investigate engine)"

        diagnostics.append({
            "request_id": req_id,
            "first_diff": diff_idx,
            "base_tok": b_tok,
            "opt_tok": o_tok,
            "top1_id": top1_id,
            "top1_val": round(top1_v, 4),
            "top2_id": top2_id,
            "top2_val": round(top2_v, 4),
            "top1_minus_top2": round(gap, 4),
            "top1_minus_opt": round(opt_gap, 4),
            "verdict": verdict,
        })

    return f"{matched}/{len(base_out)}", diagnostics


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = _detect_model_id()

    print(f"src/driver.py dtype references: {_inspect_driver_dtype()}")
    print(f"Loading model: {model_id} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    eos_id = int(tokenizer.eos_token_id)

    with torch.inference_mode():
        _ = model(input_ids=torch.tensor([[eos_id]], device=device), use_cache=True)
    if device == "cuda":
        torch.cuda.synchronize()

    scenarios = _build_scenarios(tokenizer)
    summary: dict[str, dict] = {}

    for name, (max_active, requests) in scenarios.items():
        print(
            f"\n================ TEST: {name} "
            f"(n={len(requests)}, max_active={max_active}) ================"
        )
        ctx = StressContext(target=model, device=device, eos_id=eos_id, max_active=max_active)

        base_eng = NaiveBaselineEngine(ctx)
        base_res = _run_trace(base_eng, requests, eos_id, device)
        del base_eng

        opt_eng = submission.make_engine(ctx, "optimized")
        opt_res = _run_trace(opt_eng, requests, eos_id, device)
        del opt_eng

        exact_str, diagnostics = _diagnose_mismatches(
            model, device, requests, base_res["outputs"], opt_res["outputs"]
        )
        speedup = round(base_res["makespan"] / max(opt_res["makespan"], 1e-6), 2)
        all_benign = all("FP16_NEAR_TIE" in d["verdict"] for d in diagnostics)
        status = (
            "PASS (>=2x)"
            if speedup >= 2.0 and not diagnostics
            else ("PASS_NEAR_TIE" if speedup >= 2.0 and all_benign else "CHECK")
        )

        print(
            f"[baseline ] makespan={base_res['makespan']:7.1f} ms | "
            f"p95_TTFT={base_res['p95_TTFT']:7.1f} ms | "
            f"p95_gap={base_res['p95_worst_gap_ms']:6.1f} ms | peak_MiB={base_res['peak_MiB']:6.1f}"
        )
        print(
            f"[optimized] exact={exact_str:<5} | makespan={opt_res['makespan']:7.1f} ms | "
            f"p95_TTFT={opt_res['p95_TTFT']:7.1f} ms | "
            f"p95_gap={opt_res['p95_worst_gap_ms']:6.1f} ms | peak_MiB={opt_res['peak_MiB']:6.1f} | "
            f"speedup={speedup:.2f}x [{status}]"
        )
        for d in diagnostics:
            print(
                f"  DIAG {d['request_id']}@{d['first_diff']}: "
                f"base={d['base_tok']} opt={d['opt_tok']} | "
                f"top1={d['top1_id']}({d['top1_val']}) top2={d['top2_id']}({d['top2_val']}) | "
                f"gap={d['top1_minus_top2']} opt_gap={d['top1_minus_opt']} -> {d['verdict']}"
            )

        summary[name] = {
            "num_requests": len(requests),
            "max_active": max_active,
            "exact": exact_str,
            "diagnostics": diagnostics,
            "speedup": speedup,
            "baseline": {k: v for k, v in base_res.items() if k != "outputs"},
            "optimized": {k: v for k, v in opt_res.items() if k != "outputs"},
        }

    print("\n============================ STRESS TEST PART 2 SUMMARY ============================")
    print(
        f"{'Scenario':<24} | {'Exact':<6} | {'Base_ms':>8} | {'Opt_ms':>8} | "
        f"{'Speedup':>7} | {'Opt_TTFT':>8} | {'Opt_gap':>7} | {'Opt_MiB':>7}"
    )
    print("-" * 96)
    for name, s in summary.items():
        b = s["baseline"]
        o = s["optimized"]
        print(
            f"{name:<24} | {s['exact']:<6} | {b['makespan']:7.1f} | {o['makespan']:7.1f} | "
            f"{s['speedup']:6.2f}x | {o['p95_TTFT']:7.1f} | {o['p95_worst_gap_ms']:6.1f} | {o['peak_MiB']:7.1f}"
        )

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_id": model_id,
                "driver_dtype_refs": _inspect_driver_dtype(),
                "scenarios": summary,
            },
            f,
            indent=2,
        )
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()