from datetime import datetime
import gc
import json
import os
import torch

import submission
import src.driver as driver

BUSY_CHUNK_SIZES = [128, 160, 256, 320, 384, 512]
ABLATION_BUSY_CHUNK_SIZE = 192
FIXED_SPEC_K = 8
FIXED_NGRAM_SIZE = 4
EXPECTED_WORKLOADS = ("burst", "pressure")
EXPECTED_VARIANTS = ("baseline", "optimized", "ablation")

SUMMARY_IN = os.path.join("results", "summary.json")
SWEEP_OUT = os.path.join("results", "busy_chunk_sweep_summary.json")

_ORIG_MAKE_ENGINE = submission.make_engine


def _bind_chunk_args(busy_chunk_size: int) -> None:
    def _patched_make_engine(context, variant: str):
        eng = _ORIG_MAKE_ENGINE(context, variant)
        if variant in ("optimized", "ablation"):
            eng.busy_chunk_size = (
                busy_chunk_size if variant == "optimized" else ABLATION_BUSY_CHUNK_SIZE
            )
            eng.spec_k = FIXED_SPEC_K
            eng.ngram_size = FIXED_NGRAM_SIZE
            eng.use_batch_decode = True
            eng.use_speculative = True
            eng.use_batch_prefill = True
            eng.use_persistent_cache = True
            eng.use_selective_lm_head = True
            eng.use_mixed_batching = True
            eng.use_mixed_cache = True
        return eng

    submission.make_engine = _patched_make_engine
    if hasattr(driver, "make_engine"):
        driver.make_engine = _patched_make_engine


def _verify_all_modes_and_variants(medians: dict, key: str) -> None:
    for wl in EXPECTED_WORKLOADS:
        if wl not in medians:
            raise RuntimeError(f"[{key}] Missing workload '{wl}' in {SUMMARY_IN}")
        for var in EXPECTED_VARIANTS:
            if var not in medians[wl]:
                raise RuntimeError(
                    f"[{key}] Missing variant '{var}' under workload '{wl}' in {SUMMARY_IN}"
                )


def _save_sweep(combinations: dict) -> None:
    os.makedirs(os.path.dirname(SWEEP_OUT) or ".", exist_ok=True)
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "grid": {
            "busy_chunk_size": BUSY_CHUNK_SIZES,
            "ablation_busy_chunk_size": ABLATION_BUSY_CHUNK_SIZE,
            "spec_k": FIXED_SPEC_K,
            "ngram_size": FIXED_NGRAM_SIZE,
        },
        "combinations": combinations,
    }
    with open(SWEEP_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _print_leaderboard(combinations: dict) -> None:
    rows = []
    for key, entry in combinations.items():
        b_opt = entry.get("medians", {}).get("burst", {}).get("optimized", {})
        b_abl = entry.get("medians", {}).get("burst", {}).get("ablation", {})
        p_opt = entry.get("medians", {}).get("pressure", {}).get("optimized", {})
        p_abl = entry.get("medians", {}).get("pressure", {}).get("ablation", {})
        rows.append((
            b_opt.get("makespan", 1e9) + p_opt.get("makespan", 1e9),
            key,
            b_opt.get("makespan", 0.0),
            b_abl.get("makespan", 0.0),
            b_opt.get("p95_TTFT", 0.0),
            p_opt.get("makespan", 0.0),
            p_abl.get("makespan", 0.0),
            p_opt.get("p95_TTFT", 0.0),
            p_opt.get("p95_worst_gap_ms", 0.0),
            p_opt.get("peak_MiB", 0.0),
        ))
    rows.sort(key=lambda r: r[0])

    print("\n======================== BUSY CHUNK SWEEP LEADERBOARD ========================")
    print(
        f"{'Chunk':<8} | {'B_opt':>8} | {'B_abl':>8} | {'B_TTFT':>8} | "
        f"{'P_opt':>8} | {'P_abl':>8} | {'P_TTFT':>8} | {'P_gap':>7} | {'P_MiB':>7}"
    )
    print("-" * 96)
    for _, key, bm, ba, bt, pm, pa, pt, pg, pmib in rows:
        print(
            f"{key:<8} | {bm:7.1f}ms | {ba:7.1f}ms | {bt:7.1f}ms | "
            f"{pm:7.1f}ms | {pa:7.1f}ms | {pt:7.1f}ms | {pg:6.1f}ms | {pmib:7.1f}"
        )


def main() -> None:
    combinations = {}
    total = len(BUSY_CHUNK_SIZES)

    for idx, busy_chunk_size in enumerate(BUSY_CHUNK_SIZES, start=1):
        key = f"busy{busy_chunk_size}"
        print(
            f"\n================ [{idx}/{total}] {key} "
            f"(opt={busy_chunk_size}, abl={ABLATION_BUSY_CHUNK_SIZE}) ================"
        )

        _bind_chunk_args(busy_chunk_size)
        driver.main()

        with open(SUMMARY_IN, "r", encoding="utf-8") as f:
            run_summary = json.load(f)

        medians = run_summary.get("medians", {})
        _verify_all_modes_and_variants(medians, key)

        combinations[key] = {
            "busy_chunk_size": busy_chunk_size,
            "ablation_busy_chunk_size": ABLATION_BUSY_CHUNK_SIZE,
            "spec_k": FIXED_SPEC_K,
            "ngram_size": FIXED_NGRAM_SIZE,
            "timestamp": run_summary.get("timestamp"),
            "medians": medians,
        }

        _save_sweep(combinations)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _print_leaderboard(combinations)
    print(f"\nSaved all {len(combinations)} combinations to {SWEEP_OUT}")


if __name__ == "__main__":
    main()