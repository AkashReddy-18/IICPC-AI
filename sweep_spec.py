from datetime import datetime
import gc
import json
import os
import torch

import submission
import src.driver as driver

SPEC_K_VALUES = [4, 6, 8]
NGRAM_SIZES = [3, 4, 5]

SUMMARY_IN = os.path.join("results", "summary.json")
SWEEP_OUT = os.path.join("results", "spec_sweep_summary.json")

_ORIG_MAKE_ENGINE = submission.make_engine


def _bind_spec_args(spec_k: int, ngram_size: int) -> None:
    def _patched_make_engine(context, variant: str):
        eng = _ORIG_MAKE_ENGINE(context, variant)
        if variant == "optimized":
            eng.spec_k = spec_k
            eng.ngram_size = ngram_size
            if hasattr(eng, "ngram_sizes"):
                eng.ngram_sizes = (ngram_size,)
        return eng

    submission.make_engine = _patched_make_engine
    if hasattr(driver, "make_engine"):
        driver.make_engine = _patched_make_engine


def _save_sweep(combinations: dict) -> None:
    os.makedirs(os.path.dirname(SWEEP_OUT) or ".", exist_ok=True)
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "grid": {
            "spec_k": SPEC_K_VALUES,
            "ngram_size": NGRAM_SIZES,
        },
        "combinations": combinations,
    }
    with open(SWEEP_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _print_leaderboard(combinations: dict) -> None:
    rows = []
    for key, entry in combinations.items():
        b = entry.get("medians", {}).get("burst", {}).get("optimized", {})
        p = entry.get("medians", {}).get("pressure", {}).get("optimized", {})
        rows.append((
            b.get("makespan", 1e9) + p.get("makespan", 1e9),
            key,
            b.get("makespan", 0.0),
            b.get("p95_TTFT", 0.0),
            p.get("makespan", 0.0),
            p.get("p95_TTFT", 0.0),
            p.get("p95_worst_gap_ms", 0.0),
        ))
    rows.sort(key=lambda r: r[0])

    print("\n================ SWEEP LEADERBOARD (OPTIMIZED) ================")
    print(f"{'Combo':<10} | {'B_make':>8} | {'B_TTFT':>8} | {'P_make':>8} | {'P_TTFT':>8} | {'P_gap':>7}")
    print("-" * 64)
    for _, key, bm, bt, pm, pt, pg in rows:
        print(f"{key:<10} | {bm:7.1f}ms | {bt:7.1f}ms | {pm:7.1f}ms | {pt:7.1f}ms | {pg:6.1f}ms")


def main() -> None:
    combinations = {}
    total = len(SPEC_K_VALUES) * len(NGRAM_SIZES)
    idx = 0

    for spec_k in SPEC_K_VALUES:
        for ngram_size in NGRAM_SIZES:
            idx += 1
            key = f"k{spec_k}_ng{ngram_size}"
            print(f"\n================ [{idx}/{total}] {key} (spec_k={spec_k}, ngram_size={ngram_size}) ================")

            _bind_spec_args(spec_k, ngram_size)
            driver.main()

            with open(SUMMARY_IN, "r", encoding="utf-8") as f:
                run_summary = json.load(f)

            combinations[key] = {
                "spec_k": spec_k,
                "ngram_size": ngram_size,
                "timestamp": run_summary.get("timestamp"),
                "medians": run_summary.get("medians", {}),
            }

            _save_sweep(combinations)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    _print_leaderboard(combinations)
    print(f"\nSaved all {len(combinations)} combinations to {SWEEP_OUT}")


if __name__ == "__main__":
    main()