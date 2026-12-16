import json
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path("results")
SUMMARY_PATH = RESULTS_DIR / "summary.json"
HISTORY_PATH = RESULTS_DIR / "history.json"


def save_and_compare(medians: dict, tag: str = "run"):
    """
    medians format:
    {
        "burst": {
            "baseline":  {"makespan": ..., "p95_TTFT": ..., "peak_MiB": ..., "exact": ...},
            "optimized": {"makespan": ..., "p95_TTFT": ..., "peak_MiB": ..., "exact": ...},
            "ablation":  {"makespan": ..., "p95_TTFT": ..., "peak_MiB": ..., "exact": ...},
        },
        "pressure": { ... }
    }
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    entry = {
        "tag": tag,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "medians": medians,
    }

    # 1. Save clean latest snapshot (no per-token commit timestamps)
    SUMMARY_PATH.write_text(json.dumps(entry, indent=2))

    # 2. Load history and compare optimized vs previous run
    history = json.loads(HISTORY_PATH.read_text()) if HISTORY_PATH.exists() else []
    if history:
        prev = history[-1]
        print(f"\n=== Delta vs previous run ({prev['tag']}) ===")
        for workload, variants in medians.items():
            cur_opt = variants.get("optimized", {})
            prev_opt = prev["medians"].get(workload, {}).get("optimized", {})
            if not cur_opt or not prev_opt:
                continue

            parts = []
            for key in ("makespan", "p95_TTFT", "p95_worst_gap_ms", "peak_MiB"):
                if key in cur_opt and key in prev_opt:
                    diff = cur_opt[key] - prev_opt[key]
                    sign = "+" if diff >= 0 else ""
                    parts.append(f"{key}: {cur_opt[key]:.1f} ({sign}{diff:.1f})")
            print(f"  [{workload}] " + " | ".join(parts))

    # 3. Append current run to history.json
    history.append(entry)
    HISTORY_PATH.write_text(json.dumps(history, indent=2))
    print(f"Saved clean medians -> {SUMMARY_PATH} and {HISTORY_PATH}")