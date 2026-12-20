from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace#can attach variables directly without writing whole class

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT=Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import BaselineEngine
from submission import make_engine

MODEL_ID="Qwen/Qwen2.5-1.5B"
REVISION="8faed761d45a263340a0528343f099c05c9a4323"

def p95nearest(values: list[float])->float:
    ordered=sorted(values)
    idx=math.ceil(0.95*len(ordered))-1
    return ordered[max(0, idx)]

def build_engine(ctx, variant:str):
    if variant=="baseline":
        return BaselineEngine(ctx, chunk_size=128)
    return make_engine(ctx, variant)#if not base line it returns as per optimized or abilation

def run_warmup(ctx, variant:str)->None:#first time CUDA compiles and allocate memory which is slow
    eng=build_engine(ctx, variant)
    warmup_requests=[
        {"request_id": "w0", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "w1", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]#two fake requests (32 × token 17 and 160 × token 21, 3 tokens each)
    counts={"w0":0, "w1":0}#dict counting how many tokens each warmup request has emitted so far
    def emit(rid: str, tok: int)->None:
        counts[rid]+=1
    eng.step(warmup_requests, emit)
    while counts["w0"]<3 or counts["w1"]<3:#keeps stepping with an empty list until both request emit 3 tokens
        eng.step([], emit)

def run_trial(ctx, variant: str, workload_name: str, raw_requests: list[dict])->tuple[dict, dict]:
    run_warmup(ctx, variant)

    if torch.cuda.is_available():
        torch.cuda.synchronize()#GPU runs asynchronusly
        torch.cuda.reset_peak_memory_stats()

    eng=build_engine(ctx, variant)

    pending=[]#waiting requests to release into eng.step()
    held_back=[]#used only under pressure mode. holds the delayed 768-token prompts until the 4th-token trigger fires
    steady_ids=set()

    for idx, req in enumerate(raw_requests):
        clean_req={
            "request_id": req["request_id"],
            "arrival_ms":float(req["arrival_ms"]),
            "prompt_ids":list(req["prompt_ids"]),
            "output_tokens": int(req["output_tokens"]),
        }
        if workload_name=="pressure" and not req.get("steady", False):
            held_back.append((idx, clean_req))
        else:
            if req.get("steady", False):#If the "steady" key doesn't exist in the dictionary, 
                #.get() returns False instead of crashing with a KeyError.
                steady_ids.add(req["request_id"])
            pending.append((clean_req["arrival_ms"], idx, clean_req))
    pending.sort(key=lambda item:(item[0], item[1]))#sorted by (arrival, original_idx)

    records={
        req["request_id"]:#creates an empty log book entry for every request id 
        {
            "token_ids":[],
            "scheduled_arrival_ms":float(req["arrival_ms"]),
            "commit_ms":[],
        }
        for req in raw_requests
    }
    target_counts={req["request_id"]:int(req["output_tokens"]) for req in raw_requests}#quick lookup dict
    total_requests=len(raw_requests)
    released_counts=0#how many entered the engine
    finished_count=0#how many have finished all their output tokens
    triggered=False#pressure trigger is fired or not

    start_ms=time.perf_counter()*1000.0

    def emit(rid: str, tok: int):#records token and the exact time it arrived
        nonlocal finished_count, triggered
        now_ms=time.perf_counter()*1000.0-start_ms
        rec=records[rid]
        rec["token_ids"].append(int(tok))
        rec["commit_ms"].append(now_ms)

        if len(rec["token_ids"])==target_counts[rid]:#If this was the request's last token, count it as finished.
            finished_count+=1

        if workload_name=="pressure" and not triggered and rid in steady_ids and len(rec["commit_ms"])==4:
            triggered=True
            for org_idx, hreq in held_back:
                abs_arrival=now_ms+hreq["arrival_ms"]
                hreq["arrival_ms"]=abs_arrival
                records[hreq["request_id"]]["scheduled_arrival_ms"]=abs_arrival
                pending.append((abs_arrival, org_idx, hreq))
            pending.sort(key=lambda item: (item[0], item[1]))

    while finished_count<total_requests:
        now_ms=time.perf_counter()*1000.0-start_ms
        due=[]
        while pending and pending[0][0]<=now_ms:
            _, _, req=pending.pop(0)
            due.append(req)
            released_counts+=1
        in_flight=released_counts-finished_count#still running requests
        if due or in_flight>0:
            eng.step(due, emit)
        elif pending:
            sleep_s=max(0.0, (pending[0][0]-now_ms)/1000.0)
            time.sleep(sleep_s)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_mib=torch.cuda.max_memory_allocated()/(2**20)
    else:
        peak_mib=0.0
    counters={
        "decode_forwards": getattr(eng, "decode_forwards", None),
        "prefill_forwards": getattr(eng, "prefill_forwards", None),
        "idle_chunk_uses": getattr(eng, "idle_chunk_uses", None),
        "busy_chunk_uses": getattr(eng, "busy_chunk_uses", None),
    }
    trial_out={"peak_allocated_mib": round(peak_mib, 2)}
    trial_out.update(records)
    return trial_out, counters

def summarize_trial(trail: dict, raw_requests: list[dict], workload_name: str)->dict:
    all_arrivals=[]
    all_commits=[]
    ttfts=[]
    steady_max_gaps=[]

    for req in raw_requests:
        rid=req["request_id"]
        rec=trail[rid]
        sched=rec["scheduled_arrival_ms"]
        commits=rec["commit_ms"]
        all_arrivals.append(sched)
        all_commits.extend(commits)#.append() would add the whole list as a nested list; 
        #.extend() pours every timestamp from commits directly into all_commits as flat numbers.
        ttfts.append(commits[0]-sched)#time for first token

        if workload_name=="pressure" and req.get("steady", False):
            gaps=[commits[i]-commits[i-1] for i in range(1, len(commits))]
            steady_max_gaps.append(max(gaps))

    summary={
        "makespan_ms":max(all_commits)-min(all_arrivals),#last commit anywhere minus earliest scheduled arrival
        "p95_ttft_ms":p95nearest(ttfts),
        "peak_mib":trail["peak_allocated_mib"],
    }
    if workload_name=="pressure":
        summary["p95_worst_gap_ms"]=p95nearest(steady_max_gaps)
    return summary

def main()->None:
    inputs_path=REPO_ROOT/"public-inputs.json"
    if not inputs_path.is_file():
        raise FileNotFoundError(
            "public-inputs.json not found. Run: python benchmark/prepare_inputs.py --out public-inputs.json"
        )
    data=json.loads(inputs_path.read_text())
    device="cuda"  if torch.cuda.is_available() else "cpu"
    dtype=torch.float16 if device=="cuda" else torch.float32

    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)#load tokenizer
    model=AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=dtype
    ).to(device)
    model.eval()#load model
    ctx=SimpleNamespace(
        target=model,
        device=device,
        eos_id=int(tokenizer.eos_token_id),
        max_active=8,
    )

    output={
        "environment":{
            "gpu":torch.cuda.get_device_name(0) if device=="cuda" else "cpu",
            "torch": torch.__version__,
            "transformers":transformers.__version__,
            "target_revision":REVISION,
        },
        "workloads":{"burst":{}, "pressure":{}},
        "summary":{"burst":{}, "pressure":{}},
    }

    for wname in ["burst", "pressure"]:
        print(f"\n=== Workload: {wname} ===")
        for variant in ["baseline", "optimized", "ablation"]:
            trials=[]
            summaries=[]
            last_counters={}

            for _ in range(3):
                trail_data, counters=run_trial(ctx, variant, wname, data[wname])
                trials.append(trail_data)
                summaries.append(summarize_trial(trail_data, data[wname], wname))
                last_counters=counters

            output["workloads"][wname][variant]={"trials": trials}

            ref=output["workloads"][wname]["baseline"]["trials"][0]
            exact_trials=[]
            for t in trials:
                exact=sum(
                    1
                    for r in data[wname]
                    if t[r["request_id"]]["token_ids"]==ref[r["request_id"]]["token_ids"]
                )
                exact_trials.append(f"{exact}/{len(data[wname])}")

            makespans=[s["makespan_ms"] for s in summaries]
            ttfts=[s["p95_ttft_ms"] for s in summaries]
            mibs=[s["peak_mib"] for s in summaries]

            med_makespan=statistics.median(makespans)
            med_ttft=statistics.median(ttfts)
            med_mib=statistics.median(mibs)

            var_makespan=statistics.variance(makespans) if len(makespans)>1 else 0.0
            var_ttft=statistics.variance(ttfts) if len(ttfts)>1 else 0.0
            var_mib=statistics.variance(mibs) if len(mibs)>1 else 0.0

            line=(
                f"[{variant:9s}] exact={exact_trials} | "
                f"makespan={med_makespan:.1f} ms | "
                f"p95_TTFT={med_ttft:.1f} ms | "
                f"peak_MiB={med_mib:.1f}"
            )

            variant_summary={
                "exact": exact_trials,
                "medians": {
                    "makespan_ms": round(med_makespan, 1),
                    "p95_ttft_ms": round(med_ttft, 1),
                    "peak_mib": round(med_mib, 1),
                },
                "variance": {
                    "makespan_ms": round(var_makespan, 2),
                    "p95_ttft_ms": round(var_ttft, 2),
                    "peak_mib": round(var_mib, 2),
                },
                "counters": last_counters,
            }

            if wname=="pressure":
                gaps=[s["p95_worst_gap_ms"] for s in summaries]
                med_gap=statistics.median(gaps)
                var_gap=statistics.variance(gaps) if len(gaps)>1 else 0.0
                line+=f" | p95_worst_gap_ms={med_gap:.1f}ms"
                variant_summary["medians"]["p95_worst_gap_ms"]=round(med_gap, 1)
                variant_summary["variance"]["p95_worst_gap_ms"]=round(var_gap, 2)
            if last_counters["prefill_forwards"] is not None:
                line+=f" | counters={last_counters}"
            output["summary"][wname][variant]=variant_summary
            print(line)

    result_dir=REPO_ROOT/"results"
    result_dir.mkdir(exist_ok=True)
    out_file=result_dir/"practice.json"
    out_file.write_text(json.dumps(output, indent=2))
    print(f"\nsaved {out_file}")

if __name__=="__main__":
    main()