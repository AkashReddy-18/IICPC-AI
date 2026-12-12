# Drafts on Two Clocks

**Participant scoring rules · 100 points**

## Scoring at a glance

| Criterion | Points | Evidence |
| --- | ---: | --- |
| Exact greedy output | 30 | Hidden replay and independent oracle |
| Benchmark A · Burst p95 time to first token | 20 | Hidden driver timestamps |
| Benchmark B · Pressure p95 worst inter-token gap | 20 | Hidden driver timestamps for designated streams |
| Reproducible experiment and analysis | 20 | Submitted commit, report and raw results |
| Live technical check | 10 | Fresh mini-trace and code walkthrough |
| **Total** | **100** | |

## Numerical scoring · 70 points

The reference is the supplied target-only engine. It admits requests FIFO up to eight active requests. In each step, it advances each decoding request by one token in admission order and then runs one 128-token prefill chunk for the oldest request still in prefill. Every forward contains one request. The oracle runs each request alone with the same chunk size and greedy argmax. EOS is an ordinary token during the benchmark. Every request commits its specified number of tokens.

The official suite contains **four hidden Burst traces and four hidden Streaming Pressure traces**. Each trace is an independent replay with fresh request and KV state. The fixed suite and the scoring rules are the same for all teams. Public traces are practice only. The report still requires baseline, optimized and ablation on the two public traces; the official numerical score uses only the judge baseline and the submitted optimized variant.

For each official trace and each scored variant, the runner warms up on fixed public inputs and takes three measurements with fresh state. The judge timestamps commits on receipt from the worker; baseline and optimized use the same IPC path. Load and warmup are outside the timed region. Use the median of each metric across the three runs. Within a run, nearest-rank p95 is the value at one-based index `ceil(0.95 × n)`. Each timed replay has a 90-second limit.

### Exact greedy output · 30

For each of the eight traces, compute the fraction of requests whose complete token sequence and count match the independent oracle. Take the lowest fraction across the three optimized runs. Average these eight fractions equally and multiply by 30. A callback violation, timeout or crash gives zero correctness for that trace. Other traces are scored independently. A reference failure invalidates the official comparison; judges must resolve it before awarding a score.

### Benchmark A · Burst · 20

For each request, subtract its scheduled release time from its first commit timestamp. Take p95 across every request in the trace. A trace is latency-eligible only if all requests are exact in all three optimized runs and its median makespan is at most 125% of the baseline median makespan. Makespan is final commit time minus earliest scheduled arrival time.

### Benchmark B · Streaming Pressure · 20

Four designated steady streams arrive at zero. The first fourth-token commit among them triggers the remaining requests, whose scheduled arrival times are the trigger timestamp plus their fixture-defined offsets. Delivery at the next driver step includes any delay in TTFT. The engine does not receive the steady label.

For each of the four steady streams, take its largest gap across all its consecutive token pairs. The primary metric is nearest-rank p95 across these four maxima. Long or delayed request gaps do not enter the primary metric. A trace is latency-eligible only if all requests are exact in all three optimized runs, and both its median p95 TTFT (across every request) and median makespan are at most 125% of the respective baseline medians.

### Convert timing to points and aggregate

For each latency-eligible trace, let B be the baseline median primary metric and T be the optimized median primary metric, in milliseconds. Define its normalized score as `20 × min(1, B / (2 × max(0.001, T)))`. An inexact trace, invalid team run or guard failure earns zero for its latency score. A reference failure is not a team failure and invalidates the numerical comparison until resolved.

Average the four normalized Burst scores to obtain the Burst points (maximum 20). Separately average the four normalized Pressure scores to obtain the Pressure points (maximum 20). Each trace therefore contributes up to five latency points to its family. No trace is weighted by its request count or runtime. Add the two family scores and exact-output points for the subtotal out of 70. No timing failure is dropped from an average. Round only the final total to two decimals.

Example: if all outputs are exact and all guards pass, normalized Burst scores of 20, 16, 10, 14 give 15 points; Pressure scores of 15, 20, 10, 15 give 15 points. The numerical subtotal is 30 + 15 + 15 = 60/70. Baseline parity on every trace with exact outputs gives 50/70.

## Report and experimental evidence · 20 points

| Check | Points | Award full credit when |
| --- | ---: | --- |
| Rerunnable submission | 5 | The team’s documented public practice command starts from the submitted commit and writes the required raw JSON. |
| Controlled comparison | 5 | Baseline, optimized, and ablation run on both practice workloads. The ablation changes one identified mechanism and leaves the workload and environment fixed. |
| Measurement to mechanism | 5 | The team links a measured difference to an inference counter or a trace and identifies the code responsible. |
| Limits and interpretation | 5 | The report explains a real regression, surprising result, or observed limit and the likely cause. |

Give 0 for absent evidence, 2.5 for incomplete evidence, and 5 for evidence that meets the full-credit description. A measured regression can receive full report credit when the experiment is sound. Evaluate the report’s technical content and use the live check to confirm authorship and understanding.

## Live technical check · 10 points

Allow five minutes with the runtime ready. Use the same two tasks for every team.

1. **Fresh run · 5 points.** Run the fixed public-derived mini-trace once using the optimized adapter with the judges. This is a correctness and understanding check, not another private latency score. The fixed mini-trace uses four short burst requests and four steady streams followed by two long prompts. Award 5 when both optimized outputs are exact and the team shows the timestamp records, 2.5 when one workload is exact and the team shows its records, or 0 otherwise.
2. **Code walkthrough · 5 points.** Ask the team to identify one inference decision in code and explain one timestamp or counter that shows its effect on the live or practice trace. Award 2.5 for each of those two checks.
