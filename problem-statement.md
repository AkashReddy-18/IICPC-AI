# Drafts on Two Clocks

**Participant brief · AI inference systems challenge**

## The problem

A team runs a language model on one GPU. Some requests have just arrived and need their first token. Others are already streaming and need their next token. A long prompt can occupy the GPU while active streams pause. Giving all GPU time to active streams can leave new requests waiting.

Build a local inference engine that improves this trade-off. Your engine receives tokenized requests as they arrive and streams committed token IDs. The target model’s greedy output is the correctness contract. The two clocks measure how long a new request waits for its first token and how long a running stream stalls between tokens.

For example, four short requests may already be decoding when two 768-token prompts arrive. Running those prefills as one large batch may help the newcomers and cause a pause on all four active streams. Smaller chunks create more opportunities to decode, with a cost in scheduling and kernel overhead. Use measurements to decide what your engine should do.

## What you can build

Implement at least one mechanism in the inference path and make it possible to disable or replace it for a controlled comparison. Possible directions include:

- **Scheduling and batching.** Choose prefill chunk sizes, decode batch composition, or admission priorities based on the current queue and cache state.
- **Speculative verification.** Use a small draft model or token lookup to propose continuations. Change draft length or verification batch shape as load changes. Commit only target-verified tokens and roll back rejected state.
- **Cache management.** Reuse matching prefixes, change cache layout, or reduce state-management overhead while preserving exact outputs.

These are starting points. A well-tested change in one area is sufficient. You may use libraries, kernels, and existing model code. Identify the part your team implemented and show it running. The mechanism, source layout, and internal language are your choice. The benchmark adapter is Python.

## Runtime and model

- All scored runs use **one NVIDIA T4 in a Google Colab hosted runtime**. Select T4 GPU under **Runtime → Change runtime type** and confirm the device with `nvidia-smi`. The runner rejects other GPU models.
- Use the pinned **Qwen/Qwen2.5-1.5B base target in FP16**. The judge driver loads the target and exposes it to your adapter. Use the identical checkpoint and precision in your practice code and in any alternative target runtime. You may use **Qwen/Qwen2.5-0.5B** as a draft on the same GPU.
- Install `benchmark/requirements-t4.txt`. Scored runs use PyTorch **2.12.0+cu126** and Transformers **5.15.1**. The reference uses PyTorch scaled dot-product attention.
- Weights, runtime setup, and warmup are outside the timed replay. After the clock starts, process each request on the assigned GPU with no outbound inference calls. Your engine may queue excess work and admit up to eight requests at a time.
- Select T4 before uploading the kit. Switching runtimes can clear `/content` and notebook variables, so rerun setup after a switch. A Colab T4 is mandatory for the submitted measurements and official scoring. You can prepare inputs and debug the adapter on CPU.

Colab GPU access varies with availability and usage limits. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

Model checkpoints are pinned in the runner. [Target checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) · [Optional draft checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

## Request and streaming contract

The driver calls `engine.step(arrivals, emit)` repeatedly. It supplies each arrived request only once. Keep unfinished requests in your own engine state and make progress even when `arrivals` is empty. Each request has four fields.

| Field | Meaning |
| --- | --- |
| `request_id` | Unique string within the replay. |
| `arrival_ms` | Scheduled release time in milliseconds from replay start. Can be fractional for requests triggered during Streaming Pressure. |
| `prompt_ids` | Nonempty list of target-tokenizer IDs, at most 768. |
| `output_tokens` | Exact output length from 1 to 64. |

Call `emit(request_id, token_id)` inside `step` as soon as a committed token is host-ready. Each request emits exactly `output_tokens` tokens, even if the target chooses EOS along the way. Use at most eight commits per request per call to `step`. The full output must match the oracle’s per-position target argmax, with the lowest ID winning a tie. Verify a draft proposal before emitting it.

Do not buffer ready output to manipulate timing, identify workloads by request ID, read future arrivals, or reuse prompt-derived state across separate timed trials. Prefix reuse based on inputs already seen in the current replay is allowed. Reports and scores use the committed token stream and independently recorded timestamps.

## Two benchmark families and public practice traces

The exact public traces below are for practice and report evidence. Official scoring uses four fixed, organizer-only traces per family (eight in total). They use the same adapter and metrics but are not limited to the public request counts, prompt lengths, output lengths, arrival patterns or prompt content.

### A · Burst

The practice trace sends 12 requests. Each generates exactly 24 tokens. In each row, prompt lengths are listed in release order.

| Release (ms) | Prompt lengths (tokens) |
| ---: | --- |
| 0 | 128, 512, 512, 256 |
| 80 | 128, 512, 256 |
| 160 | 512, 128, 256 |
| 240 | 512, 128 |

For every request, subtract its scheduled release time from its first commit time. Sort the 12 differences and take p95 by nearest rank. This is the **12th value**. Queueing and prefill count.

### B · Streaming Pressure

At time zero, release four steady streams with 128 prompt tokens and 48 output tokens each. Set the trigger time to the first instant any steady stream commits its fourth token. Release two 768-token prompts at each of **0, 40, 100 and 160 ms after the trigger**. Each long request generates 16 tokens. The runner withholds cohort labels from the engine.

For each steady stream, compute its largest gap across its 47 consecutive token pairs. Sort the four maxima and take p95 by nearest rank. This is the **fourth value**. Long-request gaps do not enter this metric.

### Official evaluation envelope

Your implementation must handle all valid requests in the following bounds, not only the two public examples. Hidden inputs, arrival offsets and oracle outputs are not distributed. The private suite is frozen before judging and identical for all teams.

| Property | Official bounds |
| --- | --- |
| Requests per trace | Burst: 1–24; Pressure: 5–24, including four designated steady streams |
| Prompt length | 1–768 target-tokenizer IDs per request |
| Output budget | 1–64 tokens per request; designated steady streams: 12–64 |
| Release offsets | Integer 0–5,000 ms; simultaneous and irregular arrivals allowed |
| Pressure trigger | Four steady streams at time zero; first fourth-token commit triggers delayed requests, at least one at offset zero |
| Active requests | At most eight; queue excess arrivals |
| Prompt content | Valid token IDs, possibly repeated prompts, shared prefixes, near matches, diverse content and non-aligned lengths |
| Replay deadline | 90 seconds from replay start, including release waits and processing |

For Burst, use nearest-rank p95 across all request TTFT values. For Pressure, take each designated stream's largest gap across its actual consecutive token pairs, then nearest-rank p95 across the four maxima. There is no fixed output length or wave count in private traces. The judge computes all metrics from actual committed outputs, not team-reported timings. All eight traces contribute to scoring; see the scoring rules for aggregation and guard conditions.

Do not infer cohort membership, future inputs or fixture identity from request IDs, release patterns or other benchmark-specific clues. Scheduling based on the actual arrived request's length, observed queue and cache state is allowed. The engine must remain correct for valid inputs regardless of whether they resemble practice examples.

### How you receive the inputs

`public-workloads.json` contains the practice prompt text, lengths, and release offsets. Run `python benchmark/prepare_inputs.py --out public-inputs.json` or use the Colab notebook. The converter uses the pinned target tokenizer without added special tokens. For each `topic`, it starts the records at that index, wraps around, then repeats and truncates the token IDs to the requested `prompt_tokens` length. The output has `burst` and `pressure` arrays of tokenized requests.

The fixture's `steady` field selects which pressure streams count in the metric. Before a trigger, hold back the other pressure requests. Convert their offsets to absolute replay times when the trigger fires. The driver calls `step` with released requests only, and leaves out `steady`. During judging, the organizer driver uses the same input format with a fixed private suite. Your adapter receives requests through `step` in both settings.

### Run your practice experiment

Write your own practice driver, target-only baseline, and engine. For the baseline, admit FIFO up to eight requests. In each step, decode one token for each already-decoding request in admission order, then process one 128-token prefill chunk for the oldest request still in prefill. Use one request per forward. Commit the first token from the final prefill chunk’s logits. Feed that committed token into the next decode forward.

Before timing each variant on each workload, warm up with two requests at time zero. The first has 32 copies of token ID 17 and the second has 160 copies of token ID 21. Both emit three tokens. Then start a host monotonic clock with fresh engine state. Before each step, pass all due arrivals in scheduled time order. Break ties by fixture order. Timestamp every host-ready commit inside the callback. Wait until the next release if no admitted or queued work remains. Stop after the step that completes every request’s token budget.

Use `adapter-canary.json` for a hand-checkable example of output ordering, argmax ties and EOS handling. Its four expected tokens come from the included synthetic logits. An official Qwen canary, when supplied with the event files, gives four reference token IDs from a Colab T4. To debug a mismatch, find the first different token in a request. Check its input prefix, position, and the argmax for that position before looking at later tokens.

Run three times per variant for each workload. Use your baseline to check every token before interpreting timings. Compare the baseline, optimized design, and one ablation that disables or replaces your mechanism. The official 40 latency points come from the private judge replays. Only the published practice pair is required for the report. We recommend additional local tests with short and non-aligned prompts, mixed output budgets, more than eight queued requests, irregular release times, and repeated or nearly matching prefixes. Do not assume EOS ends a request.

## Judge adapter

`submission.py` exports `make_engine(context, variant)`. Return a fresh object with `step(arrivals, emit) -> None`. `arrivals` is a list of request dictionaries and may be empty. Call `emit(str_request_id, int_token_id)` synchronously during the step. Use a Python integer for the token ID. Support both `"optimized"` and `"ablation"`.

| Context attribute | Value on the judge T4 |
| --- | --- |
| `context.target` | Loaded Transformers `Qwen2ForCausalLM` in FP16 and evaluation mode on CUDA. Keep its weights fixed. |
| `context.device` | Python string `"cuda"`. |
| `context.eos_id` | Python integer for the target EOS ID. The benchmark still requires the full token budget. |
| `context.max_active` | Python integer `8`. |

Use attribute access, for example `context.target`. The judge calls the factory for warmup and again for every measured replay. You may keep immutable weights and compiled code in the worker process. The request queue, KV state and any prefix-derived cache start empty on each call.

## Deliverable 1 · Hand-typed project report

Submit a **3–5 page PDF** written and typed by the team in its own words. Follow the outline below.

1. **Hypothesis.** What trade-off did you optimize? What did you expect on each workload?
2. **Design.** Explain one full step of your engine, its cache ownership and how it preserves exact output. Point to the main implementation files.
3. **Measurements.** For each variant, report exact-request fraction and makespan on both workloads, Burst p95 time to first token, and Pressure p95 time to first token and p95 worst gap. Report peak allocated GPU MiB. Reset `torch.cuda.reset_peak_memory_stats()` after warmup and before timing each fresh replay, then read `torch.cuda.max_memory_allocated() / 2**20` after the replay. Link the raw run JSON.
4. **Analysis.** Explain one real win or regression using a relevant internal counter or a timestamped trace. Describe one observed failure mode or limit.
5. **Contributions.** List team contributions, reused code and any AI-assisted coding. Normal spelling and accessibility tools are welcome. The technical narrative and interpretation must be the team’s own writing.

## Deliverable 2 · GitHub repository

Make the GitHub repository public before the submission deadline. Submit its URL and full Git commit SHA using the event announcement’s instructions. Use these paths in the judged commit.

```text
README.md               Install, run and design entry points
submission.py           Benchmark adapter exporting make_engine
requirements.txt        Additional installable dependencies
report.pdf              Hand-typed project report
results/
  practice.json         Raw output from your public practice command
```

Keep these paths so judges can run every project the same way. Organize source, tests, notebooks, kernels, diagrams, and further results as you choose. The README must give one command that reproduces `results/practice.json`. An empty requirements file is fine when the supplied environment is sufficient.

In `environment`, record `gpu`, `torch`, `transformers`, and `target_revision`. Under `workloads.burst` and `workloads.pressure`, include `baseline`, `optimized`, and `ablation`, each with a `trials` array of three records. Each trial contains `peak_allocated_mib` and three fields keyed by request ID. Use `token_ids` for the emitted integer list, `scheduled_arrival_ms` for one scheduled time, and `commit_ms` for the list of actual commit times. Both time fields are elapsed milliseconds from the start of that replay.

## How to make a strong submission

Judges run the submitted adapter on the private suite, reproduce one public comparison using the team’s command, and ask the team to trace one scheduler or cache decision. A measured regression with a clear explanation can earn full experimentation credit.

