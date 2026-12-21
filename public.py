import json
from types import SimpleNamespace
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from submission import make_engine

with open("public-oracle.json") as f:
    oracle = json.load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(oracle["target"], revision=oracle["revision"])
model = AutoModelForCausalLM.from_pretrained(
    oracle["target"], revision=oracle["revision"], dtype=dtype
).to(device).eval()

ctx = SimpleNamespace(
    target=model,
    device=device,
    eos_id=int(tokenizer.eos_token_id),
    max_active=8,
)

for variant in ("optimized", "ablation"):
    eng = make_engine(ctx, variant)
    emitted = []

    def emit(rid: str, tok: int) -> None:
        assert rid == oracle["request"]["request_id"]
        emitted.append(int(tok))

    eng.step([dict(oracle["request"])], emit)
    while len(emitted) < oracle["request"]["output_tokens"]:
        eng.step([], emit)

    expected = oracle["expected_token_ids"]
    status = "PASS" if emitted == expected else "FAIL"
    print(f"[{variant:9s}] {status} | got={emitted} | expected={expected}")