import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

REPO_ROOT=Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import BaselineEngine
from submission import make_engine

class FakeTargetModel:#checks weather it produces according to ouptu rules or not
    """Returns fixed logits rows from adapter-canary.json one forward pass at a time."""
    def __init__(self, logit_rows):#runs once when we create the fake model
        self.logit_rows=logit_rows
        self.call_idx=0

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        seq_len=input_ids.shape[1]
        row=self.logit_rows[self.call_idx]
        self.call_idx+=1
        logits=torch.zeros((1, seq_len, len(row)), dtype=torch.float32)#(1 request, seq_len tokens, 8 vocab scores) shape of hugging face model
        logits[0, -1, :]=torch.tensor(row, dtype=torch.float32)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)

class DeterministicToyModel:#checks wether input is being proccessed correctly or not
    """Deterministic CPU model to verify multi-request exact greedy parity against BaselineEngine."""
    def __init__(self, vocab_size=32, eos_id=0):
        self.vocab_size=vocab_size
        self.eos_id=eos_id

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        batch_size, seq_len=input_ids.shape
        past_len=past_key_values.get_seq_length() if past_key_values is not None else 0#how many tokens are already cached from earlier steps

        if past_key_values is not None:#Since this fake model doesn't run real Transformer layers,
            #we still need DynamicCache to grow its token count after each chunk. Qwen2.5 attention layers do call that exact same
            dummyk=torch.zeros((batch_size, 1, seq_len, 4))
            dummyv=torch.zeros((batch_size, 1, seq_len, 4))
            past_key_values.update(dummyk, dummyv, 0)

        logits=torch.zeros((batch_size, seq_len, self.vocab_size), dtype=torch.float32)
        for pos in range(seq_len):
            abs_pos=past_len+pos#Finds the token's true position in the whole sequence
            tok=int(input_ids[0, pos].item())
            winner=self.eos_id if (abs_pos%3==1) else (((tok*7+abs_pos+3)%self.vocab_size))
            logits[0, pos, winner]=10.0

        return SimpleNamespace(logits=logits, past_key_values=past_key_values)

def test_canary():#Does my engine turn scores into the right tokens, in the right way?
    canary=json.loads((REPO_ROOT / "adapter-canary.json").read_text())

    for variant in ["optimized", "ablation"]:
        ctx = SimpleNamespace(
            target=FakeTargetModel(canary["next_token_logits"]),
            device="cpu",
            eos_id=canary["eos_id"],
            max_active=8,
        )
        engine=make_engine(ctx, variant)
        emitted=[]

        def emit(req_id, token_id):
            assert isinstance(req_id, str)
            assert isinstance(token_id, int)
            emitted.append(token_id)

        engine.step([canary["request"]], emit)#check src/engine.py
        while len(emitted)<canary["request"]["output_tokens"]:
            engine.step([], emit)#for emit check driver.py

        assert emitted==canary["expected_token_ids"], f"{variant}: {emitted} != {canary['expected_token_ids']}"
        print(f"PASS canary [{variant}]: {emitted}")

def edge_case_vs_baseline():#confirm that your chunking, positions, caches and queue handling produce exactly what the simple baseline produces.
    requests = [
        {"request_id": f"r{i}", "arrival_ms": 0.0, "prompt_ids": list(range(1, length + 1)), "output_tokens": out_len}
        for i, (length, out_len) in enumerate(
            [(1, 1), (17, 4), (129, 3), (300, 5), (64, 2), (256, 4), (5, 1), (190, 3), (70, 2), (128, 4)]
        )#out_len - tokens
    ]

    def run_all(variant):#random input for stress testing the logic
        ctx=SimpleNamespace(target=DeterministicToyModel(), device="cpu", eos_id=0, max_active=8)
        eng=BaselineEngine(ctx) if variant=="baseline" else make_engine(ctx, variant)
        outputs={r["request_id"]:[] for r in requests}
        total_needed=sum(r["output_tokens"] for r in requests)

        def emit(rid, tok):
            outputs[rid].append(tok)

        eng.step(requests, emit)#hands over all the 10 requests at once
        while sum(len(v) for v in outputs.values())<total_needed:
            eng.step([], emit)
        return outputs
    base_out=run_all("baseline")
    for variant in ["optimized", "ablation"]:
        var_out=run_all(variant)
        assert var_out==base_out, f"Mismatch in {variant}"
        print(f"PASS edge-cases [{variant}]: 10/10 exact match with baseline")

if __name__=="__main__":
    test_canary()
    edge_case_vs_baseline()