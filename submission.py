from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

from src.engine import PrefillDecodeEngine

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    if variant=="ablation":
        return PrefillDecodeEngine(
            context,
            idle_chunk_size=512,
            busy_chunck_size=192,
            use_batch_decode=True,
            use_speculative=True,
            use_batch_prefill=True,
            use_persistent_cache=True,
            use_selective_lm_head=True,
            use_mixed_batching=True,
            use_mixed_cache=False,
            spec_k=8,
            ngram_size=4,
        )
    return PrefillDecodeEngine(
        context,
        idle_chunk_size=512,
        busy_chunck_size=192,
        use_batch_decode=True,
        use_speculative=True,
        use_batch_prefill=True,
        use_persistent_cache=True,
        use_selective_lm_head=True,
        use_mixed_batching=True,
        use_mixed_cache=True,
        spec_k=8,
        ngram_size=4,
    )
    raise NotImplementedError("Implement the optimized and ablation variants.")
