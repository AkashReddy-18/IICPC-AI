from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache


@dataclass
class RequestState:#like a dedicated folder holding everything we need about one request
    request_id: str
    prompt_ids: list[int]
    output_tokens: int#how many tokens we must generate for this reuqest before it is done
    emitted: int = 0#tracks how many tokens we have generated and sent out so far
    prefill_pos: int = 0 #tracks how many tokens from prompt_ids have processed into the KV cache 
    last_token_id: int | None = None#most recently generated token id 
    cache: DynamicCache = field(default_factory=DynamicCache)#creates a new empty dynamic cache for each request

    @property
    def is_decoding(self) -> bool:
        return self.prefill_pos >= len(self.prompt_ids)#gets the total number of tokens in the prompt. 
        #If prefill_pos has reached that length, we are done prefilling and are now in decode mode

    @property
    def is_done(self) -> bool:
        return self.emitted >= self.output_tokens#Returns True once we have emitted all requested output tokens.


class BaselineEngine:

    def __init__(self, context, chunk_size: int = 128):
        self.target = context.target
        self.device = context.device
        self.max_active = context.max_active#8
        self.chunk_size = chunk_size

        self.waiting: deque[RequestState] = deque()#creates an empty waiting line for requests 
        #that arrive when all 8 active slots are full.
        self.active: list[RequestState] = []#empty list that can hold up to 8 requests
        self.decode_forwards=0
        self.prefill_forwards=0

    def _admit(self, arrivals: list[dict]) -> None:#starting with _ mean it is a internal helper
        for req in arrivals:#packing every request in the waiting list
            self.waiting.append(
                RequestState(
                    request_id=req["request_id"],
                    prompt_ids=req["prompt_ids"],
                    output_tokens=req["output_tokens"],
                )
            )

        while self.waiting and len(self.active) < self.max_active:#pushing left most 8(max_active) back into active list 
            self.active.append(self.waiting.popleft())

    @torch.inference_mode()#A PyTorch decorator that disables gradient calculations (which are only needed for training). 
                            #This makes inference faster and uses much less GPU memory.

    def _forward_one(#Runs a single forward pass for one request (state) on a list of token_ids 
        #(either 128 prompt tokens during prefill, or 1 token during decode) and returns the next predicted token ID.
        self,
        state: RequestState,
        token_ids: list[int]
    ) -> int:

        input_ids = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device
        )
        out = self.target(#Calls Qwen2.5-1.5B. It reads state.cache for all earlier tokens, 
            #runs the Transformer layers on the new input_ids, and returns out containing the new logits and updated KV cache.
            input_ids=input_ids,
            past_key_values=state.cache,
            use_cache=True,
        )
        state.cache = out.past_key_values#update the cache
        next_token = int(
            torch.argmax(out.logits[0, -1, :]).item()
        )#argmax: finds the index (token ID) with the highest score. If there is a tie, argmax picks the lowest index.
        return next_token
    
    def step(self, arrivals: list[dict], emit: callable[[str, int], None])->None:#emit is a callback function passed in by the driver
        self._admit(arrivals)#First, admit any newly arrived requests into waiting and move them into active if slots are free.

        #decode phase
        for state in self.active:
            if not state.is_decoding or state.is_done:#if a request hasn't finished prefill yet or is already finished, we skip it during the decode phase.
                continue
            next_tok=self._forward_one(state, [state.last_token_id])#Wraps state.last_token_id in a 1-item list [...] and runs one decode forward pass
            self.decode_forwards+=1
            state.last_token_id=next_tok#saves this new token as the input for the next decode step.
            state.emitted+=1
            emit(state.request_id, next_tok)

        #prefill phase
        for state in self.active:
            if not state.is_decoding:
                chunk=state.prompt_ids[
                    state.prefill_pos:state.prefill_pos+self.chunk_size#It grabs up to 128 unread tokens starting at prefill_pos
                ]
                next_tok=self._forward_one(state, chunk)
                state.prefill_pos+=len(chunk)
                self.prefill_forwards+=1
                if state.is_decoding:
                    state.last_token_id=next_tok
                    state.emitted+=1
                    emit(state.request_id, next_tok)
                break
        self.active=[s for s in self.active if not s.is_done]