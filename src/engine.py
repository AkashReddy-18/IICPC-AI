from collections import deque
import torch
from transformers import DynamicCache

class RequestState:
    """stores the KV cache and progress for one request."""
    def __init__(self, request_id, prompt_ids, output_tokens):
        self.request_id=request_id
        self.prompt_ids=prompt_ids
        self.output_tokens=output_tokens

        self.cache=DynamicCache()#each request has its own KV cache
        self.prefill_pos=0
        self.emitted=0
        self.last_token_id=None
    def is_decoding(self):
        return self.prefill_pos>=len(self.prompt_ids)

    def is_done(self):
        return self.emitted>=self.output_tokens

class PrefillDecodeEngine:
    def __init__(self, context, idle_chunk_size=256, busy_chunck_size=64):
        self.target=context.target
        self.device=context.device
        self.max_active=context.max_active

        self.idle_chunk_size=idle_chunk_size
        self.busy_chunk_size=busy_chunck_size

        self.waiting=deque()
        self.active=[]
        self.decode_forwards=0
        self.prefill_forwards=0
        self.idle_chunk_uses=0
        self.busy_chunk_uses=0

    def admit_requests(self, arrivals):
        for req in arrivals:
            state=RequestState(
                request_id=req["request_id"],
                prompt_ids=req["prompt_ids"],
                output_tokens=req["output_tokens"],
            )
            self.waiting.append(state)

        while len(self.waiting)>0 and len(self.active)<self.max_active:
            self.active.append(self.waiting.popleft())

    @torch.inference_mode()
    def run_model(self, state, token_ids):
        input_ids=torch.tensor([token_ids], dtype=torch.long, device=self.device)

        out=self.target(
            input_ids=input_ids,
            past_key_values=state.cache,  
            use_cache=True,  
        )
        state.cache=out.past_key_values

        last_logits=out.logits[0, -1, :]
        next_token=int(torch.argmax(last_logits).item())
        return next_token

    def decode(self, state, emit):
        """S3 Decode: feed 1 token, reuse KV cache, emit 1 token."""
        next_token=self.run_model(state, [state.last_token_id])
        self.decode_forwards+=1
        state.last_token_id=next_token#Updates last_token_id so the next decode step feeds in this new token.
        state.emitted+=1
        emit(state.request_id, next_token)#Sends the token to the driver immediately so it records the timestamp.

    def prefill(self, state, chunk_size, emit):
        """S3 Prefill: feed a chunk of prompt to fill KV cache."""
        start=state.prefill_pos
        end=start+chunk_size
        chunk=state.prompt_ids[start:end]

        next_token=self.run_model(state, chunk)
        self.prefill_forwards+=1
        state.prefill_pos+=len(chunk)

        if state.is_decoding():#emit the first output token only if entire prompt is finished
            state.last_token_id=next_token
            state.emitted+=1
            emit(state.request_id, next_token)

    def step(self, arrivals, emit):
        self.admit_requests(arrivals)#send new requests to waiting queue

        #decode phase
        decoding_count=0
        for state in self.active:
            if state.is_decoding() and not state.is_done():#if prefill is finished and still needs
                #more output tokens, call decode
                self.decode(state, emit)
                decoding_count+=1

        #prefill phase
        busy=decoding_count>0
        chunk_size=self.busy_chunk_size if decoding_count>0 else self.idle_chunk_size
        for state in self.active:
            if not state.is_decoding():
                if busy:
                    self.busy_chunk_uses+=1
                else:
                    self.idle_chunk_uses+=1
                self.prefill(state, chunk_size, emit)
                break

        running=[]
        for state in self.active:
            if not state.is_done():
                running.append(state)
        self.active=running