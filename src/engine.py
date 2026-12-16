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
    def __init__(self, context, idle_chunk_size=512, busy_chunck_size=128, use_batch_decode=True):
        self.target=context.target
        self.device=context.device
        self.max_active=context.max_active

        self.idle_chunk_size=idle_chunk_size
        self.busy_chunk_size=busy_chunck_size
        self.use_batch_decode=use_batch_decode

        self.waiting=deque()
        self.active=[]
        self.decode_forwards=0
        self.prefill_forwards=0
        self.idle_chunk_uses=0
        self.busy_chunk_uses=0

    @staticmethod
    def _get_layer_kv(cache, layer_idx:int):
        if hasattr(cache, "layers"):
            layer=cache.layers[layer_idx]
            return layer.keys, layer.values
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    

    def admit_requests(self, arrivals):
        for req in arrivals:
            state=RequestState(
                request_id=req["request_id"],
                prompt_ids=req["prompt_ids"],
                output_tokens=req["output_tokens"],
            )
            self.waiting.append(state)

        while len(self.waiting)>0 and len(self.active)<self.max_active:
            state=self.waiting.popleft()
            self.active.append(state)

    @torch.inference_mode()
    def run_model(self, state, token_ids):
        input_ids=torch.tensor([token_ids], dtype=torch.long, device=self.device)

        out=self.target(
            input_ids=input_ids,
            past_key_values=state.cache,  
            use_cache=True,  
        )
        state.cache=out.past_key_values

        last_logits=out.logits[0, -1, :]#to get next token from previous tokens
        next_token=int(torch.argmax(last_logits).item())
        return next_token

    def decode(self, state, emit):
        """S3 Decode: feed 1 token, reuse KV cache, emit 1 token."""
        next_token=self.run_model(state, [state.last_token_id])
        self.decode_forwards+=1
        state.last_token_id=next_token#Updates last_token_id so the next decode step feeds in this new token.
        state.emitted+=1
        emit(state.request_id, next_token)#Sends the token to the driver immediately so it records the timestamp.

    @torch.inference_mode()
    def decode_batch(self, states, emit):
        if not self.use_batch_decode or len(states)==1 or not hasattr(self.target, "config"):
            for state in states:
                self.decode(state, emit)
            return
        B=len(states)#NO. of decoding requests
        num_layers=self.target.config.num_hidden_layers
        lengths=[s.cache.get_seq_length() for s in states]#how many past tokens each request has in its KV cache
        max_len=max(lengths)

        batch_cache=DynamicCache()
        for layer_idx in range(num_layers):#padding shortest caches to match with longest cache
            k_list, v_list=[], []
            for s, length in zip(states, lengths):
                k, v=self._get_layer_kv(s.cache, layer_idx)
                pad=max_len-length
                if pad>0:
                    pad_shape=(1, k.shape[1], pad, k.shape[3])
                    zeros=torch.zeros(pad_shape, dtype=k.dtype, device=k.device)
                    k=torch.cat([zeros, k], dim=2)
                    v=torch.cat([zeros, v], dim=2)
                k_list.append(k)
                v_list.append(v)
            batch_cache.update(torch.cat(k_list, dim=0), torch.cat(v_list, dim=0), layer_idx)#stacking all B requests along batch dimension

        input_ids=torch.tensor(
            [[s.last_token_id] for s in states], dtype=torch.long, device=self.device
        )#holds 1 latest token for each B requests
        attention_mask=torch.zeros((B, max_len+1), dtype=torch.long, device=self.device)

        for b, length in enumerate(lengths):
            attention_mask[b, max_len-length:]=1
        position_ids=torch.tensor(
            [[length] for length in lengths], dtype=torch.long, device=self.device
        )#tells RoPE each requests true token positions
        out=self.target(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=batch_cache,
            use_cache=True,
        )
        self.decode_forwards+=1

        for layer_idx in range(num_layers):
            k_batched, v_batched=self._get_layer_kv(out.past_key_values, layer_idx)
            for b, state in enumerate(states):
                state.cache.update(
                    k_batched[b:b+1, :, -1:, :].contiguous(),
                    v_batched[b:b+1, :, -1:, :].contiguous(),
                    layer_idx,
                )#

        next_tokens=torch.argmax(out.logits[:, -1, :], dim=-1).tolist()#picks the greedy next token for all B integers
        for state, next_token in zip(states, next_tokens):
            state.last_token_id=int(next_token)
            state.emitted+=1
            emit(state.request_id, int(next_token))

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
        decoding_states=[
            state for state in self.active
            if state.is_decoding() and not state.is_done()
        ]
        decoding_count=len(decoding_states)
        if decoding_count>0:
            self.decode_batch(decoding_states, emit)#gathering all active requests and sending them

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