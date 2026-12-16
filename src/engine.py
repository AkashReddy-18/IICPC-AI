from collections import deque
import torch
from transformers import DynamicCache
from transformers.cache_utils import Cache

try:
    from transformers.cache_utils import DynamicLayer
except ImportError:
    DynamicLayer=object

class SlotKVLayer(DynamicLayer):
    """One transformer layer inside a pre-allocated KV slot."""

    def __init__(self, k_layer:torch.Tensor, v_layer:torch.Tensor, max_seq_len: int):
        if DynamicLayer is not object:
            super().__init__()
        self.k_layer = k_layer  # shape: (1, kv_heads, max_seq_len, head_dim)
        self.v_layer = v_layer
        self.max_seq_len = max_seq_len
        self.cur_len = 0
        self.dtype = k_layer.dtype
        self.device = k_layer.device
        self.is_initialized = True
        self.keys = self.k_layer[:, :, :0, :]
        self.values = self.v_layer[:, :, :0, :]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        cur=self.layer_lens[layer_idx]
        seq_len=key_states.shape[2]#how many new tokens are arriving right now
        new_len=cur+seq_len
        if new_len>self.pool.max_seq_len:#safet guardrail
            raise RuntimeError(
                f"KV slot overflow: {new_len} > max_seq_len={self.pool.max_seq_len}"
            )
        self.k_layer[layer_idx, :, :, cur:new_len, :].copy_(key_states)#copying the contents in respective sector
        self.v_layer[layer_idx, :, :, cur:new_len, :].copy_(value_states)
        self.cur_len=new_len
        self.keys=self.k_layer[:, :, :new_len, :]#updating keys 
        self.values=self.v_layer[:, :, :new_len, :]
        return self.keys, self.values
    
    def get_seq_length(self, layer_idx = 0)-> int:#tells how many past tokens are already cached so 
        #it computes right RoPE positions
        return self.layer_lens[layer_idx]
    
    def get_max_cache_shape(self):
        return self.pool.max_seq_len

    def crop(self, max_length:int):#Instant O(1) rollback for speculative decoding later
        if self.cur_len > max_length:
            self.cur_len = max_length
            self.keys = self.k_layer[:, :, :max_length, :]
            self.values = self.v_layer[:, :, :max_length, :]

    def reset(self):
        self.cur_len = 0
        self.keys = self.k_layer[:, :, :0, :]
        self.values = self.v_layer[:, :, :0, :]

class SlotKVCache(Cache):
    """A single pre-allocated KV chunk (slot) carved from KVMemoryPool."""
    def __init__(self, pool, slot_idx: int):
        super().__init__()
        self.pool=pool
        self.slot_idx=slot_idx
        layers=[
            SlotKVLayer(
                pool.k_pool[slot_idx, i],
                pool.v_pool[slot_idx, i],
                pool.max_seq_len,
            )
            for i in range(pool.num_layers)
        ]
        super().__init__(layers=layers)

    def reset(self):
        for layer in self.layers:
            layer.reset() 

class KVMemoryPool:
    """Pre-allocates one dedicated KV-cache GPU block and divides it into `num_slots` chunks."""

    def __init__(self, target, device, num_slots:int, max_seq_len:int=2048):
        self.enabled=hasattr(target, "config")#check wether target is real hugging face model
        if not self.enabled:
            return

        cfg=target.config
        self.num_layers=cfg.num_hidden_layers
        self.num_kv_heads=cfg.num_key_value_heads
        self.head_dim=getattr(cfg, "head_dim", cfg.hidden_size//cfg.num_attention_heads)
        self.max_seq_len=max_seq_len#max token (prompt + generated output)

        dtype=next(target.parameters()).dtype
        shape=(num_slots, self.num_layers, 1, self.num_kv_heads, max_seq_len, self.head_dim)
        self.k_pool=torch.empty(shape, dtype=dtype, device=device)
        self.v_pool=torch.empty(shape, dtype=dtype, device=device)
        self.free_slots=list(range(num_slots))

    def acquire(self):#called when a request moved from waiting to active
        if not self.enabled:#for CPU tests
            return DynamicCache()
        slot_idx=self.free_slots.pop()
        return SlotKVCache(self, slot_idx)

    def release(self, cache):#called when request finished the output tokens
        if self.enabled and isinstance(cache, SlotKVCache):
            cache.reset()
            self.free_slots.append(cache.slot_idx)

class RequestState:
    """stores the KV cache and progress for one request."""
    def __init__(self, request_id, prompt_ids, output_tokens):
        self.request_id=request_id
        self.prompt_ids=prompt_ids
        self.output_tokens=output_tokens

        self.cache=None#a request in waiting queue dont need memory yet.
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

        self.kv_pool=KVMemoryPool(
            target=self.target,
            device=self.device,
            num_slots=self.max_active,
            max_seq_len=2048,
        )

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
            state=self.waiting.popleft()
            state.cache=self.kv_pool.acquire()#giving slot for an active request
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
            else:
                self.kv_pool.release(state.cache)#removing slot for finished request
                state.cache=None
        self.active=running