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
        self.history=list(prompt_ids)#stores every token seen by the request so far
    def is_decoding(self):
        return self.prefill_pos>=len(self.prompt_ids)

    def is_done(self):
        return self.emitted>=self.output_tokens

    def rem_prefill(self):
        return len(self.prompt_ids)-self.prefill_pos

class PrefillDecodeEngine:
    def __init__(
        self,
        context, 
        idle_chunk_size=512, 
        busy_chunck_size=192, 
        use_batch_decode=True,
        use_speculative=True,
        use_batch_prefill=True,
        use_persistent_cache=True,
        use_selective_lm_head=True,
        spec_k=8,
        ngram_size=4
    ):
        self.target=context.target
        self.device=context.device
        self.max_active=context.max_active

        self.idle_chunk_size=idle_chunk_size
        self.busy_chunk_size=busy_chunck_size
        self.use_batch_decode=use_batch_decode
        self.use_speculative=use_speculative
        self.use_batch_prefill=use_batch_prefill
        self.use_persistent_cache=use_persistent_cache
        self.use_selective_lm_head=use_selective_lm_head
        self.spec_k=spec_k
        self.ngram_size=ngram_size

        self.waiting=deque()
        self.active=[]
        self.decode_forwards=0
        self.prefill_forwards=0
        self.idle_chunk_uses=0
        self.busy_chunk_uses=0
        self.spec_drafted=0
        self.spec_accepted=0

        # Persistent decode batch KV state
        self.batch_cache=None#shape : (B, num_kv_heads, cache_len, head_dim)
        self.batch_states=[]#list of request states
        self.batch_mask=None#A (B, cache_len) tensor of 1s (valid tokens) and 0s (left-padding or rejected speculative draft holes).
        self.batch_pos=[]#holding each requests true logical token count
        self.batch_spans=[]

    @staticmethod
    def _get_layer_kv(cache, layer_idx:int):
        if hasattr(cache, "layers"):
            layer=cache.layers[layer_idx]
            return layer.keys, layer.values
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    
    @staticmethod
    def _ngram_draft(history: list[int], max_draft: int, ngram_size: int)->list[int]:
        if max_draft<=0 or len(history)<ngram_size+1:
            return []
        needle=history[-ngram_size:]
        limit=len(history)-ngram_size
        for i in range(limit-1, -1, -1):#scanning backwards to prefer freshest context match
            if history[i:i+ngram_size]==needle:
                return history[i+ngram_size:i+ngram_size+max_draft]#ngram - search engine, max_draft - the output we predict after the ngram is satisfied
        return []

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
    def run_model(self, state, token_ids, need_logits=True):
        input_ids=torch.tensor([token_ids], dtype=torch.long, device=self.device)

        if self.use_selective_lm_head and hasattr(self.target, "model") and hasattr(self.target, "lm_head"):
            out=self.target.model(
                input_ids=input_ids,
                past_key_values=state.cache,  
                use_cache=True,  
            )
            state.cache=out.past_key_values
            if not need_logits:
                return None
            last_hidden=out.last_hidden_state[0, -1:, :]
            last_logits=self.target.lm_head(last_hidden)[0]#Projects just that 1 vector into 151,936 vocab logits
            return int(torch.argmax(last_logits).item())

        out=self.target(
            input_ids=input_ids,
            past_key_values=state.cache,  
            use_cache=True,  
        )
        state.cache=out.past_key_values

        if not need_logits:
            return None
        last_logits=out.logits[0, -1, :]#to get next token from previous tokens
        next_token=int(torch.argmax(last_logits).item())
        return next_token

    def decode(self, state, emit):
        """S3 Decode: feed 1 token, reuse KV cache, emit 1 token."""
        next_token=self.run_model(state, [state.last_token_id])
        self.decode_forwards+=1
        state.last_token_id=next_token#Updates last_token_id so the next decode step feeds in this new token.
        state.history.append(next_token)
        state.emitted+=1
        emit(state.request_id, next_token)#Sends the token to the driver immediately so it records the timestamp.

    def _build_batch_cache(self, states, lengths, max_len):#padding everything to max length
        num_layers=self.target.config.num_hidden_layers
        batch_cache=DynamicCache()
        for layer_idx in range(num_layers):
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
            batch_cache.update(torch.cat(k_list, dim=0), torch.cat(v_list, dim=0), layer_idx)
        return batch_cache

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
        batch_cache=self._build_batch_cache(states, lengths, max_len)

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
            state.history.append(int(next_token))
            state.emitted+=1
            emit(state.request_id, int(next_token))

    @torch.inference_mode()
    def decode_speculative(self, states, emit):
        if not hasattr(self.target, "config"):
            self.decode_batch(states, emit)
            return

        drafts_per_req=[]
        for s in states:
            remaining=s.output_tokens-s.emitted
            max_d=min(self.spec_k, remaining-1)
            drafts_per_req.append(self._ngram_draft(s.history, max_d, self.ngram_size))

        K=max((len(d) for d in drafts_per_req), default=0)#longest draft in the batch
        if K==0:
            self.decode_batch(states, emit)
            return

        B=len(states)
        num_layers=self.target.config.num_hidden_layers
        lengths=[s.cache.get_seq_length() for s in states]
        max_len=max(lengths)
        batch_cache=self._build_batch_cache(states, lengths, max_len)

        rows=[]
        for s, d in zip(states, drafts_per_req):
            pad_d=[s.last_token_id]*(K-len(d))
            rows.append([s.last_token_id]+d+pad_d)

        input_ids=torch.tensor(rows, dtype=torch.long, device=self.device)
        attention_mask=torch.zeros((B, max_len+K+1), dtype=torch.long, device=self.device)#masks leftout padding

        for b, length in enumerate(lengths):
            attention_mask[b, max_len-length:]=1
        position_ids=torch.tensor(
            [[length+i for i in range(K+1)] for length in lengths],
            dtype=torch.long,
            device=self.device,
        )#to find correct positions for RoPE

        out=self.target(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=batch_cache,
            use_cache=True,
        )
        self.decode_forwards+=1

        preds=torch.argmax(out.logits, dim=-1).tolist()#pred_row[j] is the target model's greedy prediction for the token after position j  
        accepted_counts=[]
        for state, d, pred_row in zip(states, drafts_per_req, preds):
            self.spec_drafted+=len(d)
            accepted=0
            for j in range(len(d)):
                if int(pred_row[j])==d[j]:
                    accepted+=1
                else:#on the first mismatch it stops
                    break
            self.spec_accepted+=accepted#accepted- total matches
            accepted_counts.append(accepted)

            new_tokens=d[:accepted]+[int(pred_row[accepted])]#Next to all accepted tokens 
            remaining=state.output_tokens-state.emitted
            new_tokens=new_tokens[:remaining]#remaining > len(new_tokens) doesnt effect any thing

            for tok in new_tokens:
                state.history.append(tok)
                state.emitted+=1
                emit(state.request_id, tok)
            state.last_token_id=new_tokens[-1]

        for layer_idx in range(num_layers):
            k_batched, v_batched=self._get_layer_kv(out.past_key_values, layer_idx)
            start=k_batched.shape[2]-(K+1)#Points to the first of the K + 1 newly computed KV entries.
            for b, (state, accepted) in enumerate(zip(states, accepted_counts)):
                if not state.is_done():
                    keep=accepted+1
                    state.cache.update(
                        k_batched[b:b+1, :, start:start+keep, :].contiguous(),
                        v_batched[b:b+1, :, start:start+keep, :].contiguous(),
                        layer_idx
                    )

    def _clear_persistent_cache(self):
        self.batch_cache=None
        self.batch_states=[]
        self.batch_mask=None
        self.batch_pos=[]
        self.batch_spans=[]

    @staticmethod
    def _append_span(spans: list[tuple[int, int]], start:int, width:int)->None:
        if spans and spans[-1][1]==start:#If the new valid tokens begin right where the previous valid span ended 
            #(no hole in between), merge them into one single tuple
            spans[-1]=(spans[-1][0], start+width)
        else:
            spans.append((start, start+width))

    def _sync_persistent_cache(self, decodings_states):
        """Syncs self.batch_cache with decoding_states: zero-copy when unchanged,
            fast row-slice on shrink, and compacted merge only when a new request joins."""
        if not decodings_states:
            self._clear_persistent_cache()
            return
        if self.batch_cache is not None and decodings_states==self.batch_states:
            dead_cols=self.batch_mask.shape[1]-max(self.batch_pos)#Measures how many wasted columns exist beyond 
            #the longest active sequence due to rejected speculative drafts
            if dead_cols<=48:
                return

        old_cache=self.batch_cache
        old_mask=self.batch_mask
        old_pos=self.batch_pos
        old_spans=self.batch_spans
        old_index={id(s): i for i, s in enumerate(self.batch_states)}#maps each state objects memory identity to its row index
        num_layers=self.target.config.num_hidden_layers

        if old_cache is not None and all(id(s) in old_index for s in decodings_states):#true only if every request in decoding states already in old cache
            keep_idx=[old_index[id(s)] for s in decodings_states]#Row indices of the requests that are still decoding.
            first_one=min(old_spans[i][0][0] for i in keep_idx)#first col containing one, before this gets sliced
            trimmed_width=old_mask.shape[1]-first_one#Calculates how many wasted columns will remain after trimming the left edge
            dead_cols=trimmed_width-max(old_pos[i] for i in keep_idx)
            if dead_cols<=48:#drop the rows of finished requests in one GPU operation.
                new_cache=DynamicCache()
                if len(keep_idx)==1:
                    idx=keep_idx[0]
                    new_mask=old_mask[idx:idx+1, first_one:].contiguous()
                    for layer_idx in range(num_layers):
                        k_old, v_old=self._get_layer_kv(old_cache, layer_idx)
                        new_cache.update(
                            k_old[idx:idx+1, :, first_one:, :].contiguous(),
                            v_old[idx:idx+1, :, first_one:, :].contiguous(),
                            layer_idx,
                        )
                else:
                    keep_idx_t=torch.tensor(keep_idx, dtype=torch.long, device=self.device)
                    new_mask=old_mask.index_select(0, keep_idx_t)[:, first_one:].contiguous()
                    for layer_idx in range(num_layers):
                        k_old, v_old=self._get_layer_kv(old_cache, layer_idx)
                        new_cache.update(
                            k_old.index_select(0, keep_idx_t)[:, :, first_one:, :].contiguous(),
                            v_old.index_select(0, keep_idx_t)[:, :, first_one:, :].contiguous(),
                            layer_idx,
                        )
                self.batch_cache=new_cache
                self.batch_states=list(decodings_states)
                self.batch_mask=new_mask
                self.batch_pos=[old_pos[i] for i in keep_idx]
                self.batch_spans=[
                    [(c0-first_one, c1-first_one) for c0, c1 in old_spans[i]]
                    for i in keep_idx
                ]
                return
            

        B=len(decodings_states)
        if B==1 and (old_cache is None or id(decodings_states[0]) not in old_index):
            s=decodings_states[0]
            length=s.cache.get_seq_length()
            self.batch_cache=s.cache
            s.cache=None
            self.batch_states=[s]
            self.batch_mask=torch.ones((1, length), dtype=torch.long, device=self.device)
            self.batch_pos=[length]
            self.batch_spans=[[(0, length)]]
            return

        new_pos=[]
        row_plan=[]
        for s in decodings_states:
            if old_cache is not None and id(s) in old_index:
                old_b=old_index[id(s)]
                new_pos.append(old_pos[old_b])
                spans=old_spans[old_b]
                if len(spans)==1:
                    c0, c1=spans[0]
                    row_plan.append(("slice", old_b, c0, c1))
                else:
                    cols=[c for c0, c1 in spans for c in range(c0, c1)]#Expands its valid column indices in Python
                    idx_t=torch.tensor(cols, dtype=torch.long, device=self.device)
                    row_plan.append(("gather", old_b, idx_t, None))
            else:
                new_pos.append(s.cache.get_seq_length())
                row_plan.append(("new", None, None, None))#Newly prefilled request whose KV still sits in s.cache.
        max_len=max(new_pos)
        if old_cache is not None and id(decodings_states[0]) in old_index:
            sample_k, _=self._get_layer_kv(old_cache, 0)
        else:
            sample_k,_=self._get_layer_kv(decodings_states[0].cache, 0)
        num_kv_heads, head_dim=sample_k.shape[1], sample_k.shape[3]
        dtype=sample_k.dtype

        new_cache=DynamicCache()#allocate new left padded k, v tensors for each layer
        for layer_idx in range(num_layers):
            k_out=torch.zeros((B, num_kv_heads, max_len, head_dim), dtype=dtype, device=self.device)
            v_out=torch.zeros_like(k_out)
            k_old_all, v_old_all=(
                self._get_layer_kv(old_cache, layer_idx) if old_cache is not None else (None, None)
            )

            for b, (s, length, plan) in enumerate(zip(decodings_states, new_pos, row_plan)):
                start=max_len-length
                mode=plan[0]
                if mode=="slice":
                    _, old_b, c0, c1=plan
                    k_out[b, :, start:, :]=k_old_all[old_b, :, c0:c1, :]
                    v_out[b, :, start:, :]=v_old_all[old_b, :, c0:c1, :]
                elif mode=="gather":
                    _, old_b, idx_t, _=plan
                    k_out[b, :, start:, :]=k_old_all[old_b].index_select(1, idx_t)
                    v_out[b, :, start:, :]=v_old_all[old_b].index_select(1, idx_t)
                else:
                    k_s, v_s=self._get_layer_kv(s.cache, layer_idx)
                    k_out[b, :, start:, :]=k_s[0]
                    v_out[b, :, start:, :]=v_s[0]
            new_cache.update(k_out, v_out, layer_idx)

        for s in decodings_states:
            s.cache=None

        new_mask=torch.zeros((B, max_len), dtype=torch.long, device=self.device)
        new_spans=[]
        for b, length in enumerate(new_pos):
            start=max_len-length
            new_mask[b, start:]=1
            new_spans.append([(start, max_len)])

        self.batch_cache=new_cache
        self.batch_states=list(decodings_states)
        self.batch_mask=new_mask
        self.batch_pos=new_pos
        self.batch_spans=new_spans

    @torch.inference_mode()
    def decode_persistent(self, states, emit):
        self._sync_persistent_cache(states)
        B=len(states)
        cache_len=self.batch_mask.shape[1]#saves before the forward pass so we know the exact column index 
        #where the newly appended KV entries will begin.

        drafts_per_req=[]
        K=0
        if self.use_speculative:
            for s in states:
                rem=s.output_tokens-s.emitted
                max_d=min(self.spec_k, rem-1)
                drafts_per_req.append(self._ngram_draft(s.history, max_d, self.ngram_size))
            K=max((len(d) for d in drafts_per_req), default=0)

        if K==0:# Runs standard 1-token batched decode and returns
            input_ids=torch.tensor(
                [[s.last_token_id] for s in states], dtype=torch.long, device=self.device
            )
            full_mask=torch.cat(
                [self.batch_mask, torch.ones((B,1), dtype=torch.long, device=self.device)],
                dim=1,
            )
            position_ids=torch.tensor(
                [[p] for p in self.batch_pos], dtype=torch.long, device=self.device
            )
            out=self.target(
                input_ids=input_ids,
                attention_mask=full_mask,
                position_ids=position_ids,
                past_key_values=self.batch_cache,
                use_cache=True,
            )
            self.decode_forwards+=1
            self.batch_cache=out.past_key_values#keeps the updated cache directly in place
            self.batch_mask=full_mask
            self.batch_pos=[p+1 for p in self.batch_pos]#no speculative decoding so the model processes exactly 1 real token
            for b in range(B):#Every request appended 1 valid token starting at column cache_len.
                self._append_span(self.batch_spans[b], cache_len, 1)

            next_tokens=torch.argmax(out.logits[:, -1, :], dim=-1).tolist()
            for state, next_token in zip(states, next_tokens):
                tok=int(next_token)
                state.last_token_id=tok
                state.history.append(tok)
                state.emitted+=1
                emit(state.request_id, tok)
            return

        rows=[]
        for s,d in zip(states, drafts_per_req):
            pad_d=[s.last_token_id]*(K-len(d))
            rows.append([s.last_token_id]+d+pad_d)

        input_ids=torch.tensor(rows, dtype=torch.long, device=self.device)
        full_mask=torch.cat(
            [self.batch_mask, torch.ones((B, K+1), dtype=torch.long, device=self.device)],
            dim=1
        )
        position_ids=torch.tensor(
            [[p+i for i in range(K+1)]for p in self.batch_pos],
            dtype=torch.long,
            device=self.device
        )

        out=self.target(
            input_ids=input_ids,
            attention_mask=full_mask,
            position_ids=position_ids,
            past_key_values=self.batch_cache,
            use_cache=True,
        )
        self.decode_forwards+=1
        self.batch_cache=out.past_key_values

        preds=torch.argmax(out.logits, dim=-1).tolist()
        for b, (state, d, pred_row) in enumerate(zip(states, drafts_per_req, preds)):
            self.spec_drafted+=len(d)
            accepted=0
            for j in range(len(d)):
                if int(pred_row[j])==d[j]:
                    accepted+=1
                else:
                    break
            self.spec_accepted+=accepted
            new_tokens=d[:accepted]+[int(pred_row[accepted])]
            rem=state.output_tokens-state.emitted
            new_tokens=new_tokens[:rem]

            for tok in new_tokens:
                state.history.append(tok)
                state.emitted+=1
                emit(state.request_id, tok)
            state.last_token_id=new_tokens[-1]

            keep=accepted+1
            if keep<K+1:
                full_mask[b, cache_len+keep:]=0
            self.batch_pos[b]+=keep
            self._append_span(self.batch_spans[b], cache_len, keep)

        self.batch_mask=full_mask

    #================ Prefill ================
    def prefill(self, state, chunk_size, emit):
        """S3 Prefill: feed a chunk of prompt to fill KV cache."""
        start=state.prefill_pos
        end=start+chunk_size
        chunk=state.prompt_ids[start:end]
        will_finish=(start+len(chunk))>=len(state.prompt_ids)#Checks if this chunk reaches the end of state.prompt_ids

        next_token=self.run_model(state, chunk, need_logits=will_finish)
        self.prefill_forwards+=1
        state.prefill_pos+=len(chunk)

        if state.is_decoding():#emit the first output token only if entire prompt is finished
            state.last_token_id=next_token
            state.history.append(next_token)
            state.emitted+=1
            emit(state.request_id, next_token)

    @torch.inference_mode()
    def prefill_batch(self, batch_states, batch_chunks, emit):
        if len(batch_states)==1 or not hasattr(self.target, "config"):
            for state, chunk in zip(batch_states, batch_chunks):
                self.prefill(state, len(chunk), emit)
            return
        B=len(batch_states)
        cfg=self.target.config
        num_layers=cfg.num_hidden_layers
        past_lens=[s.cache.get_seq_length() for s in batch_states]#How many prompt tokens each request has already prefilled in earlier steps
        q_lens=[len(c) for c in batch_chunks]#How many new prompt tokens each request is prefilling in this step.
        max_past=max(past_lens)
        max_q=max(q_lens)

        batch_cache=None
        if max_past>0:#Padding....
            batch_cache=DynamicCache()
            num_kv_heads=getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
            head_dim=getattr(cfg, "head_dim", cfg.hidden_size//cfg.num_attention_heads)
            dtype=next(self.target.parameters()).dtype

            for layer_idx in range(num_layers):
                k_list, v_list=[], []
                for s, p_len in zip(batch_states, past_lens):
                    if p_len==0:#Brand new requests have no KV tensors yet..
                        zeros=torch.zeros(
                            (1, num_kv_heads, max_past, head_dim),
                            dtype=dtype,
                            device=self.device
                        )
                        k_list.append(zeros)
                        v_list.append(zeros.clone())
                    else:#partially filled gets paded.
                        k, v=self._get_layer_kv(s.cache, layer_idx)
                        pad=max_past-p_len
                        if pad>0:
                            pad_shape=(1, k.shape[1], pad, k.shape[3])
                            zeros=torch.zeros(pad_shape, dtype=k.dtype, device=k.device)
                            k=torch.cat([zeros, k], dim=2)
                            v=torch.cat([zeros, v], dim=2)
                        k_list.append(k)
                        v_list.append(v)
                batch_cache.update(
                    torch.cat(k_list, dim=0),
                    torch.cat(v_list, dim=0),
                    layer_idx
                )
        rows=[c+[0]*(max_q-len(c)) for c in batch_chunks]
        input_ids=torch.tensor(rows, dtype=torch.long, device=self.device)

        attention_mask=torch.zeros(
            (B, max_past+max_q), dtype=torch.long, device=self.device
        )
        for b, (p_len, q_len) in enumerate(zip(past_lens, q_lens)):
            attention_mask[b, max_past-p_len:max_past+q_len]=1#For request b, every column in [max_past - p_len : max_past + q_len] is 1

        position_ids=torch.tensor(
            [[p_len+i if i< q_len else 0 for i in range(max_q)] for p_len, q_len in zip(past_lens, q_lens)],
            dtype=torch.long,
            device=self.device,
        )

        use_backbone=(
            self.use_selective_lm_head 
            and hasattr(self.target, "model") 
            and hasattr(self.target, "lm_head")
        )#lm_head just assign the score to all the vocab_words and argmax picks the probable one..

        if use_backbone:
            out=self.target.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=batch_cache,
                use_cache=True,
            )
        else:
            out=self.target(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=batch_cache,
                use_cache=True,
            )
        self.prefill_forwards+=1

        for layer_idx in range(num_layers):
            k_batched, v_batched=self._get_layer_kv(out.past_key_values, layer_idx)
            for b, (state, q_len) in enumerate(zip(batch_states, q_lens)):
                state.cache.update(
                    k_batched[b:b+1, :, max_past:max_past+q_len, :].contiguous(),
                    v_batched[b:b+1, :, max_past:max_past+q_len, :].contiguous(),
                    layer_idx,
                )

        finish_rows=[]
        finish_cols=[]
        for b, (state, q_len) in enumerate(zip(batch_states, q_lens)):
            state.prefill_pos+=q_len
            if state.is_decoding():
                finish_rows.append(b)
                finish_cols.append(q_len-1)

        if finish_rows:#we only use lm_head on last token in prefill.. 
            #so that decode again runs target.model and assigns score use lm_head
            if use_backbone:
                row_idx=torch.tensor(finish_rows, dtype=torch.long, device=self.device)
                col_idx=torch.tensor(finish_cols, dtype=torch.long, device=self.device)
                last_hidden=out.last_hidden_state[row_idx, col_idx, :]
                finish_logits=self.target.lm_head(last_hidden)
                next_tokens=torch.argmax(finish_logits, dim=-1).tolist()
            else:
                next_tokens=[
                    int(torch.argmax(out.logits[b, col, :]).item())
                    for b, col in zip(finish_rows, finish_cols)
                ]
            for b, next_token in zip(finish_rows, next_tokens):
                state=batch_states[b]
                tok=int(next_token)
                state.last_token_id=tok
                state.history.append(tok)
                state.emitted+=1
                emit(state.request_id, tok)

    def step(self, arrivals, emit):
        self.admit_requests(arrivals)#send new requests to waiting queue

        #decode phase
        decoding_states=[
            state for state in self.active
            if state.is_decoding() and not state.is_done()
        ]
        decoding_count=len(decoding_states)
        if decoding_count>0:
            if self.use_persistent_cache and self.use_batch_decode and hasattr(self.target, "config"):
                self.decode_persistent(decoding_states, emit)
            elif self.use_speculative and self.use_batch_decode:
                self.decode_speculative(decoding_states, emit)
            else:
                self.decode_batch(decoding_states, emit)
        else:
            self._clear_persistent_cache()

        #prefill phase
        busy=decoding_count>0
        chunk_size=self.busy_chunk_size if decoding_count>0 else self.idle_chunk_size
        prefilling_states=[
            state for state in self.active
            if not state.is_decoding()
        ]
        if prefilling_states:
            prefilling_states.sort(key=lambda s: s.rem_prefill())
            if busy:
                self.busy_chunk_uses+=1
            else:
                self.idle_chunk_uses+=1
            
            if self.use_batch_prefill:
                budget=chunk_size
                batch_states,batch_chunks=[], []
                for s in prefilling_states:
                    take=min(s.rem_prefill(), budget)#Greedily slices as many tokens as fit in the remaining budget from each waiting request
                    if take<=0:
                        break
                    batch_states.append(s)
                    batch_chunks.append(s.prompt_ids[s.prefill_pos:s.prefill_pos+take])
                    budget-=take
                    if budget==0:
                        break
                self.prefill_batch(batch_states, batch_chunks, emit)
            else:
                self.prefill(prefilling_states[0], chunk_size, emit)

        running=[]
        for state in self.active:
            if not state.is_done():
                running.append(state)
        self.active=running