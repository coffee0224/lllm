from __future__ import annotations

import logging

import torch

from .attention import FlashInferBackend
from .beam_search import BeamSearchState
from .config import EngineConfig, SamplingParams
from .core import Batch, Context, LatentReq, set_global_ctx
from .graph import GraphRunner
from .kvcache import PageManager
from .kvcache_pool import create_kvcache_pool
from .layers import set_rope_device
from .models.weight import load_weight
from .sampling import Sampler
from .utils import load_tokenizer, torch_dtype

logger = logging.getLogger(__name__)


def _align_up_32(n: int) -> int:
    return (n + 31) // 32 * 32


class LatentEngine:
    def __init__(self, config: EngineConfig):
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype

        # Context (placeholder page_table, replaced below)
        self.ctx = Context(page_table=torch.empty(0, device=self.device))
        set_global_ctx(self.ctx)

        # ---- Model ----
        set_rope_device(self.device)
        model_config = config.model_config
        from .models.qwen3_latent import Qwen3LatentForCausalLM

        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = Qwen3LatentForCausalLM(model_config)

        free_before_model = torch.cuda.mem_get_info(self.device)[0]
        self.model.load_state_dict(
            {
                k: v.to(self.dtype)
                for k, v in load_weight(config.model_path, self.device)
            }
        )
        free_after_model = torch.cuda.mem_get_info(self.device)[0]
        model_memory = free_before_model - free_after_model

        # ---- KV cache ----
        cache_per_page = (
            2  # key + value
            * model_config.head_dim
            * model_config.num_kv_heads
            * config.page_size
            * self.dtype.itemsize
            * model_config.num_layers
        )
        available_memory = int(config.memory_ratio * free_before_model) - model_memory
        self.num_pages = max(1, available_memory // cache_per_page)
        self._dummy_page_id = self.num_pages * config.page_size
        num_tokens = self._dummy_page_id
        logger.info(f"KV cache: {num_tokens} tokens, {self.num_pages} pages")

        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=model_config,
            num_pages=self.num_pages + 1,  # +1 dummy page
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
        )

        # ---- Page table ----
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        self.aligned_max_seq_len = _align_up_32(self.max_seq_len)
        self.ctx.page_table = self.page_table = torch.zeros(
            (config.max_running_req + 1, self.aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )

        # ---- Attention backend ----
        self.ctx.attn_backend = self.attn_backend = FlashInferBackend(
            config=model_config,
            device=self.device,
            kv_cache=self.kv_cache,
        )

        # ---- Sampler ----
        self.sampler = Sampler(self.device, model_config.vocab_size)
        self.vocab_size = model_config.vocab_size
        self.hidden_size = model_config.hidden_size
        self.model_config = model_config

        # ---- Page manager ----
        self.page_manager = PageManager(
            self.num_pages + 1, config.page_size, self.page_table
        )

        # ---- Dummy request for CUDA graph padding ----
        self.dummy_req = LatentReq(
            uid=-1,
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            device_len=1,
            max_device_len=2,
        )
        self.page_table[self.dummy_req.table_idx].fill_(self._dummy_page_id)  # dummy page

        # ---- CUDA graphs ----
        free_for_graphs = torch.cuda.mem_get_info(self.device)[0]
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=free_for_graphs,
            max_seq_len=self.aligned_max_seq_len,
            vocab_size=model_config.vocab_size,
            hidden_size=model_config.hidden_size,
            dtype=self.dtype,
            dummy_req=self.dummy_req,
        )

        # ---- Tokenizer ----
        self.tokenizer = load_tokenizer(config.model_path)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.config = config

    def _reset_page_manager(self) -> None:
        """Reset page manager and restore dummy req's page table row."""
        self.page_manager.reset()
        self.page_table[self.dummy_req.table_idx].fill_(self._dummy_page_id)

    # ================================================================== #
    #  Main inference entry
    # ================================================================== #

    @torch.inference_mode()
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams,
    ) -> list[dict]:
        if sampling_params.is_beam_search:
            return self._generate_beam(prompts, sampling_params)

        num_latent = sampling_params.num_latent_tokens

        # 1. Create requests
        reqs = self._create_requests(prompts, sampling_params)

        # 2. Prefill (rmpad batch)
        hidden_states, logits = self._prefill(reqs)

        # 3. Latent decode
        for _ in range(num_latent):
            hidden_states, logits = self._latent_decode_step(reqs, hidden_states)

        # 4. Sample first token (from prefill logits or last latent logits)
        first_tokens = self.sampler.sample(
            logits,
            temperature=sampling_params.temperature,
            top_k=sampling_params.top_k,
            top_p=sampling_params.top_p,
        )
        first_tokens_cpu = first_tokens.to("cpu")
        torch.cuda.current_stream().synchronize()
        for i, req in enumerate(reqs):
            tok = int(first_tokens_cpu[i].item())
            req.append_output(tok)
            if tok == self.eos_token_id:
                req.finished = True

        # 5. Decode loop
        while any(req.can_decode for req in reqs):
            active = [r for r in reqs if r.can_decode]
            dec_logits = self._decode_step(active)
            next_tokens = self.sampler.sample(
                dec_logits,
                temperature=sampling_params.temperature,
                top_k=sampling_params.top_k,
                top_p=sampling_params.top_p,
            )
            next_tokens_cpu = next_tokens.to("cpu")
            torch.cuda.current_stream().synchronize()
            for i, req in enumerate(active):
                tok = int(next_tokens_cpu[i].item())
                req.append_output(tok)
                if tok == self.eos_token_id:
                    req.finished = True

        # 6. Results
        results = []
        for req in reqs:
            text = self.tokenizer.decode(req.output_ids)
            results.append({"text": text, "output_ids": req.output_ids})

        # Cleanup
        self._reset_page_manager()

        return results

    # ================================================================== #
    #  Request creation
    # ================================================================== #

    def _create_requests(
        self, prompts: list[str] | list[list[int]], sp: SamplingParams
    ) -> list[LatentReq]:
        reqs = []
        for uid, prompt in enumerate(prompts):
            if isinstance(prompt, str):
                ids = (
                    self.tokenizer.encode(prompt, return_tensors="pt")
                    .view(-1)
                    .to(torch.int32)
                )
            else:
                ids = torch.tensor(prompt, dtype=torch.int32, device="cpu")
            reqs.append(
                LatentReq(
                    uid=uid,
                    input_ids=ids,
                    table_idx=self.page_manager.allocate_table_idx(),
                    cached_len=0,
                    device_len=len(ids),
                    max_device_len=len(ids) + sp.num_latent_tokens + sp.max_tokens,
                )
            )
        return reqs

    # ================================================================== #
    #  Prefill (rmpad batch)
    # ================================================================== #

    def _prefill(self, reqs: list[LatentReq]) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch prefill all requests with rmpad (no padding).
        Returns (last_hidden_per_req [num_reqs, hidden_size], logits).
        """
        for req in reqs:
            self.page_manager.allocate_for_req(req)

        batch = Batch(reqs=reqs, phase="prefill")
        total_tokens = sum(req.extend_len for req in reqs)

        input_ids_cpu = torch.empty(total_tokens, dtype=torch.int32, pin_memory=True)
        positions_cpu = torch.empty(total_tokens, dtype=torch.int32, pin_memory=True)
        out_loc_parts: list[torch.Tensor] = []
        offset = 0
        for req in reqs:
            length = req.extend_len
            input_ids_cpu[offset : offset + length] = req.input_ids[
                req.cached_len : req.device_len
            ]
            torch.arange(
                req.cached_len,
                req.device_len,
                dtype=torch.int32,
                out=positions_cpu[offset : offset + length],
            )
            out_loc_parts.append(
                self.page_table[req.table_idx, req.cached_len : req.device_len]
            )
            offset += length

        batch.input_ids = input_ids_cpu.to(self.device, non_blocking=True)
        batch.positions = positions_cpu.to(self.device, non_blocking=True)
        batch.out_loc = torch.cat(out_loc_parts)

        self.attn_backend.prepare_metadata(batch)
        with self.ctx.forward_batch(batch):
            hidden, logits = self.model.forward_prefill()

        # Extract last hidden state per request for latent decode
        last_indices = batch.attn_metadata.get_last_indices(batch.size)
        last_hidden = hidden[last_indices]  # (num_reqs, hidden_size)

        for req in reqs:
            req.complete_one()

        return (
            last_hidden,
            logits,
        )  # logits already (num_reqs, vocab_size) from lm_head prefiltering

    # ================================================================== #
    #  Latent decode
    # ================================================================== #

    def _latent_decode_step(
        self, reqs: list[LatentReq], hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One step of latent decode. Returns (new_hidden, logits)."""
        batch = Batch(reqs=reqs, phase="latent_decode")
        self.graph_runner.pad_batch(batch)

        # Allocate 1 new page per real request
        for req in batch.padded_reqs:
            if req.uid >= 0:
                self.page_manager.allocate_for_req(req)

        # Position = cached_len for each request's new token
        positions_cpu = torch.tensor(
            [req.cached_len for req in batch.padded_reqs],
            dtype=torch.int32,
            pin_memory=True,
        )
        batch.positions = positions_cpu.to(self.device, non_blocking=True)

        # out_loc: page_table[table_idx, cached_len] for each req
        out_loc_parts = []
        for req in batch.padded_reqs:
            out_loc_parts.append(
                self.page_table[req.table_idx, req.cached_len : req.cached_len + 1]
            )
        batch.out_loc = torch.cat(out_loc_parts)

        self.attn_backend.prepare_metadata(batch)

        if self.graph_runner.can_use_cuda_graph(batch):
            new_hidden, logits = self.graph_runner.replay_latent(batch, hidden_states)
        else:
            # Pad hidden states for dummy reqs
            if batch.padded_size > batch.size:
                padded = torch.zeros(
                    batch.padded_size,
                    self.hidden_size,
                    dtype=self.dtype,
                    device=self.device,
                )
                padded[: batch.size] = hidden_states
                batch.input_embedding = padded
            else:
                batch.input_embedding = hidden_states
            with self.ctx.forward_batch(batch):
                new_hidden, logits = self.model.forward_latent()

        for req in reqs:
            req.complete_one()

        return new_hidden[: batch.size], logits[: batch.size]

    # ================================================================== #
    #  Normal decode
    # ================================================================== #

    def _decode_step(self, reqs: list[LatentReq]) -> torch.Tensor:
        """One step of normal decode. Returns logits (num_active_reqs, vocab_size)."""
        batch = Batch(reqs=reqs, phase="decode")
        self.graph_runner.pad_batch(batch)

        # Allocate 1 new page per real request
        for req in batch.padded_reqs:
            if req.uid >= 0:
                self.page_manager.allocate_for_req(req)

        # Position = cached_len for each request
        positions_cpu = torch.tensor(
            [req.cached_len for req in batch.padded_reqs],
            dtype=torch.int32,
            pin_memory=True,
        )
        batch.positions = positions_cpu.to(self.device, non_blocking=True)

        # out_loc: page_table[table_idx, cached_len] for each req
        out_loc_parts = []
        for req in batch.padded_reqs:
            out_loc_parts.append(
                self.page_table[req.table_idx, req.cached_len : req.cached_len + 1]
            )
        batch.out_loc = torch.cat(out_loc_parts)

        # input_ids: last output token per request (0 for dummy)
        input_ids_cpu = torch.tensor(
            [req.output_ids[-1] if req.output_ids else 0 for req in batch.padded_reqs],
            dtype=torch.int32,
            pin_memory=True,
        )
        batch.input_ids = input_ids_cpu.to(self.device, non_blocking=True)

        self.attn_backend.prepare_metadata(batch)

        if self.graph_runner.can_use_cuda_graph(batch):
            logits = self.graph_runner.replay_decode(batch)
        else:
            with self.ctx.forward_batch(batch):
                logits = self.model.forward()

        for req in reqs:
            req.complete_one()

        return logits[: batch.size]

    # ================================================================== #
    #  Beam search
    # ================================================================== #

    @torch.inference_mode()
    def _generate_beam(
        self,
        prompts: list[str] | list[list[int]],
        sp: SamplingParams,
    ) -> list[dict]:
        beam_width = sp.beam_width

        # 1. Create requests
        reqs = self._create_requests(prompts, sp)

        # 2. Prefill
        hidden_states, logits = self._prefill(reqs)

        # 3. Latent decode
        for _ in range(sp.num_latent_tokens):
            hidden_states, logits = self._latent_decode_step(reqs, hidden_states)

        # 4. Initialize beams from prefill/latent logits
        all_beam_reqs, beam_states, prompt_lens = self._init_beams(reqs, logits, sp)

        # 5. Beam decode loop
        while any(not state.all_finished for state in beam_states):
            # Gather active beam reqs across all requests
            active_beam_reqs = []
            for beam_reqs in all_beam_reqs:
                for req in beam_reqs:
                    if not req.finished:
                        active_beam_reqs.append(req)
            if not active_beam_reqs:
                break

            dec_logits = self._decode_step(active_beam_reqs)
            log_probs = self.sampler.log_softmax(dec_logits)

            self._beam_step(
                log_probs,
                active_beam_reqs,
                all_beam_reqs,
                beam_states,
                prompt_lens,
                sp,
            )

        # 6. Collect results
        results = self._collect_beam_results(beam_states)

        # Cleanup
        self._reset_page_manager()

        return results

    def _init_beams(
        self,
        reqs: list[LatentReq],
        logits: torch.Tensor,
        sp: SamplingParams,
    ) -> tuple[list[list[LatentReq]], list[BeamSearchState], list[int]]:
        """Initialize beam_width beam requests per original request.

        Returns:
            all_beam_reqs: list (num_prompts) of list (beam_width) of LatentReq
            beam_states: list (num_prompts) of BeamSearchState
            prompt_lens: list (num_prompts) of prompt lengths (including latent tokens)
        """
        beam_width = sp.beam_width
        log_probs = self.sampler.log_softmax(logits)

        all_beam_reqs = []
        beam_states = []
        prompt_lens = []

        for i, req in enumerate(reqs):
            # Create beam search state
            state = BeamSearchState(beam_width, sp.length_penalty)
            first_tokens = state.init_from_logprobs(log_probs[i], self.eos_token_id)
            beam_states.append(state)

            prompt_len = req.cached_len  # prompt_len + num_latent
            prompt_lens.append(prompt_len)

            # Original request's table_idx is used as source for KV sharing
            orig_table_idx = req.table_idx

            beam_reqs = []
            for beam_idx in range(beam_width):
                # Handle case where beam immediately hit EOS
                if beam_idx < len(state.active):
                    token = state.active[beam_idx].tokens[0]
                else:
                    # Completed at init (EOS on first token), use first token anyway
                    token = first_tokens[min(beam_idx, len(first_tokens) - 1)]

                new_table_idx = self.page_manager.allocate_table_idx()

                # Share prompt KV pages (pointer copy)
                self.page_table[new_table_idx, :prompt_len] = self.page_table[
                    orig_table_idx, :prompt_len
                ].clone()

                beam_req = LatentReq(
                    uid=i * beam_width + beam_idx,
                    input_ids=req.input_ids,
                    table_idx=new_table_idx,
                    cached_len=prompt_len,
                    device_len=prompt_len + 1,
                    max_device_len=prompt_len + sp.max_tokens,
                )
                beam_req.append_output(token)

                # Mark as finished if beam completed at init
                if beam_idx >= len(state.active):
                    beam_req.finished = True

                beam_reqs.append(beam_req)

            all_beam_reqs.append(beam_reqs)

        # Free original reqs' page table rows (no longer needed)
        # They're still allocated but unused; bump allocator doesn't free
        return all_beam_reqs, beam_states, prompt_lens

    def _beam_step(
        self,
        log_probs: torch.Tensor,
        active_beam_reqs: list[LatentReq],
        all_beam_reqs: list[list[LatentReq]],
        beam_states: list[BeamSearchState],
        prompt_lens: list[int],
        sp: SamplingParams,
    ) -> None:
        """One beam search step: selection + page table reordering."""
        eos_id = self.eos_token_id
        max_tokens = sp.max_tokens

        # Split log_probs by original request
        log_prob_offset = 0
        for req_idx, (beam_reqs, state, prompt_len) in enumerate(
            zip(all_beam_reqs, beam_states, prompt_lens)
        ):
            active_count = sum(1 for r in beam_reqs if not r.finished)
            if active_count == 0:
                continue

            beam_log_probs = log_probs[log_prob_offset : log_prob_offset + active_count]
            log_prob_offset += active_count

            # Run beam selection
            selection = state.select_from_decode_logprobs(
                beam_log_probs, eos_id, max_tokens
            )

            # Map active beam indices to actual req indices
            active_reqs = [r for r in beam_reqs if not r.finished]
            surviving_count = len(selection.parent_indices)

            # Save original data BEFORE modification to avoid corruption
            # when beam reordering causes later iterations to read already-
            # overwritten output_ids or page table rows.
            orig_output_ids = [req.output_ids[:] for req in active_reqs]
            orig_page_data = [
                self.page_table[
                    req.table_idx, prompt_len : req.cached_len
                ].clone()
                for req in active_reqs
            ]

            for new_idx in range(surviving_count):
                parent_idx = selection.parent_indices[new_idx]
                token = selection.selected_tokens[new_idx]
                new_req = active_reqs[new_idx]

                # Update output_ids from saved original
                new_req.output_ids = orig_output_ids[parent_idx] + [token]

                # Page table reordering: copy parent's decode pages to beam's row
                if parent_idx != new_idx:
                    target = self.page_table[
                        new_req.table_idx, prompt_len : new_req.cached_len
                    ]
                    target.copy_(orig_page_data[parent_idx])

            # Mark pruned beams as finished (free their slots conceptually)
            for idx in range(len(active_reqs)):
                if idx not in set(selection.parent_indices[:surviving_count]):
                    # This beam was pruned - mark finished
                    pass  # Already handled by not being in surviving set

            # Mark beams that weren't selected as finished
            selected_set = set(range(surviving_count))
            for idx, req in enumerate(active_reqs):
                if idx not in selected_set and not req.finished:
                    req.finished = True

            # Mark newly completed beams from this step
            # Beams that completed are already tracked in state.completed

            # Check if all beams are done
            if state.all_finished:
                for req in beam_reqs:
                    req.finished = True

    def _collect_beam_results(
        self,
        beam_states: list[BeamSearchState],
    ) -> list[dict]:
        """Collect beam search results for all requests."""
        results = []
        for state in beam_states:
            sorted_hypos = state.all_hypotheses_sorted()
            beams = []
            for h in sorted_hypos:
                beams.append(
                    {
                        "text": self.tokenizer.decode(h.tokens),
                        "output_ids": h.tokens,
                        "score": h.beam_score(state.length_penalty),
                        "finish_reason": h.finish_reason,
                    }
                )
            best = (
                beams[0]
                if beams
                else {"text": "", "output_ids": [], "score": 0.0, "finish_reason": None}
            )
            results.append(
                {
                    "text": best["text"],
                    "output_ids": best["output_ids"],
                    "beams": beams,
                }
            )
        return results

    def shutdown(self) -> None:
        self.graph_runner.destroy()
