"""Verification tests for the lllm latent inference framework.

Unit tests (no GPU required):
    pytest tests/test_lllm.py -k "unit" -v

End-to-end tests (requires GPU + model):
    pytest tests/test_lllm.py -k "e2e" --model-path Qwen/Qwen3-0.6B -v
"""

from __future__ import annotations

import pytest
import torch


# ================================================================== #
#  Unit tests — pure CPU, no GPU/model needed
# ================================================================== #


class TestSamplingParams:
    def test_greedy_by_temperature(self):
        from lllm.config import SamplingParams

        sp = SamplingParams(temperature=0.0)
        assert sp.is_greedy

    def test_greedy_by_negative_temperature(self):
        from lllm.config import SamplingParams

        sp = SamplingParams(temperature=-1.0)
        assert sp.is_greedy

    def test_greedy_by_top_k_1(self):
        from lllm.config import SamplingParams

        sp = SamplingParams(temperature=1.0, top_k=1)
        assert sp.is_greedy

    def test_not_greedy_with_top_p(self):
        from lllm.config import SamplingParams

        sp = SamplingParams(temperature=0.0, top_p=0.9)
        assert not sp.is_greedy

    def test_not_greedy_with_temperature(self):
        from lllm.config import SamplingParams

        sp = SamplingParams(temperature=0.8, top_k=-1)
        assert not sp.is_greedy

    def test_not_greedy_with_top_k(self):
        from lllm.config import SamplingParams

        sp = SamplingParams(temperature=1.0, top_k=50)
        assert not sp.is_greedy

    def test_defaults(self):
        from lllm.config import SamplingParams

        sp = SamplingParams()
        assert sp.is_greedy
        assert sp.num_latent_tokens == 0
        assert sp.max_tokens == 1024


class TestLatentReq:
    def _make_req(self, input_len=5, output_len=10, num_latent=0):
        from lllm.core import LatentReq

        return LatentReq(
            uid=0,
            input_ids=torch.arange(input_len, dtype=torch.int32),
            table_idx=0,
            cached_len=0,
            device_len=input_len,
            max_device_len=input_len + num_latent + output_len,
        )

    def test_initial_state(self):
        req = self._make_req(input_len=5, output_len=10)
        assert req.input_len == 5
        assert req.cached_len == 0
        assert req.device_len == 5
        assert req.extend_len == 5
        assert req.remain_decode_len == 10
        assert req.can_decode

    def test_complete_one_after_prefill(self):
        """After prefill, complete_one marks all prefilled tokens as cached."""
        req = self._make_req(input_len=5, output_len=10)
        req.complete_one()
        assert req.cached_len == 5
        assert req.device_len == 6
        assert req.extend_len == 1  # ready for one decode step
        assert req.remain_decode_len == 9
        assert req.can_decode

    def test_multiple_complete_one(self):
        """Simulate multiple decode steps."""
        req = self._make_req(input_len=3, output_len=4)
        # prefill step
        req.complete_one()
        assert req.cached_len == 3
        assert req.device_len == 4
        # decode step 1
        req.complete_one()
        assert req.cached_len == 4
        assert req.device_len == 5
        # decode step 2
        req.complete_one()
        assert req.cached_len == 5
        assert req.device_len == 6
        # decode step 3
        req.complete_one()
        assert req.cached_len == 6
        assert req.device_len == 7
        # now remain = max_device_len(7) - device_len(7) = 0
        assert not req.can_decode

    def test_with_latent_tokens(self):
        """max_device_len includes latent token slots."""
        req = self._make_req(input_len=5, output_len=3, num_latent=2)
        assert req.max_device_len == 10  # 5 + 2 + 3
        assert req.remain_decode_len == 5  # 10 - 5

    def test_latent_decode_progress(self):
        """Latent decode steps consume remain_decode_len."""
        req = self._make_req(input_len=5, output_len=3, num_latent=2)
        # After prefill: complete_one marks cached and advances device_len
        req.complete_one()
        assert req.cached_len == 5
        assert req.device_len == 6
        # 2 latent steps
        req.complete_one()
        assert req.cached_len == 6
        req.complete_one()
        assert req.cached_len == 7
        assert req.device_len == 8
        assert req.remain_decode_len == 2  # 10 - 8
        # 2 normal decode steps (then done)
        for _ in range(2):
            assert req.can_decode
            req.complete_one()
        assert not req.can_decode

    def test_finished_flag(self):
        req = self._make_req(input_len=5, output_len=3)
        assert req.can_decode
        req.finished = True
        assert not req.can_decode

    def test_append_output(self):
        req = self._make_req()
        req.append_output(42)
        req.append_output(99)
        assert req.output_ids == [42, 99]


class TestBatch:
    def test_prefill_batch(self):
        from lllm.core import Batch, LatentReq

        reqs = [
            LatentReq(
                uid=0,
                input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
                table_idx=0,
                cached_len=0,
                device_len=3,
                max_device_len=10,
            ),
            LatentReq(
                uid=1,
                input_ids=torch.tensor([4, 5], dtype=torch.int32),
                table_idx=1,
                cached_len=0,
                device_len=2,
                max_device_len=8,
            ),
        ]
        batch = Batch(reqs=reqs, phase="prefill")
        assert batch.size == 2
        assert batch.padded_size == 2  # defaults to reqs
        assert batch.is_prefill
        assert not batch.is_decode
        assert not batch.is_latent_decode

    def test_decode_batch(self):
        from lllm.core import Batch, LatentReq

        reqs = [
            LatentReq(
                uid=0,
                input_ids=torch.tensor([1], dtype=torch.int32),
                table_idx=0,
                cached_len=5,
                device_len=6,
                max_device_len=10,
            ),
        ]
        batch = Batch(reqs=reqs, phase="decode")
        assert batch.is_decode
        assert batch.size == 1

    def test_latent_decode_batch(self):
        from lllm.core import Batch, LatentReq

        reqs = [
            LatentReq(
                uid=0,
                input_ids=torch.tensor([1], dtype=torch.int32),
                table_idx=0,
                cached_len=5,
                device_len=6,
                max_device_len=10,
            ),
        ]
        batch = Batch(reqs=reqs, phase="latent_decode")
        assert batch.is_latent_decode
        assert not batch.is_prefill
        assert not batch.is_decode

    def test_padded_reqs(self):
        from lllm.core import Batch, LatentReq

        reqs = [
            LatentReq(
                uid=0,
                input_ids=torch.tensor([1], dtype=torch.int32),
                table_idx=0,
                cached_len=0,
                device_len=1,
                max_device_len=5,
            ),
        ]
        dummy = LatentReq(
            uid=-1,
            input_ids=torch.tensor([0], dtype=torch.int32),
            table_idx=99,
            cached_len=0,
            device_len=1,
            max_device_len=2,
        )
        batch = Batch(reqs=reqs, phase="decode")
        batch.padded_reqs = reqs + [dummy] * 3
        assert batch.size == 1
        assert batch.padded_size == 4


class TestPageManager:
    def _make_pm(self, num_pages=100, page_size=1):
        from lllm.kvcache import PageManager

        page_table = torch.zeros((10, 1024), dtype=torch.int32, device="cpu")
        pm = PageManager(num_pages, page_size, page_table)
        return pm, page_table

    def test_initial_state(self):
        pm, _ = self._make_pm(100)
        assert pm.available_size == 100

    def test_allocate_for_req(self):
        from lllm.core import LatentReq

        pm, pt = self._make_pm(100)
        req = LatentReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32),
            table_idx=0,
            cached_len=0,
            device_len=5,
            max_device_len=10,
        )
        pm.allocate_for_req(req)
        # Should have allocated 5 pages for positions 0..4
        assert pm.available_size == 95
        # page_table[0, 0:5] should be filled with allocated page indices
        assert (pt[0, :5] == torch.arange(5)).all()
        assert (pt[0, 5:] == 0).all()

    def test_allocate_incremental(self):
        """Allocate more pages after complete_one."""
        from lllm.core import LatentReq

        pm, pt = self._make_pm(100)
        req = LatentReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            table_idx=0,
            cached_len=0,
            device_len=3,
            max_device_len=10,
        )
        # Prefill: allocate 3 pages
        pm.allocate_for_req(req)
        assert pm.available_size == 97
        req.complete_one()  # cached_len=3, device_len=4

        # Decode: allocate 1 more page
        pm.allocate_for_req(req)
        assert pm.available_size == 96
        assert pt[0, 3] == 3  # page index 3 allocated for position 3

    def test_allocate_no_pages_needed(self):
        """If cached_len == device_len, no pages needed."""
        from lllm.core import LatentReq

        pm, pt = self._make_pm(100)
        req = LatentReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            table_idx=0,
            cached_len=3,
            device_len=3,
            max_device_len=10,
        )
        pm.allocate_for_req(req)
        assert pm.available_size == 100  # nothing allocated

    def test_reset(self):
        from lllm.core import LatentReq

        pm, pt = self._make_pm(100)
        req = LatentReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            table_idx=0,
            cached_len=0,
            device_len=3,
            max_device_len=10,
        )
        pm.allocate_for_req(req)
        assert pm.available_size == 97

        pm.reset()
        assert pm.available_size == 100
        assert (pt == 0).all()

    def test_allocate_table_idx(self):
        pm, _ = self._make_pm(100)
        assert pm.allocate_table_idx() == 0
        assert pm.allocate_table_idx() == 1
        assert pm.allocate_table_idx() == 2
        pm.reset()
        assert pm.allocate_table_idx() == 0

    def test_multiple_reqs(self):
        from lllm.core import LatentReq

        pm, pt = self._make_pm(100)
        req0 = LatentReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            table_idx=0,
            cached_len=0,
            device_len=3,
            max_device_len=10,
        )
        req1 = LatentReq(
            uid=1,
            input_ids=torch.tensor([4, 5], dtype=torch.int32),
            table_idx=1,
            cached_len=0,
            device_len=2,
            max_device_len=8,
        )
        pm.allocate_for_req(req0)
        pm.allocate_for_req(req1)
        assert pm.available_size == 95  # 100 - 3 - 2
        # Each req's page table entries should be filled
        # req0 gets pages [0, 1, 2], req1 gets pages [3, 4]
        assert torch.equal(pt[0, :3], torch.tensor([0, 1, 2], dtype=torch.int32))
        assert torch.equal(pt[1, :2], torch.tensor([3, 4], dtype=torch.int32))


# ================================================================== #
#  End-to-end tests — requires GPU + model
# ================================================================== #


def _skip_if_no_gpu():
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")


@pytest.mark.e2e
class TestEndToEnd:
    """End-to-end tests using a real Qwen3 model.

    Run with: pytest tests/test_lllm.py -k "e2e" --model-path Qwen/Qwen3-0.6B -v
    """

    def test_single_generate_greedy(self, model_path):
        """Single prompt, greedy decode, no latent tokens."""
        _skip_if_no_gpu()
        from lllm.config import SamplingParams
        from lllm.llm import LLM

        llm = LLM(model_path, cuda_graph_max_bs=4)
        results = llm.generate(
            ["The capital of France is"],
            SamplingParams(max_tokens=20, temperature=0.0),
        )
        assert len(results) == 1
        assert "text" in results[0]
        assert "output_ids" in results[0]
        assert len(results[0]["output_ids"]) > 0
        assert len(results[0]["output_ids"]) <= 20
        # Greedy should be deterministic
        text = results[0]["text"]
        assert isinstance(text, str) and len(text) > 0
        print(f"[single greedy] output: {text!r}")

        llm.engine.shutdown()

    def test_batch_generate_greedy(self, model_path):
        """Multiple prompts with different lengths, greedy decode, rmpad prefill."""
        _skip_if_no_gpu()
        from lllm.config import SamplingParams
        from lllm.llm import LLM

        llm = LLM(model_path, cuda_graph_max_bs=8)
        prompts = [
            "Hello",
            "The capital of Japan is",
            "1 + 1 =",
        ]
        results = llm.generate(
            prompts,
            SamplingParams(max_tokens=15, temperature=0.0),
        )
        assert len(results) == 3
        for i, r in enumerate(results):
            assert len(r["output_ids"]) > 0, f"Prompt {i} produced no output"
            assert len(r["output_ids"]) <= 15
            print(f"[batch greedy {i}] {prompts[i]!r} → {r['text']!r}")

        llm.engine.shutdown()

    def test_single_generate_with_latent(self, model_path):
        """Single prompt with latent decode steps."""
        _skip_if_no_gpu()
        from lllm.config import SamplingParams
        from lllm.llm import LLM

        llm = LLM(model_path, cuda_graph_max_bs=4)
        results = llm.generate(
            ["2 + 2 ="],
            SamplingParams(max_tokens=20, num_latent_tokens=1, temperature=0.0),
        )
        assert len(results) == 1
        assert len(results[0]["output_ids"]) > 0
        print(f"[single latent] output: {results[0]['text']!r}")

        llm.engine.shutdown()

    def test_batch_generate_with_latent(self, model_path):
        """Multiple prompts with latent decode steps."""
        _skip_if_no_gpu()
        from lllm.config import SamplingParams
        from lllm.llm import LLM

        llm = LLM(model_path, cuda_graph_max_bs=8)
        prompts = [
            "The sky is",
            "Water boils at",
        ]
        results = llm.generate(
            prompts,
            SamplingParams(max_tokens=15, num_latent_tokens=2, temperature=0.0),
        )
        assert len(results) == 2
        for i, r in enumerate(results):
            assert len(r["output_ids"]) > 0, f"Prompt {i} produced no output"
            print(f"[batch latent {i}] {prompts[i]!r} → {r['text']!r}")

        llm.engine.shutdown()

    def test_reproducibility_greedy(self, model_path):
        """Greedy decode should produce identical results across runs."""
        _skip_if_no_gpu()
        from lllm.config import SamplingParams
        from lllm.llm import LLM

        sp = SamplingParams(max_tokens=10, temperature=0.0)

        llm = LLM(model_path, cuda_graph_max_bs=4)
        r1 = llm.generate(["Hello, world"], sp)
        r2 = llm.generate(["Hello, world"], sp)
        llm.engine.shutdown()

        assert r1[0]["output_ids"] == r2[0]["output_ids"], (
            f"Greedy not deterministic: {r1[0]['output_ids']} vs {r2[0]['output_ids']}"
        )
        print(f"[reproducibility] output_ids: {r1[0]['output_ids']}")


# ================================================================== #
#  Beam search unit tests — pure CPU
# ================================================================== #


class TestBeamHypothesis:
    def test_beam_score_default_penalty(self):
        from lllm.beam_search import BeamHypothesis

        h = BeamHypothesis(tokens=[1, 2, 3], cum_logprob=-6.0)
        assert h.beam_score(1.0) == -2.0  # -6.0 / 3

    def test_beam_score_zero_penalty(self):
        from lllm.beam_search import BeamHypothesis

        h = BeamHypothesis(tokens=[1, 2, 3], cum_logprob=-6.0)
        assert h.beam_score(0.0) == -6.0  # -6.0 / 1 (len^0)

    def test_beam_score_high_penalty(self):
        from lllm.beam_search import BeamHypothesis

        h = BeamHypothesis(tokens=[1, 2, 3, 4], cum_logprob=-8.0)
        assert h.beam_score(2.0) == -0.5  # -8.0 / 16


class TestBeamSearchState:
    def _make_state(self, beam_width=3, length_penalty=1.0):
        from lllm.beam_search import BeamSearchState

        return BeamSearchState(beam_width, length_penalty)

    def test_init_from_logprobs(self):
        state = self._make_state(beam_width=3)
        log_probs = torch.tensor([-1.0, -2.0, -0.5, -3.0, -1.5])
        tokens = state.init_from_logprobs(log_probs, eos_token_id=99)
        assert len(state.active) == 3
        assert tokens == [2, 0, 4]  # top-3 by log prob
        assert all(h.finish_reason is None for h in state.active)

    def test_init_with_eos(self):
        state = self._make_state(beam_width=2)
        log_probs = torch.tensor([-0.1, -5.0])  # token 0 is most likely
        tokens = state.init_from_logprobs(log_probs, eos_token_id=0)
        assert len(state.completed) == 1
        assert state.completed[0].finish_reason == "EOS"
        assert len(state.active) == 1
        assert state.active[0].tokens == [1]

    def test_select_from_decode_logprobs(self):
        state = self._make_state(beam_width=2)
        # Init: 2 beams with tokens [2, 0]
        log_probs = torch.tensor([-1.0, -2.0, -0.5, -3.0, -1.5])
        state.init_from_logprobs(log_probs, eos_token_id=99)

        assert len(state.active) == 2
        # active[0]: tokens=[2], cum_logprob=-0.5
        # active[1]: tokens=[0], cum_logprob=-1.0

        # Decode step: 2 active beams, vocab_size=5
        decode_logprobs = torch.tensor([
            [-0.1, -5.0, -5.0, -0.2, -5.0],  # beam 0: tokens 0,3 are best
            [-5.0, -0.1, -5.0, -5.0, -0.2],   # beam 1: tokens 1,4 are best
        ])
        sel = state.select_from_decode_logprobs(decode_logprobs, eos_token_id=99, max_tokens=10)

        # beam 0 (cum=-0.5) + token 0 (lp=-0.1) = -0.6
        # beam 0 (cum=-0.5) + token 3 (lp=-0.2) = -0.7
        # beam 1 (cum=-1.0) + token 1 (lp=-0.1) = -1.1
        # beam 1 (cum=-1.0) + token 4 (lp=-0.2) = -1.2
        # top-2: beam0→tok0 (-0.6), beam0→tok3 (-0.7)
        assert len(sel.parent_indices) == 2
        assert sel.parent_indices == [0, 0]
        assert sel.selected_tokens == [0, 3]
        assert state.active[0].tokens == [2, 0]
        assert state.active[1].tokens == [2, 3]

    def test_select_with_eos(self):
        state = self._make_state(beam_width=2)
        log_probs = torch.tensor([-1.0, -2.0, -0.5])
        state.init_from_logprobs(log_probs, eos_token_id=99)

        # Decode: beam 0 generates EOS
        decode_logprobs = torch.tensor([
            [-0.1, -5.0, -5.0],  # beam 0: token 0 best
            [-5.0, -0.1, -5.0],  # beam 1: token 1 best
        ])
        sel = state.select_from_decode_logprobs(decode_logprobs, eos_token_id=0, max_tokens=10)
        # beam 0 (cum=-0.5) + token 0 (EOS, lp=-0.1) → completed
        # beam 1 (cum=-1.0) + token 1 (lp=-0.1) = -1.1
        # top-2: only 1 non-EOS + 1 EOS
        assert len(state.completed) == 1
        assert state.completed[0].finish_reason == "EOS"
        assert len(state.active) == 1

    def test_all_finished(self):
        state = self._make_state(beam_width=1)
        log_probs = torch.tensor([-0.1, -5.0])
        state.init_from_logprobs(log_probs, eos_token_id=0)
        # beam 0 hits EOS immediately
        if len(state.completed) > 0:
            assert state.all_finished

    def test_max_tokens_finish(self):
        state = self._make_state(beam_width=1)
        log_probs = torch.tensor([-0.5, -1.0])
        state.init_from_logprobs(log_probs, eos_token_id=99)
        assert len(state.active) == 1

        # max_tokens=2 means 2 total tokens (1 init + 1 decode)
        # So after init (1 token), max_tokens=2 means len(new_tokens)=2 triggers finish
        decode_logprobs = torch.tensor([[-0.3, -2.0]])
        sel = state.select_from_decode_logprobs(decode_logprobs, eos_token_id=99, max_tokens=2)
        # new_tokens = [1] + [0] = [1, 0], len=2 >= max_tokens=2 → finish
        assert len(state.completed) == 1
        assert state.completed[0].finish_reason == "max_tokens"

    def test_all_hypotheses_sorted(self):
        state = self._make_state(beam_width=2, length_penalty=1.0)
        log_probs = torch.tensor([-1.0, -0.5, -2.0])
        state.init_from_logprobs(log_probs, eos_token_id=99)

        sorted_h = state.all_hypotheses_sorted()
        assert len(sorted_h) == 2
        # beam with token 1 (lp=-0.5) should score higher than token 0 (lp=-1.0)
        assert sorted_h[0].cum_logprob > sorted_h[1].cum_logprob


class TestSamplingParamsBeamSearch:
    def test_beam_search_enabled(self):
        from lllm.config import SamplingParams

        sp = SamplingParams(beam_width=3)
        assert sp.is_beam_search

    def test_beam_search_disabled(self):
        from lllm.config import SamplingParams

        sp = SamplingParams()
        assert not sp.is_beam_search

    def test_beam_search_defaults(self):
        from lllm.config import SamplingParams

        sp = SamplingParams()
        assert sp.beam_width == 1
        assert sp.length_penalty == 1.0
