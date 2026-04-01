"""Compare lllm beam search with HuggingFace transformers beam search.

Both use num_latent_tokens=0 (standard autoregressive) so the token-level
logits should be identical, and beam search should produce the same output.

Run:
    pytest tests/test_beam_vs_transformers.py --model-path Qwen/Qwen3-0.6B -v
"""

from __future__ import annotations

import pytest
import torch


def _skip_if_no_gpu():
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")


def _run_hf_beam_search(model_path: str, prompt: str, beam_width: int, max_tokens: int, length_penalty: float):
    """Run beam search using HuggingFace transformers and return results."""
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            num_beams=beam_width,
            length_penalty=length_penalty,
            num_return_sequences=beam_width,
            early_stopping=False,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )

    # Decode all beam sequences
    beams = []
    for seq_idx in range(beam_width):
        generated_ids = outputs.sequences[seq_idx, input_ids.shape[-1]:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        # Get raw token ids (excluding prompt)
        token_ids = generated_ids.tolist()
        beams.append({"text": text, "output_ids": token_ids})

    # The first sequence is the best beam
    best_beam = beams[0]

    del model
    torch.cuda.empty_cache()

    return best_beam, beams


def _run_lllm_beam_search(model_path: str, prompt: str, beam_width: int, max_tokens: int, length_penalty: float):
    """Run beam search using lllm and return results."""
    from lllm.config import SamplingParams
    from lllm.llm import LLM

    llm = LLM(model_path, cuda_graph_max_bs=16)
    sp = SamplingParams(
        max_tokens=max_tokens,
        beam_width=beam_width,
        length_penalty=length_penalty,
        num_latent_tokens=0,
    )
    results = llm.generate([prompt], sp)
    llm.engine.shutdown()

    r = results[0]
    best_beam = {"text": r["text"], "output_ids": r["output_ids"]}
    beams = [
        {"text": b["text"], "output_ids": b["output_ids"]}
        for b in r["beams"]
    ]
    return best_beam, beams


@pytest.mark.e2e
class TestBeamVsTransformers:
    """Compare lllm beam search output against HuggingFace transformers."""

    def test_single_prompt_beam3(self, model_path):
        _skip_if_no_gpu()

        prompt = "The capital of France is"
        beam_width = 3
        max_tokens = 20
        length_penalty = 1.0

        hf_best, hf_beams = _run_hf_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )
        llm_best, llm_beams = _run_lllm_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )

        print(f"[HF]  best: {hf_best['output_ids']}")
        print(f"[lllm] best: {llm_best['output_ids']}")
        for i in range(beam_width):
            print(f"  HF  beam[{i}]: {hf_beams[i]['output_ids']}")
            print(f"  lllm beam[{i}]: {llm_beams[i]['output_ids'] if i < len(llm_beams) else 'N/A'}")

        assert llm_best["output_ids"] == hf_best["output_ids"], (
            f"Best beam mismatch:\n  lllm: {llm_best['output_ids']}\n  HF:   {hf_best['output_ids']}"
        )

    def test_single_prompt_beam2(self, model_path):
        _skip_if_no_gpu()

        prompt = "1 + 1 ="
        beam_width = 2
        max_tokens = 15
        length_penalty = 1.0

        hf_best, hf_beams = _run_hf_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )
        llm_best, llm_beams = _run_lllm_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )

        print(f"[HF]  best: {hf_best['output_ids']}")
        print(f"[lllm] best: {llm_best['output_ids']}")

        assert llm_best["output_ids"] == hf_best["output_ids"], (
            f"Best beam mismatch:\n  lllm: {llm_best['output_ids']}\n  HF:   {hf_best['output_ids']}"
        )

    def test_single_prompt_beam4_length_penalty(self, model_path):
        _skip_if_no_gpu()

        prompt = "The sky is"
        beam_width = 4
        max_tokens = 20
        length_penalty = 0.8

        hf_best, _ = _run_hf_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )
        llm_best, _ = _run_lllm_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )

        print(f"[HF]  best: {hf_best['output_ids']}")
        print(f"[lllm] best: {llm_best['output_ids']}")

        assert llm_best["output_ids"] == hf_best["output_ids"], (
            f"Best beam mismatch:\n  lllm: {llm_best['output_ids']}\n  HF:   {hf_best['output_ids']}"
        )

    def test_all_beams_match_beam3(self, model_path):
        """All beam hypotheses should match between lllm and HF."""
        _skip_if_no_gpu()

        prompt = "Water boils at"
        beam_width = 3
        max_tokens = 15
        length_penalty = 1.0

        hf_best, hf_beams = _run_hf_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )
        llm_best, llm_beams = _run_lllm_beam_search(
            model_path, prompt, beam_width, max_tokens, length_penalty
        )

        # Compare all beams as sets of token sequences
        hf_beam_ids = {tuple(b["output_ids"]) for b in hf_beams}
        llm_beam_ids = {tuple(b["output_ids"]) for b in llm_beams}

        print(f"HF  beams: {[b['output_ids'] for b in hf_beams]}")
        print(f"lllm beams: {[b['output_ids'] for b in llm_beams]}")

        assert hf_beam_ids == llm_beam_ids, (
            f"Beam sets differ:\n  lllm: {llm_beam_ids}\n  HF:   {hf_beam_ids}"
        )
