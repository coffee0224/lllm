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


def _run_hf_beam_search(model_path, prompts, beam_width, max_tokens, length_penalty):
    """Run beam search using HuggingFace transformers. Supports batch."""
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    all_results = []
    for prompt in prompts:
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

        beams = []
        for seq_idx in range(beam_width):
            generated_ids = outputs.sequences[seq_idx, input_ids.shape[-1]:]
            text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            token_ids = generated_ids.tolist()
            beams.append({"text": text, "output_ids": token_ids})

        all_results.append({
            "best": beams[0],
            "beams": beams,
        })

    del model
    torch.cuda.empty_cache()

    return all_results


def _run_lllm_beam_search(model_path, prompts, beam_width, max_tokens, length_penalty):
    """Run beam search using lllm. Supports batch."""
    from lllm.config import SamplingParams
    from lllm.llm import LLM

    llm = LLM(model_path, cuda_graph_max_bs=beam_width * len(prompts) + 1)
    sp = SamplingParams(
        max_tokens=max_tokens,
        beam_width=beam_width,
        length_penalty=length_penalty,
        num_latent_tokens=0,
    )
    results = llm.generate(prompts, sp)
    llm.engine.shutdown()

    all_results = []
    for r in results:
        beams = [
            {"text": b["text"], "output_ids": b["output_ids"]}
            for b in r["beams"]
        ]
        all_results.append({
            "best": {"text": r["text"], "output_ids": r["output_ids"]},
            "beams": beams,
        })
    return all_results


def _assert_best_beam_match(hf_r, llm_r, label=""):
    hf_ids = hf_r["best"]["output_ids"]
    llm_ids = llm_r["best"]["output_ids"]
    assert llm_ids == hf_ids, (
        f"{label}Best beam mismatch:\n  lllm: {llm_ids}\n  HF:   {hf_ids}"
    )


def _assert_all_beams_match(hf_r, llm_r, label=""):
    hf_set = {tuple(b["output_ids"]) for b in hf_r["beams"]}
    llm_set = {tuple(b["output_ids"]) for b in llm_r["beams"]}
    assert hf_set == llm_set, (
        f"{label}Beam sets differ:\n  lllm: {llm_set}\n  HF:   {hf_set}"
    )


# ================================================================== #
#  Single-prompt tests — various beam widths
# ================================================================== #


@pytest.mark.e2e
class TestBeamSinglePrompt:
    """Single-prompt beam search comparison across beam widths."""

    def test_beam2(self, model_path):
        _skip_if_no_gpu()
        prompt = "1 + 1 ="
        bw, mt, lp = 2, 15, 1.0
        hf = _run_hf_beam_search(model_path, [prompt], bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, [prompt], bw, mt, lp)
        print(f"[beam2] HF  best: {hf[0]['best']['output_ids']}")
        print(f"[beam2] lllm best: {llm[0]['best']['output_ids']}")
        _assert_best_beam_match(hf[0], llm[0], "beam2: ")

    def test_beam3(self, model_path):
        _skip_if_no_gpu()
        prompt = "The capital of France is"
        bw, mt, lp = 3, 20, 1.0
        hf = _run_hf_beam_search(model_path, [prompt], bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, [prompt], bw, mt, lp)
        print(f"[beam3] HF  best: {hf[0]['best']['output_ids']}")
        print(f"[beam3] lllm best: {llm[0]['best']['output_ids']}")
        _assert_best_beam_match(hf[0], llm[0], "beam3: ")

    def test_beam4_length_penalty(self, model_path):
        _skip_if_no_gpu()
        prompt = "The sky is"
        bw, mt, lp = 4, 20, 0.8
        hf = _run_hf_beam_search(model_path, [prompt], bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, [prompt], bw, mt, lp)
        print(f"[beam4 lp=0.8] HF  best: {hf[0]['best']['output_ids']}")
        print(f"[beam4 lp=0.8] lllm best: {llm[0]['best']['output_ids']}")
        _assert_best_beam_match(hf[0], llm[0], "beam4 lp=0.8: ")

    def test_beam5(self, model_path):
        _skip_if_no_gpu()
        prompt = "The meaning of life is"
        bw, mt, lp = 5, 15, 1.0
        hf = _run_hf_beam_search(model_path, [prompt], bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, [prompt], bw, mt, lp)
        print(f"[beam5] HF  best: {hf[0]['best']['output_ids']}")
        print(f"[beam5] lllm best: {llm[0]['best']['output_ids']}")
        _assert_best_beam_match(hf[0], llm[0], "beam5: ")

    def test_beam10(self, model_path):
        _skip_if_no_gpu()
        prompt = "In the year 2050,"
        bw, mt, lp = 10, 12, 1.0
        hf = _run_hf_beam_search(model_path, [prompt], bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, [prompt], bw, mt, lp)
        print(f"[beam10] HF  best: {hf[0]['best']['output_ids']}")
        print(f"[beam10] lllm best: {llm[0]['best']['output_ids']}")
        _assert_best_beam_match(hf[0], llm[0], "beam10: ")

    def test_all_beams_beam3(self, model_path):
        """All beam hypotheses should match between lllm and HF."""
        _skip_if_no_gpu()
        prompt = "Water boils at"
        bw, mt, lp = 3, 15, 1.0
        hf = _run_hf_beam_search(model_path, [prompt], bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, [prompt], bw, mt, lp)
        print(f"[beam3 all] HF  beams: {[b['output_ids'] for b in hf[0]['beams']]}")
        print(f"[beam3 all] lllm beams: {[b['output_ids'] for b in llm[0]['beams']]}")
        _assert_all_beams_match(hf[0], llm[0], "beam3 all: ")


# ================================================================== #
#  Batch tests — multiple prompts in one call
# ================================================================== #


@pytest.mark.e2e
class TestBeamBatch:
    """Batch beam search comparison (multiple prompts in one generate call)."""

    def test_batch2_beam3(self, model_path):
        _skip_if_no_gpu()
        prompts = ["1 + 1 =", "The sky is"]
        bw, mt, lp = 3, 15, 1.0
        hf = _run_hf_beam_search(model_path, prompts, bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, prompts, bw, mt, lp)
        for i in range(len(prompts)):
            print(f"[batch2 beam3] prompt {i}: {prompts[i]!r}")
            print(f"  HF  best: {hf[i]['best']['output_ids']}")
            print(f"  lllm best: {llm[i]['best']['output_ids']}")
            _assert_best_beam_match(hf[i], llm[i], f"batch2 beam3 prompt {i}: ")

    def test_batch3_beam4(self, model_path):
        _skip_if_no_gpu()
        prompts = ["The largest ocean", "2 + 2 =", "The color of grass is"]
        bw, mt, lp = 4, 15, 1.0
        hf = _run_hf_beam_search(model_path, prompts, bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, prompts, bw, mt, lp)
        for i in range(len(prompts)):
            print(f"[batch3 beam4] prompt {i}: {prompts[i]!r}")
            print(f"  HF  best: {hf[i]['best']['output_ids']}")
            print(f"  lllm best: {llm[i]['best']['output_ids']}")
            _assert_best_beam_match(hf[i], llm[i], f"batch3 beam4 prompt {i}: ")

    def test_batch2_beam5(self, model_path):
        _skip_if_no_gpu()
        prompts = ["The meaning of life is", "Water boils at"]
        bw, mt, lp = 5, 12, 1.0
        hf = _run_hf_beam_search(model_path, prompts, bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, prompts, bw, mt, lp)
        for i in range(len(prompts)):
            print(f"[batch2 beam5] prompt {i}: {prompts[i]!r}")
            print(f"  HF  best: {hf[i]['best']['output_ids']}")
            print(f"  lllm best: {llm[i]['best']['output_ids']}")
            _assert_best_beam_match(hf[i], llm[i], f"batch2 beam5 prompt {i}: ")

    def test_batch2_beam10(self, model_path):
        _skip_if_no_gpu()
        prompts = ["Once upon a time", "The largest planet is"]
        bw, mt, lp = 10, 10, 1.0
        hf = _run_hf_beam_search(model_path, prompts, bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, prompts, bw, mt, lp)
        for i in range(len(prompts)):
            print(f"[batch2 beam10] prompt {i}: {prompts[i]!r}")
            print(f"  HF  best: {hf[i]['best']['output_ids']}")
            print(f"  lllm best: {llm[i]['best']['output_ids']}")
            _assert_best_beam_match(hf[i], llm[i], f"batch2 beam10 prompt {i}: ")

    def test_batch3_beam3_all_beams(self, model_path):
        """All beam hypotheses should match for batch with beam=3."""
        _skip_if_no_gpu()
        prompts = ["The sky is", "1 + 1 =", "Water boils at"]
        bw, mt, lp = 3, 15, 1.0
        hf = _run_hf_beam_search(model_path, prompts, bw, mt, lp)
        llm = _run_lllm_beam_search(model_path, prompts, bw, mt, lp)
        for i in range(len(prompts)):
            print(f"[batch3 beam3 all] prompt {i}: {prompts[i]!r}")
            _assert_best_beam_match(hf[i], llm[i], f"batch3 beam3 prompt {i}: ")
            _assert_all_beams_match(hf[i], llm[i], f"batch3 beam3 prompt {i}: ")
