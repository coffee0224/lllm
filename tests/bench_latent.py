"""Benchmark TTFT and TPOT for latent vs non-latent inference.

Usage:
    python bench_latent.py --model-path Qwen/Qwen3-0.6B
    python bench_latent.py --model-path Qwen/Qwen3-0.6B --prompt-len 32 128 512 --num-latent 0 1 2 4 --max-tokens 64
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass

import torch

from lllm.config import EngineConfig, SamplingParams
from lllm.engine import LatentEngine

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


@dataclass
class BenchResult:
    num_latent: int
    prompt_len: int
    batch_size: int
    num_output_tokens: int
    ttft_ms: float  # prefill + latent decode → first token
    prefill_ms: float  # prefill only
    latent_ms: float  # total latent decode steps
    tpot_ms: float  # time per output token (decode phase)
    total_ms: float  # end-to-end
    throughput: float  # output tokens / second (total generate)


def _make_dummy_prompt(tokenizer, target_len: int) -> str:
    """Build a string that tokenizes to roughly target_len tokens."""
    base = "The quick brown fox jumps over the lazy dog \n"
    base_ids = tokenizer.encode(base, return_tensors="pt").view(-1)
    base_len = len(base_ids)
    if target_len <= base_len:
        ids = base_ids[:target_len]
        return tokenizer.decode(ids)

    repeats = (target_len // base_len) + 1
    text = base * repeats
    ids = tokenizer.encode(text, return_tensors="pt").view(-1)
    ids = ids[:target_len]

    return tokenizer.decode(ids)


@torch.inference_mode()
def bench_one(
    engine: LatentEngine,
    prompts: list[str],
    sampling_params: SamplingParams,
) -> BenchResult:
    """Run a single timed benchmark, replicating LatentEngine.generate() with timing."""
    num_latent = sampling_params.num_latent_tokens

    # 1. Create requests
    reqs = engine._create_requests(prompts, sampling_params)

    # 2. Prefill
    torch.cuda.synchronize()
    t_prefill_start = time.perf_counter()
    hidden_states, logits = engine._prefill(reqs)
    torch.cuda.synchronize()
    t_prefill_end = time.perf_counter()
    prefill_ms = (t_prefill_end - t_prefill_start) * 1000

    # 3. Latent decode
    latent_ms = 0.0
    for _ in range(num_latent):
        torch.cuda.synchronize()
        t_lat_start = time.perf_counter()
        hidden_states, logits = engine._latent_decode_step(reqs, hidden_states)
        torch.cuda.synchronize()
        t_lat_end = time.perf_counter()
        latent_ms += (t_lat_end - t_lat_start) * 1000

    ttft_ms = (t_prefill_end - t_prefill_start) * 1000 + latent_ms

    # 4. Sample first token
    first_tokens = engine.sampler.sample(
        logits,
        temperature=sampling_params.temperature,
        top_k=sampling_params.top_k,
        top_p=sampling_params.top_p,
    )
    first_tokens_cpu = first_tokens.to("cpu")
    torch.cuda.synchronize()
    for i, req in enumerate(reqs):
        tok = int(first_tokens_cpu[i].item())
        req.append_output(tok)
        if tok == engine.eos_token_id:
            req.finished = True

    # 5. Decode loop
    torch.cuda.synchronize()
    t_decode_start = time.perf_counter()
    while any(req.can_decode for req in reqs):
        active = [r for r in reqs if r.can_decode]
        dec_logits = engine._decode_step(active)
        next_tokens = engine.sampler.sample(
            dec_logits,
            temperature=sampling_params.temperature,
            top_k=sampling_params.top_k,
            top_p=sampling_params.top_p,
        )
        next_tokens_cpu = next_tokens.to("cpu")
        torch.cuda.synchronize()
        for i, req in enumerate(active):
            tok = int(next_tokens_cpu[i].item())
            req.append_output(tok)
            if tok == engine.eos_token_id:
                req.finished = True
    torch.cuda.synchronize()
    t_decode_end = time.perf_counter()

    decode_total_ms = (t_decode_end - t_decode_start) * 1000
    num_output_tokens = len(reqs[0].output_ids)
    tpot_ms = decode_total_ms / max(num_output_tokens - 1, 1)

    total_ms = prefill_ms + latent_ms + decode_total_ms
    throughput = num_output_tokens / (total_ms / 1000)

    # Cleanup
    engine.page_manager.reset()

    return BenchResult(
        num_latent=num_latent,
        prompt_len=len(reqs[0].input_ids),
        batch_size=len(reqs),
        num_output_tokens=num_output_tokens,
        ttft_ms=ttft_ms,
        prefill_ms=prefill_ms,
        latent_ms=latent_ms,
        tpot_ms=tpot_ms,
        total_ms=total_ms,
        throughput=throughput,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark latent vs non-latent TTFT/TPOT"
    )
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--prompt-len", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--num-latent", type=int, nargs="+", default=[0, 1, 2, 4])
    parser.add_argument("--batch-size", type=int, nargs="+", default=[1])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1, help="Number of warmup runs")
    parser.add_argument(
        "--repeat", type=int, default=3, help="Number of timed runs (report median)"
    )
    args = parser.parse_args()

    max_bs = max(args.batch_size)
    config = EngineConfig(
        model_path=args.model_path,
        cuda_graph_bs=[bs for bs in [1, 2, 4] if bs <= max_bs],
        max_running_req=max_bs + 1,
        memory_ratio=0.80,
    )
    engine = LatentEngine(config)
    tokenizer = engine.tokenizer

    free_mem, total_mem = torch.cuda.mem_get_info()

    print("=" * 90)
    print(f"Model: {args.model_path}")
    print(f"GPU:   {torch.cuda.get_device_name()}")
    print(f"Dtype: {config.dtype}")
    print(f"VRAM:  {free_mem / 1e9:.1f} GB free / {total_mem / 1e9:.1f} GB total")
    print(f"Pages: {engine.num_pages} ({engine.num_pages * config.page_size} tokens)")
    print("=" * 90)

    # Collect all results
    all_results: list[BenchResult] = []

    for bs in args.batch_size:
        for plen in args.prompt_len:
            prompts = [_make_dummy_prompt(tokenizer, plen)] * bs
            for nlatent in args.num_latent:
                sp = SamplingParams(
                    max_tokens=args.max_tokens,
                    num_latent_tokens=nlatent,
                    temperature=0.0,
                )

                # Warmup runs (use engine.generate to exercise full pipeline)
                for _ in range(args.warmup):
                    engine.generate(prompts, sp)

                # Timed runs
                runs: list[BenchResult] = []
                for _ in range(args.repeat):
                    result = bench_one(engine, prompts, sp)
                    runs.append(result)

                # Take median of timed runs
                runs.sort(key=lambda r: r.total_ms)
                median = runs[len(runs) // 2]
                all_results.append(median)

    # Print table
    print()
    header = (
        f"{'Batch':>5} {'P_Len':>6} {'Latent':>6} | "
        f"{'TTFT(ms)':>9} {'Prefill':>9} {'LatDec':>9} | "
        f"{'TPOT(ms)':>9} {'Tokens':>7} | {'Total(ms)':>10} {'tok/s':>8}"
    )
    print(header)
    print("-" * len(header))

    # Group by (batch_size, prompt_len) for easy comparison
    for bs in args.batch_size:
        for plen in args.prompt_len:
            group = [
                r for r in all_results if r.batch_size == bs and r.prompt_len == plen
            ]
            for r in group:
                print(
                    f"{r.batch_size:>5} {r.prompt_len:>6} {r.num_latent:>6} | "
                    f"{r.ttft_ms:>9.2f} {r.prefill_ms:>9.2f} {r.latent_ms:>9.2f} | "
                    f"{r.tpot_ms:>9.3f} {r.num_output_tokens:>7} | {r.total_ms:>10.2f} {r.throughput:>8.1f}"
                )
            if len(group) > 1:
                # Show overhead of latent vs non-latent for TTFT
                baseline = next(r for r in group if r.num_latent == 0)
                for r in group:
                    if r.num_latent > 0:
                        ttft_overhead = r.ttft_ms - baseline.ttft_ms
                        tpot_ratio = (
                            r.tpot_ms / baseline.tpot_ms
                            if baseline.tpot_ms > 0
                            else float("inf")
                        )
                        print(
                            f"{'':>5} {'':>6} {'':>6} | "
                            f"  TTFT +{ttft_overhead:>6.2f}ms  "
                            f"(+{ttft_overhead / baseline.ttft_ms * 100:>5.1f}%)  "
                            f"TPOT ×{tpot_ratio:.2f}"
                        )
            print()

    engine.shutdown()


if __name__ == "__main__":
    main()
