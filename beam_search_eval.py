import argparse
import json
import math
import os
from dataclasses import dataclass

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from lllm import LLM
from lllm.config import SamplingParams


@dataclass
class BeamState:
    token_ids: list[int]
    score: float


def calculate_metrics_from_id_triples(preds: torch.Tensor, gt: torch.Tensor, k_list=(1, 3, 5, 10)) -> dict:
    results = {}
    hits = torch.all(preds == gt.unsqueeze(0), dim=1)
    for k in k_list:
        results[f"recall@{k}"] = float(hits[:k].any().item())

    target_rank = None
    hit_indices = torch.nonzero(hits, as_tuple=False).flatten()
    if hit_indices.numel() > 0:
        target_rank = int(hit_indices[0].item()) + 1

    for k in k_list:
        dcg = 0.0
        if target_rank is not None and target_rank <= k:
            dcg = 1.0 / math.log2(target_rank + 1)
        results[f"ndcg@{k}"] = dcg

    results["mrr"] = 1.0 / target_rank if target_rank is not None else 0.0
    return results


def _extract_sid3_id(tokenizer, token_ids: torch.Tensor) -> int | None:
    text = tokenizer.decode(token_ids.tolist(), skip_special_tokens=False)
    prefix = "<sid3_"
    start = text.find(prefix)
    if start < 0:
        return None
    start += len(prefix)
    end = text.find(">", start)
    if end < 0:
        return None
    value = text[start:end]
    return int(value) if value.isdigit() else None


def calculate_metrics_sid3_from_id_triples(tokenizer, preds: torch.Tensor, gt: torch.Tensor, k_list=(1, 3, 5, 10)) -> dict:
    results = {}
    gt_sid3 = _extract_sid3_id(tokenizer, gt)
    preds_sid3 = [_extract_sid3_id(tokenizer, preds[i]) for i in range(preds.shape[0])]

    for k in k_list:
        results[f"recall_sid3@{k}"] = float(gt_sid3 is not None and gt_sid3 in preds_sid3[:k])

    target_rank = None
    if gt_sid3 is not None:
        for i, sid3 in enumerate(preds_sid3):
            if sid3 == gt_sid3:
                target_rank = i + 1
                break

    for k in k_list:
        dcg = 0.0
        if target_rank is not None and target_rank <= k:
            dcg = 1.0 / math.log2(target_rank + 1)
        results[f"ndcg_sid3@{k}"] = dcg

    results["mrr_sid3"] = 1.0 / target_rank if target_rank is not None else 0.0
    return results


def encode_ground_truth_triple(tokenizer, assistant_text: str, max_new_tokens: int) -> torch.Tensor | None:
    gt_ids = tokenizer.encode(assistant_text, add_special_tokens=False)
    if len(gt_ids) < max_new_tokens:
        return None
    return torch.tensor(gt_ids[:max_new_tokens], dtype=torch.long)


def make_tokenizer(model_path: str):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except ImportError as exc:
        if "protobuf" in str(exc).lower():
            raise ImportError(
                "Tokenizer 初始化失败：当前环境缺少 `protobuf`。请先执行 `.venv/bin/pip install protobuf` 或 `uv sync`。"
            ) from exc
        raise
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def build_prompts(tokenizer, eval_file: str, num_samples: int | None, prompt_max_length: int, max_new_tokens: int):
    df = pd.read_parquet(eval_file, columns=["user", "assistant"])
    if num_samples is not None:
        df = df.head(num_samples)

    prompt_token_ids = []
    gt_ids = []
    for user_text, assistant_text in zip(df["user"].tolist(), df["assistant"].tolist()):
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=True,
            max_length=prompt_max_length,
            padding=False,
            return_attention_mask=False,
        )
        gt = encode_ground_truth_triple(tokenizer, assistant_text, max_new_tokens=max_new_tokens)
        if gt is None:
            continue
        prompt_token_ids.append(encoded["input_ids"])
        gt_ids.append(gt)
    return prompt_token_ids, gt_ids


def batched(iterable: list, batch_size: int):
    for start in range(0, len(iterable), batch_size):
        yield iterable[start:start + batch_size]


def _prefill_logprobs(engine, prompts_token_ids: list[list[int]]) -> torch.Tensor:
    sampling_params = SamplingParams(temperature=0.0, top_k=1, top_p=1.0, max_tokens=1, num_latent_tokens=0)
    reqs = engine._create_requests(prompts_token_ids, sampling_params)
    try:
        _, logits = engine._prefill(reqs)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        return logprobs.cpu()
    finally:
        engine.page_manager.reset()


def _topk_from_prefill(engine, prompts_token_ids: list[list[int]], num_beams: int) -> tuple[torch.Tensor, torch.Tensor]:
    topk_token_ids_parts = []
    topk_logprobs_parts = []
    max_chunk_size = max(1, int(engine.config.max_running_req))
    for prompt_chunk in batched(prompts_token_ids, max_chunk_size):
        logprobs = _prefill_logprobs(engine, prompt_chunk)
        beam_width = min(num_beams, logprobs.shape[-1])
        chunk_topk_logprobs, chunk_topk_token_ids = torch.topk(logprobs, k=beam_width, dim=-1)
        topk_token_ids_parts.append(chunk_topk_token_ids)
        topk_logprobs_parts.append(chunk_topk_logprobs)
    return torch.cat(topk_token_ids_parts, dim=0), torch.cat(topk_logprobs_parts, dim=0)


def beam_search_batch(engine, prompts_token_ids: list[list[int]], num_beams: int, max_new_tokens: int, pad_token_id: int) -> torch.Tensor:
    num_prompts = len(prompts_token_ids)
    beam_states: list[list[BeamState]] = [[BeamState(token_ids=[], score=0.0)] for _ in range(num_prompts)]

    for step in range(max_new_tokens):
        flat_prompts = []
        flat_meta = []
        for prompt_idx, prompt_ids in enumerate(prompts_token_ids):
            for beam_idx, beam_state in enumerate(beam_states[prompt_idx]):
                if len(beam_state.token_ids) != step:
                    continue
                flat_prompts.append(prompt_ids + beam_state.token_ids)
                flat_meta.append((prompt_idx, beam_idx))

        if not flat_prompts:
            break

        topk_token_ids, topk_logprobs = _topk_from_prefill(engine, flat_prompts, num_beams)
        candidates_per_prompt: list[list[BeamState]] = [[] for _ in range(num_prompts)]

        for row_idx, (prompt_idx, beam_idx) in enumerate(flat_meta):
            parent = beam_states[prompt_idx][beam_idx]
            row_token_ids = topk_token_ids[row_idx].tolist()
            row_logprobs = topk_logprobs[row_idx].tolist()
            for token_id, logprob in zip(row_token_ids, row_logprobs):
                candidates_per_prompt[prompt_idx].append(
                    BeamState(
                        token_ids=parent.token_ids + [int(token_id)],
                        score=parent.score + float(logprob),
                    )
                )

        next_beams: list[list[BeamState]] = []
        for prompt_candidates in candidates_per_prompt:
            prompt_candidates.sort(key=lambda item: item.score, reverse=True)
            selected = prompt_candidates[:num_beams]
            if not selected:
                selected = [BeamState(token_ids=[pad_token_id] * (step + 1), score=float("-inf"))]
            next_beams.append(selected)
        beam_states = next_beams

    preds = torch.full((num_prompts, num_beams, max_new_tokens), fill_value=pad_token_id, dtype=torch.long)
    for prompt_idx, prompt_beams in enumerate(beam_states):
        for beam_idx, beam_state in enumerate(prompt_beams[:num_beams]):
            token_ids = beam_state.token_ids[:max_new_tokens]
            preds[prompt_idx, beam_idx, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)
    return preds


def empty_totals() -> dict:
    return {
        "n": 0,
        "recall@1": 0.0,
        "recall@3": 0.0,
        "recall@5": 0.0,
        "recall@10": 0.0,
        "ndcg@1": 0.0,
        "ndcg@3": 0.0,
        "ndcg@5": 0.0,
        "ndcg@10": 0.0,
        "mrr": 0.0,
        "recall_sid3@1": 0.0,
        "recall_sid3@3": 0.0,
        "recall_sid3@5": 0.0,
        "recall_sid3@10": 0.0,
        "ndcg_sid3@1": 0.0,
        "ndcg_sid3@3": 0.0,
        "ndcg_sid3@5": 0.0,
        "ndcg_sid3@10": 0.0,
        "mrr_sid3": 0.0,
    }


@torch.inference_mode()
def evaluate_lllm(
    model_path: str,
    eval_file: str,
    num_samples: int | None,
    num_beams: int,
    max_new_tokens: int,
    prompt_batch_size: int,
    prompt_max_length: int,
    memory_ratio: float,
    max_running_req: int,
    max_seq_len: int,
):
    tokenizer = make_tokenizer(model_path)
    prompt_token_ids, gt_ids = build_prompts(
        tokenizer=tokenizer,
        eval_file=eval_file,
        num_samples=num_samples,
        prompt_max_length=prompt_max_length,
        max_new_tokens=max_new_tokens,
    )

    totals = empty_totals()
    totals.update(
        {
            "lllm_memory_ratio": memory_ratio,
            "lllm_max_running_req": max_running_req,
            "lllm_max_seq_len": max_seq_len,
        }
    )

    if not prompt_token_ids:
        return totals

    llm = LLM(
        model_path=model_path,
        dtype=torch.bfloat16,
        memory_ratio=memory_ratio,
        max_running_req=max_running_req,
        max_seq_len_override=max_seq_len,
    )
    engine = llm.engine

    try:
        sample_indices = list(range(len(prompt_token_ids)))
        total_batches = math.ceil(len(sample_indices) / prompt_batch_size)
        for batch_indices in tqdm(batched(sample_indices, prompt_batch_size), total=total_batches, desc="Evaluating (lllm beam)"):
            batch_prompts = [prompt_token_ids[idx] for idx in batch_indices]
            batch_gt = torch.stack([gt_ids[idx] for idx in batch_indices], dim=0)
            preds = beam_search_batch(
                engine=engine,
                prompts_token_ids=batch_prompts,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            for row_idx in range(preds.shape[0]):
                metrics = calculate_metrics_from_id_triples(preds[row_idx], batch_gt[row_idx])
                metrics_sid3 = calculate_metrics_sid3_from_id_triples(tokenizer, preds[row_idx], batch_gt[row_idx])
                totals["n"] += 1
                for key, value in metrics.items():
                    totals[key] += float(value)
                for key, value in metrics_sid3.items():
                    totals[key] += float(value)
    finally:
        engine.shutdown()

    if totals["n"]:
        for key in list(totals.keys()):
            if key == "n" or key.startswith("lllm_"):
                continue
            totals[key] /= totals["n"]
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--eval_file", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=2000)
    parser.add_argument("--num_beams", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=3)
    parser.add_argument("--prompt_batch_size", type=int, default=32)
    parser.add_argument("--memory_ratio", type=float, default=0.8)
    parser.add_argument("--max_running_req", type=int, default=256)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--prompt_max_length", type=int, default=0)
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    prompt_max_length = args.prompt_max_length if args.prompt_max_length > 0 else args.max_model_len
    totals = evaluate_lllm(
        model_path=args.model_path,
        eval_file=args.eval_file,
        num_samples=args.num_samples if args.num_samples > 0 else None,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        prompt_batch_size=args.prompt_batch_size,
        prompt_max_length=prompt_max_length,
        memory_ratio=args.memory_ratio,
        max_running_req=args.max_running_req,
        max_seq_len=args.max_model_len,
    )

    print("=" * 70)
    print("LLLM Beam Search 评估结果")
    print(f"model_path: {args.model_path}")
    print(f"eval_file: {args.eval_file}")
    print(f"samples: {totals['n']}")
    print(f"lllm_memory_ratio: {totals.get('lllm_memory_ratio')}")
    print(f"lllm_max_running_req: {totals.get('lllm_max_running_req')}")
    print(f"lllm_max_seq_len: {totals.get('lllm_max_seq_len')}")
    print("=" * 70)
    for key in [
        "recall@1", "recall@3", "recall@5", "recall@10",
        "ndcg@1", "ndcg@3", "ndcg@5", "ndcg@10",
        "mrr",
        "recall_sid3@1", "recall_sid3@3", "recall_sid3@5", "recall_sid3@10",
        "ndcg_sid3@1", "ndcg_sid3@3", "ndcg_sid3@5", "ndcg_sid3@10",
        "mrr_sid3",
    ]:
        print(f"{key}: {totals[key]:.4f}")
    print("=" * 70)

    if args.out_json:
        payload = {
            "model_path": args.model_path,
            "eval_file": args.eval_file,
            "engine": "lllm",
            "num_beams": args.num_beams,
            "num_samples": totals.get("n"),
            "max_new_tokens": args.max_new_tokens,
            "metrics": {k: totals[k] for k in [
                "recall@1", "recall@3", "recall@5", "recall@10",
                "ndcg@1", "ndcg@3", "ndcg@5", "ndcg@10",
                "mrr",
                "recall_sid3@1", "recall_sid3@3", "recall_sid3@5", "recall_sid3@10",
                "ndcg_sid3@1", "ndcg_sid3@3", "ndcg_sid3@5", "ndcg_sid3@10",
                "mrr_sid3",
            ]},
            "lllm": {
                "memory_ratio": totals.get("lllm_memory_ratio"),
                "max_running_req": totals.get("lllm_max_running_req"),
                "max_seq_len": totals.get("lllm_max_seq_len"),
            },
        }
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
