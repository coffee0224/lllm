"""Quick E2E test for beam search."""

from lllm.config import SamplingParams
from lllm.llm import LLM

model_path = "Qwen/Qwen3-0.6B"
llm = LLM(model_path, cuda_graph_max_bs=16q)  # disable cuda graphs for beam search

# Test 1: Single prompt, beam_width=3
print("=" * 60)
print("Test 1: Single prompt, beam_width=3")
print("=" * 60)
sp = SamplingParams(
    max_tokens=20, beam_width=3, length_penalty=1.0, num_latent_tokens=1
)
results = llm.generate(["The capital of France is"], sp)
for i, r in enumerate(results):
    print(f"\nPrompt {i}:")
    print(f"  Best: {r['text']!r}")
    print(f"  Beams ({len(r['beams'])}):")
    for j, beam in enumerate(r["beams"]):
        print(
            f"    [{j}] score={beam['score']:.4f} reason={beam['finish_reason']} "
            f"tokens={beam['output_ids'][:10]}... text={beam['text'][:80]!r}..."
        )

# Test 2: Batch of prompts, beam_width=3
print("\n" + "=" * 60)
print("Test 2: Batch of prompts, beam_width=3")
print("=" * 60)
sp2 = SamplingParams(max_tokens=15, beam_width=3)
prompts = ["1 + 1 =", "The sky is", "once upon a time,", "who are you?"]
# prompts = ["1 + 1 =", "The sky is"]
results2 = llm.generate(prompts, sp2)
for i, r in enumerate(results2):
    print(f"\nPrompt {i}: {prompts[i]!r}")
    print(f"  Best: {r['text']!r}")
    for j, beam in enumerate(r["beams"]):
        print(f"    [{j}] score={beam['score']:.4f} text={beam['text']!r}")

llm.engine.shutdown()
print("\nDone!")
