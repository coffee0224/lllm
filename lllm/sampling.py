from __future__ import annotations

import torch


class Sampler:
    def __init__(self, device: torch.device, vocab_size: int):
        self.device = device
        self.vocab_size = vocab_size

    def sample(self, logits: torch.Tensor, temperature: float = 0.0, top_k: int = -1, top_p: float = 1.0) -> torch.Tensor:
        """Sample next tokens from logits. Returns int32 GPU tensor of shape (batch_size,).

        Shared params for the whole batch since all requests use the same SamplingParams.
        """
        is_greedy = (temperature <= 0.0 or top_k == 1) and top_p == 1.0
        if is_greedy:
            return torch.argmax(logits, dim=-1).to(torch.int32)

        import flashinfer.sampling as sampling

        temperatures = torch.full(
            (logits.shape[0],), max(temperature, 1e-6), dtype=torch.float32, device=self.device
        )
        probs = sampling.softmax(logits.float(), temperatures)

        if 0 < top_k < self.vocab_size:
            if top_p < 1.0:
                return sampling.top_k_top_p_sampling_from_probs(
                    probs,
                    torch.full((logits.shape[0],), top_k, dtype=torch.int32, device=self.device),
                    top_p,
                )
            return sampling.top_k_sampling_from_probs(
                probs,
                torch.full((logits.shape[0],), top_k, dtype=torch.int32, device=self.device),
            )
        if top_p < 1.0:
            return sampling.top_p_sampling_from_probs(probs, top_p)
        return sampling.sampling_from_probs(probs)

    def log_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        """Return log_softmax of logits. Used by beam search for log prob extraction."""
        return torch.log_softmax(logits.float(), dim=-1)
