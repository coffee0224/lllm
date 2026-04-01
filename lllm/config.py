from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    max_tokens: int = 1024
    num_latent_tokens: int = 0
    beam_width: int = 1
    length_penalty: float = 1.0

    @property
    def is_beam_search(self) -> bool:
        return self.beam_width > 1

    @property
    def is_greedy(self) -> bool:
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    dtype: torch.dtype = torch.bfloat16
    max_running_req: int = 256
    page_size: int = 1
    memory_ratio: float = 0.80
    cuda_graph_bs: list[int] | None = None
    cuda_graph_max_bs: int | None = None
    max_seq_len_override: int | None = None

    @cached_property
    def hf_config(self):
        from lllm.utils import cached_load_hf_config

        return cached_load_hf_config(self.model_path)

    @cached_property
    def model_config(self):
        from lllm.config_models import ModelConfig

        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position
