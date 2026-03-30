from __future__ import annotations

import logging

from .config import EngineConfig, SamplingParams
from .engine import LatentEngine

logger = logging.getLogger(__name__)


class LLM:
    """User-facing API for latent LLM offline batch inference."""

    def __init__(self, model_path: str, **kwargs):
        config = EngineConfig(model_path=model_path, **kwargs)
        self.engine = LatentEngine(config)

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | None = None,
    ) -> list[dict]:
        if sampling_params is None:
            sampling_params = SamplingParams()
        return self.engine.generate(prompts, sampling_params)
