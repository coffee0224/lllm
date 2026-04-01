from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from .attention import FIMetadata
    from .beam_search import BeamSearchState

_global_ctx: Context | None = None


def set_global_ctx(ctx: Context) -> None:
    global _global_ctx
    _global_ctx = ctx


def get_global_ctx() -> Context:
    assert _global_ctx is not None, "Global context not set"
    return _global_ctx


@dataclass(eq=False)
class LatentReq:
    uid: int
    input_ids: torch.Tensor  # cpu int32
    output_ids: list[int] = field(default_factory=list)
    table_idx: int = -1
    cached_len: int = 0
    device_len: int = 0
    max_device_len: int = 0
    finished: bool = False
    beam_state: BeamSearchState | None = None

    def __post_init__(self):
        assert self.input_ids.is_cpu

    @property
    def input_len(self) -> int:
        return len(self.input_ids)

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    @property
    def remain_decode_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def can_decode(self) -> bool:
        return self.remain_decode_len > 0 and not self.finished

    def complete_one(self) -> None:
        self.cached_len = self.device_len
        self.device_len += 1

    def append_output(self, token_id: int) -> None:
        self.output_ids.append(token_id)


@dataclass
class Batch:
    reqs: list[LatentReq]
    phase: Literal["prefill", "latent_decode", "decode"]
    input_ids: torch.Tensor | None = None
    input_embedding: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    out_loc: torch.Tensor | None = None
    padded_reqs: list[LatentReq] = field(default_factory=list)
    attn_metadata: FIMetadata | None = None

    def __post_init__(self):
        if not self.padded_reqs:
            self.padded_reqs = self.reqs

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def is_latent_decode(self) -> bool:
        return self.phase == "latent_decode"

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)


@dataclass
class Context:
    page_table: torch.Tensor
    kv_cache: object = None
    attn_backend: object = None
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        assert self._batch is not None, "No active batch"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: Batch):
        assert self._batch is None, "Batch already set"
        try:
            self._batch = batch
            yield
        finally:
            self._batch = None
