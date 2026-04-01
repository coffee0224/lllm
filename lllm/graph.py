from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tqdm import tqdm

from .core import Batch, LatentReq, get_global_ctx

if TYPE_CHECKING:
    from .attention import FlashInferBackend

logger = logging.getLogger(__name__)


@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor  # (max_bs,) int32
    input_embedding: torch.Tensor  # (max_bs, hidden_size) dtype
    out_loc: torch.Tensor  # (max_bs,) int32
    positions: torch.Tensor  # (max_bs,) int32
    logits: torch.Tensor  # (max_bs, vocab_size) float32
    hidden_states: torch.Tensor  # (max_bs, hidden_size) dtype

    @classmethod
    def init(
        cls,
        max_bs: int,
        vocab_size: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> GraphCaptureBuffer:
        return cls(
            input_ids=torch.zeros(max_bs, dtype=torch.int32, device=device),
            input_embedding=torch.zeros(
                max_bs, hidden_size, dtype=dtype, device=device
            ),
            out_loc=torch.zeros(max_bs, dtype=torch.int32, device=device),
            positions=torch.zeros(max_bs, dtype=torch.int32, device=device),
            logits=torch.empty(max_bs, vocab_size, dtype=torch.float32, device=device),
            hidden_states=torch.empty(max_bs, hidden_size, dtype=dtype, device=device),
        )

    def set_batch(self, batch: Batch) -> None:
        """Redirect batch tensor views into capture buffer slices."""
        s = slice(batch.padded_size)
        batch.input_ids = self.input_ids[s]
        batch.out_loc = self.out_loc[s]
        batch.positions = self.positions[s]
        if batch.is_latent_decode:
            batch.input_embedding = self.input_embedding[s]

    def copy_from_decode(self, batch: Batch) -> None:
        """Copy real decode data into capture buffer."""
        s = slice(batch.padded_size)
        self.input_ids[s] = batch.input_ids
        self.out_loc[s] = batch.out_loc
        self.positions[s] = batch.positions

    def copy_from_latent(self, batch: Batch, hidden_states: torch.Tensor) -> None:
        """Copy latent decode data into capture buffer."""
        s = slice(batch.padded_size)
        self.input_embedding[s].zero_()
        self.input_embedding[: batch.size].copy_(hidden_states)
        self.out_loc[s] = batch.out_loc
        self.positions[s] = batch.positions


def _determine_cuda_graph_bs(
    cuda_graph_bs: list[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> list[int]:
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        cuda_graph_max_bs = 256 if free_memory_gb > 80 else 160

    if cuda_graph_max_bs < 1:
        return []

    sizes = [bs for bs in [1, 2, 4] if bs <= cuda_graph_max_bs]
    sizes += list(range(8, cuda_graph_max_bs + 1, 8))
    return sizes


def _mem_gb(size: int) -> str:
    return f"{size / (1024**3):.2f} GiB"


class GraphRunner:
    def __init__(
        self,
        stream: torch.cuda.Stream,
        device: torch.device,
        model,
        attn_backend: FlashInferBackend,
        cuda_graph_bs: list[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        vocab_size: int,
        hidden_size: int,
        dtype: torch.dtype,
        dummy_req: LatentReq,
    ) -> None:
        cuda_graph_bs = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
        )
        self.attn_backend = attn_backend
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0
        self.graph_bs_list = sorted(cuda_graph_bs)
        self.dummy_req = dummy_req
        self.stream = stream
        self.device = device
        self._capture_graphs(max_seq_len, vocab_size, hidden_size, dtype, model)

    def _capture_graphs(
        self,
        max_seq_len: int,
        vocab_size: int,
        hidden_size: int,
        dtype: torch.dtype,
        model,
    ) -> None:
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.latent_graphs: dict[int, torch.cuda.CUDAGraph] = {}

        if self.max_graph_bs == 0:
            logger.info("CUDA graph is disabled.")
            return

        self.attn_backend.init_capture_graph(
            max_seq_len=max_seq_len, bs_list=self.graph_bs_list
        )

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        logger.info(f"Capturing CUDA graphs with sizes: {self.graph_bs_list}")
        logger.info(
            f"Free GPU memory before capture: {_mem_gb(torch.cuda.mem_get_info(self.device)[0])}"
        )

        self.buffer = GraphCaptureBuffer.init(
            self.max_graph_bs, vocab_size, hidden_size, dtype, self.device
        )

        pbar = tqdm(
            sorted(self.graph_bs_list, reverse=True),
            desc="Capturing CUDA graphs",
            unit="batch",
        )
        pool = None
        for bs in pbar:
            pbar.desc = f"Capturing graphs: bs={bs:<3} | avail={_mem_gb(torch.cuda.mem_get_info(self.device)[0])}"
            pbar.refresh()

            # --- Capture normal decode graph ---
            graph = torch.cuda.CUDAGraph()
            batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
            batch.padded_reqs = batch.reqs
            self.attn_backend.prepare_for_capture(batch)
            self.buffer.set_batch(batch)
            with get_global_ctx().forward_batch(batch):
                # Warmup
                self.buffer.logits[:bs] = model.forward()
                # Capture
                with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                    self.buffer.logits[:bs] = model.forward()
            if pool is None:
                pool = graph.pool()
            self.decode_graphs[bs] = graph

            # --- Capture latent decode graph ---
            graph_latent = torch.cuda.CUDAGraph()
            batch_latent = Batch(reqs=[self.dummy_req] * bs, phase="latent_decode")
            batch_latent.padded_reqs = batch_latent.reqs
            self.attn_backend.prepare_for_capture(batch_latent)
            self.buffer.set_batch(batch_latent)
            self.buffer.input_embedding[:bs].zero_()
            with get_global_ctx().forward_batch(batch_latent):
                # Warmup
                hidden, logits = model.forward_latent()
                self.buffer.hidden_states[:bs] = hidden
                self.buffer.logits[:bs] = logits
                # Capture
                with torch.cuda.graph(graph_latent, pool=pool, stream=self.stream):
                    hidden, logits = model.forward_latent()
                    self.buffer.hidden_states[:bs] = hidden
                    self.buffer.logits[:bs] = logits
            self.latent_graphs[bs] = graph_latent

        logger.info(
            f"Free GPU memory after capture: {_mem_gb(torch.cuda.mem_get_info(self.device)[0])}"
        )

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return (
            batch.is_decode or batch.is_latent_decode
        ) and batch.size <= self.max_graph_bs

    def replay_decode(self, batch: Batch) -> torch.Tensor:
        """Replay normal decode graph. Returns logits (batch_size, vocab_size)."""
        assert batch.padded_size in self.decode_graphs
        self.buffer.copy_from_decode(batch)
        self.attn_backend.prepare_for_replay(batch)
        self.decode_graphs[batch.padded_size].replay()
        return self.buffer.logits[: batch.size]

    def replay_latent(
        self, batch: Batch, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay latent decode graph. Returns (hidden_states, logits)."""
        assert batch.padded_size in self.latent_graphs
        self.buffer.copy_from_latent(batch, hidden_states)
        self.attn_backend.prepare_for_replay(batch)
        self.latent_graphs[batch.padded_size].replay()
        return (
            self.buffer.hidden_states[: batch.size].clone(),
            self.buffer.logits[: batch.size],
        )

    def pad_batch(self, batch: Batch) -> None:
        if not self.can_use_cuda_graph(batch):
            batch.padded_reqs = batch.reqs
            return
        padded_size = next(
            (bs for bs in self.graph_bs_list if bs >= batch.size), batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    def destroy(self) -> None:
        del self.decode_graphs, self.latent_graphs
        gc.collect()
