from __future__ import annotations

import torch
from minisgl.utils import div_ceil


class PageManager:
    """Simple page allocator for KV cache. No eviction, no prefix caching."""

    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor):
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=page_table.device) * page_size
        self.page_table = page_table
        self.page_size = page_size
        self.num_pages = num_pages

    @property
    def available_size(self) -> int:
        return len(self.free_slots) * self.page_size

    def allocate_table_idx(self) -> int:
        """Allocate a row index in the page table for a new request."""
        # Simple linear scan; rows are never freed in this simple impl
        # because we always process one batch at a time.
        idx = self._next_table_idx
        self._next_table_idx = idx + 1
        return idx

    _next_table_idx: int = 0

    def allocate_for_req(self, req) -> None:
        """Allocate pages for a request's extend_len new tokens and write into page_table."""
        first_page = div_ceil(req.cached_len, self.page_size)
        last_page = div_ceil(req.device_len, self.page_size)
        needed = last_page - first_page
        if needed <= 0:
            return
        assert needed <= len(self.free_slots), (
            f"Not enough pages: need {needed}, have {len(self.free_slots)}"
        )
        allocated = self.free_slots[:needed]
        self.free_slots = self.free_slots[needed:]
        first_pos = first_page * self.page_size
        last_pos = last_page * self.page_size
        self.page_table[req.table_idx, first_pos:last_pos] = allocated

    def free_for_req(self, req) -> None:
        """Return all pages used by a finished request."""
        num_pages_used = div_ceil(req.device_len, self.page_size)
        if num_pages_used == 0:
            return
        indices = self.page_table[req.table_idx, : num_pages_used * self.page_size]
        self.free_slots = torch.cat([self.free_slots, indices[:: self.page_size]])

    def reset(self) -> None:
        """Reset all state for a new batch."""
        self.free_slots = torch.arange(self.num_pages, dtype=torch.int32, device=self.page_table.device) * self.page_size
        self.page_table.zero_()
        self._next_table_idx = 0
