"""Beam search data structures and selection algorithm."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class BeamHypothesis:
    """A single beam hypothesis (candidate sequence)."""

    tokens: list[int]
    cum_logprob: float = 0.0
    finish_reason: str | None = None  # None / "EOS" / "max_tokens"

    def beam_score(self, length_penalty: float = 1.0) -> float:
        """Length-penalized score matching HuggingFace formula."""
        return self.cum_logprob / (len(self.tokens) ** length_penalty)


@dataclass
class BeamSelection:
    """Result of one beam selection step."""

    parent_indices: list[int]  # which old beam each new beam descends from
    selected_tokens: list[int]  # token chosen for each surviving beam
    all_finished: bool


class BeamSearchState:
    """Tracks beam search state for a single request."""

    def __init__(self, beam_width: int, length_penalty: float = 1.0):
        self.beam_width = beam_width
        self.length_penalty = length_penalty
        self.completed: list[BeamHypothesis] = []
        self.active: list[BeamHypothesis] = []

    @property
    def all_finished(self) -> bool:
        return len(self.active) == 0

    def init_from_logprobs(
        self, log_probs: torch.Tensor, eos_token_id: int
    ) -> list[int]:
        """Initialize beam_width hypotheses from prefill logprobs.

        Args:
            log_probs: 1D tensor of log probabilities (vocab_size,)
            eos_token_id: end-of-sequence token id

        Returns:
            List of beam_width initial token ids.
        """
        topk = torch.topk(log_probs, self.beam_width)
        tokens = topk.indices.tolist()
        logprobs = topk.values.tolist()

        self.active = []
        self.completed = []
        for tok, lp in zip(tokens, logprobs):
            if tok == eos_token_id:
                self.completed.append(BeamHypothesis([tok], lp, "EOS"))
            else:
                self.active.append(BeamHypothesis([tok], lp, None))

        return tokens

    def select_from_decode_logprobs(
        self,
        log_probs: torch.Tensor,
        eos_token_id: int,
        max_tokens: int,
    ) -> BeamSelection:
        """Core beam selection algorithm.

        Args:
            log_probs: (num_active_beams, vocab_size) log_softmax output
            eos_token_id: end-of-sequence token id
            max_tokens: maximum number of tokens to generate

        Returns:
            BeamSelection with parent indices and selected tokens for
            surviving beams.
        """
        num_active = len(self.active)
        candidates_per_beam = min(2 * self.beam_width, log_probs.shape[-1])

        # Collect all expansion candidates
        all_candidates = []
        for beam_idx in range(num_active):
            topk = torch.topk(log_probs[beam_idx], candidates_per_beam)
            for j in range(candidates_per_beam):
                tok = topk.indices[j].item()
                lp = topk.values[j].item()
                cum_lp = self.active[beam_idx].cum_logprob + lp
                all_candidates.append((cum_lp, beam_idx, tok, lp))

        # Sort by cumulative logprob descending, select top beam_width
        all_candidates.sort(key=lambda x: x[0], reverse=True)
        selected = all_candidates[: self.beam_width]

        new_active = []
        parent_indices = []
        selected_tokens = []

        for cum_lp, parent_idx, tok, _lp in selected:
            new_tokens = self.active[parent_idx].tokens + [tok]
            if tok == eos_token_id or len(new_tokens) >= max_tokens:
                reason = "EOS" if tok == eos_token_id else "max_tokens"
                self.completed.append(BeamHypothesis(new_tokens, cum_lp, reason))
            else:
                new_active.append(BeamHypothesis(new_tokens, cum_lp, None))
                parent_indices.append(parent_idx)
                selected_tokens.append(tok)

        self.active = new_active

        return BeamSelection(
            parent_indices=parent_indices,
            selected_tokens=selected_tokens,
            all_finished=len(self.active) == 0,
        )

    def all_hypotheses_sorted(self) -> list[BeamHypothesis]:
        """Return all hypotheses (completed + active) sorted by score desc."""
        all_hypos = self.completed + self.active
        return sorted(
            all_hypos,
            key=lambda h: h.beam_score(self.length_penalty),
            reverse=True,
        )
