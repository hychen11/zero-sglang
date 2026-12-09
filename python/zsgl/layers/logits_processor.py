"""Hidden states -> next-token logits (upstream ``sglang/srt/layers/logits_processor.py``).

For EXTEND batches only the last token of each request is projected, unless
``forward_batch.return_full_logits`` is set (used by the HF-parity tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from zsgl.model_executor.forward_batch_info import ForwardBatch


@dataclass
class LogitsProcessorOutput:
    next_token_logits: torch.Tensor  # [batch_size, vocab] float32
    full_logits: torch.Tensor | None = None  # [num_tokens, vocab] float32, on request


class LogitsProcessor(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(
        self, hidden_states: torch.Tensor, lm_head: nn.Module, forward_batch: ForwardBatch
    ) -> LogitsProcessorOutput:
        if forward_batch.forward_mode.is_decode():
            last = hidden_states
        else:
            last_index = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            last = hidden_states[last_index]
        next_logits = F.linear(last, lm_head.weight).float()
        full = None
        if forward_batch.return_full_logits:
            full = F.linear(hidden_states, lm_head.weight).float()
        return LogitsProcessorOutput(next_logits, full)
