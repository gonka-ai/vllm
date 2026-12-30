# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ThinkingBudgetStateHolder batch index moves."""

import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    MoveDirectionality,
)
from vllm.v1.sample.thinking_budget_state import ThinkingBudgetStateHolder


class _MockReasoningConfig:
    reasoning_start_token_ids = [151667]
    reasoning_end_token_ids = [151668]


def _make_holder() -> ThinkingBudgetStateHolder:
    return ThinkingBudgetStateHolder(
        _MockReasoningConfig(),
        8,
        0,
        torch.device("cpu"),
        False,
    )


def test_swap_budgeted_with_unbudgeted_clears_empty_side():
    """Asymmetric SWAP must not leave the empty index sharing state."""
    h = _make_holder()
    h.sync_batch(
        BatchUpdate(
            batch_size=2,
            removed=(),
            added=[
                (0, SamplingParams(thinking_token_budget=5), None, []),
                (1, SamplingParams(), None, []),
            ],
            moved=(),
        )
    )
    assert list(h._state.keys()) == [0]
    budget_state = h._state[0]

    h.sync_batch(
        BatchUpdate(
            batch_size=2,
            removed=(),
            added=(),
            moved=[(0, 1, MoveDirectionality.SWAP)],
        )
    )
    assert list(h._state.keys()) == [1]
    assert h._state[1] is budget_state
    assert h._state[1]["thinking_token_budget"] == 5

    h.sync_batch(
        BatchUpdate(
            batch_size=2,
            removed=(),
            added=(),
            moved=[(0, 1, MoveDirectionality.SWAP)],
        )
    )
    assert list(h._state.keys()) == [0]
    assert h._state[0] is budget_state


def test_swap_exchanges_two_budgeted_states():
    h = _make_holder()
    h.sync_batch(
        BatchUpdate(
            batch_size=2,
            removed=(),
            added=[
                (0, SamplingParams(thinking_token_budget=3), None, []),
                (1, SamplingParams(thinking_token_budget=7), None, []),
            ],
            moved=(),
        )
    )
    b0 = h._state[0]["thinking_token_budget"]
    b1 = h._state[1]["thinking_token_budget"]
    h.sync_batch(
        BatchUpdate(
            batch_size=2,
            removed=(),
            added=(),
            moved=[(0, 1, MoveDirectionality.SWAP)],
        )
    )
    assert h._state[0]["thinking_token_budget"] == b1
    assert h._state[1]["thinking_token_budget"] == b0


def _add(h: ThinkingBudgetStateHolder, budget: int, out: list[int]) -> None:
    h.sync_batch(
        BatchUpdate(
            batch_size=1,
            removed=(),
            added=[(0, SamplingParams(thinking_token_budget=budget), None, out)],
            moved=(),
        )
    )


def test_marker_search_does_not_rescan_history(monkeypatch):
    """Each decode step searches only the new tokens, not the whole output."""
    h = _make_holder()
    out: list[int] = []
    _add(h, 100_000, out)
    lengths: list[int] = []
    find = ThinkingBudgetStateHolder._find_last_sequence_index

    def spy(target_list, token_ids):
        lengths.append(len(target_list))
        return find(target_list, token_ids)

    monkeypatch.setattr(h, "_find_last_sequence_index", spy)
    for _ in range(2000):
        out.append(7)
        h.update_state([out], None)
    assert max(lengths) <= 2


def test_marker_found_after_split_and_placeholder():
    """A multi-token end marker split across steps or behind a -1 placeholder
    is still found."""

    class _TwoTokenConfig:
        reasoning_start_token_ids = [10, 11]
        reasoning_end_token_ids = [20, 21]

    h = ThinkingBudgetStateHolder(_TwoTokenConfig(), 8, 0, torch.device("cpu"), False)
    out: list[int] = []
    _add(h, 1000, out)
    for tok in (10, 11, 5, 20):
        out.append(tok)
        h.update_state([out], None)
    assert h._state[0]["start_thinking"] == 0
    assert h._state[0]["end_thinking"] == -1
    out.append(-1)  # async placeholder, patched on the next step
    h.update_state([out], None)
    out[-1] = 21
    out.append(5)
    h.update_state([out], None)
    assert h._state[0]["start_thinking"] == -1  # think block closed
    assert h._state[0]["scan_offset"] == len(out)


def test_marker_found_after_output_is_cut():
    """Tokens rewritten below the search cursor are searched again."""

    class _TwoTokenConfig:
        reasoning_start_token_ids = [10, 11]
        reasoning_end_token_ids = [20, 21]

    h = ThinkingBudgetStateHolder(_TwoTokenConfig(), 8, 0, torch.device("cpu"), False)
    out: list[int] = []
    _add(h, 1000, out)
    for _ in range(20):
        out.append(5)
        h.update_state([out], None)
    del out[-5:]  # sync-KV-load failure drops tokens, new ones replace them
    out.extend([20, 21, 5, 5, 5])
    h.update_state([out], None)
    assert h._state[0]["end_thinking"] == 15
