# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-PoC rows under speculative decoding: one position per step, no drafts,
and nothing reserved for drafts."""

import pytest

from vllm.config import SpeculativeConfig
from vllm.poc.poc_params import PoCParams
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
NUM_SPEC = 3
DRAFTS = [11, 12, 13]


def _poc_request(nonce: int) -> Request:
    return Request(
        request_id=f"poc-{nonce}",
        prompt_token_ids=[0] * BLOCK_SIZE,
        sampling_params=None,
        pooling_params=None,
        poc_params=PoCParams(
            block_hash="h",
            public_key="k",
            block_height=1,
            nonce=nonce,
            seq_len=BLOCK_SIZE,
            poc_decode=True,
            max_tokens=8,
        ),
    )


def _runner_output(req_ids: list[str]) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
        sampled_token_ids=[[0] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _scheduler(monkeypatch, async_scheduling: bool = False, **kwargs):
    """A drafter that, like DSpark, takes extra input slots and lookahead KV."""
    monkeypatch.setattr(SpeculativeConfig, "max_num_new_slots_for_drafting", NUM_SPEC)
    scheduler = create_scheduler(
        num_speculative_tokens=NUM_SPEC,
        async_scheduling=async_scheduling,
        speculative_method="ngram_gpu" if async_scheduling else None,
        block_size=BLOCK_SIZE,
        **kwargs,
    )
    scheduler.num_lookahead_tokens = NUM_SPEC
    return scheduler


def _step(scheduler, async_scheduling: bool):
    """Schedule and finish one step whose drafter proposes for every row."""
    output = scheduler.schedule()
    ids = list(output.num_scheduled_tokens)
    drafts = DraftTokenIds(ids, [list(DRAFTS) for _ in ids])
    if async_scheduling:
        scheduler.update_draft_token_ids_in_output(drafts, output)
    scheduler.update_from_output(output, _runner_output(ids))
    if not async_scheduling:
        scheduler.update_draft_token_ids(drafts)
    return output


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_poc_row_decodes_one_position_per_step(monkeypatch, async_scheduling):
    scheduler = _scheduler(monkeypatch, async_scheduling)
    scheduler.add_request(_poc_request(0))

    assert _step(scheduler, async_scheduling).num_scheduled_tokens == {
        "poc-0": BLOCK_SIZE
    }
    for _ in range(4):
        output = _step(scheduler, async_scheduling)
        assert output.num_scheduled_tokens == {"poc-0": 1}
        assert not output.scheduled_spec_decode_tokens


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_chat_row_keeps_its_drafts(monkeypatch, async_scheduling):
    scheduler = _scheduler(monkeypatch, async_scheduling)
    (chat,) = create_requests(num_requests=1, num_tokens=BLOCK_SIZE)
    scheduler.add_request(chat)

    _step(scheduler, async_scheduling)
    output = _step(scheduler, async_scheduling)
    assert output.num_scheduled_tokens == {chat.request_id: 1 + NUM_SPEC}
    assert output.scheduled_spec_decode_tokens == {chat.request_id: DRAFTS}


def test_poc_row_holds_no_kv_for_drafts(monkeypatch):
    scheduler = _scheduler(monkeypatch)
    scheduler.add_request(_poc_request(0))

    _step(scheduler, async_scheduling=False)
    assert len(scheduler.kv_cache_manager.get_block_ids("poc-0")[0]) == 1
    # 14 decode positions leave no room for NUM_SPEC lookahead slots in block 2.
    for _ in range(14):
        _step(scheduler, async_scheduling=False)
    assert len(scheduler.kv_cache_manager.get_block_ids("poc-0")[0]) == 2


def test_poc_rows_fill_the_step_budget(monkeypatch):
    num_rows = 8
    scheduler = _scheduler(
        monkeypatch,
        max_num_batched_tokens=2 * BLOCK_SIZE + NUM_SPEC,
        max_model_len=2 * BLOCK_SIZE,
    )
    for nonce in range(num_rows):
        scheduler.add_request(_poc_request(nonce))

    output = _step(scheduler, async_scheduling=False)
    assert output.num_scheduled_tokens == {"poc-0": BLOCK_SIZE, "poc-1": BLOCK_SIZE}
    for _ in range(num_rows):
        output = _step(scheduler, async_scheduling=False)
    assert output.num_scheduled_tokens == {f"poc-{n}": 1 for n in range(num_rows)}
