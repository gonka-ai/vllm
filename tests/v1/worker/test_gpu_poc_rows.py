# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-PoC rows in Model Runner V2. They carry no sampling params, are never
drafted for, and report token 0: it becomes the next input id, which hash-routed
MoE layers read."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.worker.gpu import model_runner as mrv2
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.cpu_test

DEVICE = torch.device("cpu")
NUM_SPEC = 5


def _make_runner(poc_ids: set[str]) -> Any:
    runner: Any = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    for name in (
        "eplb",
        "req_states",
        "sampler",
        "prompt_logprobs_worker",
        "model",
        "model_state",
        "block_tables",
        "lora_state",
        "kv_connector",
        "speculator",
        "draft_tokens_handler",
        "adaptive_verification",
    ):
        setattr(runner, name, MagicMock())
    runner.device = DEVICE
    runner.is_last_pp_rank = True
    runner.pp_handler = runner.pcp_manager = None
    runner.pooling_runner = runner.encoder_cache = None
    runner.aux_output_connector = None
    runner.kv_connector.requires_step_completion = False
    runner.kv_connector.add_kv_checksums = lambda output: output
    runner.main_stream = runner.output_copy_stream = None
    runner.check_ep_fault = False
    runner._draft_workspace_lane = 0
    runner.num_speculative_steps = NUM_SPEC
    runner._remove_request = lambda req_id: None
    runner.req_states.req_id_to_index = {"a": 0, "b": 1, "c": 2}
    runner._poc_bridge = SimpleNamespace(
        poc_row_indices=lambda ids: [i for i, r in enumerate(ids) if r in poc_ids],
        extract=lambda hidden_states: {rid: "artifact" for rid in poc_ids},
    )
    return runner


def _sample_step(monkeypatch, runner, req_ids: list[str]) -> tuple[Any, Any]:
    """Run ``sample_tokens`` on one decode step; (async output kwargs, tokens the
    runner stored as the next inputs)."""
    monkeypatch.setattr(mrv2, "AsyncOutput", lambda **kwargs: SimpleNamespace(**kwargs))
    stored = []
    runner.postprocess_sampled = lambda idx, tokens, *args: stored.append(
        tokens.clone()
    )
    n = len(req_ids)
    runner.execute_model_state = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=n,
            req_ids=req_ids,
            idx_mapping=torch.arange(n),
            query_start_loc=None,
            num_draft_tokens_per_req=None,
        ),
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=torch.zeros(n, 4),
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=NUM_SPEC,
    )
    output = mrv2.GPUModelRunner.sample_tokens(runner, None)
    return output, stored[0]


def test_poc_only_step_reports_token_zero_and_skips_the_drafter(monkeypatch):
    runner = _make_runner({"a", "b"})
    runner.sample = MagicMock(side_effect=AssertionError("sampled a PoC row"))

    output, stored = _sample_step(monkeypatch, runner, ["a", "b"])

    assert stored.tolist() == [[0], [0]]
    assert output.num_sampled_tokens.tolist() == [1, 1]
    assert output.model_runner_output.poc_outputs == {"a": "artifact", "b": "artifact"}
    runner.speculator.propose.assert_not_called()


def test_poc_row_in_a_chat_batch_reports_token_zero(monkeypatch):
    runner = _make_runner({"b"})
    sampled = SamplerOutput(
        sampled_token_ids=torch.full((3, 1 + NUM_SPEC), 7),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=torch.tensor([6, 6, 2]),
        num_rejected=torch.tensor([0, 0, 4]),
    )
    runner.sample = lambda *args: (sampled, sampled.num_sampled, sampled.num_rejected)
    runner.speculator.propose.return_value = torch.zeros(3, NUM_SPEC)
    runner.req_states.draft_tokens = torch.zeros(3, NUM_SPEC)
    monkeypatch.delattr(runner.model, "get_mtp_target_hidden_states", raising=False)

    output, stored = _sample_step(monkeypatch, runner, ["a", "b", "c"])

    chat = [7] * (1 + NUM_SPEC)
    assert stored.tolist() == [chat, [0] * (1 + NUM_SPEC), chat]
    assert output.num_sampled_tokens.tolist() == [6, 1, 2]
    assert sampled.num_rejected.tolist() == [0, 0, 4]
    runner.speculator.propose.assert_called_once()


def _new_request(req_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        req_id=req_id,
        prompt_len=256,
        prefill_token_ids=[0] * 256,
        prompt_token_ids=[0] * 256,
        num_computed_tokens=0,
        block_ids=([1],),
        lora_request=None,
        mm_features=[],
        sampling_params=None,
        poc_params=object(),
    )


def test_poc_row_resets_the_sampling_state_of_its_slot():
    runner = _make_runner({"b"})
    mrv2.GPUModelRunner.add_requests(
        runner, SimpleNamespace(scheduled_new_reqs=[_new_request("b")])
    )

    (index, prompt_len, params), _ = runner.sampler.add_request.call_args
    assert (index, prompt_len) == (1, 256)
    assert params.prompt_logprobs is None and params.logprobs is None
    runner.prompt_logprobs_worker.add_request.assert_called_once_with("b", 1, params)


def test_poc_request_is_refused_without_a_bridge():
    runner = _make_runner(set())
    runner._poc_bridge = None
    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        mrv2.GPUModelRunner.add_requests(
            runner, SimpleNamespace(scheduled_new_reqs=[_new_request("b")])
        )
