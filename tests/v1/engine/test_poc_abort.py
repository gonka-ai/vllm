# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A cancelled decode-PoC request must be aborted inside the engine core."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from vllm.v1.engine import EngineCoreOutput
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor

pytestmark = pytest.mark.cpu_test

POC_PARAMS = SimpleNamespace(seq_len=4, max_tokens=8, nonce=1)


def _make_async_llm(stream_interval: int = 1) -> AsyncLLM:
    """AsyncLLM with a real output processor and a recording engine core."""
    llm = AsyncLLM.__new__(AsyncLLM)
    llm.engine_core = SimpleNamespace(
        add_request_async=AsyncMock(),
        abort_requests_async=AsyncMock(),
        resources=SimpleNamespace(engine_dead=False),
        shutdown=lambda *args, **kwargs: None,
    )
    llm.input_processor = SimpleNamespace(
        assign_request_id=InputProcessor.assign_request_id
    )
    llm.output_processor = OutputProcessor(
        None, log_stats=False, stream_interval=stream_interval
    )
    llm.output_handler = None
    llm.log_requests = False
    llm.check_admission = lambda *args, **kwargs: None
    llm._run_output_handler = lambda: None
    return llm


async def _start(llm: AsyncLLM, request_id: str):
    async def consume():
        return [
            output
            async for output in llm.generate(
                None, None, request_id, poc_params=POC_PARAMS
            )
        ]

    task = asyncio.create_task(consume())
    while not llm.engine_core.add_request_async.await_count:
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    return task, llm.engine_core.add_request_async.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_interval", [1, 2])
async def test_cancelled_poc_request_is_aborted_in_the_engine_core(stream_interval):
    llm = _make_async_llm(stream_interval)
    task, request = await asyncio.wait_for(_start(llm, "poc-1"), timeout=10)
    assert request.external_req_id == "poc-1"
    assert request.request_id != "poc-1"

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    llm.engine_core.abort_requests_async.assert_awaited_once_with([request.request_id])
    assert not llm.output_processor.request_states
    assert not llm.output_processor.external_req_ids


@pytest.mark.asyncio
async def test_finished_poc_request_returns_its_artifact_without_an_abort():
    llm = _make_async_llm()
    task, request = await asyncio.wait_for(_start(llm, "poc-1"), timeout=10)

    llm.output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                poc_output={"nonce": 1},
            )
        ]
    )
    outputs = await asyncio.wait_for(task, timeout=10)

    assert [output.poc_output for output in outputs] == [{"nonce": 1}]
    llm.engine_core.abort_requests_async.assert_not_awaited()
    assert not llm.output_processor.request_states
