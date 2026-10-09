"""Actual local Temporal workflow and replay checks, with an in-process fake model."""
import os
from datetime import timedelta
from uuid import uuid4

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    import pytest
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, Worker

    from pydantic_ai import Agent
    from pydantic_ai._experimental_eager import ExperimentalEagerTools
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.models.test import TestModel

    calls = []

    async def lookup(x: int) -> int:
        calls.append(x)
        return x

    class Streaming(AbstractCapability):
        async def wrap_run_event_stream(self, ctx, *, stream):
            async for event in stream:
                yield event

    ordinary = Agent(
        TestModel(custom_output_text='done'), name='eager_research_baseline', tools=[lookup],
        capabilities=[TemporalDurability(), Streaming()],
    )
    eager = Agent(
        TestModel(custom_output_text='done'), name='eager_research_guard', tools=[lookup],
        end_strategy='exhaustive',
        capabilities=[TemporalDurability(), ExperimentalEagerTools(tools=frozenset({'lookup'}))],
    )


@workflow.defn
class ProbeWorkflow:
    @workflow.run
    async def run(self, enable_eager: bool) -> str:
        agent = eager if enable_eager else ordinary
        try:
            return (await agent.run('lookup')).output
        except UserError as exc:
            return str(exc)


async def test_existing_streamed_workflow_and_replay_then_eager_rejection():
    binary = os.environ.get('EAGER_PROBE_TEMPORAL_BINARY')
    if not binary:
        pytest.skip('Set EAGER_PROBE_TEMPORAL_BINARY to a local Temporal CLI; never downloads a server')
    calls.clear()
    async with await WorkflowEnvironment.start_local(
        dev_server_existing_path=binary,
        dev_server_extra_args=['--dynamic-config-value', 'frontend.enableServerVersionCheck=false'],
        plugins=[PydanticAIPlugin()],
    ) as env:
        queue = 'eager-probe-' + str(uuid4())
        async with Worker(env.client, task_queue=queue, workflows=[ProbeWorkflow],
                          plugins=[AgentPlugin(ordinary), AgentPlugin(eager)]):
            handle = await env.client.start_workflow(
                ProbeWorkflow.run, False, id=str(uuid4()), task_queue=queue,
                execution_timeout=timedelta(seconds=30),
            )
            assert await handle.result() == 'done'
            history = await handle.fetch_history()
            assert len(calls) == 1
            rejection = await env.client.execute_workflow(
                ProbeWorkflow.run, True, id=str(uuid4()), task_queue=queue,
                execution_timeout=timedelta(seconds=30),
            )
            assert rejection == 'Experimental eager tools do not support durable execution'
            assert len(calls) == 1
        await Replayer(workflows=[ProbeWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
        assert len(calls) == 1, 'Replay must not re-execute the tool activity'
