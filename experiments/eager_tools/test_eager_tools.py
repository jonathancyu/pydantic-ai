"""Offline protocol and scheduling checks; no provider account or service is contacted."""
import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx2
import pytest
from openai import AsyncOpenAI

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai._experimental_eager import ExperimentalEagerTools
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ApprovalRequired, ModelAPIError, ModelRetry, UnexpectedModelBehavior, UsageLimitExceeded, UserError
from pydantic_ai.messages import (
    FunctionToolCallEvent, FunctionToolResultEvent, PartEndEvent, ToolCallPart, ToolReturn, ToolReturnPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.usage import UsageLimits

TIMEOUT = 10


@dataclass
class Scenario:
    count: int = 2
    wait_for_early: bool = True
    fail_stream: bool = False
    hang_tool: bool = False
    invalid: bool = False
    duplicate: bool = False
    changed_done: bool = False
    arguments_done_only: bool = False
    trace: list = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)
    cleaned: asyncio.Event = field(default_factory=asyncio.Event)
    requests: list = field(default_factory=list)

    async def lookup(self, ctx: RunContext[None], x: int):
        self.trace.append(f'execute:{x}')
        self.started.set()
        try:
            if self.hang_tool:
                await asyncio.Event().wait()
            return ToolReturn(return_value={'x': x}, content=f'image-like-content:{x}', metadata={'x': x})
        finally:
            self.cleaned.set()

    async def events(self, second):
        sequence = 0

        def event(kind, **data):
            nonlocal sequence
            sequence += 1
            return {'type': kind, 'sequence_number': sequence, **data}

        def response(status):
            return {'id': 'resp_123', 'object': 'response', 'created_at': 1, 'model': 'gpt-5',
                    'status': status, 'output': [], 'usage': None, 'incomplete_details': None,
                    'background': False, 'error': None, 'moderation': None, 'conversation': None}

        yield event('response.created', response=response('in_progress'))
        if second:
            yield event('response.output_text.delta', item_id='msg_1', output_index=0, content_index=0,
                        delta='done', logprobs=[])
        else:
            items = []
            # Interleave both starts BEFORE either call's arguments are complete.
            for i in range(self.count):
                call_id = 'same' if self.duplicate else f'call_{i}'
                item = {'type': 'function_call', 'id': f'fc_{i}', 'call_id': call_id, 'name': 'lookup',
                        'arguments': '', 'status': 'in_progress'}
                items.append(item)
                yield event('response.output_item.added', output_index=i, item=item)
                yield event('response.function_call_arguments.delta', output_index=i, item_id=f'fc_{i}',
                            delta='{"x":')
            for i, item in enumerate(items):
                arg = '"bad"' if self.invalid else str(i)
                yield event('response.function_call_arguments.delta', output_index=i, item_id=item['id'],
                            delta=arg + '}')
                args = '{"x":' + arg + '}'
                yield event('response.function_call_arguments.done', output_index=i, item_id=item['id'],
                            arguments=args, name='lookup')
                if not self.arguments_done_only:
                    yield event('response.output_item.done', output_index=i,
                                item={**item, 'arguments': args, 'status': 'completed'})
                if i == 0 and self.wait_for_early:
                    await asyncio.wait_for(self.started.wait(), TIMEOUT)
                    self.trace.append('provider:still-streaming')
                if i == 0 and self.changed_done:
                    yield event('response.output_item.done', output_index=i,
                                item={**item, 'arguments': '{"x":99}', 'status': 'completed'})
            if self.fail_stream:
                raise httpx2.ReadError('injected mid-stream failure')
        self.trace.append('provider:completed')
        yield event('response.completed', response=response('completed'))


class WireStream(httpx2.AsyncByteStream):
    def __init__(self, scenario, second):
        self.scenario, self.second = scenario, second

    async def __aiter__(self):
        async for event in self.scenario.events(self.second):
            yield ('data: ' + json.dumps(event) + '\n\n').encode()


@asynccontextmanager
async def model_for(scenario):
    async def handler(request):
        body = json.loads(request.content)
        scenario.requests.append(body)
        return httpx2.Response(200, headers={'content-type': 'text/event-stream'},
                               stream=WireStream(scenario, len(scenario.requests) > 1))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        async with AsyncOpenAI(api_key='fake', http_client=http, max_retries=0) as client:
            yield OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=client))


class Audit(AbstractCapability):
    def __init__(self, trace):
        super().__init__()
        self.trace = trace

    async def before_tool_validate(self, ctx, *, call, tool_def, args):
        self.trace.append('validate:' + call.tool_call_id)
        return args

    async def on_event(self, ctx, *, event):
        if isinstance(event, FunctionToolCallEvent):
            self.trace.append('start:' + event.part.tool_call_id)
        elif isinstance(event, FunctionToolResultEvent):
            self.trace.append('result:' + event.part.tool_call_id)


async def run(scenario, *, eager=True, tool=None, capabilities=(), limit=None, **kwargs):
    async with model_for(scenario) as model:
        caps = [Audit(scenario.trace), *capabilities]
        if eager:
            caps.append(ExperimentalEagerTools(tools=frozenset({'lookup'})))
        agent = Agent(model, tools=[tool or scenario.lookup], capabilities=caps, end_strategy='exhaustive', **kwargs)
        return await agent.run('lookup', usage_limits=UsageLimits(tool_calls_limit=limit))


async def test_actual_responses_wire_starts_before_completion_once_with_metadata_and_limit():
    s = Scenario()
    result = await run(s, limit=2)
    assert result.output == 'done'
    assert result.usage.tool_calls == 2
    counts = Counter(s.trace)
    for i in range(2):
        assert counts[f'validate:call_{i}'] == counts[f'start:call_{i}'] == counts[f'execute:{i}'] == counts[f'result:call_{i}'] == 1
    assert s.trace.index('start:call_0') < s.trace.index('execute:0') < s.trace.index('provider:still-streaming')
    returns = [p for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
    assert [p.metadata for p in returns] == [{'x': 0}, {'x': 1}]
    assert not any('experimental' in key for body in s.requests for key in body)


async def test_disabled_keeps_late_dispatch():
    s = Scenario(wait_for_early=False)
    await run(s, eager=False)
    assert s.trace.index('provider:completed') < s.trace.index('execute:0')


async def test_arguments_done_without_item_done_is_not_a_launch_boundary():
    s = Scenario(wait_for_early=False, arguments_done_only=True)
    await run(s)
    assert s.trace.index('provider:completed') < s.trace.index('execute:0')


async def test_invalid_args_never_execute_and_validate_only_once():
    s = Scenario(invalid=True, wait_for_early=False)
    result = await run(s)
    assert result.output == 'done'
    assert not any(x.startswith('execute:') for x in s.trace)
    assert s.trace.count('validate:call_0') == s.trace.count('validate:call_1') == 1


async def test_later_call_exceeds_budget_after_first_effect():
    s = Scenario()
    with pytest.raises(UsageLimitExceeded):
        await run(s, limit=1)
    assert 'execute:0' in s.trace and 'execute:1' not in s.trace


async def test_stream_failure_drains_cooperative_tool_and_no_tasks_leak():
    before = asyncio.all_tasks()
    s = Scenario(count=1, fail_stream=True, hang_tool=True)
    with pytest.raises(ModelAPIError):
        await run(s)
    assert s.cleaned.is_set()
    assert not (asyncio.all_tasks() - before)


async def test_changed_finalized_call_fails_closed():
    s = Scenario(count=1, changed_done=True)
    with pytest.raises(UnexpectedModelBehavior, match='changed'):
        await run(s)
    assert s.trace.count('execute:0') == 1 and 'execute:99' not in s.trace


async def test_duplicate_ids_fail_without_second_execution():
    s = Scenario(duplicate=True)
    with pytest.raises(UnexpectedModelBehavior, match='changed|duplicate'):
        await run(s)
    assert s.trace.count('execute:0') == 1 and 'execute:1' not in s.trace


async def test_dynamic_approval_does_not_execute_body():
    s = Scenario(count=1, wait_for_early=False)
    class Approval(AbstractCapability):
        async def before_tool_execute(self, ctx, *, call, tool_def, args):
            raise ApprovalRequired(metadata={'reason': 'test'})
    result = await run(s, capabilities=[Approval()], output_type=[str, DeferredToolRequests])
    assert isinstance(result.output, DeferredToolRequests)
    assert result.output.approvals[0].tool_call_id == 'call_0'
    assert not any(x.startswith('execute:') for x in s.trace)


async def test_static_approval_keeps_normal_deferral():
    s = Scenario(count=1, wait_for_early=False)
    result = await run(s, tool=Tool(s.lookup, requires_approval=True), output_type=[str, DeferredToolRequests])
    assert isinstance(result.output, DeferredToolRequests)
    assert not any(x.startswith('execute:') for x in s.trace)


async def test_retry_is_reused_without_second_validation():
    s = Scenario(count=1, wait_for_early=False)
    async def lookup(x: int):
        s.trace.append('body')
        raise ModelRetry('retry requested')
    result = await run(s, tool=lookup)
    assert result.output == 'done'
    assert s.trace.count('body') == s.trace.count('validate:call_0') == 1
    assert result.usage.tool_calls == 0


async def test_unsupported_provider_retains_late_dispatch():
    trace = []
    async def lookup(x: int):
        trace.append('execute')
    async def stream(history, info):
        if any(isinstance(p, ToolReturnPart) for m in history for p in m.parts):
            yield 'done'
        else:
            yield {0: DeltaToolCall(name='lookup', json_args='{"x":0}', tool_call_id='c')}
            trace.append('end')
    agent = Agent(FunctionModel(stream_function=stream), tools=[lookup], end_strategy='exhaustive',
                  capabilities=[ExperimentalEagerTools(tools=frozenset({'lookup'}))])
    await agent.run('go')
    assert trace == ['end', 'execute']


@pytest.mark.parametrize('kind', ['sequential', 'output', 'strategy', 'tokens', 'ordered', 'middleware'])
async def test_unsafe_configuration_rejected_before_request(kind):
    s = Scenario()
    async with model_for(s) as model:
        capabilities = [ExperimentalEagerTools(tools=frozenset({'lookup'}))]
        class Middleware(AbstractCapability):
            async def after_model_request(self, ctx, *, request_context, response):
                return response
        if kind == 'middleware':
            capabilities.append(Middleware())
        agent = Agent(model, tools=[Tool(s.lookup, sequential=kind == 'sequential')], capabilities=capabilities,
                      output_type=int if kind == 'output' else str,
                      end_strategy='early' if kind == 'strategy' else 'exhaustive')
        with pytest.raises(UserError):
            with agent.parallel_tool_call_execution_mode('parallel_ordered_events' if kind == 'ordered' else 'parallel'):
                await agent.run('go', usage_limits=UsageLimits(output_tokens_limit=1 if kind == 'tokens' else None))
    assert not s.requests


@pytest.mark.parametrize('engine', ['temporal', 'dbos', 'prefect'])
@pytest.mark.parametrize('eager_first', [False, True])
async def test_bundled_durability_capabilities_rejected_before_model(engine, eager_first):
    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from pydantic_ai.durable_exec.prefect import PrefectDurability
    s = Scenario()
    async with model_for(s) as model:
        caps = [
            {'temporal': TemporalDurability, 'dbos': DBOSDurability, 'prefect': PrefectDurability}[engine](),
            ExperimentalEagerTools(tools=frozenset({'lookup'})),
        ]
        if eager_first:
            caps.reverse()
        agent = Agent(model, name=f'eager_probe_{engine}_{eager_first}', tools=[s.lookup],
                      capabilities=caps, end_strategy='exhaustive')
        with pytest.raises(UserError, match='durable execution'):
            await agent.run('go')
    assert not s.requests and not s.started.is_set()


async def test_external_cancellation_cleans_up_early_task():
    before = asyncio.all_tasks()
    s = Scenario(count=1, hang_tool=True)
    task = asyncio.create_task(run(s))
    await asyncio.wait_for(s.started.wait(), TIMEOUT)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert s.cleaned.is_set()
    assert not (asyncio.all_tasks() - before)


async def test_consumer_abandons_run_after_early_tool_starts():
    before = asyncio.all_tasks()
    s = Scenario(count=2, hang_tool=True)
    async with model_for(s) as model:
        agent = Agent(model, tools=[s.lookup], end_strategy='exhaustive',
                      capabilities=[ExperimentalEagerTools(tools=frozenset({'lookup'}))])
        async with agent.iter('go') as agent_run:
            async for node in agent_run:
                if Agent.is_model_request_node(node):
                    async with node.stream(agent_run.ctx) as events:
                        async for event in events:
                            if s.started.is_set():
                                break
                    break
    assert s.cleaned.is_set()
    assert not (asyncio.all_tasks() - before)


async def test_effect_already_completed_is_not_rolled_back_by_stream_failure():
    s = Scenario(count=1, fail_stream=True)
    with pytest.raises(ModelAPIError):
        await run(s)
    assert s.trace.count('execute:0') == 1
    assert s.cleaned.is_set()


async def test_concurrent_runs_on_same_agent_do_not_share_tasks():
    scenarios = {'run-one': Scenario(count=1), 'run-two': Scenario(count=1)}

    async def lookup(ctx: RunContext[Scenario], x: int):
        return await ctx.deps.lookup(ctx, x)

    async def handler(request):
        body = json.loads(request.content)
        prompt = 'run-one' if 'run-one' in json.dumps(body['input']) else 'run-two'
        scenario = scenarios[prompt]
        scenario.requests.append(body)
        return httpx2.Response(200, headers={'content-type': 'text/event-stream'},
                               stream=WireStream(scenario, len(scenario.requests) > 1))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        async with AsyncOpenAI(api_key='fake', http_client=http, max_retries=0) as client:
            model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=client))
            agent = Agent(model, deps_type=Scenario, tools=[lookup], end_strategy='exhaustive',
                          capabilities=[ExperimentalEagerTools(tools=frozenset({'lookup'}))])
            results = await asyncio.gather(*(agent.run(prompt, deps=scenario) for prompt, scenario in scenarios.items()))
    assert [r.usage.tool_calls for r in results] == [1, 1]
    for scenario in scenarios.values():
        assert scenario.trace.index('execute:0') < scenario.trace.index('provider:still-streaming')
        assert scenario.trace.count('execute:0') == 1


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason='Prototype baseline accounting cannot safely handle nested shared usage yet')
async def test_nested_shared_tool_usage_must_not_be_hidden_by_eager_accounting():
    s = Scenario(count=1)
    async def lookup(ctx: RunContext[None], x: int):
        from pydantic_ai.models.test import TestModel
        async def nested_lookup():
            return 'nested'
        nested = Agent(TestModel(custom_output_text='nested-done'), tools=[nested_lookup])
        await nested.run('go', usage=ctx.usage)
        s.started.set()
        return x
    with pytest.raises(UsageLimitExceeded):
        await run(s, tool=lookup, limit=1)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason='Completed eager receipts are not yet committed on model stream failure')
async def test_completed_eager_receipt_survives_model_stream_failure():
    s = Scenario(count=1, fail_stream=True)
    captured = []
    class Capture(AbstractCapability):
        async def on_run_error(self, ctx, *, error):
            captured.extend(ctx.messages)
            raise error
    with pytest.raises(ModelAPIError):
        await run(s, capabilities=[Capture()])
    assert any(isinstance(p, ToolReturnPart) and p.content == {'x': 0} for m in captured for p in m.parts)
