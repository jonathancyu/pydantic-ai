"""Research prototype: ordinary tools may start before an OpenAI Responses stream ends.

Not a production API. See experiments/eager_tools/README.md for the supported subset.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from . import exceptions, messages
from ._run_context import RunContext, dispatch_event_stream
from ._tool_execution import EagerToolCall, start_eager_tool_call
from ._utils import cancel_and_drain
from .capabilities.abstract import AbstractCapability, WrapRunHandler, leaf_capabilities
from .models import ModelRequestContext

if TYPE_CHECKING:
    from pydantic_graph import GraphRunContext

    from ._agent_graph import GraphAgentDeps, GraphAgentState
    from .run import AgentRunResult


@dataclass
class ExperimentalEagerTools(AbstractCapability[Any]):
    """Opt-in experiment for explicitly selected, cancellation-cooperative, read-only tools.

    Requires exhaustive execution. Refuses bundled durable backends and response middleware.
    Selection is an application assertion of safety, not a sandbox or an idempotency guarantee.
    """

    tools: frozenset[str]
    graph: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]] | None = field(
        default=None, init=False, repr=False
    )
    _tasks: list[asyncio.Task[Any]] = field(default_factory=list[asyncio.Task[Any]], init=False, repr=False)

    async def for_run(self, ctx: RunContext[Any]) -> ExperimentalEagerTools:
        return ExperimentalEagerTools(tools=self.tools)

    async def before_run(self, ctx: RunContext[Any]) -> None:
        # Durability imports Agent; defer it until package initialization has completed.
        from .durable_exec._base import BaseDurabilityCapability

        assert ctx.root_capability is not None
        for cap in leaf_capabilities(ctx.root_capability):
            if isinstance(cap, BaseDurabilityCapability):
                raise exceptions.UserError('Experimental eager tools do not support durable execution')
            if isinstance(cap, ExperimentalEagerTools):
                continue
            if (
                type(cap).wrap_model_request is not AbstractCapability.wrap_model_request
                or type(cap).after_model_request is not AbstractCapability.after_model_request
                or type(cap).on_model_request_error is not AbstractCapability.on_model_request_error
            ):
                raise exceptions.UserError(
                    f'Experimental eager tools cannot be combined with response middleware: {type(cap).__name__}'
                )

    async def wrap_run(self, ctx: RunContext[Any], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        try:
            return await handler()
        finally:
            # One run owns all tasks, including failed streams and abandoned iterators.
            await cancel_and_drain(*self._tasks)

    async def wrap_run_event_stream(
        self, ctx: RunContext[Any], *, stream: AsyncIterable[messages.AgentStreamEvent]
    ) -> AsyncIterator[messages.AgentStreamEvent]:
        async for event in stream:
            yield event
            if not (
                isinstance(event, messages.PartEndEvent)
                and event.provider_confirmed
                and isinstance(event.part, messages.ToolCallPart)
                and self.graph is not None
            ):
                continue
            graph = self.graph
            call = deepcopy(event.part)
            if call.tool_call_id in graph.deps.eager_tool_calls:
                graph.deps.eager_tool_calls[call.tool_call_id].check(call)
                continue
            manager = graph.deps.tool_manager
            definition = manager.get_tool_def(call.tool_name)
            if call.tool_name not in self.tools or definition is None or definition.kind != 'function':
                continue
            # Reserve against the pre-response baseline, not success counters racing in sibling tasks.
            projected = deepcopy(graph.state.usage)
            assert graph.deps.eager_usage_baseline is not None
            projected.tool_calls = graph.deps.eager_usage_baseline + len(graph.deps.eager_tool_calls) + 1
            graph.deps.usage_limits.check_before_tool_call(projected)
            validated = await manager.validate_tool_call(call)

            async def call_events() -> AsyncIterator[messages.AgentStreamEvent]:
                yield messages.FunctionToolCallEvent(call, args_valid=validated.args_valid)

            # Native listeners and stream consumers see the start before the task is launched.
            async for started in dispatch_event_stream(ctx, call_events()):
                yield started
            task = start_eager_tool_call(graph, validated)
            self._tasks.append(task)
            graph.deps.eager_tool_calls[call.tool_call_id] = EagerToolCall(call=call, validated=validated, task=task)


def prepare_eager_tools(
    graph: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]], request: ModelRequestContext
) -> ModelRequestContext:
    """Bind experimental runtime state after before-model hooks, before opening the transport."""
    eager = next(
        (cap for cap in leaf_capabilities(graph.deps.root_capability) if isinstance(cap, ExperimentalEagerTools)),
        None,
    )
    if eager is None:
        return request
    if graph.deps.end_strategy != 'exhaustive':
        raise exceptions.UserError("Experimental eager tools require `end_strategy='exhaustive'`")
    if graph.deps.tool_manager.get_parallel_execution_mode() != 'parallel':
        raise exceptions.UserError('Experimental eager tools require unordered parallel execution')
    if any(tool.sequential for tool in graph.deps.tool_manager.tool_defs):
        raise exceptions.UserError('Experimental eager tools do not support sequential tool barriers')
    if request.model_request_parameters.output_tools or request.model_request_parameters.native_tools:
        raise exceptions.UserError('Experimental eager tools do not support output tools or native tools')
    limits = graph.deps.usage_limits
    if any(
        limit is not None
        for limit in (
            limits.input_tokens_limit,
            limits.output_tokens_limit,
            limits.total_tokens_limit,
            limits.per_request_input_tokens_limit,
            limits.cost_limit,
        )
    ):
        raise exceptions.UserError('Experimental eager tools do not support token or cost limits')
    if any(not call.task.done() for call in graph.deps.eager_tool_calls.values()):
        raise exceptions.UserError('An eager task is still running at the next model request')
    eager._tasks.clear()  # pyright: ignore[reportPrivateUsage]
    graph.deps.eager_tool_calls.clear()
    graph.deps.eager_usage_baseline = graph.state.usage.tool_calls
    eager.graph = graph
    # Only the OpenAI Responses adapter consumes this option. Others keep late dispatch.
    return replace(
        request,
        model_settings={
            **(request.model_settings or {}),
            'openai_experimental_tool_call_end_events': True,
        },
    )
