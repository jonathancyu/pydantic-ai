# Eager ordinary function tools: fork experiment

**Research prototype, not a production-ready patch.** Starting a normal function tool while
OpenAI Responses is still streaming is feasible with a small core change. The hard part is
preserving failure, accounting, event, and durability contracts. Two strict expected-failure
tests deliberately record unresolved correctness gaps below.

Fork: https://github.com/jonathancyu/pydantic-ai

Branch: `feat/jyu/eager-function-tools`

Upstream base: `36529f3a8ebc5a5675129fe6262223b9da0815ec` (the upstream default branch cloned for
this investigation). The source SHA, rather than the installed package metadata, defines the
implementation tested. No SF code, production configuration, or deployment was changed.

## What is implemented

```python
from pydantic_ai import Agent
from pydantic_ai._experimental_eager import ExperimentalEagerTools

agent = Agent(
    'openai-responses:gpt-5',
    tools=[lookup],  # caller must establish that this is safe to execute early
    end_strategy='exhaustive',
    capabilities=[ExperimentalEagerTools(tools=frozenset({'lookup'}))],
)
```

1. The Responses adapter emits an explicitly marked boundary on
   `response.output_item.done` with `status='completed'`, using the item's final name, ID,
   and arguments. A JSON parse, another part starting, and `function_call_arguments.done`
   alone are not sufficient in this prototype.
2. The capability validates the selected call using the existing `ToolManager`, emits the
   native start event, and starts the existing result-normalizing tool execution path.
3. The regular exhaustive collector adopts that task and its validated arguments. It does
   not revalidate or run the body again. Retries, dynamic approvals, tool-result metadata,
   and content still pass through the existing machinery.
4. Runtime task handles live on graph dependencies, not persisted graph state. A per-run
   capability owns their teardown. Runs on the same agent do not share task state.

The experiment changes six implementation files, rather than replacing provider serializers
or the entire agent loop. Its internal imports and private module are intentional research
scaffolding, not a proposed stable public API.

The current start-event path reaches native event listeners and stream consumers before
execution. **Result events still wait for the regular tool phase.** This is not complete live
event parity. A long model-stream read also delays buffered tool progress events.

## Guarded subset

Without `ExperimentalEagerTools`, early execution is not enabled. The new marker defaults to
false, and the provider emission setting defaults to off. Other streaming-capable adapters that do not emit a confirmed boundary keep dispatch at
stream end. The capability forces streaming, so non-streaming-only models are unsupported. This is not a claim that every OpenAI-compatible gateway
implements the same completion guarantees.

The prototype requires exhaustive, unordered parallel execution. It rejects sequential tool
barriers, output tools, provider-native tools, token/cost limits, and response middleware
(`wrap_model_request`, `after_model_request`, `on_model_request_error`). These deliberately broad
checks also reject some combinations that could eventually be safe, including instrumentation
that wraps model requests. Static unapproved/external tools stay in the ordinary deferred path.

The selected-tool list is an application assertion, **not enforcement of read-only behavior**.
Use this experiment only with controlled, cooperative tools. Custom graph persistence,
third-party durable wrappers, nested agents sharing usage, runtime-added capabilities,
`run_stream` early final-output commitment, response suspension/resumption, and all UI adapter
compositions are not established as safe.

## Executed evidence

**35 passing tests, 2 expected failures:** 28 passing experiment tests, the local Temporal
workflow/replay test, and 6 selected existing upstream tests for streaming, approvals and tool
limits. The two expected failures are detailed below. Ruff and scoped Pyright checks pass.
Repository-wide CI and coverage were not run; this branch is not presented as merge-ready.


The offline suite sends synthetic SSE through **the real OpenAI SDK and Responses adapter**
using an in-memory HTTP transport. It never contacts a model provider. Assertions establish:

- Early execution before `response.completed`, including interleaved partial arguments.
- One validation, one execution, and one start/result event per call in the successful run.
- Two ordinary calls succeed with a two-call usage limit and preserve `ToolReturn` metadata/content.
- Disabled mode, unsupported providers, and arguments-done without item-done keep late dispatch.
- Invalid arguments, static approval, dynamic approval, retry feedback, mutated completed calls,
  duplicate call IDs, and later budget exhaustion are handled without a second body execution.
- Cooperative cleanup on a failed stream, external cancellation, and an abandoned iterator;
  no leaked asyncio tasks in those cases.
- Concurrent runs on one agent isolate their early tasks even when call IDs match.
- Temporal, DBOS, and Prefect capability combinations are rejected before the model request,
  in either capability order.

An additional test starts a disposable local **Temporal server**, runs an ordinary streamed
agent with a tool activity, replays the resulting history, and verifies that replay does not
execute the tool again. It also enables eager mode inside an actual workflow and verifies the
explicit rejection before another tool activity. This is a same-version execution/replay
smoke test, not an old-history migration or worker-crash fault-injection certification.

### Known failures, retained as strict xfails

1. **Shared/nested usage accounting:** the pre-response baseline avoids double-counting the
   simple two-call case, but can hide tool usage added by a nested run sharing `ctx.usage`.
   The test expects `UsageLimitExceeded` and demonstrates that it is not raised. This must be
   replaced with per-invocation reservations/settlement before production use.
2. **Lost completed receipts on a stream failure:** a tool can finish, then the model stream
   fail before the ordinary collector adds its result to history. The test demonstrates that
   the completed result is missing from captured history. Cancellation does not undo that
   effect. Production needs an explicit completed/failed/unknown receipt path and a deliberate
   retry policy. Do not automatically retry an effectful run based on that incomplete history.

These are real prototype failures, not hypothetical risks or passing correctness claims.

## Durable execution: why it is disabled

The bundled integrations put model I/O and tool execution in separate durable units. In
`durable_exec/_utils.py`, `DurableModel.request_stream()` awaits a complete
`StreamedActivityResult(response, events)` and then yields a `CompletedStreamedResponse`.
`durable_exec/_base.py` captures the live provider events inside the model operation.

Consequences:

- Starting a tool while replaying these events is already **after the live model request**;
  it does not achieve the requested overlap.
- Starting it inside the model activity/task instead crosses the existing boundary. A model
  retry can repeat a completed external effect, runtime task handles cannot be serialized,
  and nondeterministic completion order can change workflow command order.
- Temporal's tools normally run as separate registered activities. DBOS and Prefect also
  have their own checkpoint/cache and ordering semantics. A raw asyncio task is not a
  replacement for those units.
- Even existing durable activities can execute again after a side effect but before checkpoint
  commit. Durable execution is not an exactly-once guarantee for external effects.

The experiment refuses all bundled `BaseDurabilityCapability` combinations, even outside an
active durable context. This is stricter than necessary, but avoids claiming accidental support.
It leaves ordinary durable execution available when the experimental capability is absent.
DBOS/Prefect runtime recovery and pre-fork Temporal histories were not exercised.

Real eager durability would require a design for a durably recorded call-admission stream,
workflow-owned scheduling, stable invocation identities, retries, cancellation, idempotency,
and receipts across worker failures. Do not remove the guard and run tool bodies from a
stream callback inside the model activity.

## Other important footguns

| Case | Consequence / required decision |
| --- | --- |
| A later guardrail rejects or rewrites the response | An earlier effect cannot be recalled. Finish the relevant guards before tool admission; the prototype rejects response middleware. |
| `end_strategy='early'` or an output tool wins later | Existing semantics can skip function tools. Early execution changes that contract; the prototype requires exhaustive execution and no output tools. |
| A later sequential call or ordered-event mode | Starting other calls speculatively can cross an ordering barrier. The prototype rejects these configurations. |
| A later call exceeds the limit or has an invalid/duplicate ID | An earlier call may already have executed, unlike upfront whole-batch rejection. This is an inherent timing change that must be explicit. |
| Mutable `RunContext.messages` | An early tool sees history before the current response is committed. Concurrent mutation/inspection needs an explicit snapshot contract. |
| Blocking/synchronous or cancellation-ignoring tools | Cancelling the owning asyncio task cannot reliably stop their external effects. The tests prove only cooperative async cleanup. |
| Slow consumers or validation | The prototype validates at the stream boundary; slow validation/event consumers can backpressure model reads. |
| Early task errors | The ordinary collector retrieves them after the stream; it does not currently interrupt the provider immediately. |
| Event compatibility | `PartEndEvent.provider_confirmed` is an experimental additive field. Interleaving can expose a synthetic part end and later confirmed end for one call. A production API should use a distinct finalized-call signal and audit exhaustive consumers/serialization. |
| Checkpoint or retry before receipt commit | In-memory task reuse only prevents duplicate execution inside this live run. It provides no cross-process deduplication. |

## Effort assessment and next patch

The mechanics are modest; production correctness is the larger job. Rough engineering estimates,
not commitments:

- **A narrow OpenAI Responses/non-durable feature:** several focused engineering days, including
  fixing receipt persistence and accounting, integrating task ownership into the core scheduler,
  and finishing event/cancellation tests.
- **A generally composable upstream feature:** approximately one to two weeks of implementation
  and review, with maintainer agreement on final-call events, output/guardrail semantics,
  sequential barriers, provider support, and the compatibility matrix. Upstream acceptance
  timelines are outside this estimate.
- **True overlap under durable execution:** a separate design and test effort; not a small
  follow-up flag change. Leave it disabled for the first version.

Recommended production shape: a distinct provider-confirmed final-call event; a single core
scheduler that owns admission, validation, authorization, reservations, tasks, and receipts;
a later tool phase that adopts that state; and fail-closed capability negotiation for durable
backends. Keep public APIs native and propose the design upstream before maintaining a fork.

## Reproduce

From the fork root, create an isolated environment and install the pinned
`experiments/eager_tools/requirements.txt`. Set `PYTHONPATH` so tests import this checkout,
not the installed release used to supply dependencies:

```sh
PYTHONPATH=pydantic_ai_slim:pydantic_graph PREFECT_HOME=/tmp/eager-probe-prefect \
  .venv/bin/python -m pytest -c experiments/eager_tools/pytest.ini \
  experiments/eager_tools/test_eager_tools.py -q

EAGER_PROBE_TEMPORAL_BINARY=/absolute/path/to/temporal \
  PYTHONPATH=pydantic_ai_slim:pydantic_graph \
  .venv/bin/python -m pytest -c experiments/eager_tools/pytest.ini \
  experiments/eager_tools/test_temporal_workflow.py -q

.venv/bin/pyright -p experiments/eager_tools/pyrightconfig.json
```

The Temporal check starts and stops its own local server; it never downloads one automatically.
The two xfails are strict so a future correction requires updating the corresponding test.
