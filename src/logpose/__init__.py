"""logpose — a provider-neutral agent loop for Python applications.

logpose drives a provider, executes application-defined tools, and streams
normalized events. Provider-specific behavior stays behind
:mod:`logpose.providers`.

.. code-block:: python

    import asyncio

    from logpose import Agent, tool


    @tool
    def get_weather(city: str) -> str:
        '''Get the current weather.

        Args:
            city: City name, e.g. "Pune".
        '''
        return f"22C and sunny in {city}"


    async def main() -> None:
        agent = Agent("openai-compat", model="gpt-5.1", tools=[get_weather], system="Be concise.")
        result = await agent.run("What's the weather in Pune?")
        print(result.text, result.usage)


    asyncio.run(main())

Not async? :class:`SyncAgent`, :func:`run_sync`, and :func:`stream_sync` wrap the
same loop for blocking callers.

Importing this package is cheap and side-effect free: no provider SDK is
imported, no credential is read, and no network call is made. Backends are
resolved by name (:func:`resolve`) and import their SDK lazily, so
``import logpose`` works on a machine with no configuration at all.
"""

from __future__ import annotations

from logpose.agent import (
    Agent,
    Conversation,
    ToolErrorContext,
    ToolErrorFormatter,
    ToolErrorMode,
    ToolGate,
    ToolGateOutcome,
    ToolGateResult,
)
from logpose.cancellation import ToolDeadlineHandle, current_tool_deadline
from logpose.clock import current_time
from logpose.context import ContextInput, ContextPolicy, ContextPreparationError, PreparedContext
from logpose.errors import (
    AuthError,
    ContextOverflowError,
    GuardrailTripped,
    LogposeError,
    MaxIterationsError,
    OutputRefusalError,
    OutputValidationError,
    ProviderError,
    RunTimeoutError,
    SessionBusyError,
    StructuredOutputUnsupportedError,
    ToolExecutionError,
    ToolSchemaError,
)
from logpose.events import (
    Event,
    RunEnd,
    RunResult,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolResult,
    TurnEnd,
)
from logpose.guardrails import (
    GuardrailInput,
    GuardrailResult,
    GuardrailVerdict,
    InputGuardrail,
    openai_decision_guard,
    pattern_guard,
)
from logpose.lifecycle import ToolObservation, ToolObservationError, ToolObserver
from logpose.messages import (
    ContentBlock,
    Message,
    RawBlock,
    RedactedThinkingBlock,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from logpose.providers import (
    CompletionDone,
    CompletionRequest,
    CredentialKind,
    Provider,
    ProviderEvent,
    ProviderInfo,
    ProviderStatus,
    ProviderTextDelta,
    ProviderThinkingDelta,
    ToolSpec,
    WireApi,
    known_providers,
    provider_catalog,
    provider_info,
    provider_status,
    register,
    resolve,
)
from logpose.retry import DEFAULT_RETRY_POLICY, RetryPolicy
from logpose.runtime import RuntimeContext, RuntimeEvent, RuntimeObserver, current_runtime_context
from logpose.store.base import SessionHandle
from logpose.sync import SyncAgent, close_sync, run_sync, stream_sync
from logpose.tools import ToolDef, discover_tools, tool
from logpose.tracing.export import ExportResult, export_traces
from logpose.tracing.send import SendResult, send_traces
from logpose.tracing.spans import Tracing

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # the loop
    "Agent",
    "Conversation",
    "ToolErrorContext",
    "ToolErrorFormatter",
    "ToolErrorMode",
    "ToolGate",
    "ToolGateOutcome",
    "ToolGateResult",
    "RuntimeContext",
    "RuntimeEvent",
    "RuntimeObserver",
    "ToolObservation",
    "ToolObservationError",
    "ToolObserver",
    "Tracing",
    "export_traces",
    "ExportResult",
    "send_traces",
    "SendResult",
    "ContextInput",
    "ContextPolicy",
    "ContextPreparationError",
    "PreparedContext",
    "current_runtime_context",
    "current_tool_deadline",
    "ToolDeadlineHandle",
    # guardrails
    "GuardrailInput",
    "GuardrailVerdict",
    "GuardrailResult",
    "GuardrailTripped",
    "InputGuardrail",
    "pattern_guard",
    "openai_decision_guard",
    # tools
    "tool",
    "ToolDef",
    "discover_tools",
    "current_time",
    # sync facade
    "SyncAgent",
    "run_sync",
    "stream_sync",
    "close_sync",
    # messages
    "Message",
    "Usage",
    "StopReason",
    "ContentBlock",
    "TextBlock",
    "ThinkingBlock",
    "RedactedThinkingBlock",
    "ToolUseBlock",
    "ToolResultBlock",
    "RawBlock",
    # events
    "Event",
    "RunResult",
    "RunEnd",
    "TextDelta",
    "ThinkingDelta",
    "ToolCall",
    "ToolResult",
    "TurnEnd",
    # errors
    "LogposeError",
    "AuthError",
    "ContextOverflowError",
    "ProviderError",
    "SessionBusyError",
    "SessionHandle",
    "MaxIterationsError",
    "RunTimeoutError",
    "OutputValidationError",
    "OutputRefusalError",
    "StructuredOutputUnsupportedError",
    "ToolSchemaError",
    "ToolExecutionError",
    # provider seam (for writing your own backend)
    "Provider",
    "ProviderEvent",
    "ProviderTextDelta",
    "ProviderThinkingDelta",
    "CompletionDone",
    "CompletionRequest",
    "ToolSpec",
    "register",
    "resolve",
    "known_providers",
    # discovering what is available
    "provider_catalog",
    "provider_info",
    "provider_status",
    "ProviderInfo",
    "ProviderStatus",
    "CredentialKind",
    "WireApi",
    # resilience
    "RetryPolicy",
    "DEFAULT_RETRY_POLICY",
]
