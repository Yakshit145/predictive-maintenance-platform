"""Read-only AI Maintenance Assistant services (Phases E5.2–E5.4)."""

from backend.app.services.assistant.conversation_store import (
    MAX_STORED_MESSAGE_CHARS,
    CommitResult,
    ConversationSnapshot,
    ConversationTurn,
    InMemoryConversationStore,
    conversation_store,
    derive_owner_key,
)
from backend.app.services.assistant.docs_retriever import (
    ALLOWLISTED_DOCS,
    MAX_EXCERPT_CHARS,
    MAX_SECTIONS_RETURNED,
    search_allowlisted_docs,
)
from backend.app.services.assistant.orchestrator import (
    MAX_EVIDENCE_ITEMS,
    MAX_EVIDENCE_TOTAL_CHARS,
    MAX_SINGLE_EVIDENCE_CHARS,
    answer_question,
)
from backend.app.services.assistant.providers import (
    ConfigurationErrorProvider,
    DisabledProvider,
    LLMCompletionResult,
    LLMMessage,
    LLMProvider,
    OpenAICompatibleProvider,
    build_provider_from_settings,
    redact_secrets,
)
from backend.app.services.assistant.tools import (
    FORBIDDEN_LIVE_RUL_KEYS,
    TOOL_ALLOWLIST,
    ToolExecutionContext,
    assert_no_forbidden_live_keys,
    execute_tool,
    list_tool_descriptors,
)

__all__ = [
    "ALLOWLISTED_DOCS",
    "FORBIDDEN_LIVE_RUL_KEYS",
    "MAX_EVIDENCE_ITEMS",
    "MAX_EVIDENCE_TOTAL_CHARS",
    "MAX_EXCERPT_CHARS",
    "MAX_SECTIONS_RETURNED",
    "MAX_SINGLE_EVIDENCE_CHARS",
    "MAX_STORED_MESSAGE_CHARS",
    "TOOL_ALLOWLIST",
    "CommitResult",
    "ConfigurationErrorProvider",
    "ConversationSnapshot",
    "ConversationTurn",
    "DisabledProvider",
    "InMemoryConversationStore",
    "LLMCompletionResult",
    "LLMMessage",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "ToolExecutionContext",
    "answer_question",
    "assert_no_forbidden_live_keys",
    "build_provider_from_settings",
    "conversation_store",
    "derive_owner_key",
    "execute_tool",
    "list_tool_descriptors",
    "redact_secrets",
    "search_allowlisted_docs",
]
