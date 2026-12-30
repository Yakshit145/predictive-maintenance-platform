"""Authenticated read-only AI Maintenance Assistant API endpoints (Phase E5.4).

Preserves existing authentication, revoked-session rejection, simulator-key denial (403),
cookie CSRF enforcement, Bearer auth, per-user rate limiting, and privacy-safe audit logs.
"""

from __future__ import annotations

import logging
import re

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    get_client_ip,
    get_runtime_settings,
    get_user_agent,
    require_demo_read_or_user_access,
    require_user_access,
)
from backend.app.core.errors import (
    AppError,
    ConflictError,
    DomainValidationError,
    TooManyRequestsError,
)
from backend.app.core.security import assistant_rate_limiter, demo_reset_rate_limiter
from backend.app.db.models import User, UserSession
from backend.app.db.session import get_db
from backend.app.schemas.assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
    AssistantStatusResponse,
    ConversationResetResponse,
    validate_conversation_id,
)
from backend.app.services.assistant.conversation_store import (
    conversation_store,
    derive_owner_key,
)
from backend.app.services.assistant.orchestrator import answer_question
from backend.app.services.assistant.providers import build_provider_from_settings
from backend.app.services.assistant.tools import ToolExecutionContext
from backend.app.services.audit_service import record_audit_event
from backend.app.services.auth_service import DemoPrincipal, DemoSession, is_demo_user
from backend.app.services.model_loader import ModelManager
from backend.app.services.query_service import get_machine_or_404, resolve_session_for_machine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/assistant", tags=["assistant"])

_MACHINE_MENTION_RE = re.compile(r"\b(FD\d{3}-E\d{1,4})\b", re.IGNORECASE)
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(it|its|this\s+machine|that\s+machine|this\s+engine|that\s+engine|same\s+machine)\b",
    re.IGNORECASE,
)


def _safe_audit(
    db: Session,
    request: Request,
    *,
    action: str,
    outcome: str,
    actor_user_id: int | None,
    target_id: str | None = None,
    metadata: dict | None = None,
) -> None:
    """Persist privacy-safe audit metadata (never raw prompts, answers, keys, or tokens)."""
    record_audit_event(
        db,
        action=action,
        outcome=outcome,
        actor_user_id=actor_user_id,
        target_type="assistant",
        target_id=target_id,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
        metadata=metadata,
        commit=True,
    )


def _check_rate_limit(
    db: Session,
    request: Request,
    *,
    owner_key: str,
    actor_user_id: int | None,
    limit_per_min: int,
) -> None:
    allowed = assistant_rate_limiter.check_and_record(
        owner_key,
        max_attempts=limit_per_min,
        window_s=60,
    )
    if not allowed:
        _safe_audit(
            db,
            request,
            action="assistant.rate_limited",
            outcome="denied",
            actor_user_id=actor_user_id,
            metadata={"limit_per_min": limit_per_min},
        )
        raise TooManyRequestsError(
            "Assistant rate limit exceeded. Please wait before sending another question.",
            code="assistant_rate_limited",
        )


@router.get("/status", response_model=AssistantStatusResponse)
def get_assistant_status(
    request: Request,
    _user: User | None = Depends(require_user_access),  # noqa: B008
) -> AssistantStatusResponse:
    """Return safe assistant runtime metadata (zero secrets or internal error details)."""
    settings = get_runtime_settings(request)
    provider = build_provider_from_settings(settings)
    is_gemini_ok = (
        settings.assistant_enabled
        and settings.assistant_provider == "gemini"
        and bool(settings.effective_assistant_api_key)
        and bool(settings.effective_assistant_model)
    )
    is_compat_ok = (
        settings.assistant_enabled
        and settings.assistant_provider == "openai_compatible"
        and bool(settings.assistant_api_base_url)
        and bool(settings.effective_assistant_api_key)
        and bool(settings.effective_assistant_model)
    )
    configured = provider.provider_name not in {"disabled"} and (is_gemini_ok or is_compat_ok)
    return AssistantStatusResponse(
        enabled=bool(settings.assistant_enabled),
        provider=str(settings.assistant_provider),
        configured=configured,
        model=settings.effective_assistant_model if configured else None,
        max_question_chars=2000,
        max_conversation_turns=settings.assistant_max_turns,
        conversation_ttl_s=settings.assistant_conversation_ttl_s,
        rate_limit_per_min=settings.assistant_rate_limit_per_min,
    )


@router.post("/chat", response_model=AssistantChatResponse)
def post_assistant_chat(
    payload: AssistantChatRequest,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    current: tuple[User | DemoPrincipal | None, UserSession | DemoSession | None] = Depends(  # noqa: B008
        require_demo_read_or_user_access
    ),
) -> AssistantChatResponse:
    """Answer an authenticated, grounded read-only question with isolated conversation context."""
    settings = get_runtime_settings(request)
    user, auth_sess = current
    demo_mode = is_demo_user(user)
    actor_user_id = None if (user is None or demo_mode) else user.id
    demo_sid = auth_sess.id if (demo_mode and auth_sess is not None) else None
    client_ip = get_client_ip(request)
    owner_key = derive_owner_key(
        user_id=actor_user_id,
        auth_enabled=settings.auth_enabled,
        client_ip=client_ip,
        demo_session_id=demo_sid,
    )

    # 1. Per-user (or stricter per-IP + per-session demo) rate limit BEFORE DB or LLM calls.
    if demo_mode:
        demo_limit = settings.demo_assistant_rate_limit_per_min
        _check_rate_limit(
            db,
            request,
            owner_key=f"demo_ip:{client_ip or 'unknown'}",
            actor_user_id=None,
            limit_per_min=demo_limit,
        )
        _check_rate_limit(
            db,
            request,
            owner_key=owner_key,
            actor_user_id=None,
            limit_per_min=demo_limit,
        )
    else:
        _check_rate_limit(
            db,
            request,
            owner_key=owner_key,
            actor_user_id=actor_user_id,
            limit_per_min=settings.assistant_rate_limit_per_min,
        )

    # 2. Resolve caller's conversation ID without probing foreign/busy entries.
    # Only acquire busy guard on the caller's own existing ID (or newly minted UUID).
    snapshot = conversation_store.load_snapshot(
        owner_key=owner_key,
        requested_conversation_id=payload.conversation_id,
        ttl_s=settings.assistant_conversation_ttl_s,
    )
    conv_id = snapshot.conversation_id
    conv_prefix = conv_id[:12]

    with conversation_store.acquire_conversation(
        owner_key=owner_key,
        conversation_id=conv_id,
    ) as acquired:
        if not acquired:
            _safe_audit(
                db,
                request,
                action="assistant.conversation_busy",
                outcome="denied",
                actor_user_id=actor_user_id,
                target_id=conv_prefix,
                metadata={
                    "conversation_id_prefix": conv_prefix,
                    "error_code": "conversation_busy",
                },
            )
            raise ConflictError(
                "A request for this conversation is already in progress. Please retry shortly.",
                code="conversation_busy",
            )

        # Reload snapshot after acquiring the per-conversation slot so version is fresh.
        if payload.conversation_id and not snapshot.context_expired_or_missing:
            snapshot = conversation_store.load_snapshot(
                owner_key=owner_key,
                requested_conversation_id=conv_id,
                ttl_s=settings.assistant_conversation_ttl_s,
            )
            conv_id = snapshot.conversation_id
            conv_prefix = conv_id[:12]

        # 3. Resolve & REVALIDATE machine/session ownership through existing backend services.
        explicit_mention = _MACHINE_MENTION_RE.search(payload.question)
        candidate_machine_code: str | None = None
        candidate_session_id: str | None = None
        used_stored_context = False

        if payload.machine_code:
            candidate_machine_code = payload.machine_code
            candidate_session_id = payload.session_id
        elif explicit_mention:
            candidate_machine_code = explicit_mention.group(1).upper()
            candidate_session_id = payload.session_id
        elif payload.session_id and snapshot.last_machine_code:
            candidate_machine_code = snapshot.last_machine_code
            candidate_session_id = payload.session_id
            used_stored_context = True
        elif snapshot.last_machine_code and _FOLLOWUP_PRONOUN_RE.search(payload.question):
            candidate_machine_code = snapshot.last_machine_code
            candidate_session_id = snapshot.last_session_id
            used_stored_context = True
        elif payload.session_id and not candidate_machine_code:
            _safe_audit(
                db,
                request,
                action="assistant.chat",
                outcome="failure",
                actor_user_id=actor_user_id,
                target_id=conv_prefix,
                metadata={
                    "conversation_id_prefix": conv_prefix,
                    "status": "insufficient_evidence",
                    "error_code": "session_requires_machine_code",
                    "question_chars": len(payload.question),
                },
            )
            return AssistantChatResponse(
                conversation_id=conv_id,
                status="insufficient_evidence",
                answer="Provide a machine_code when specifying a session_id.",
                provider=str(settings.assistant_provider),
                model=None,
                evidence=[],
                limitations=[],
                error_code="session_requires_machine_code",
                active_machine_code=snapshot.last_machine_code,
                context_expired_or_missing=snapshot.context_expired_or_missing,
            )

        validated_machine_code: str | None = None
        validated_session_id: str | None = None
        if candidate_machine_code is not None:
            try:
                machine = get_machine_or_404(db, candidate_machine_code)
                if candidate_session_id is not None:
                    sess = resolve_session_for_machine(db, machine, session_id=candidate_session_id)
                    validated_session_id = sess.id if sess else None
                validated_machine_code = machine.machine_code
            except AppError as exc:
                # Invalid machine/session pair MUST NOT overwrite previously stored valid context.
                _safe_audit(
                    db,
                    request,
                    action="assistant.chat",
                    outcome="failure",
                    actor_user_id=actor_user_id,
                    target_id=conv_prefix,
                    metadata={
                        "conversation_id_prefix": conv_prefix,
                        "status": "insufficient_evidence",
                        "error_code": exc.code,
                        "machine_code": candidate_machine_code,
                        "question_chars": len(payload.question),
                    },
                )
                return AssistantChatResponse(
                    conversation_id=conv_id,
                    status="insufficient_evidence",
                    answer=(
                        f"Could not validate the requested machine/session context ({exc.code}): "
                        f"{exc.message}"
                    ),
                    provider=str(settings.assistant_provider),
                    model=None,
                    evidence=[],
                    limitations=[],
                    error_code=exc.code,
                    active_machine_code=snapshot.last_machine_code,
                    context_expired_or_missing=snapshot.context_expired_or_missing,
                )

        # 4. Execute orchestrator with fresh DB evidence & untrusted turns (no global lock held).
        manager: ModelManager | None = getattr(request.app.state, "model_manager", None)
        provider = getattr(request.app.state, "assistant_provider_override", None)
        ctx = ToolExecutionContext(
            db=db,
            settings=settings,
            model_manager=manager,
            current_user=user,
        )
        orch_input = {
            "question": payload.question,
            "machine_code": validated_machine_code,
            "session_id": validated_session_id,
        }
        try:
            result = answer_question(
                orch_input,
                ctx,
                provider=provider,
                prior_turns=snapshot.turns,
            )
        except Exception:
            logger.exception("Unhandled error during assistant orchestration")
            _safe_audit(
                db,
                request,
                action="assistant.chat",
                outcome="failure",
                actor_user_id=actor_user_id,
                target_id=conv_prefix,
                metadata={
                    "conversation_id_prefix": conv_prefix,
                    "status": "provider_error",
                    "error_code": "assistant_internal_error",
                    "question_chars": len(payload.question),
                },
            )
            return AssistantChatResponse(
                conversation_id=conv_id,
                status="provider_error",
                answer=(
                    "The assistant encountered an unexpected error while processing the request."
                ),
                provider=str(settings.assistant_provider),
                model=None,
                evidence=[],
                limitations=[],
                error_code="assistant_internal_error",
                active_machine_code=snapshot.last_machine_code,
                context_expired_or_missing=snapshot.context_expired_or_missing,
            )

        # 5. Version-checked atomic commit (rejects stale versions & reset-during-inflight).
        should_update_ctx = validated_machine_code is not None and result.error_code not in {
            "policy_refused",
            "read_only_assistant",
            "ground_truth_isolated",
        }
        if result.status in {"success", "insufficient_evidence"} and result.error_code not in {
            "policy_refused",
            "read_only_assistant",
            "ground_truth_isolated",
        }:
            commit_res = conversation_store.commit_turn(
                owner_key=owner_key,
                conversation_id=conv_id,
                expected_version=snapshot.version,
                user_message=payload.question,
                assistant_message=result.answer,
                active_machine_code=validated_machine_code,
                active_session_id=validated_session_id,
                update_machine_context=should_update_ctx,
                ttl_s=settings.assistant_conversation_ttl_s,
                max_turns=settings.assistant_max_turns,
                max_history_chars=settings.assistant_max_history_chars,
                max_per_user=settings.assistant_max_conversations_per_user,
                max_total=settings.assistant_max_total_conversations,
                secret_to_redact=settings.effective_assistant_api_key,
            )
            if not commit_res.committed:
                _safe_audit(
                    db,
                    request,
                    action="assistant.conversation_conflict",
                    outcome="failure",
                    actor_user_id=actor_user_id,
                    target_id=conv_prefix,
                    metadata={
                        "conversation_id_prefix": conv_prefix,
                        "error_code": "conversation_conflict",
                        "reason": commit_res.reason,
                    },
                )
                raise ConflictError(
                    "Conversation state changed while processing your request. Please retry.",
                    code="conversation_conflict",
                )

        # 6. Privacy-safe audit record (zero prompts/answers/history/tokens/keys/actual_rul).
        audit_action = (
            "assistant.policy_refused"
            if result.error_code
            in {"policy_refused", "read_only_assistant", "ground_truth_isolated"}
            else "assistant.chat"
        )
        audit_outcome = (
            "denied"
            if audit_action == "assistant.policy_refused"
            else ("success" if result.status == "success" else "failure")
        )
        _safe_audit(
            db,
            request,
            action=audit_action,
            outcome=audit_outcome,
            actor_user_id=actor_user_id,
            target_id=conv_prefix,
            metadata={
                "conversation_id_prefix": conv_prefix,
                "status": result.status,
                "error_code": result.error_code,
                "provider": result.provider,
                "machine_code": validated_machine_code,
                "used_stored_context": used_stored_context,
                "evidence_count": len(result.evidence),
                "question_chars": len(payload.question),
            },
        )

        return AssistantChatResponse(
            conversation_id=conv_id,
            status=result.status,
            answer=result.answer,
            provider=result.provider,
            model=result.model,
            evidence=result.evidence,
            limitations=result.limitations,
            error_code=result.error_code,
            active_machine_code=(
                validated_machine_code if should_update_ctx else snapshot.last_machine_code
            ),
            context_expired_or_missing=snapshot.context_expired_or_missing,
        )


@router.post("/conversations/{conversation_id}/reset", response_model=ConversationResetResponse)
def post_reset_conversation(
    conversation_id: str,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    current: tuple[User | DemoPrincipal | None, UserSession | DemoSession | None] = Depends(  # noqa: B008
        require_demo_read_or_user_access
    ),
) -> ConversationResetResponse:
    """Clear strictly the caller's conversation (never reveals other users' entries)."""
    try:
        validated_id = validate_conversation_id(conversation_id)
    except ValueError as exc:
        raise DomainValidationError(str(exc), code="invalid_conversation_id") from exc

    settings = get_runtime_settings(request)
    user, auth_sess = current
    demo_mode = is_demo_user(user)
    actor_user_id = None if (user is None or demo_mode) else user.id
    demo_sid = auth_sess.id if (demo_mode and auth_sess is not None) else None
    client_ip = get_client_ip(request)
    conv_prefix = validated_id[:12]

    if demo_mode:
        demo_limit = settings.demo_reset_rate_limit_per_min
        sid_allowed = demo_reset_rate_limiter.check_and_record(
            f"demo_reset_sid:{demo_sid or 'unknown'}",
            max_attempts=demo_limit,
            window_s=60,
        )
        ip_allowed = sid_allowed and demo_reset_rate_limiter.check_and_record(
            f"demo_reset_ip:{client_ip or 'unknown'}",
            max_attempts=demo_limit,
            window_s=60,
        )
        if not sid_allowed or not ip_allowed:
            _safe_audit(
                db,
                request,
                action="assistant.reset_rate_limited",
                outcome="denied",
                actor_user_id=None,
                target_id=conv_prefix,
                metadata={
                    "limit_per_min": demo_limit,
                    "scope": "session" if not sid_allowed else "ip",
                },
            )
            raise TooManyRequestsError(
                "Demo conversation reset rate limit exceeded. Please wait before retrying.",
                code="demo_reset_rate_limited",
            )

    owner_key = derive_owner_key(
        user_id=actor_user_id,
        auth_enabled=settings.auth_enabled,
        client_ip=client_ip,
        demo_session_id=demo_sid,
    )
    cleared = conversation_store.reset_conversation(
        owner_key=owner_key,
        conversation_id=validated_id,
        ttl_s=settings.assistant_conversation_ttl_s,
    )
    _safe_audit(
        db,
        request,
        action="assistant.conversation_reset",
        outcome="success",
        actor_user_id=actor_user_id,
        target_id=conv_prefix,
        metadata={"conversation_id_prefix": conv_prefix, "cleared": cleared},
    )
    return ConversationResetResponse(conversation_id=validated_id, cleared=cleared)
