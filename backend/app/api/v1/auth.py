"""Authentication, session management, and Google OAuth endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    get_client_ip,
    get_runtime_settings,
    get_user_agent,
    require_authenticated_user,
)
from backend.app.core.config import Settings
from backend.app.db.models import User, UserSession
from backend.app.db.session import get_db
from backend.app.schemas.auth import (
    AuthSessionResponse,
    LoginRequest,
    OAuthStartResponse,
    RegisterRequest,
    UserDTO,
    UserSessionDTO,
)
from backend.app.services.auth_service import (
    authenticate_user,
    list_user_sessions,
    register_user,
    revoke_session,
)
from backend.app.services.oauth_service import handle_google_callback, start_google_oauth

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_session_cookie(response: Response, raw_token: str, settings: Settings) -> None:
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_token,
        max_age=settings.session_ttl_hours * 3600,
        httponly=True,
        secure=settings.effective_cookie_secure,
        samesite=settings.session_cookie_samesite,
        path=settings.session_cookie_path,
    )


def _clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.session_cookie_name,
        path=settings.session_cookie_path,
        httponly=True,
        secure=settings.effective_cookie_secure,
        samesite=settings.session_cookie_samesite,
    )


@router.post("/register", response_model=AuthSessionResponse, status_code=status.HTTP_201_CREATED)
def post_register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),  # noqa: B008
) -> AuthSessionResponse:
    settings = get_runtime_settings(request)
    user, sess, raw_token = register_user(
        db,
        email=payload.email,
        password=payload.password,
        display_name=payload.display_name,
        settings=settings,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
    )
    _set_session_cookie(response, raw_token, settings)
    return AuthSessionResponse(
        user=UserDTO.model_validate(user),
        session=UserSessionDTO.model_validate(sess),
        session_token=raw_token,
        email_verification_note=(
            "Email verification is not dispatched automatically (no email provider configured). "
            "Account email_verified remains false."
        ),
    )


@router.post("/login", response_model=AuthSessionResponse)
def post_login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),  # noqa: B008
) -> AuthSessionResponse:
    settings = get_runtime_settings(request)
    user, sess, raw_token = authenticate_user(
        db,
        email=payload.email,
        password=payload.password,
        settings=settings,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
    )
    _set_session_cookie(response, raw_token, settings)
    return AuthSessionResponse(
        user=UserDTO.model_validate(user),
        session=UserSessionDTO.model_validate(sess),
        session_token=raw_token,
    )


@router.post("/logout")
def post_logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),  # noqa: B008
    current: tuple[User, UserSession] = Depends(require_authenticated_user),  # noqa: B008
) -> dict[str, Any]:
    settings = get_runtime_settings(request)
    user, sess = current
    revoke_session(
        db,
        session_id=sess.id,
        actor=user,
        action="auth.logout",
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
    )
    _clear_session_cookie(response, settings)
    return {"status": "logged_out", "session_id": sess.id}


@router.get("/me", response_model=UserDTO)
def get_me(
    current: tuple[User, UserSession] = Depends(require_authenticated_user),  # noqa: B008
) -> UserDTO:
    user, _sess = current
    return UserDTO.model_validate(user)


@router.get("/sessions")
def get_my_sessions(
    db: Session = Depends(get_db),  # noqa: B008
    current: tuple[User, UserSession] = Depends(require_authenticated_user),  # noqa: B008
) -> dict[str, Any]:
    user, active_sess = current
    rows = list_user_sessions(db, user.id)
    return {
        "current_session_id": active_sess.id,
        "items": [UserSessionDTO.model_validate(s).model_dump() for s in rows],
    }


@router.post("/sessions/{session_id}/revoke")
def post_revoke_my_session(
    session_id: str,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    current: tuple[User, UserSession] = Depends(require_authenticated_user),  # noqa: B008
) -> dict[str, Any]:
    user, _active = current
    sess = revoke_session(
        db,
        session_id=session_id,
        actor=user,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
    )
    return {"session": UserSessionDTO.model_validate(sess).model_dump()}


@router.get("/google/start", response_model=OAuthStartResponse)
def get_google_oauth_start(
    request: Request,
    redirect_uri: str | None = Query(default=None),
    db: Session = Depends(get_db),  # noqa: B008
) -> OAuthStartResponse:
    settings = get_runtime_settings(request)
    auth_url, ttl_s = start_google_oauth(db, settings=settings, redirect_uri=redirect_uri)
    return OAuthStartResponse(authorization_url=auth_url, expires_in_seconds=ttl_s)


@router.get("/google/callback", response_model=AuthSessionResponse)
def get_google_oauth_callback(
    request: Request,
    response: Response,
    code: str = Query(..., min_length=1),
    state: str = Query(..., min_length=1),
    redirect_uri: str | None = Query(default=None),
    db: Session = Depends(get_db),  # noqa: B008
) -> AuthSessionResponse:
    settings = get_runtime_settings(request)
    user, sess, raw_token = handle_google_callback(
        db,
        code=code,
        state=state,
        settings=settings,
        redirect_uri=redirect_uri,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
    )
    _set_session_cookie(response, raw_token, settings)
    return AuthSessionResponse(
        user=UserDTO.model_validate(user),
        session=UserSessionDTO.model_validate(sess),
        session_token=raw_token,
    )
