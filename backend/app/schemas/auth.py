"""Pydantic v2 request/response schemas for authentication, sessions, RBAC, and audit logs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=10, max_length=256)
    display_name: str = Field(..., min_length=2, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=256)


class UserDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    display_name: str
    role: Literal["user", "admin", "demo"]
    is_active: bool
    email_verified: bool
    created_at: datetime
    updated_at: datetime
    last_login_at: datetime | None = None


class UserSessionDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: int
    created_at: datetime
    expires_at: datetime
    last_seen_at: datetime
    revoked_at: datetime | None = None
    user_agent: str | None = None
    ip_address: str | None = None


class AuthSessionResponse(BaseModel):
    user: UserDTO
    session: UserSessionDTO
    session_token: str
    token_type: str = "Bearer"
    email_verification_note: str | None = None


class OAuthStartResponse(BaseModel):
    authorization_url: str
    expires_in_seconds: int
    provider: str = "google"


class AdminUpdateStatusRequest(BaseModel):
    is_active: bool


class AdminUpdateRoleRequest(BaseModel):
    role: Literal["user", "admin"]


class AuditLogDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: int
    actor_user_id: int | None
    action: str
    target_type: str | None
    target_id: str | None
    outcome: Literal["success", "failure", "denied"]
    request_id: str | None
    ip_address: str | None
    user_agent: str | None
    metadata: dict[str, Any]
    created_at: datetime
