"""FastAPI application factory, lifespan model loading, middleware, and error handlers."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.v1.router import api_v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import AppError, build_error_envelope
from backend.app.core.logging import configure_logging, request_id_var
from backend.app.db.session import init_db_runtime
from backend.app.services.model_loader import ModelManager

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    model_manager: ModelManager | None = None,
    init_db: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        if init_db:
            init_db_runtime(cfg.database_url, echo=cfg.sql_echo, settings=cfg)
        if model_manager is not None:
            app.state.model_manager = model_manager
        else:
            mgr = ModelManager()
            if cfg.load_models_on_startup:
                mgr.load_from_settings(cfg)
            app.state.model_manager = mgr
        logger.info("FastAPI startup complete", extra={"event": "app_startup"})
        yield
        logger.info("FastAPI shutdown complete", extra={"event": "app_shutdown"})

    docs_enabled = cfg.effective_enable_api_docs
    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    app.state.settings = cfg
    app.state.model_manager = model_manager or ModelManager()

    allowed_hosts = cfg.allowed_hosts_list
    if allowed_hosts and "*" not in allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    allow_creds = "*" not in cfg.cors_origins_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=allow_creds,
        allow_methods=list(cfg.cors_allow_methods),
        allow_headers=list(cfg.cors_allow_headers),
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: Any) -> Any:
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid4().hex[:12]}"
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            response.headers["X-Request-ID"] = req_id
            if cfg.security_headers_enabled:
                response.headers.setdefault("X-Content-Type-Options", "nosniff")
                response.headers.setdefault("X-Frame-Options", "DENY")
                response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
                response.headers.setdefault(
                    "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
                )
                if cfg.hsts_enabled:
                    response.headers.setdefault(
                        "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
                    )
                if request.url.path.startswith(
                    ("/api/v1/auth", "/api/v1/admin", "/api/v1/assistant")
                ):
                    response.headers.setdefault("Cache-Control", "no-store")
            logger.info(
                "HTTP request completed",
                extra={
                    "event": "http_request",
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round(elapsed_ms, 2),
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_envelope(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=build_error_envelope(
                "request_validation_error",
                "Request payload failed validation.",
                {"errors": exc.errors()},
            ),
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_envelope(f"http_{exc.status_code}", str(exc.detail)),
        )

    @app.exception_handler(SQLAlchemyError)
    async def sqlalchemy_error_handler(_request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.exception("Database error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=build_error_envelope(
                "database_error",
                "A database error occurred while processing the request.",
            ),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_envelope(
                "internal_server_error",
                "An unexpected internal error occurred.",
            ),
        )

    app.include_router(api_v1_router, prefix=cfg.api_v1_prefix)
    return app


app = create_app()
