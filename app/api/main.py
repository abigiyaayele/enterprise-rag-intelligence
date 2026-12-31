"""The FastAPI application. Start it with ``uvicorn app.api.main:app``."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.api.routes import health_router, router
from app.api.services import Services, build_services
from app.core.config import get_settings
from app.core.errors import (
    DocumentParseError,
    DuplicateDocumentError,
    LanguageModelError,
    NotFoundError,
    RagError,
    UnsupportedFileError,
)
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)

_STATUS_CODES: dict[type[RagError], int] = {
    NotFoundError: 404,
    DuplicateDocumentError: 409,
    UnsupportedFileError: 415,
    DocumentParseError: 422,
    LanguageModelError: 503,
}


def _default_services() -> Services:
    settings = get_settings()
    configure_logging(settings.log_level)
    return build_services(settings)


def create_app(services_factory: Callable[[], Services] = _default_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = await run_in_threadpool(services_factory)
        yield
        app.state.services.pool.close()

    app = FastAPI(
        title="Enterprise RAG Intelligence",
        version="0.1.0",
        description="Ask questions about company documents and get answers with sources.",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(router)

    @app.exception_handler(RagError)
    def handle_rag_error(_: Request, exc: RagError) -> JSONResponse:
        status_code = _STATUS_CODES.get(type(exc), 500)
        if status_code >= 500:
            logger.warning("request failed: %s", exc)
        content = {"detail": str(exc)}
        if isinstance(exc, DuplicateDocumentError):
            content["existing_id"] = exc.existing_id
        return JSONResponse(content, status_code=status_code)

    return app


app = create_app()
