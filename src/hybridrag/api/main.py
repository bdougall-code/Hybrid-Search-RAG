"""
FastAPI application for HybridRAG.

Production-ready API with:
- Document ingestion
- Query endpoint
- Health checks
- Proper lifecycle management
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import tempfile
import time
from datetime import UTC, datetime
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

try:
    from openai import RateLimitError as OpenAIRateLimitError
except Exception:  # pragma: no cover - OpenAI is an optional dependency
    OpenAIRateLimitError = None

from .. import __version__
from ..config.settings import get_settings
from ..core.mongodb_client import (
    close_shared_client,
    get_database_from_settings,
    get_shared_client,
)
from ..core.rag import HybridRAG, create_hybridrag
from ..engine.exceptions import (
    RetrievalCapabilityError,
    RetrievalExecutionError,
    RetrievalValidationError,
)
from ..engine.security import (
    api_key_security_context,
    organization_header_security_context,
    reset_request_security_context,
    resolve_retrieval_security_context,
    scope_document_metadata,
    set_request_security_context,
)
from ..engine.utils import bson_to_jsonable
from ..ingestion.document_processor import create_document_processor
from .models import (
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    QueryStreamChunk,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

logger = logging.getLogger("hybridrag.api")


def _is_openai_rate_limit_error(exc: Exception) -> bool:
    """Return True when the exception is an OpenAI rate/billing limit error."""
    return OpenAIRateLimitError is not None and isinstance(exc, OpenAIRateLimitError)


QUERY_UI_HTML = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>HybridRAG Query UI</title>
    <style>
      body { font-family: system-ui, sans-serif; max-width: 860px; margin: 24px auto; padding: 0 12px; }
      textarea, input, select { width: 100%; padding: 8px; margin: 4px 0 12px; }
      button { padding: 8px 14px; cursor: pointer; }
      pre { white-space: pre-wrap; background: #f6f7f9; padding: 12px; border-radius: 6px; }
      .row { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 12px; }
      .status { margin: 10px 0; color: #555; }
      .error { color: #b00020; }
    </style>
  </head>
  <body>
    <h1>HybridRAG Query UI</h1>

    <label for="apiKey">X-API-Key (optional)</label>
    <input id="apiKey" placeholder="Needed only if HYBRIDRAG_API_KEY is set" />

    <label for="query">Query</label>
    <textarea id="query" rows="4" placeholder="Ask a question..."></textarea>

    <div class="row">
      <div>
        <label for="mode">Mode</label>
        <select id="mode">
          <option value="mix" selected>mix</option>
          <option value="hybrid">hybrid</option>
          <option value="vector">vector</option>
          <option value="keyword">keyword</option>
          <option value="naive">naive</option>
          <option value="local">local</option>
          <option value="global">global</option>
          <option value="bypass">bypass</option>
        </select>
      </div>
      <div>
        <label for="topK">Top K</label>
        <input id="topK" type="number" min="1" value="10" />
      </div>
      <div>
        <label for="rerankTopK">Rerank Top K</label>
        <input id="rerankTopK" type="number" min="1" value="10" />
      </div>
    </div>

    <button id="runBtn" type="button">Run Query</button>
    <hr />
    <h3>Upload Document</h3>
    <label for="docFile">File (.txt, .md, .pdf, .docx, .html)</label>
    <input id="docFile" type="file" accept=".txt,.md,.pdf,.docx,.html" />
    <label for="uploadDocId">Document ID (optional, enables update/upsert)</label>
    <input id="uploadDocId" placeholder="e.g. org-123:policy:abc" />
    <label for="uploadSourceHash">Source Hash (optional)</label>
    <input id="uploadSourceHash" placeholder="sha256 hash; auto-generated if blank" />
    <button id="uploadBtn" type="button">Upload & Ingest</button>
    <div id="status" class="status"></div>

    <h3>Answer</h3>
    <pre id="answer">(no result yet)</pre>

    <h3>Raw Response</h3>
    <pre id="raw">{}</pre>

    <script>
      const runBtn = document.getElementById('runBtn');
      const uploadBtn = document.getElementById('uploadBtn');
      const statusEl = document.getElementById('status');
      const answerEl = document.getElementById('answer');
      const rawEl = document.getElementById('raw');

      async function runQuery() {
        const query = document.getElementById('query').value.trim();
        if (!query) {
          statusEl.className = 'status error';
          statusEl.textContent = 'Please enter a query.';
          return;
        }

        const mode = document.getElementById('mode').value;
        const topK = Number(document.getElementById('topK').value || '10');
        const rerankTopK = Number(document.getElementById('rerankTopK').value || '10');
        const apiKey = document.getElementById('apiKey').value.trim();

        runBtn.disabled = true;
        statusEl.className = 'status';
        statusEl.textContent = 'Running query...';
        answerEl.textContent = 'Loading...';

        const headers = { 'Content-Type': 'application/json' };
        if (apiKey) {
          headers['X-API-Key'] = apiKey;
        }

        try {
          const response = await fetch('/v1/query', {
            method: 'POST',
            headers,
            body: JSON.stringify({
              query,
              mode,
              top_k: topK,
              rerank_top_k: rerankTopK,
              rerank_strategy: 'external',
              fusion_strategy: 'score',
              include_context: false,
              include_references: true,
            }),
          });

          const payload = await response.json();
          rawEl.textContent = JSON.stringify(payload, null, 2);

          if (!response.ok) {
            const detail = payload?.detail;
            const message =
              typeof detail === 'string'
                ? detail
                : JSON.stringify(detail ?? payload);
            throw new Error(message);
          }

          answerEl.textContent = payload.answer ?? '(no answer returned)';
          statusEl.textContent = 'Done';
        } catch (error) {
          answerEl.textContent = '(request failed)';
          statusEl.className = 'status error';
          statusEl.textContent = `Error: ${error.message}`;
        } finally {
          runBtn.disabled = false;
        }
      }


      async function uploadDocument() {
        const apiKey = document.getElementById('apiKey').value.trim();
        const uploadDocId = document.getElementById('uploadDocId').value.trim();
        const uploadSourceHash = document.getElementById('uploadSourceHash').value.trim();
        const fileInput = document.getElementById('docFile');
        const selectedFile = fileInput.files?.[0];

        if (!selectedFile) {
          statusEl.className = 'status error';
          statusEl.textContent = 'Please choose a file to upload.';
          return;
        }

        uploadBtn.disabled = true;
        statusEl.className = 'status';
        statusEl.textContent = 'Uploading and ingesting document...';

        const headers = {};
        if (apiKey) {
          headers['X-API-Key'] = apiKey;
        }

        const formData = new FormData();
        formData.append('file', selectedFile);
        if (uploadDocId) {
          formData.append('doc_id', uploadDocId);
        }
        if (uploadSourceHash) {
          formData.append('source_hash', uploadSourceHash);
        }

        try {
          const response = await fetch('/v1/ingest/file', {
            method: 'POST',
            headers,
            body: formData,
          });

          const payload = await response.json();
          rawEl.textContent = JSON.stringify(payload, null, 2);

          if (!response.ok) {
            const detail = payload?.detail;
            const message =
              typeof detail === 'string'
                ? detail
                : JSON.stringify(detail ?? payload);
            throw new Error(message);
          }

          answerEl.textContent = payload.message ?? 'Document ingested.';
          statusEl.textContent = 'Ingestion complete.';
        } catch (error) {
          statusEl.className = 'status error';
          statusEl.textContent = `Error: ${error.message}`;
        } finally {
          uploadBtn.disabled = false;
        }
      }
      runBtn.addEventListener('click', runQuery);
      uploadBtn.addEventListener('click', uploadDocument);
    </script>
  </body>
</html>
"""

# Global RAG instance
_rag: HybridRAG | None = None
_rate_limit_state: dict[str, list[float]] = {}


def _iter_exception_chain(error: Exception) -> list[Exception]:
    chain: list[Exception] = []
    current: Exception | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _is_mongodb_search_backend_unavailable(error: Exception) -> bool:
    phrases = (
        "mongot unix socket missing",
        "error connecting to localhost:28000",
        "connection refused",
    )
    for item in _iter_exception_chain(error):
        details = getattr(item, "details", None)
        if isinstance(details, dict) and details.get("code") == 65332:
            return True
        message = str(item).lower()
        if "65332" in message:
            return True
        if any(phrase in message for phrase in phrases):
            return True
    return False


def _retrieval_http_exception(error: Exception) -> HTTPException:
    if isinstance(error, RetrievalValidationError):
        return HTTPException(
            status_code=400,
            detail={
                "code": "retrieval_validation_error",
                "message": str(error),
            },
        )

    if _is_mongodb_search_backend_unavailable(error):
        return HTTPException(
            status_code=503,
            detail={
                "code": "mongodb_search_backend_unavailable",
                "message": (
                    "MongoDB Search backend is unavailable (mongot). "
                    "Wait for Atlas search services to recover, then retry."
                ),
            },
        )

    if isinstance(error, RetrievalCapabilityError):
        return HTTPException(
            status_code=422,
            detail={
                "code": "retrieval_capability_error",
                "message": str(error),
            },
        )

    return HTTPException(
        status_code=502,
        detail={
            "code": "retrieval_execution_error",
            "message": "Retrieval backend failed",
        },
    )


def _get_api_key() -> str | None:
    return os.environ.get("HYBRIDRAG_API_KEY")


def _get_env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_rate_limit_per_window() -> int:
    return _get_env_int("HYBRIDRAG_RATE_LIMIT_PER_WINDOW", 0)


def _get_rate_limit_window_seconds() -> int:
    return _get_env_int("HYBRIDRAG_RATE_LIMIT_WINDOW_SECONDS", 60)


def _workspace_collection_name(workspace: str, collection: str) -> str:
    workspace_name = workspace.strip()
    collection_name = collection.strip()
    if workspace_name:
        return f"{workspace_name}_{collection_name}"
    return collection_name


def _header_value_or_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


async def _write_query_audit_entry(
    *,
    question: str,
    answer: str,
    mode: str,
    is_stream: bool,
    organization_id: str | None,
    organization_name: str | None,
    user_id: str | None,
    user_name: str | None,
    user_email: str | None,
) -> None:
    settings = get_settings()
    if not settings.enable_query_audit_log:
        return

    try:
        now = datetime.now(UTC)
        client = get_shared_client(settings)
        database = get_database_from_settings(client, settings)
        collection_name = _workspace_collection_name(
            settings.mongodb_workspace,
            settings.query_audit_collection,
        )
        payload = {
            "event_type": "query_audit",
            "organization_id": organization_id,
            "organization_name": organization_name,
            "userId": user_id,
            "user_id": user_id,
            "userName": user_name,
            "user_name": user_name,
            "userEmail": user_email,
            "user_email": user_email,
            "question": question,
            "answer": answer,
            "mode": mode,
            "stream": is_stream,
            "timestamp": now,
            "requestTimestamp": now,
            "request_timestamp": now,
            "date": now.date().isoformat(),
            "requestDate": now.date().isoformat(),
            "request_date": now.date().isoformat(),
            "time": now.time().isoformat(),
        }
        await database[collection_name].insert_one(payload)
    except Exception as exc:
        logger.warning("Query audit logging failed: %s", exc)


async def guard_request(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    x_organisation_id: Annotated[
        str | None,
        Header(alias="X-Organisation-Id"),
    ] = None,
    x_organization_id: Annotated[
        str | None,
        Header(alias="X-Organization-Id"),
    ] = None,
) -> AsyncGenerator[None, None]:
    """Optional auth and rate-limit seam for the public reference API."""
    required_api_key = _get_api_key()
    if required_api_key and x_api_key != required_api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-API-Key",
        )

    rate_limit = _get_rate_limit_per_window()
    if rate_limit > 0:
        window_seconds = _get_rate_limit_window_seconds()
        client_host = request.client.host if request.client else "unknown"
        now = time.time()
        recent_requests = _rate_limit_state.setdefault(client_host, [])
        cutoff = now - window_seconds
        recent_requests[:] = [stamp for stamp in recent_requests if stamp >= cutoff]

        if len(recent_requests) >= rate_limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for this API instance",
            )

        recent_requests.append(now)

    try:
        org_id = x_organisation_id or x_organization_id
        security_context = resolve_retrieval_security_context(
            api_key_security_context(x_api_key),
            organization_header_security_context(org_id),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from None

    context_token = set_request_security_context(security_context)
    try:
        yield
    finally:
        reset_request_security_context(context_token)


async def guard_operator_request(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Require a configured API key for detailed operational diagnostics."""
    required_api_key = os.environ.get("HYBRIDRAG_OPERATOR_API_KEY")
    if not required_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Operational diagnostics require HYBRIDRAG_OPERATOR_API_KEY",
        )
    if x_api_key is None or not secrets.compare_digest(x_api_key, required_api_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing operator X-API-Key",
        )


def get_rag() -> HybridRAG:
    """Get the initialized RAG instance."""
    if _rag is None:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized",
        )
    return _rag


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager.

    The RAG system is initialized at startup when possible. If MongoDB or API
    keys are not configured yet, the app still boots in degraded mode so /health
    and /docs remain reachable with an actionable message.
    """
    global _rag

    # Startup: Initialize HybridRAG (degrade gracefully if not configured)
    try:
        _rag = await create_hybridrag(auto_initialize=True)
    except Exception as exc:
        logger.warning(
            "RAG system not initialized at startup: %s. "
            "Configure MONGODB_URI and API keys in .env, then restart. "
            "API is running in degraded mode (/health reports 'degraded').",
            exc,
        )
        _rag = None

    yield

    # Shutdown: Cleanup
    _rag = None
    close_shared_client()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="HybridRAG API",
        description="State-of-the-art RAG system with MongoDB + Voyage AI",
        version=__version__,
        lifespan=lifespan,
    )

    # CORS middleware - configure allowed origins from environment
    # Default to localhost for development; set CORS_ORIGINS in production
    cors_origins = os.environ.get(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:8000"
    )
    allowed_origins = [
        origin.strip() for origin in cors_origins.split(",") if origin.strip()
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "X-API-Key",
            "X-Organisation-Id",
            "X-Organization-Id",
            "X-Organisation-Name",
            "X-Organization-Name",
            "X-User-Id",
            "X-User-Name",
            "X-User-Email",
        ],
    )

    # Register routes
    register_routes(app)

    return app


def register_routes(app: FastAPI) -> None:
    """Register all API routes."""


    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    async def query_ui() -> HTMLResponse:
        """Serve a lightweight localhost query UI."""
        return HTMLResponse(content=QUERY_UI_HTML)

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["health"],
    )
    async def health_check() -> HealthResponse:
        """Check system health."""
        components: dict[str, str] = {"api": "healthy"}

        try:
            rag = get_rag()
            status = await rag.get_status()
            components["rag"] = "healthy" if status["initialized"] else "unhealthy"
            components["mongodb"] = "healthy"
        except Exception:
            components["rag"] = "unhealthy"
            components["mongodb"] = "unknown"

        overall = (
            "healthy"
            if all(v == "healthy" for v in components.values())
            else "degraded"
        )

        return HealthResponse(
            status=overall,
            components=components,
            version=__version__,
        )

    @app.get("/ready", tags=["health"])
    async def readiness_check() -> dict:
        """Kubernetes readiness probe."""
        try:
            get_rag()
            return {"ready": True}
        except HTTPException:
            return {"ready": False}

    @app.post(
        "/v1/ingest",
        response_model=IngestResponse,
        dependencies=[Depends(guard_request)],
        responses={
            400: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["documents"],
    )
    async def ingest_documents(request: IngestRequest) -> IngestResponse:
        """
        Ingest documents into the RAG system.

        Upsert behavior when `ids` are provided:
        1. If ID does not exist -> insert
        2. If ID exists and `source_hash` is unchanged -> skip (idempotent)
        3. If ID exists and `source_hash` changed -> delete + re-ingest
        """
        rag = get_rag()

        # Validate IDs if provided
        if request.ids and len(request.ids) != len(request.documents):
            raise HTTPException(
                status_code=400,
                detail="IDs list must match documents list length",
            )

        scoped_metadata = scope_document_metadata(
            request.metadata,
            len(request.documents),
        )

        if not request.ids:
            try:
                await rag.insert(
                    documents=request.documents,
                    metadata=scoped_metadata,
                )

                return IngestResponse(
                    status="success",
                    documents_processed=len(request.documents),
                    inserted=len(request.documents),
                    message=f"Successfully ingested {len(request.documents)} documents",
                )
            except Exception as e:
                logger.error(f"Ingestion error: {e}", exc_info=True)
                raise HTTPException(
                    status_code=500,
                    detail="Internal server error during ingestion",
                ) from None

        inserted = 0
        updated = 0
        unchanged = 0
        failed = 0
        failure_messages: list[str] = []

        for doc, doc_id, document_metadata in zip(
            request.documents,
            request.ids,
            scoped_metadata,
            strict=True,
        ):
            metadata_obj = dict(document_metadata)
            incoming_hash = metadata_obj.get("source_hash")
            if not isinstance(incoming_hash, str) or not incoming_hash.strip():
                incoming_hash = hashlib.sha256(doc.encode("utf-8")).hexdigest()
                metadata_obj["source_hash"] = incoming_hash
            else:
                incoming_hash = incoming_hash.strip()
                metadata_obj["source_hash"] = incoming_hash

            try:
                existing = await rag.get_document_status(doc_id)

                if existing is None:
                    await rag.insert(
                        documents=[doc],
                        ids=[doc_id],
                        metadata=[metadata_obj],
                    )
                    inserted += 1
                    continue

                existing_metadata = existing.get("metadata")
                existing_hash = (
                    existing_metadata.get("source_hash")
                    if isinstance(existing_metadata, dict)
                    else None
                )

                if isinstance(existing_hash, str) and existing_hash == incoming_hash:
                    unchanged += 1
                    continue

                await rag.delete_document(doc_id)
                await rag.insert(
                    documents=[doc],
                    ids=[doc_id],
                    metadata=[metadata_obj],
                )
                updated += 1

            except PermissionError:
                failed += 1
                failure_messages.append(
                    f"{doc_id}: document is not accessible for this tenant"
                )
            except Exception as e:
                logger.error(
                    "Per-document ingestion upsert failed for doc_id=%s: %s",
                    doc_id,
                    e,
                    exc_info=True,
                )
                failed += 1
                failure_messages.append(f"{doc_id}: ingestion failed")

        status_value = "success"
        if failed > 0 and (inserted > 0 or updated > 0 or unchanged > 0):
            status_value = "partial"
        elif failed > 0:
            status_value = "failed"

        message = (
            f"Ingestion complete: inserted={inserted}, updated={updated}, "
            f"unchanged={unchanged}, failed={failed}"
        )
        if failure_messages:
            message = f"{message}. Errors: {'; '.join(failure_messages[:5])}"

        return IngestResponse(
            status=status_value,
            documents_processed=len(request.documents),
            inserted=inserted,
            updated=updated,
            unchanged=unchanged,
            failed=failed,
            message=message,
        )

    @app.post(
        "/v1/ingest/file",
        response_model=IngestResponse,
        dependencies=[Depends(guard_request)],
        responses={
            400: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["documents"],
    )
    async def ingest_document_file(
        file: UploadFile = File(...),
        doc_id: str | None = Form(default=None),
        source_hash: str | None = Form(default=None),
    ) -> IngestResponse:
        """Upload and ingest a single document file via multipart/form-data.

        If ``doc_id`` is supplied, ingestion uses upsert semantics with ``source_hash``:
        - unchanged hash => skip
        - changed hash => delete old + re-ingest
        - missing hash => generated from extracted document content
        """
        rag = get_rag()

        filename = file.filename or "uploaded_document"
        suffix = os.path.splitext(filename)[1].lower()
        allowed_suffixes = {".txt", ".md", ".pdf", ".docx", ".html"}

        if suffix and suffix not in allowed_suffixes:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported file type. Supported extensions: "
                    ".txt, .md, .pdf, .docx, .html"
                ),
            )

        temp_path: str | None = None
        try:
            payload = await file.read()
            if not payload:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty",
                )

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix or ".txt",
            ) as tmp:
                tmp.write(payload)
                temp_path = tmp.name

            cleaned_doc_id = doc_id.strip() if isinstance(doc_id, str) else ""
            if cleaned_doc_id:
                processor = create_document_processor(enable_audio=False)
                processed = processor.process_file(temp_path)
                document_text = processed.content

                incoming_hash = (
                    source_hash.strip()
                    if isinstance(source_hash, str) and source_hash.strip()
                    else hashlib.sha256(document_text.encode("utf-8")).hexdigest()
                )

                metadata_obj: dict[str, Any] = dict(processed.metadata or {})
                metadata_obj["source_hash"] = incoming_hash
                metadata_obj["source_filename"] = filename

                scoped_metadata = scope_document_metadata([metadata_obj], 1)
                existing = await rag.get_document_status(cleaned_doc_id)
                existing_metadata = existing.get("metadata") if existing else None
                existing_hash = (
                    existing_metadata.get("source_hash")
                    if isinstance(existing_metadata, dict)
                    else None
                )

                if isinstance(existing_hash, str) and existing_hash == incoming_hash:
                    return IngestResponse(
                        status="success",
                        documents_processed=1,
                        inserted=0,
                        updated=0,
                        unchanged=1,
                        failed=0,
                        message=(
                            f"Document '{cleaned_doc_id}' unchanged "
                            f"(matching source_hash)"
                        ),
                    )

                if existing is not None:
                    await rag.delete_document(cleaned_doc_id)
                    updated = 1
                    inserted = 0
                    unchanged = 0
                    action_text = "updated"
                else:
                    updated = 0
                    inserted = 1
                    unchanged = 0
                    action_text = "ingested"

                await rag.insert(
                    documents=[document_text],
                    ids=[cleaned_doc_id],
                    metadata=scoped_metadata,
                )

                return IngestResponse(
                    status="success",
                    documents_processed=1,
                    inserted=inserted,
                    updated=updated,
                    unchanged=unchanged,
                    failed=0,
                    message=(
                        f"Successfully {action_text} '{cleaned_doc_id}' "
                        f"from '{filename}'"
                    ),
                )

            result = await rag.ingest_file(temp_path)
            if not result.success:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "code": "ingestion_failed",
                        "message": "File ingestion failed",
                        "errors": result.errors,
                    },
                )

            return IngestResponse(
                status="success",
                documents_processed=1,
                inserted=1,
                message=(
                    f"Successfully ingested '{filename}' "
                    f"({result.chunks_created} chunks)"
                ),
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"File ingestion error: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal server error during file ingestion",
            ) from None
        finally:
            await file.close()
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    logger.warning(
                        "Temporary upload file cleanup failed: %s", temp_path
                    )

    @app.post(
        "/v1/query",
        response_model=QueryResponse,
        dependencies=[Depends(guard_request)],
        responses={
            400: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["query"],
    )
    async def query(
        request: QueryRequest,
        x_organisation_id: Annotated[
            str | None,
            Header(alias="X-Organisation-Id"),
        ] = None,
        x_organization_id: Annotated[
            str | None,
            Header(alias="X-Organization-Id"),
        ] = None,
        x_organisation_name: Annotated[
            str | None,
            Header(alias="X-Organisation-Name"),
        ] = None,
        x_organization_name: Annotated[
            str | None,
            Header(alias="X-Organization-Name"),
        ] = None,
        x_user_name: Annotated[
            str | None,
            Header(alias="X-User-Name"),
        ] = None,
        x_user_id: Annotated[
            str | None,
            Header(alias="X-User-Id"),
        ] = None,
        x_user_email: Annotated[
            str | None,
            Header(alias="X-User-Email"),
        ] = None,
    ) -> QueryResponse:
        """
        Query the RAG system.

        Query modes:
        - **local**: Entity-focused retrieval via graph neighbors
        - **global**: Community-level summaries
        - **hybrid**: Combines local + global
        - **naive**: Direct vector search without graph
        - **mix**: All modes combined (recommended)
        - **bypass**: Skip retrieval, direct LLM
        """
        rag = get_rag()
        organization_id = _header_value_or_none(x_organisation_id) or _header_value_or_none(
            x_organization_id
        )
        organization_name = _header_value_or_none(
            x_organisation_name
        ) or _header_value_or_none(x_organization_name)
        user_id = _header_value_or_none(x_user_id)
        user_name = _header_value_or_none(x_user_name)
        user_email = _header_value_or_none(x_user_email)

        if request.stream:
            raise HTTPException(
                status_code=400,
                detail="Use /v1/query/stream when stream=true",
            )

        try:
            if request.include_context or request.include_references:
                result = await rag.query_with_sources(
                    query=request.query,
                    mode=request.mode,
                    top_k=request.top_k,
                    rerank_top_k=request.rerank_top_k,
                    enable_rerank=request.enable_rerank,
                    filter_config=request.filter_config,
                    fusion_strategy=request.fusion_strategy,
                    vector_search_mode=request.vector_search_mode,
                    rerank_strategy=request.rerank_strategy,
                    native_rerank_model=request.native_rerank_model,
                )
                await _write_query_audit_entry(
                    question=request.query,
                    answer=result["answer"],
                    mode=request.mode,
                    is_stream=False,
                    organization_id=organization_id,
                    organization_name=organization_name,
                    user_id=user_id,
                    user_name=user_name,
                    user_email=user_email,
                )
                return QueryResponse(
                    answer=result["answer"],
                    searchMode=result.get("searchMode"),
                    logId=result.get("logId"),
                    answerSourceLabels=result.get("answerSourceLabels", []),
                    results=result.get("results", []),
                    context=result["context"] if request.include_context else None,
                    references=(
                        result.get("references", [])
                        if request.include_references
                        else []
                    ),
                    metadata={
                        "mode": result["mode"],
                        "top_k": request.top_k,
                        "rerank_top_k": request.rerank_top_k,
                        **result.get("metadata", {}),
                    },
                )
            else:
                retrieval_options: dict[str, Any] = {}
                if request.filter_config is not None:
                    retrieval_options["filter_config"] = request.filter_config
                if request.fusion_strategy is not None:
                    retrieval_options["fusion_strategy"] = request.fusion_strategy
                retrieval_options["vector_search_mode"] = request.vector_search_mode
                retrieval_options["rerank_strategy"] = request.rerank_strategy
                retrieval_options["native_rerank_model"] = request.native_rerank_model
                answer = await rag.query(
                    query=request.query,
                    mode=request.mode,
                    top_k=request.top_k,
                    rerank_top_k=request.rerank_top_k,
                    enable_rerank=request.enable_rerank,
                    **retrieval_options,
                )
                if not isinstance(answer, str):
                    raise ValueError(
                        "Non-streaming endpoint received a streaming response"
                    )
                await _write_query_audit_entry(
                    question=request.query,
                    answer=answer,
                    mode=request.mode,
                    is_stream=False,
                    organization_id=organization_id,
                    organization_name=organization_name,
                    user_id=user_id,
                    user_name=user_name,
                    user_email=user_email,
                )
                return QueryResponse(
                    answer=answer,
                    references=[],
                    metadata={
                        "mode": request.mode,
                        "top_k": request.top_k,
                        "rerank_top_k": request.rerank_top_k,
                    },
                )
        except (RetrievalCapabilityError, RetrievalExecutionError) as e:
            raise _retrieval_http_exception(e) from None
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        except Exception as e:
            if _is_mongodb_search_backend_unavailable(e):
                raise _retrieval_http_exception(e) from None
            if _is_openai_rate_limit_error(e):
                logger.warning("OpenAI quota/rate-limit during query: %s", e)
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "OpenAI request failed due to rate limit or exhausted billing credits. "
                        "Add credits at platform.openai.com or switch LLM_PROVIDER in .env."
                    ),
                ) from None
            # M34: Do not leak internal exception details to API callers
            logger.error(f"Query error: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal server error during query",
            ) from None

    @app.post(
        "/v1/query/stream",
        dependencies=[Depends(guard_request)],
        tags=["query"],
        responses={
            200: {
                "description": "NDJSON stream of metadata followed by answer chunks",
                "content": {
                    "application/x-ndjson": {
                        "schema": QueryStreamChunk.model_json_schema()
                    }
                },
            },
            429: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def stream_query(
        request: QueryRequest,
        x_organisation_id: Annotated[
            str | None,
            Header(alias="X-Organisation-Id"),
        ] = None,
        x_organization_id: Annotated[
            str | None,
            Header(alias="X-Organization-Id"),
        ] = None,
        x_organisation_name: Annotated[
            str | None,
            Header(alias="X-Organisation-Name"),
        ] = None,
        x_organization_name: Annotated[
            str | None,
            Header(alias="X-Organization-Name"),
        ] = None,
        x_user_name: Annotated[
            str | None,
            Header(alias="X-User-Name"),
        ] = None,
        x_user_id: Annotated[
            str | None,
            Header(alias="X-User-Id"),
        ] = None,
        x_user_email: Annotated[
            str | None,
            Header(alias="X-User-Email"),
        ] = None,
    ) -> StreamingResponse:
        """Stream a query response as NDJSON with metadata first."""
        rag = get_rag()
        organization_id = _header_value_or_none(x_organisation_id) or _header_value_or_none(
            x_organization_id
        )
        organization_name = _header_value_or_none(
            x_organisation_name
        ) or _header_value_or_none(x_organization_name)
        user_id = _header_value_or_none(x_user_id)
        user_name = _header_value_or_none(x_user_name)
        user_email = _header_value_or_none(x_user_email)

        try:
            result = await rag.stream_query(
                query=request.query,
                mode=request.mode,
                top_k=request.top_k,
                rerank_top_k=request.rerank_top_k,
                enable_rerank=request.enable_rerank,
                include_context=request.include_context,
                include_references=request.include_references,
                filter_config=request.filter_config,
                fusion_strategy=request.fusion_strategy,
                vector_search_mode=request.vector_search_mode,
                rerank_strategy=request.rerank_strategy,
                native_rerank_model=request.native_rerank_model,
            )
        except (RetrievalCapabilityError, RetrievalExecutionError) as e:
            raise _retrieval_http_exception(e) from None
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        except Exception as e:
            if _is_mongodb_search_backend_unavailable(e):
                raise _retrieval_http_exception(e) from None
            if _is_openai_rate_limit_error(e):
                logger.warning("OpenAI quota/rate-limit during stream query: %s", e)
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "OpenAI request failed due to rate limit or exhausted billing credits. "
                        "Add credits at platform.openai.com or switch LLM_PROVIDER in .env."
                    ),
                ) from None
            logger.error(f"Streaming query error: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal server error during streaming query",
            ) from None

        async def stream_generator():
            envelope: dict[str, Any] = {
                "metadata": {
                    "mode": result["mode"],
                    "top_k": request.top_k,
                    "rerank_top_k": request.rerank_top_k,
                    **result.get("metadata", {}),
                },
                "searchMode": result.get("searchMode"),
                "logId": result.get("logId"),
                "answerSourceLabels": result.get("answerSourceLabels", []),
                "results": result.get("results", []),
            }
            if request.include_context:
                envelope["context"] = result.get("context")
            if request.include_references:
                envelope["references"] = result.get("references", [])
            yield json.dumps(bson_to_jsonable(envelope)) + "\n"

            answer_chunks: list[str] = []
            try:
                async for chunk in result["response_iterator"]:
                    if chunk:
                        answer_chunks.append(str(chunk))
                        yield json.dumps({"answer": chunk}) + "\n"
            except Exception as e:
                logger.error(f"Streaming response failure: {e}", exc_info=True)
                yield json.dumps({"error": "Streaming response interrupted"}) + "\n"
            finally:
                await _write_query_audit_entry(
                    question=request.query,
                    answer="".join(answer_chunks),
                    mode=request.mode,
                    is_stream=True,
                    organization_id=organization_id,
                    organization_name=organization_name,
                    user_id=user_id,
                    user_name=user_name,
                    user_email=user_email,
                )

        return StreamingResponse(
            stream_generator(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post(
        "/v1/query/explain",
        dependencies=[Depends(guard_operator_request)],
        tags=["query"],
    )
    async def explain_query(request: QueryRequest) -> dict[str, Any]:
        """Execute a redacted MongoDB explanation for the effective pipeline."""
        rag = get_rag()
        options: dict[str, Any] = {}
        if request.filter_config is not None:
            options["filter_config"] = request.filter_config
        if request.fusion_strategy is not None:
            options["fusion_strategy"] = request.fusion_strategy
        options["vector_search_mode"] = request.vector_search_mode
        options["rerank_strategy"] = request.rerank_strategy
        options["native_rerank_model"] = request.native_rerank_model
        options["enable_rerank"] = request.enable_rerank
        try:
            return bson_to_jsonable(
                await rag.explain_query(
                    request.query,
                    mode=request.mode,
                    top_k=request.top_k,
                    **options,
                )
            )
        except (RetrievalCapabilityError, RetrievalExecutionError) as exc:
            raise _retrieval_http_exception(exc) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            if _is_mongodb_search_backend_unavailable(exc):
                raise _retrieval_http_exception(exc) from None
            logger.error(f"Query explain error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal server error during query explanation",
            ) from None

    @app.get(
        "/v1/search-indexes",
        dependencies=[Depends(guard_operator_request)],
        tags=["diagnostics"],
    )
    async def list_search_indexes() -> list[dict[str, Any]]:
        """Return stable search-index readiness records."""
        try:
            return bson_to_jsonable(await get_rag().list_search_indexes())
        except Exception as exc:
            logger.error(f"Search index status error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal server error while reading search indexes",
            ) from None

    @app.get(
        "/v1/search-indexes/sync",
        dependencies=[Depends(guard_operator_request)],
        tags=["diagnostics"],
    )
    async def verify_index_sync(
        timeout_seconds: float = 60,
        poll_interval_seconds: float = 2,
    ) -> dict[str, Any]:
        """Functional probe: confirm seeded documents are queryable.

        Fires minimal ``$vectorSearch`` and ``$search`` probes to verify
        that Atlas Search indexes have ingested recently-seeded documents.
        ``queryable=True`` alone is insufficient because Atlas Search is
        eventually consistent.
        """
        # Clamp timeout to prevent unbounded long-running HTTP requests
        max_api_timeout = 300.0  # 5 minutes
        timeout_seconds = min(timeout_seconds, max_api_timeout)
        try:
            result = await get_rag().verify_index_sync(
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
            return bson_to_jsonable(result)
        except Exception as exc:
            logger.error(f"Index sync probe error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal server error during index sync probe",
            ) from None

    @app.delete(
        "/v1/documents/{doc_id}",
        dependencies=[Depends(guard_request)],
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["documents"],
    )
    async def delete_document(doc_id: str) -> dict:
        """Delete a document from the RAG system."""
        cleaned_doc_id = doc_id.strip() if isinstance(doc_id, str) else ""
        if not cleaned_doc_id:
            raise HTTPException(
                status_code=400, detail="Invalid document ID format"
            ) from None

        rag = get_rag()
        organization_id = _header_value_or_none(x_organisation_id) or _header_value_or_none(
            x_organization_id
        )
        organization_name = _header_value_or_none(
            x_organisation_name
        ) or _header_value_or_none(x_organization_name)
        user_name = _header_value_or_none(x_user_name)

        try:
            await rag.delete_document(cleaned_doc_id)
            return {"status": "deleted", "doc_id": cleaned_doc_id}
        except PermissionError:
            raise HTTPException(status_code=404, detail="Document not found") from None
        except Exception as e:
            # M34: Do not leak internal exception details to API callers
            logger.error(
                f"Delete error for doc_id={cleaned_doc_id}: {e}",
                exc_info=True,
            )
            raise HTTPException(
                status_code=500,
                detail="Internal server error during document deletion",
            ) from None

    @app.get("/v1/status", tags=["system"])
    async def get_status() -> dict:
        """Get system status and configuration."""
        rag = get_rag()
        return await rag.get_status()


# Create default app instance
app = create_app()
