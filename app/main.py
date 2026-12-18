"""Secure RAG Knowledge Base API.

Save links, notes and documents; ask questions answered only from your own
sources, with citations. Security is a feature, not an afterthought:
per-user isolation on every query, hashed passwords, signed expiring
tokens, ingest-time PII/secret redaction, prompt-injection screening,
rate limiting, audit logging and structured errors.
"""
import json
import uuid

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import db, rag
from .config import settings
from .ratelimit import RateLimiter
from .redaction import redact
from .security import create_token, decode_token, hash_password, verify_password

app = FastAPI(
    title="Secure RAG Knowledge Base",
    version="1.0.0",
    description="Per-user knowledge base with grounded, cited Q&A and layered AI security.",
)
limiter = RateLimiter()


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def error_body(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


@app.exception_handler(ApiError)
async def api_error_handler(_: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status, content=error_body(exc.code, exc.message))


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=error_body("validation_error", "Request body failed validation."),
    )


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    key = request.headers.get("authorization", "")[-16:] or (
        request.client.host if request.client else "unknown"
    )
    allowed, retry_after = limiter.allow(key)
    if not allowed:
        return JSONResponse(
            status_code=429,
            content=error_body("rate_limited", "Too many requests. Slow down."),
            headers={"Retry-After": str(retry_after)},
        )
    response = await call_next(request)
    response.headers["X-Request-Id"] = uuid.uuid4().hex
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=256)


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1)
    source_url: str | None = Field(default=None, max_length=2000)
    content_type: str = Field(default="text", pattern="^(text|markdown|link_note|pdf_text)$")


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


def current_user(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise ApiError(401, "unauthorized", "Missing bearer token.")
    payload = decode_token(authorization.split(" ", 1)[1].strip())
    if not payload:
        raise ApiError(401, "unauthorized", "Invalid or expired token.")
    return {"id": int(payload["sub"]), "email": payload["email"]}


@app.get("/health")
def health():
    db.connect()
    return {"status": "ok", "mode": "llm" if settings.llm_api_key else "local-extractive"}


@app.post("/auth/register", status_code=201)
def register(body: Credentials):
    email = body.email.strip().lower()
    if "@" not in email:
        raise ApiError(422, "validation_error", "Email address is not valid.")
    if db.get_user_by_email(email):
        raise ApiError(409, "email_taken", "An account with this email already exists.")
    user_id = db.create_user(email, hash_password(body.password))
    db.audit(user_id, "auth.register")
    return {"id": user_id, "email": email, "token": create_token(user_id, email)}


@app.post("/auth/login")
def login(body: Credentials):
    email = body.email.strip().lower()
    user = db.get_user_by_email(email)
    # Same error for unknown email and wrong password: no account enumeration.
    if not user or not verify_password(body.password, user["password_hash"]):
        db.audit(user["id"] if user else None, "auth.login_failed")
        raise ApiError(401, "invalid_credentials", "Email or password is incorrect.")
    db.audit(user["id"], "auth.login")
    return {"id": user["id"], "email": email, "token": create_token(user["id"], email)}


@app.post("/documents", status_code=201)
def create_document(body: DocumentIn, user: dict = Depends(current_user)):
    if len(body.content) > settings.max_document_chars:
        raise ApiError(413, "document_too_large", "Document exceeds the size limit.")
    clean, redactions = redact(body.content)
    chunks = rag.chunk_text(clean)
    if not chunks:
        raise ApiError(422, "empty_document", "Document has no usable text.")
    document_id = db.create_document(
        user["id"], body.title.strip(), body.source_url, body.content_type, redactions
    )
    for position, chunk in enumerate(chunks):
        db.add_chunk(document_id, user["id"], position, chunk, rag.embedder.embed(chunk))
    db.audit(user["id"], "document.create", f"document_id={document_id} chunks={len(chunks)}")
    return {
        "id": document_id,
        "title": body.title.strip(),
        "chunks": len(chunks),
        "redactions": redactions,
    }


@app.get("/documents")
def list_documents(user: dict = Depends(current_user)):
    return {
        "documents": [
            {
                "id": row["id"],
                "title": row["title"],
                "source_url": row["source_url"],
                "content_type": row["content_type"],
                "chunks": row["chunk_count"],
                "redactions": json.loads(row["redactions"]),
                "created_at": row["created_at"],
            }
            for row in db.list_documents(user["id"])
        ]
    }


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, user: dict = Depends(current_user)):
    if not db.delete_document(user["id"], document_id):
        raise ApiError(404, "not_found", "Document not found.")
    db.audit(user["id"], "document.delete", f"document_id={document_id}")
    return JSONResponse(status_code=204, content=None)


@app.post("/ask")
def ask(body: AskIn, user: dict = Depends(current_user)):
    sources = rag.retrieve(body.question, db.user_chunks(user["id"]), top_k=body.top_k)
    stripped = sum(s["injection_lines_stripped"] for s in sources)
    if stripped:
        db.audit(user["id"], "rag.injection_stripped", f"lines={stripped}")
    result = rag.answer(body.question, sources)
    db.audit(user["id"], "rag.ask", f"sources={len(sources)} grounded={result['grounded']}")
    result["injection_lines_stripped"] = stripped
    return result


@app.get("/audit")
def audit(user: dict = Depends(current_user)):
    return {
        "events": [
            {"action": row["action"], "detail": row["detail"], "created_at": row["created_at"]}
            for row in db.list_audit(user["id"])
        ]
    }
