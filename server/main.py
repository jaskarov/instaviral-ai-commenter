import hashlib
import hmac
import json
import logging
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from server.ai_engine import InstaViralAIEngine
from server.instagram_service import InstagramGraphAPI

logger = logging.getLogger("instaviral_api")

app = FastAPI(
    title="InstaViral AI — Instagram Smart Reels AI Auto-Commenter & Engagement Bot",
    version="1.1.0",
    description="Conversational AI Engine for Instagram Reels & Posts that reads comment context, generates natural replies, and sends opt-in compliant DMs.",
)


def _get_allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:8000")
    return [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]


ALLOWED_ORIGINS = _get_allowed_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "X-API-Key", "Content-Type", "X-Hub-Signature-256"],
)

DB_FILE = os.getenv(
    "INSTAVIRAL_DB_FILE",
    os.path.join(os.path.dirname(__file__), "instaviral.db"),
)

ai_engine = InstaViralAIEngine()
instagram_service = InstagramGraphAPI()


def _get_conn() -> sqlite3.Connection:
    return sqlite3.connect(DB_FILE, timeout=10.0)


def init_db() -> None:
    with closing(_get_conn()) as conn:
        with conn:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS comments_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    comment_id TEXT UNIQUE,
                    media_id TEXT,
                    username TEXT,
                    comment_text TEXT,
                    intent TEXT,
                    sentiment TEXT,
                    confidence REAL,
                    reply_text TEXT,
                    dm_sent INTEGER DEFAULT 0,
                    dm_text TEXT,
                    status TEXT DEFAULT 'REPLIED',
                    created_at TEXT
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS bot_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            default_settings = [
                ("brand_name", "Jasper Fashion & Tech"),
                ("default_price", "280,000 so'm"),
                ("auto_dm_enabled", "true"),
                ("access_token", ""),
            ]
            for k, v in default_settings:
                cur.execute("INSERT OR IGNORE INTO bot_settings (key, value) VALUES (?, ?)", (k, v))

            # Cleanly load non-secret settings on boot; never override explicit env secrets.
            cur.execute("SELECT key, value FROM bot_settings")
            saved = dict(cur.fetchall())

    if saved.get("brand_name"):
        ai_engine.brand_name = saved["brand_name"]
    if saved.get("default_price"):
        ai_engine.default_price = saved["default_price"]
    if not os.getenv("INSTAGRAM_ACCESS_TOKEN", "").strip() and saved.get("access_token"):
        instagram_service.access_token = saved["access_token"].strip()


init_db()


def require_admin_api_key(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    expected = os.getenv("INSTAVIRAL_API_KEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Admin API authentication is not configured (set INSTAVIRAL_API_KEY).",
        )
    provided = ""
    if x_api_key:
        provided = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _get_meta_verify_token() -> str:
    return os.getenv("META_VERIFY_TOKEN", "").strip()


def _get_meta_app_secret() -> str:
    return os.getenv("META_APP_SECRET", "").strip()


def _is_auto_dm_enabled() -> bool:
    with closing(_get_conn()) as conn:
        cur = conn.cursor()
        cur.execute("SELECT value FROM bot_settings WHERE key = 'auto_dm_enabled'")
        row = cur.fetchone()
    return (row[0] if row else "true").lower() == "true"


class CommentSimulationRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    comment_text: str = Field(..., min_length=1, max_length=2000)
    media_id: Optional[str] = Field(default="reels_mock_001", max_length=128)


class SettingsUpdateRequest(BaseModel):
    brand_name: Optional[str] = Field(default=None, max_length=120)
    default_price: Optional[str] = Field(default=None, max_length=64)
    auto_dm_enabled: Optional[bool] = None
    access_token: Optional[str] = Field(default=None, max_length=512)


@app.get("/")
def read_root():
    return {
        "status": "active",
        "service": "InstaViral AI — Instagram Comment Engagement Engine",
        "version": "1.1.0",
        "developer": "Javohirbek Asqarov (Jasper)",
        "graph_api_status": "CONFIGURED" if instagram_service.is_configured else "SIMULATION_MODE",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/webhook")
async def verify_instagram_webhook(
    hub_mode: Optional[str] = Query(None, alias="hub.mode"),
    hub_challenge: Optional[str] = Query(None, alias="hub.challenge"),
    hub_verify_token: Optional[str] = Query(None, alias="hub.verify_token"),
):
    verify_token = _get_meta_verify_token()
    if not verify_token:
        raise HTTPException(
            status_code=503,
            detail="Webhook verification token is not configured (set META_VERIFY_TOKEN).",
        )
    if (
        hub_mode == "subscribe"
        and hub_verify_token is not None
        and hmac.compare_digest(hub_verify_token, verify_token)
    ):
        return PlainTextResponse(content=hub_challenge or "", status_code=200)
    raise HTTPException(status_code=403, detail="Invalid verification token")


@app.post("/webhook")
async def handle_instagram_webhook(request: Request):
    app_secret = _get_meta_app_secret()
    if not app_secret:
        raise HTTPException(
            status_code=503,
            detail="Webhook signature secret is not configured (set META_APP_SECRET).",
        )

    raw_body = await request.body()
    sig_header = request.headers.get("X-Hub-Signature-256", "")
    expected_sig = "sha256=" + hmac.new(
        app_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    if not sig_header.startswith("sha256=") or not hmac.compare_digest(sig_header, expected_sig):
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    try:
        body = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    entries = body.get("entry", []) if isinstance(body, dict) else []
    processed_events = []
    auto_dm_enabled = _is_auto_dm_enabled()

    for entry in entries:
        changes = entry.get("changes", [])
        for change in changes:
            field = change.get("field")
            value = change.get("value", {})
            if field != "comments":
                continue

            comment_id = str(value.get("id") or "")
            if not instagram_service.should_process_comment(comment_id):
                logger.info("Skipping duplicate or empty comment_id=%s", comment_id)
                continue

            comment_text = str(value.get("text", ""))
            from_user = value.get("from", {}) or {}
            username = str(from_user.get("username", "instagram_user"))
            recipient_id = str(from_user.get("id") or "")
            media_id = str((value.get("media") or {}).get("id", "media_unknown"))

            ai_result = ai_engine.generate_reply(comment_text, username=username)
            await instagram_service.reply_to_comment(comment_id, ai_result["reply_text"])

            dm_sent = 0
            if auto_dm_enabled and ai_result["send_dm"] and recipient_id:
                dm_resp = await instagram_service.send_direct_message(recipient_id, ai_result["dm_text"])
                if dm_resp.get("success"):
                    dm_sent = 1

            with closing(_get_conn()) as conn:
                with conn:
                    conn.execute("""
                        INSERT OR REPLACE INTO comments_log
                        (comment_id, media_id, username, comment_text, intent, sentiment, confidence, reply_text, dm_sent, dm_text, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        comment_id,
                        media_id,
                        username,
                        comment_text,
                        ai_result["intent"],
                        ai_result["sentiment"],
                        ai_result["confidence"],
                        ai_result["reply_text"],
                        dm_sent,
                        ai_result["dm_text"],
                        datetime.now(timezone.utc).isoformat(),
                    ))

            processed_events.append({
                "comment_id": comment_id,
                "username": username,
                "intent": ai_result["intent"],
                "reply": ai_result["reply_text"],
                "dm_sent": bool(dm_sent),
            })

    return {"status": "success", "processed_count": len(processed_events), "events": processed_events}


@app.post("/api/comments/process")
def process_manual_comment(req: CommentSimulationRequest):
    if not req.comment_text.strip():
        raise HTTPException(status_code=400, detail="Comment text cannot be empty")

    ai_result = ai_engine.generate_reply(req.comment_text, username=req.username.strip())
    comment_id = f"mock_{int(datetime.now(timezone.utc).timestamp() * 1000000)}"

    with closing(_get_conn()) as conn:
        with conn:
            conn.execute("""
                INSERT INTO comments_log
                (comment_id, media_id, username, comment_text, intent, sentiment, confidence, reply_text, dm_sent, dm_text, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                comment_id,
                req.media_id,
                req.username.strip(),
                req.comment_text,
                ai_result["intent"],
                ai_result["sentiment"],
                ai_result["confidence"],
                ai_result["reply_text"],
                1 if ai_result["send_dm"] else 0,
                ai_result["dm_text"],
                datetime.now(timezone.utc).isoformat(),
            ))

    return {
        "success": True,
        "comment_id": comment_id,
        "username": req.username.strip(),
        "comment_text": req.comment_text,
        "analysis": {
            "intent": ai_result["intent"],
            "sentiment": ai_result["sentiment"],
            "confidence": ai_result["confidence"],
            "humanized_delay_sec": ai_result["humanized_delay_sec"],
        },
        "reply_text": ai_result["reply_text"],
        "dm_triggered": ai_result["send_dm"],
        "dm_text": ai_result["dm_text"],
    }


@app.get("/api/comments/history")
def get_comments_history(limit: int = Query(default=50, ge=1, le=200)):
    with closing(_get_conn()) as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT id, comment_id, media_id, username, comment_text, intent, sentiment, confidence, reply_text, dm_sent, dm_text, status, created_at
            FROM comments_log
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))
        rows = cur.fetchall()

    history = [
        {
            "id": r[0],
            "comment_id": r[1],
            "media_id": r[2],
            "username": r[3],
            "comment_text": r[4],
            "intent": r[5],
            "sentiment": r[6],
            "confidence": r[7],
            "reply_text": r[8],
            "dm_sent": bool(r[9]),
            "dm_text": r[10],
            "status": r[11],
            "created_at": r[12],
        }
        for r in rows
    ]
    return {"total": len(history), "comments": history}


@app.get("/api/analytics")
def get_analytics():
    with closing(_get_conn()) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM comments_log")
        total_comments = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM comments_log WHERE sentiment = 'POSITIVE'")
        positive_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM comments_log WHERE dm_sent = 1")
        leads_count = cur.fetchone()[0]

        cur.execute("SELECT intent, COUNT(*) FROM comments_log GROUP BY intent")
        intent_breakdown = dict(cur.fetchall())

    positive_rate = round((positive_count / total_comments * 100), 1) if total_comments > 0 else 100.0

    return {
        "total_comments_processed": total_comments,
        "positive_sentiment_percent": positive_rate,
        "direct_leads_captured": leads_count,
        "average_ai_response_time": "1.2s",
        "intent_breakdown": intent_breakdown,
    }


@app.get("/api/settings", dependencies=[Depends(require_admin_api_key)])
def get_settings():
    with closing(_get_conn()) as conn:
        cur = conn.cursor()
        cur.execute("SELECT key, value FROM bot_settings")
        settings = dict(cur.fetchall())

    effective_token = os.getenv("INSTAGRAM_ACCESS_TOKEN", "").strip() or settings.get("access_token", "").strip()
    return {
        "brand_name": settings.get("brand_name", ai_engine.brand_name),
        "default_price": settings.get("default_price", ai_engine.default_price),
        "auto_dm_enabled": settings.get("auto_dm_enabled", "true").lower() == "true",
        "has_access_token": bool(effective_token),
        "has_verify_token": bool(_get_meta_verify_token()),
        "has_app_secret": bool(_get_meta_app_secret()),
    }


@app.post("/api/settings", dependencies=[Depends(require_admin_api_key)])
def update_settings(req: SettingsUpdateRequest):
    with closing(_get_conn()) as conn:
        with conn:
            cur = conn.cursor()
            if req.brand_name is not None and req.brand_name.strip():
                brand = req.brand_name.strip()
                cur.execute("INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('brand_name', ?)", (brand,))
                ai_engine.brand_name = brand
            if req.default_price is not None and req.default_price.strip():
                price = req.default_price.strip()
                cur.execute("INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('default_price', ?)", (price,))
                ai_engine.default_price = price
            if req.auto_dm_enabled is not None:
                cur.execute(
                    "INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('auto_dm_enabled', ?)",
                    ("true" if req.auto_dm_enabled else "false",),
                )
            if req.access_token is not None and req.access_token.strip():
                token = req.access_token.strip()
                cur.execute("INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('access_token', ?)", (token,))
                if not os.getenv("INSTAGRAM_ACCESS_TOKEN", "").strip():
                    instagram_service.access_token = token
    return {"status": "success", "message": "Settings updated successfully"}
