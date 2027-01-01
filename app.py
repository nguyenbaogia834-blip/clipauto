import io
import os
import secrets
from datetime import datetime, timezone

import edge_tts
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="ClipAuto API Server (TTS + Single-Session License)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_VOICES = {
    "vi-VN-HoaiMyNeural",
    "vi-VN-NamMinhNeural",
}

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "").strip()


class TTSRequest(BaseModel):
    text: str
    voice: str = "vi-VN-HoaiMyNeural"
    rate: str = "+0%"


class ActivateRequest(BaseModel):
    code: str


class VerifyRequest(BaseModel):
    code: str
    session_token: str


def _sb_headers():
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        raise HTTPException(
            status_code=503,
            detail="Server chưa cấu hình SUPABASE_URL / SUPABASE_SERVICE_KEY.",
        )
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Content-Type": "application/json",
    }
    # Legacy JWT service_role keys start with eyJ; new sb_secret_ keys only use apikey header
    if SUPABASE_SERVICE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_SERVICE_KEY}"
    return headers


@app.get("/")
async def health():
    return {
        "status": "ok",
        "service": "ClipAuto API Server",
        "tts": True,
        "license_configured": bool(SUPABASE_URL and SUPABASE_SERVICE_KEY),
        "key_mode": "jwt" if SUPABASE_SERVICE_KEY.startswith("eyJ") else "sb_secret",
    }


@app.post("/tts")
async def generate_tts(req: TTSRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty.")
    if len(text) > 5000:
        raise HTTPException(status_code=400, detail="Text too long (max 5000 chars).")

    voice = req.voice if req.voice in ALLOWED_VOICES else "vi-VN-HoaiMyNeural"
    rate = req.rate if req.rate else "+0%"

    try:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        audio_buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                audio_buffer.write(chunk["data"])
        audio_buffer.seek(0)
        if audio_buffer.getbuffer().nbytes == 0:
            raise HTTPException(status_code=500, detail="No audio generated.")
        return StreamingResponse(
            audio_buffer,
            media_type="audio/mpeg",
            headers={"Content-Disposition": 'inline; filename="voice.mp3"'},
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS error: {exc}")


@app.post("/license/activate")
async def activate_license(req: ActivateRequest):
    code = (req.code or "").strip().upper()
    if not code:
        return JSONResponse(status_code=400, content={"ok": False, "error": "Vui lòng nhập mã kích hoạt."})

    try:
        headers = _sb_headers()
        url = f"{SUPABASE_URL}/rest/v1/licenses"
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                url,
                headers=headers,
                params={"code": f"eq.{code}", "select": "code,is_active"},
            )
            if r.status_code != 200:
                return JSONResponse(
                    status_code=502,
                    content={"ok": False, "detail": f"Supabase lỗi {r.status_code}: {r.text[:160]}"},
                )
            rows = r.json()
            if not rows:
                return {"ok": False, "error": "Mã bản quyền không tồn tại."}
            if not rows[0].get("is_active", False):
                return {"ok": False, "error": "Mã bản quyền đã bị khóa."}

            new_token = secrets.token_hex(24)
            now_iso = datetime.now(timezone.utc).isoformat()
            patch_r = await client.patch(
                url,
                headers={**headers, "Prefer": "return=minimal"},
                params={"code": f"eq.{code}"},
                json={
                    "current_session": new_token,
                    "activated_at": now_iso,
                    "last_seen_at": now_iso,
                },
            )
            if patch_r.status_code not in (200, 204):
                return JSONResponse(
                    status_code=502,
                    content={"ok": False, "detail": f"Không lưu được phiên ({patch_r.status_code})."},
                )

        return {"ok": True, "code": code, "session_token": new_token}
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"ok": False, "detail": exc.detail})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "detail": f"Lỗi server: {exc}"})


@app.post("/license/verify")
async def verify_license(req: VerifyRequest):
    code = (req.code or "").strip().upper()
    token = (req.session_token or "").strip()
    if not code or not token:
        return {"valid": False, "reason": "missing"}

    try:
        headers = _sb_headers()
        url = f"{SUPABASE_URL}/rest/v1/licenses"
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                url,
                headers=headers,
                params={"code": f"eq.{code}", "select": "is_active,current_session"},
            )
            if r.status_code != 200:
                return {"valid": True, "warning": f"sb_{r.status_code}"}
            rows = r.json()
            if not rows:
                return {"valid": False, "reason": "not_found"}
            row = rows[0]
            if not row.get("is_active", False):
                return {"valid": False, "reason": "disabled"}
            if row.get("current_session") != token:
                return {"valid": False, "reason": "kicked"}

            await client.patch(
                url,
                headers={**headers, "Prefer": "return=minimal"},
                params={"code": f"eq.{code}"},
                json={"last_seen_at": datetime.now(timezone.utc).isoformat()},
            )
        return {"valid": True}
    except Exception:
        return {"valid": True, "warning": "network"}
