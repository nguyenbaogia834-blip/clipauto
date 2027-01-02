import base64
import io
import os
import secrets
from datetime import datetime, timedelta, timezone

import edge_tts
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="ClipAuto API Server (TTS + License + AI Quota)")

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
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Cloudflare Workers AI (Free tier: 10,000 Neurons/day, no credit card needed)
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "").strip()
CF_TEXT_MODEL = "@cf/meta/llama-3.1-8b-instruct"
CF_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"

# Quota config (point-based, Gemini-style rolling windows)
WINDOW_5H_HOURS = 5
WINDOW_WEEK_DAYS = 7
DEFAULT_LIMIT_5H = 15       # 15 points / 5h (1 script = 1pt, 1 image = 3pt)
DEFAULT_LIMIT_WEEK = 100    # 100 points / 7 days
COST_SCRIPT = 1
COST_IMAGE = 3


class TTSRequest(BaseModel):
    text: str
    voice: str = "vi-VN-HoaiMyNeural"
    rate: str = "+0%"


class ActivateRequest(BaseModel):
    code: str


class VerifyRequest(BaseModel):
    code: str
    session_token: str


class AIScriptRequest(BaseModel):
    code: str
    session_token: str
    topic: str


class AIImageRequest(BaseModel):
    code: str
    session_token: str
    prompt: str
    ratio: str = "9:16"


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
    if SUPABASE_SERVICE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_SERVICE_KEY}"
    return headers


def _cf_configured():
    return bool(CF_ACCOUNT_ID and CF_API_TOKEN)


def _parse_iso(ts):
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _compute_usage_state(row):
    now = datetime.now(timezone.utc)
    limit_5h = int(row.get("quota_5h_limit") or DEFAULT_LIMIT_5H)
    limit_week = int(row.get("quota_week_limit") or DEFAULT_LIMIT_WEEK)

    used_5h = int(row.get("quota_5h_used") or 0)
    reset_5h = _parse_iso(row.get("quota_5h_reset_at"))
    needs_update = {}

    if reset_5h is None or now >= reset_5h:
        used_5h = 0
        reset_5h = now + timedelta(hours=WINDOW_5H_HOURS)
        needs_update["quota_5h_used"] = 0
        needs_update["quota_5h_reset_at"] = reset_5h.isoformat()

    used_week = int(row.get("quota_week_used") or 0)
    reset_week = _parse_iso(row.get("quota_week_reset_at"))
    if reset_week is None or now >= reset_week:
        used_week = 0
        reset_week = now + timedelta(days=WINDOW_WEEK_DAYS)
        needs_update["quota_week_used"] = 0
        needs_update["quota_week_reset_at"] = reset_week.isoformat()

    pct_5h = min(100, round((used_5h / max(1, limit_5h)) * 100))
    pct_week = min(100, round((used_week / max(1, limit_week)) * 100))

    usage = {
        "used_5h": used_5h,
        "limit_5h": limit_5h,
        "pct_5h": pct_5h,
        "reset_5h_at": reset_5h.isoformat(),
        "used_week": used_week,
        "limit_week": limit_week,
        "pct_week": pct_week,
        "reset_week_at": reset_week.isoformat(),
        "ai_ready": bool(_cf_configured() or GEMINI_API_KEY),
    }
    return usage, needs_update


async def _fetch_valid_session(client: httpx.AsyncClient, code: str, token: str):
    headers = _sb_headers()
    url = f"{SUPABASE_URL}/rest/v1/licenses"
    select_cols = (
        "code,is_active,current_session,"
        "quota_5h_used,quota_5h_limit,quota_5h_reset_at,"
        "quota_week_used,quota_week_limit,quota_week_reset_at"
    )
    r = await client.get(
        url,
        headers=headers,
        params={"code": f"eq.{code}", "select": select_cols},
    )
    if r.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase lỗi {r.status_code}: {r.text[:160]}",
        )
    rows = r.json()
    if not rows:
        return None, "not_found"
    row = rows[0]
    if not row.get("is_active", False):
        return None, "disabled"
    if row.get("current_session") != token:
        return None, "kicked"
    return row, None


@app.get("/")
async def health():
    return {
        "status": "ok",
        "service": "ClipAuto API Server",
        "tts": True,
        "license_configured": bool(SUPABASE_URL and SUPABASE_SERVICE_KEY),
        "cloudflare_ai": _cf_configured(),
        "gemini_configured": bool(GEMINI_API_KEY),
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
        select_cols = (
            "code,is_active,"
            "quota_5h_used,quota_5h_limit,quota_5h_reset_at,"
            "quota_week_used,quota_week_limit,quota_week_reset_at"
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                url,
                headers=headers,
                params={"code": f"eq.{code}", "select": select_cols},
            )
            if r.status_code != 200:
                return JSONResponse(
                    status_code=502,
                    content={"ok": False, "detail": f"Supabase lỗi {r.status_code}: {r.text[:160]}"},
                )
            rows = r.json()
            if not rows:
                return {"ok": False, "error": "Mã bản quyền không tồn tại."}
            row = rows[0]
            if not row.get("is_active", False):
                return {"ok": False, "error": "Mã bản quyền đã bị khóa."}

            usage, reset_patch = _compute_usage_state(row)
            new_token = secrets.token_hex(24)
            now_iso = datetime.now(timezone.utc).isoformat()
            payload = {
                "current_session": new_token,
                "activated_at": now_iso,
                "last_seen_at": now_iso,
                **reset_patch,
            }
            patch_r = await client.patch(
                url,
                headers={**headers, "Prefer": "return=minimal"},
                params={"code": f"eq.{code}"},
                json=payload,
            )
            if patch_r.status_code not in (200, 204):
                return JSONResponse(
                    status_code=502,
                    content={"ok": False, "detail": f"Không lưu được phiên ({patch_r.status_code})."},
                )

        return {"ok": True, "code": code, "session_token": new_token, "usage": usage}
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
            row, err = await _fetch_valid_session(client, code, token)
            if err:
                return {"valid": False, "reason": err}
            usage, reset_patch = _compute_usage_state(row)
            await client.patch(
                url,
                headers={**headers, "Prefer": "return=minimal"},
                params={"code": f"eq.{code}"},
                json={"last_seen_at": datetime.now(timezone.utc).isoformat(), **reset_patch},
            )
        return {"valid": True, "usage": usage}
    except HTTPException as exc:
        return {"valid": True, "warning": exc.detail}
    except Exception:
        return {"valid": True, "warning": "network"}


@app.post("/ai/script")
async def ai_script(req: AIScriptRequest):
    code = (req.code or "").strip().upper()
    token = (req.session_token or "").strip()
    topic = (req.topic or "").strip()
    if not topic:
        return JSONResponse(status_code=400, content={"ok": False, "error": "Chủ đề đang trống."})
    if not _cf_configured() and not GEMINI_API_KEY:
        return JSONResponse(
            status_code=503,
            content={"ok": False, "error": "Server chưa cấu hình CF_ACCOUNT_ID / CF_API_TOKEN trên Render."},
        )

    prompt = (
        f'Viết kịch bản video ngắn 9:16 tiếng Việt hấp dẫn về chủ đề: "{topic}". '
        "Gồm đúng 4 đến 5 câu ngắn súc tích, mỗi câu trên 1 dòng riêng, "
        "không đánh số, không tiêu đề thừa, không markdown, chỉ xuất các câu kịch bản."
    )

    try:
        headers = _sb_headers()
        url = f"{SUPABASE_URL}/rest/v1/licenses"
        async with httpx.AsyncClient(timeout=40.0) as client:
            row, err = await _fetch_valid_session(client, code, token)
            if err:
                return JSONResponse(
                    status_code=401,
                    content={"ok": False, "reason": err, "error": "Phiên Pro không hợp lệ hoặc đã đăng nhập trên thiết bị khác."},
                )

            usage, reset_patch = _compute_usage_state(row)
            if usage["used_5h"] + COST_SCRIPT > usage["limit_5h"]:
                return JSONResponse(
                    status_code=429,
                    content={"ok": False, "error": "Bạn đã đạt 100% mức sử dụng hiện tại (5 giờ). Vui lòng đợi đặt lại.", "usage": usage},
                )
            if usage["used_week"] + COST_SCRIPT > usage["limit_week"]:
                return JSONResponse(
                    status_code=429,
                    content={"ok": False, "error": "Bạn đã đạt 100% hạn mức hằng tuần. Vui lòng đợi đặt lại hoặc nâng cấp thêm.", "usage": usage},
                )

            script_text = ""
            # Primary: Cloudflare Workers AI (Free tier, 10k Neurons/day, no card)
            if _cf_configured():
                cf_url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/{CF_TEXT_MODEL}"
                cf_res = await client.post(
                    cf_url,
                    headers={"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"},
                    json={
                        "messages": [
                            {"role": "system", "content": "Bạn là biên kịch video ngắn tiếng Việt chuyên nghiệp."},
                            {"role": "user", "content": prompt},
                        ]
                    },
                )
                cf_data = cf_res.json()
                if cf_res.status_code != 200 or not cf_data.get("success", False):
                    err_msg = str(cf_data.get("errors") or cf_data)[:200]
                    return JSONResponse(status_code=502, content={"ok": False, "error": f"Lỗi Cloudflare AI: {err_msg}"})
                script_text = (cf_data.get("result", {}).get("response") or "").strip()
            else:
                # Fallback: Gemini API (if billing enabled)
                ai_res = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}",
                    headers={"Content-Type": "application/json"},
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                ai_data = ai_res.json()
                if ai_res.status_code != 200:
                    msg = ai_data.get("error", {}).get("message", "Lỗi gọi AI viết kịch bản.")
                    return JSONResponse(status_code=502, content={"ok": False, "error": msg})
                script_text = (
                    ai_data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )

            if not script_text:
                return JSONResponse(status_code=502, content={"ok": False, "error": "AI không trả về kịch bản."})

            new_used_5h = usage["used_5h"] + COST_SCRIPT
            new_used_week = usage["used_week"] + COST_SCRIPT
            await client.patch(
                url,
                headers={**headers, "Prefer": "return=minimal"},
                params={"code": f"eq.{code}"},
                json={
                    **reset_patch,
                    "quota_5h_used": new_used_5h,
                    "quota_week_used": new_used_week,
                    "last_seen_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            usage["used_5h"] = new_used_5h
            usage["used_week"] = new_used_week
            usage["pct_5h"] = min(100, round((new_used_5h / max(1, usage["limit_5h"])) * 100))
            usage["pct_week"] = min(100, round((new_used_week / max(1, usage["limit_week"])) * 100))

            return {"ok": True, "text": script_text, "usage": usage}
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"ok": False, "error": exc.detail})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": f"Lỗi server: {exc}"})


@app.post("/ai/image")
async def ai_image(req: AIImageRequest):
    code = (req.code or "").strip().upper()
    token = (req.session_token or "").strip()
    prompt = (req.prompt or "").strip()
    ratio = "16:9" if req.ratio == "16:9" else "9:16"
    if not prompt:
        return JSONResponse(status_code=400, content={"ok": False, "error": "Mô tả ảnh đang trống."})
    if not _cf_configured() and not GEMINI_API_KEY:
        return JSONResponse(
            status_code=503,
            content={"ok": False, "error": "Server chưa cấu hình CF_ACCOUNT_ID / CF_API_TOKEN trên Render."},
        )

    try:
        headers = _sb_headers()
        url = f"{SUPABASE_URL}/rest/v1/licenses"
        async with httpx.AsyncClient(timeout=55.0) as client:
            row, err = await _fetch_valid_session(client, code, token)
            if err:
                return JSONResponse(
                    status_code=401,
                    content={"ok": False, "reason": err, "error": "Phiên Pro không hợp lệ hoặc đã đăng nhập trên thiết bị khác."},
                )

            usage, reset_patch = _compute_usage_state(row)
            if usage["used_5h"] + COST_IMAGE > usage["limit_5h"]:
                return JSONResponse(
                    status_code=429,
                    content={"ok": False, "error": "Không đủ mức sử dụng hiện tại (5 giờ) cho tạo ảnh AI. Vui lòng đợi đặt lại.", "usage": usage},
                )
            if usage["used_week"] + COST_IMAGE > usage["limit_week"]:
                return JSONResponse(
                    status_code=429,
                    content={"ok": False, "error": "Không đủ hạn mức hằng tuần cho tạo ảnh AI. Vui lòng đợi đặt lại hoặc nâng cấp thêm.", "usage": usage},
                )

            data_url = None
            # Primary: Cloudflare Workers AI FLUX.1-schnell (Free daily Neurons, no card)
            if _cf_configured():
                cf_url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/{CF_IMAGE_MODEL}"
                cf_res = await client.post(
                    cf_url,
                    headers={"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"},
                    json={"prompt": prompt, "num_steps": 4},
                )
                ctype = cf_res.headers.get("content-type", "")
                if cf_res.status_code != 200:
                    return JSONResponse(status_code=502, content={"ok": False, "error": f"Lỗi Cloudflare tạo ảnh ({cf_res.status_code}): {cf_res.text[:160]}"})
                if "application/json" in ctype:
                    d = cf_res.json()
                    img_b64 = (d.get("result") or {}).get("image")
                    if img_b64:
                        data_url = f"data:image/jpeg;base64,{img_b64}"
                else:
                    mime = "image/png" if "png" in ctype else "image/jpeg"
                    img_b64 = base64.b64encode(cf_res.content).decode("utf-8")
                    data_url = f"data:{mime};base64,{img_b64}"
            else:
                # Fallback: Gemini API (if billing enabled)
                res2 = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-exp-image-generation:generateContent?key={GEMINI_API_KEY}",
                    headers={"Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
                    },
                )
                d2 = res2.json()
                if res2.status_code != 200:
                    msg = d2.get("error", {}).get("message", "Lỗi tạo ảnh AI.")
                    return JSONResponse(status_code=502, content={"ok": False, "error": msg})
                parts = d2.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                for p in parts:
                    inline = p.get("inlineData")
                    if inline and inline.get("data"):
                        data_url = f"data:{inline.get('mimeType', 'image/png')};base64,{inline['data']}"
                        break

            if not data_url:
                return JSONResponse(status_code=502, content={"ok": False, "error": "AI không trả về dữ liệu ảnh."})

            new_used_5h = usage["used_5h"] + COST_IMAGE
            new_used_week = usage["used_week"] + COST_IMAGE
            await client.patch(
                url,
                headers={**headers, "Prefer": "return=minimal"},
                params={"code": f"eq.{code}"},
                json={
                    **reset_patch,
                    "quota_5h_used": new_used_5h,
                    "quota_week_used": new_used_week,
                    "last_seen_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            usage["used_5h"] = new_used_5h
            usage["used_week"] = new_used_week
            usage["pct_5h"] = min(100, round((new_used_5h / max(1, usage["limit_5h"])) * 100))
            usage["pct_week"] = min(100, round((new_used_week / max(1, usage["limit_week"])) * 100))

            return {"ok": True, "dataUrl": data_url, "usage": usage}
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"ok": False, "error": exc.detail})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": f"Lỗi server: {exc}"})
