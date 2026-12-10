"""Bangla Voice Record - free text-to-speech backend.

GET /tts?text=...&voice=nabanita -> MP3 audio (female Bengali voice by default)
Engines:
  - edge-tts (Microsoft, free, no key): nabanita, tanishaa
  - ElevenLabs v3 (needs ELEVENLABS_API_KEY env): voice=eleven
    ElevenLabs v3 is the only ElevenLabs model that supports Bengali.
    Free plan: 10,000 credits/month, no card. No key -> ElevenLabs voice
    answers 503 and the Microsoft voices keep working.
"""

import io
import os
import re

import edge_tts
import httpx
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

app = FastAPI(title="Bangla Voice Record")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

VOICES = {
    "nabanita": ("bn-BD-NabanitaNeural", "নাবানিতা (মেয়ে, বাংলাদেশ)", "edge"),
    "tanishaa": ("bn-IN-TanishaaNeural", "তানিশা (মেয়ে)", "edge"),
    # ElevenLabs default female voice (Rachel). v3 detects Bengali from text.
    # Free tier can only use default voices via API, not library voices.
    "eleven": ("21m00Tcm4TlvDq8ikWAM", "মানুষের মতো (মেয়ে)", "elevenlabs"),
}

ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
ELEVENLABS_VOICE_ID = os.environ.get(
    "ELEVENLABS_VOICE_ID", VOICES["eleven"][0]
).strip()
ELEVENLABS_MODEL_ID = os.environ.get("ELEVENLABS_MODEL_ID", "eleven_v3").strip()
ELEVENLABS_URL = "https://api.elevenlabs.io/v1/text-to-speech"

MAX_CHARS = 1000


def _eleven_speed(rate: str) -> float:
    """Map edge-style rate like '+10%' / '-10%' to ElevenLabs speed 0.7-1.2."""
    m = re.match(r"^([+-]?)(\d+)%$", (rate or "").strip())
    if not m:
        return 1.0
    pct = int(m.group(2))
    if m.group(1) == "-":
        pct = -pct
    return max(0.7, min(1.2, 1.0 + pct / 100.0))


async def _eleven_tts(text: str, rate: str) -> bytes | None:
    if not ELEVENLABS_API_KEY:
        return None
    payload = {
        "text": text,
        "model_id": ELEVENLABS_MODEL_ID,
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75,
            "style": 0.0,
            "use_speaker_boost": True,
            "speed": _eleven_speed(rate),
        },
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{ELEVENLABS_URL}/{ELEVENLABS_VOICE_ID}",
            headers={
                "xi-api-key": ELEVENLABS_API_KEY,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            params={"output_format": "mp3_44100_128"},
            json=payload,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"elevenlabs {resp.status_code}")
    return resp.content


@app.get("/health")
async def health():
    return {"status": "ok", "elevenlabs": bool(ELEVENLABS_API_KEY)}


@app.get("/voices")
async def voices():
    return {
        key: {"voice": value[0], "label": value[1], "engine": value[2]}
        for key, value in VOICES.items()
    }


@app.get("/tts")
async def tts(
    text: str = Query(..., min_length=1, max_length=MAX_CHARS),
    voice: str = Query("nabanita"),
    rate: str = Query("+0%"),
):
    engine = VOICES.get(voice, VOICES["nabanita"])[2]
    if engine == "elevenlabs":
        if not ELEVENLABS_API_KEY:
            return JSONResponse(
                {"error": "elevenlabs_key_missing"}, status_code=503
            )
        try:
            audio = await _eleven_tts(text, rate)
        except Exception:
            return JSONResponse(
                {"error": "elevenlabs_failed"}, status_code=502
            )
        if not audio:
            return JSONResponse({"error": "no audio generated"}, status_code=502)
        return Response(
            content=audio,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": 'attachment; filename="voice-record.mp3"',
                "Cache-Control": "no-store",
            },
        )

    voice_name = VOICES.get(voice, VOICES["nabanita"])[0]
    buf = io.BytesIO()
    communicate = edge_tts.Communicate(text, voice_name, rate=rate)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    audio = buf.getvalue()
    if not audio:
        return JSONResponse({"error": "no audio generated"}, status_code=502)
    return Response(
        content=audio,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": 'attachment; filename="voice-record.mp3"',
            "Cache-Control": "no-store",
        },
    )
