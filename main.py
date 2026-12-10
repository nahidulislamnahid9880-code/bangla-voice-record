"""Bangla Voice Record - free text-to-speech backend.

GET /tts?text=...&voice=nabanita -> MP3 audio (female Bengali voice by default)
Engines:
  - edge-tts (Microsoft, free, no key): nabanita, tanishaa
  - ElevenLabs v3 (needs ELEVENLABS_API_KEY env): voice=eleven
    ElevenLabs v3 is the only ElevenLabs model that supports Bengali.
    Free plan: 10,000 credits/month, no card. No key -> ElevenLabs voice
    answers 503 and the Microsoft voices keep working.
  - Gemini TTS (needs GEMINI_API_KEY env): voice=gemini
    Different engine from ElevenLabs; model gemini-3.8-flash-tts
    (fallback gemini-2.5-flash-preview-tts), voice Aoede by default.
    Sends a style prompt (warm Dhaka Bengali female presenter) via
    speechMetadata + languageCode bn-IN — that is what makes Aoede
    work and sound Bangladeshi. Returns WAV (PCM 24kHz). No key -> 503.
"""

import base64
import io
import os
import wave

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
    # Gemini TTS female voice (Zephyr). Chosen by Abdul 2026-12-10 ~23:54:
    # the first of the two styled samples (Zephyr) sounded right.
    "gemini": ("Zephyr", "জেমিনি (মেয়ে)", "gemini"),
}

ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
ELEVENLABS_VOICE_ID = os.environ.get(
    "ELEVENLABS_VOICE_ID", VOICES["eleven"][0]
).strip()
ELEVENLABS_MODEL_ID = os.environ.get("ELEVENLABS_MODEL_ID", "eleven_v3").strip()
ELEVENLABS_URL = "https://api.elevenlabs.io/v1/text-to-speech"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_TTS_VOICE = os.environ.get("GEMINI_TTS_VOICE", VOICES["gemini"][0]).strip()
GEMINI_TTS_MODEL = os.environ.get(
    "GEMINI_TTS_MODEL", "gemini-3.8-flash-tts"
).strip()
GEMINI_TTS_FALLBACK_MODEL = os.environ.get(
    "GEMINI_TTS_FALLBACK_MODEL", "gemini-2.5-flash-preview-tts"
).strip()
GEMINI_TTS_STYLE = os.environ.get(
    "GEMINI_TTS_STYLE",
    "Warm, sweet, melodious native Bangladeshi female presenter speaking "
    "fluent standard Dhaka Bengali with authentic pronunciation, natural "
    "gentle intonation, steady conversational pace, and caring family tone.",
).strip()

MAX_CHARS = 1000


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
        raise RuntimeError(
            f"elevenlabs {resp.status_code}: {resp.text[:200]}"
        )
    return resp.content


async def _gemini_tts(text: str) -> bytes:
    """Gemini TTS -> WAV bytes. API returns base64 PCM (24kHz mono).

    Sends the Dhaka-Bengali presenter style + languageCode bn-IN.
    Tries the primary model first, then the fallback model.
    NOTE: gemini-2.5-flash-preview-tts does NOT support speechMetadata
    (HTTP 400 INVALID_ARGUMENT) — for that model the style goes in the
    text instead. Verified live 2026-12-11 ~00:02: fallback + style-in-text
    returned audio while the primary was 429 (quota).
    """
    if not GEMINI_API_KEY:
        raise RuntimeError("gemini key missing")
    models = [
        (GEMINI_TTS_MODEL, True),  # speechMetadata style
        (GEMINI_TTS_FALLBACK_MODEL, False),  # style in text
    ]
    last_err = "no model tried"
    async with httpx.AsyncClient(timeout=90.0) as client:
        for model, use_meta in models:
            part = {"text": text}
            if use_meta and GEMINI_TTS_STYLE:
                part["speechMetadata"] = {"style": GEMINI_TTS_STYLE}
            elif GEMINI_TTS_STYLE:
                part["text"] = GEMINI_TTS_STYLE + "\n\n" + text
            payload = {
                "contents": [{"parts": [part]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "languageCode": "bn-IN",
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {
                                "voiceName": GEMINI_TTS_VOICE
                            }
                        },
                    },
                },
            }
            resp = await client.post(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent",
                headers={
                    "x-goog-api-key": GEMINI_API_KEY,
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if resp.status_code != 200:
                last_err = f"gemini {model} {resp.status_code}: {resp.text[:200]}"
                continue
            data = resp.json()
            try:
                parts = data["candidates"][0]["content"]["parts"]
                b64 = next(
                    p["inlineData"]["data"] for p in parts if "inlineData" in p
                )
            except (KeyError, IndexError, StopIteration):
                last_err = f"gemini {model} no audio: {resp.text[:200]}"
                continue
            pcm = base64.b64decode(b64)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(pcm)
            return buf.getvalue()
    raise RuntimeError(last_err)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "elevenlabs": bool(ELEVENLABS_API_KEY),
        "gemini": bool(GEMINI_API_KEY),
    }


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
    if engine == "gemini":
        if not GEMINI_API_KEY:
            return JSONResponse(
                {"error": "gemini_key_missing"}, status_code=503
            )
        try:
            audio = await _gemini_tts(text)
        except Exception as e:
            print(f"gemini error: {e}", flush=True)
            return JSONResponse(
                {"error": "gemini_failed", "detail": str(e)[:200]},
                status_code=502,
            )
        if not audio:
            return JSONResponse({"error": "no audio generated"}, status_code=502)
        return Response(
            content=audio,
            media_type="audio/wav",
            headers={
                "Content-Disposition": 'attachment; filename="voice-record.wav"',
                "Cache-Control": "no-store",
            },
        )
    if engine == "elevenlabs":
        if not ELEVENLABS_API_KEY:
            return JSONResponse(
                {"error": "elevenlabs_key_missing"}, status_code=503
            )
        try:
            audio = await _eleven_tts(text, rate)
        except Exception as e:
            print(f"elevenlabs error: {e}", flush=True)
            return JSONResponse(
                {"error": "elevenlabs_failed", "detail": str(e)[:200]},
                status_code=502,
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
