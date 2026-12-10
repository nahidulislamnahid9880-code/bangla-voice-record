"""Bangla Voice Record - free text-to-speech backend.

GET /tts?text=...&voice=nabanita -> MP3 audio (female Bengali voice by default)
No API key needed. Built for the owner's own voice-record website.
"""

import io

import edge_tts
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
    "nabanita": ("bn-BD-NabanitaNeural", "নাবানিতা (মেয়ে, বাংলাদেশ)"),
    "tanishaa": ("bn-IN-TanishaaNeural", "তানিশা (মেয়ে)"),
}

MAX_CHARS = 1000


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/voices")
async def voices():
    return {
        key: {"voice": value[0], "label": value[1]}
        for key, value in VOICES.items()
    }


@app.get("/tts")
async def tts(
    text: str = Query(..., min_length=1, max_length=MAX_CHARS),
    voice: str = Query("nabanita"),
    rate: str = Query("+0%"),
):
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
