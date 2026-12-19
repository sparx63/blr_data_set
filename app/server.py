"""FastAPI server for the themed dashboard and optional spoken explanations."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402

load_dotenv(ROOT / ".env")

app = FastAPI(title="Beyond the Canopy")
STATIC = ROOT / "app" / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text())


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/predictions")
def predictions():
    data = _load_json(cfg.OUT / "predictions.json", [])
    if not data:
        raise HTTPException(404, "No predictions yet. Run the pipeline first.")
    return data


@app.get("/api/metrics")
def metrics():
    return _load_json(cfg.OUT / "metrics.json", {})


@app.get("/api/umap")
def umap_points():
    path = cfg.OUT / "umap_novel.csv"
    if not path.exists():
        return []
    import pandas as pd

    return pd.read_csv(path).fillna("").to_dict(orient="records")


@app.get("/api/audit")
def audit_report():
    return _load_json(cfg.OUT / "audit.json", {})


@app.get("/media/{kind}/{name:path}")
def media(kind: str, name: str):
    if kind == "audio":
        path = cfg.ROOT / name
    elif kind == "image":
        path = cfg.ROOT / name
    elif kind == "spectrogram":
        path = cfg.OUT / "spectrograms" / Path(name).name
    elif kind == "narration":
        path = cfg.OUT / "narration" / Path(name).name
    else:
        raise HTTPException(404, "Unknown media kind")
    path = path.resolve()
    allowed = [cfg.ROOT.resolve(), cfg.OUT.resolve()]
    if not any(str(path).startswith(str(base)) for base in allowed) or not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path)


class SpeakRequest(BaseModel):
    obs_id: str
    text: str | None = None


@app.post("/api/speak")
def speak(req: SpeakRequest):
    records = _load_json(cfg.OUT / "predictions.json", [])
    rec = next((r for r in records if r["obs_id"] == req.obs_id), None)
    if rec is None:
        raise HTTPException(404, "Observation not found")
    text = req.text or rec.get("explanation") or "No explanation is available for this observation."
    cache = cfg.OUT / "narration" / f"{req.obs_id}.mp3"
    key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    if cache.exists():
        return {"mode": "elevenlabs", "url": f"/media/narration/{cache.name}", "text": text}
    if not key:
        return {"mode": "browser", "text": text, "reason": "ELEVENLABS_API_KEY is not set"}
    voice = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    try:
        response = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
            headers={"xi-api-key": key, "Accept": "audio/mpeg", "Content-Type": "application/json"},
            json={"text": text, "model_id": "eleven_multilingual_v2"},
            timeout=45,
        )
        response.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(response.content)
        return {"mode": "elevenlabs", "url": f"/media/narration/{cache.name}", "text": text}
    except Exception as exc:  # noqa: BLE001
        return {"mode": "browser", "text": text, "reason": str(exc)}


@app.get("/api/whatif/{obs_id}")
def whatif(obs_id: str, drop: str = "audio"):
    records = _load_json(cfg.OUT / "predictions.json", [])
    rec = next((r for r in records if r["obs_id"] == obs_id), None)
    if rec is None:
        raise HTTPException(404, "Observation not found")
    audio = rec.get("audio")
    image = rec.get("image")
    if drop == "audio":
        audio = None
    elif drop == "image":
        image = None
    remaining = audio or image
    if remaining is None:
        return {"state": "AMBIGUOUS", "species": None, "confidence": 0.0, "note": "No modality remains."}
    top = remaining.get("top_species") or [["unknown", 0.0]]
    novelty = float(remaining.get("novelty", 0.0))
    if remaining.get("is_noise"):
        state = "NOISE"
    elif novelty > 0.9:
        state = "NOVEL"
    elif float(top[0][1]) < 0.45:
        state = "AMBIGUOUS"
    else:
        state = "KNOWN"
    return {
        "state": state,
        "species": top[0][0] if state == "KNOWN" else None,
        "confidence": float(top[0][1]) * 0.85,
        "modalities_used": ["image" if drop == "audio" else "audio"],
        "note": f"Recomputed after dropping {drop}. Single-modality confidence is reduced.",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
