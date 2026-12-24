"""Curated media serving router with strict path traversal hardening and HTTP 206 Range streaming."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Annotated, Any
from urllib.parse import unquote

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from src.schemas import ID_REGEX

MEDIA_EXTENSIONS: dict[str, frozenset[str]] = {
    "audio": frozenset({".ogg", ".mp3", ".wav"}),
    "image": frozenset({".jpg", ".jpeg", ".png"}),
    "crop": frozenset({".jpg", ".jpeg", ".png"}),
    "spectrogram": frozenset({".png", ".jpg", ".jpeg"}),
    "spectrogram_json": frozenset({".json"}),
    "narration": frozenset({".ogg", ".wav"}),
}

MEDIA_MIME_TYPES: dict[str, str] = {
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".json": "application/json",
}


def validate_media_request(kind: str, raw_name: str, raw_url_path: bytes = b"") -> PurePosixPath:
    """Reject unknown kinds, traversal, encoded escapes, absolute paths, dotfiles, and non-media suffixes."""
    if kind not in MEDIA_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Media not found")

    raw_lower = raw_url_path.lower()
    if b"%2e%2e" in raw_lower or b"%5c" in raw_lower or b"%00" in raw_lower:
        raise HTTPException(status_code=404, detail="Media not found")

    decoded = raw_name
    for _ in range(3):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt

    decoded = decoded.strip()
    if (
        not decoded
        or "\x00" in decoded
        or "\\" in decoded
        or decoded.startswith("/")
        or (len(decoded) >= 2 and decoded[1] == ":")
    ):
        raise HTTPException(status_code=404, detail="Media not found")

    parts = decoded.split("/")
    if any(seg in {"", ".", ".."} or seg.startswith(".") for seg in parts):
        raise HTTPException(status_code=404, detail="Media not found")

    rel = PurePosixPath(*parts)
    if rel.suffix.lower() not in MEDIA_EXTENSIONS[kind]:
        raise HTTPException(status_code=404, detail="Media not found")
    return rel


def is_safe_regular_file(cand: Path, allowed_base: Path) -> Path | None:
    """Reject symlinks along the path below allowed_base and enforce base directory containment."""
    base_res = allowed_base.resolve()
    if not cand.exists() and not cand.is_symlink():
        return None

    cur = cand
    while True:
        if cur.is_symlink():
            raise HTTPException(status_code=404, detail="Media not found")
        if cur == allowed_base or cur == cur.parent:
            break
        cur = cur.parent

    try:
        resolved = cand.resolve(strict=True)
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Media not found") from exc
    if not resolved.is_relative_to(base_res):
        raise HTTPException(status_code=404, detail="Media not found")
    return resolved if resolved.is_file() else None


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse single HTTP Range header (`bytes=start-end`) into inclusive (start, end)."""
    if not range_header or not range_header.strip().lower().startswith("bytes="):
        return None
    spec = range_header.strip()[6:].split(",")[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    if not start_s and not end_s:
        return None
    try:
        if not start_s:
            suffix_len = int(end_s)
            if suffix_len <= 0:
                return None
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
    except ValueError:
        return None
    if start < 0 or end < start or start >= file_size:
        return None
    return start, min(end, file_size - 1)


def create_media_router(root: Path, outputs_dir: Path, media_dir_getter: Callable[[], Path]) -> APIRouter:
    """Create APIRouter for curated media status, attribution, and Range streaming."""
    router = APIRouter()

    def _load_bundled_index() -> set[str]:
        attr = media_dir_getter() / "ATTRIBUTION.csv"
        if not attr.exists():
            return set()
        try:
            df = pd.read_csv(attr)
            return set(df["bundle_path"].astype(str).tolist())
        except (OSError, KeyError, pd.errors.EmptyDataError):
            return set()

    def _resolve_curated_media(kind: str, name: str, raw_url_path: bytes = b"") -> Path | None:
        rel = validate_media_request(kind, name, raw_url_path=raw_url_path)
        stem, leaf = rel.stem, rel.name
        media_dir = media_dir_getter()
        data_dir = root / "data"
        crops_dir = outputs_dir / "crops"
        spec_dir = outputs_dir / "spectrograms"
        nar_dir = outputs_dir / "narration"

        candidates: list[tuple[Path, Path]] = []
        if kind == "audio":
            audio_bundle = media_dir / "audio"
            ext = rel.suffix.lower() or ".ogg"
            candidates.extend(
                [
                    (audio_bundle, audio_bundle / f"{stem}{ext}"),
                    (audio_bundle, audio_bundle / f"{stem}.ogg"),
                    (audio_bundle, audio_bundle / leaf),
                ]
            )
            if rel.parts[:1] == ("data",):
                candidates.append((data_dir, root / Path(*rel.parts)))
        elif kind == "image":
            img_bundle = media_dir / "image"
            candidates.extend([(img_bundle, img_bundle / f"{stem}.jpg"), (img_bundle, img_bundle / leaf)])
            if rel.parts[:1] == ("data",):
                candidates.append((data_dir, root / Path(*rel.parts)))
        elif kind == "crop":
            crop_bundle = media_dir / "crop"
            candidates.extend(
                [
                    (crop_bundle, crop_bundle / f"{stem}.jpg"),
                    (crop_bundle, crop_bundle / leaf),
                    (crops_dir, crops_dir / leaf),
                ]
            )
        elif kind == "spectrogram":
            spec_bundle = media_dir / "spectrogram"
            candidates.extend(
                [
                    (spec_bundle, spec_bundle / f"{stem}.png"),
                    (spec_bundle, spec_bundle / leaf),
                    (spec_dir, spec_dir / leaf),
                ]
            )
        elif kind == "spectrogram_json":
            sjson_bundle = media_dir / "spectrogram_json"
            candidates.extend([(sjson_bundle, sjson_bundle / f"{stem}.json"), (sjson_bundle, sjson_bundle / leaf)])
        elif kind == "narration":
            nar_bundle = media_dir / "narration"
            candidates.extend([(nar_dir, nar_dir / leaf), (nar_bundle, nar_bundle / leaf)])

        for base_dir, cand in candidates:
            safe_file = is_safe_regular_file(cand, base_dir)
            if safe_file is not None:
                return safe_file
        return None

    @router.get("/api/media/attribution")
    def media_attribution() -> dict[str, Any]:
        attr = media_dir_getter() / "ATTRIBUTION.csv"
        if not attr.exists():
            return {"count": 0, "items": []}
        df = pd.read_csv(attr)
        return {"count": len(df), "items": df.to_dict(orient="records")}

    @router.get("/api/media/status/{obs_id}")
    def media_status(obs_id: Annotated[str, PathParam(pattern=ID_REGEX)]) -> dict[str, Any]:
        bundled = _load_bundled_index()
        matches = sorted(p for p in bundled if f"/{obs_id}." in p or p.endswith(f"/{obs_id}"))
        if matches:
            return {"obs_id": obs_id, "media_included": True, "status": "included", "files": matches}
        return {"obs_id": obs_id, "media_included": False, "status": "media not included", "files": []}

    @router.get("/api/media/{kind}/{name:path}")
    @router.get("/media/{kind}/{name:path}")
    def serve_media(kind: str, name: str, request: Request):
        raw_path = bytes(request.scope.get("raw_path") or b"")
        resolved = _resolve_curated_media(kind, name, raw_url_path=raw_path)
        if resolved is None:
            return JSONResponse(
                status_code=200,
                content={
                    "media_included": False,
                    "status": "media not included",
                    "kind": kind,
                    "requested": name,
                    "detail": "Media for this observation is omitted from the <=40 MB curated deployment bundle.",
                },
                headers={"Cache-Control": "no-store"},
            )

        mime = MEDIA_MIME_TYPES.get(resolved.suffix.lower(), "application/octet-stream")
        file_size = resolved.stat().st_size
        common_headers = {
            "Accept-Ranges": "bytes",
            "Cache-Control": "public, max-age=86400",
            "Access-Control-Expose-Headers": "Content-Range, Accept-Ranges, Content-Length",
        }
        range_hdr = request.headers.get("range")
        if range_hdr:
            byte_range = parse_byte_range(range_hdr, file_size)
            if byte_range is None:
                return Response(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{file_size}", **common_headers},
                )
            start, end = byte_range
            length = end - start + 1
            range_headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(length),
                **common_headers,
            }
            if length <= 2 * 1024 * 1024:
                with open(resolved, "rb") as f:
                    f.seek(start)
                    data = f.read(length)
                return Response(content=data, status_code=206, media_type=mime, headers=range_headers)

            def _iter_range():
                with open(resolved, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk

            return StreamingResponse(_iter_range(), status_code=206, media_type=mime, headers=range_headers)

        return FileResponse(resolved, media_type=mime, headers=common_headers)

    return router
