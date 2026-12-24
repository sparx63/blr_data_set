"""FastAPI v2 production server backed by real pipeline outputs & curated media bundle.

Set BEYOND_CANOPY_MOCK=1 (or server.mock_mode: true in configs/default.yaml) to serve mock fixtures.
Set ENABLE_LIVE_ANALYZE=1 only when runtime weights fit cleanly in memory; otherwise POST /api/analyze
returns a clear 'not available in this deployment' status.
"""

from __future__ import annotations

import hmac
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import joblib
import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from app.middleware import (
    _POST_RATE_LIMIT_MAX as _DEFAULT_POST_RATE_LIMIT_MAX,
)
from app.middleware import (
    MAX_REQUEST_BODY_BYTES,
    register_security_middleware,
)
from app.middleware import (
    reset_rate_limits as _reset_all_rate_limits,
)
from app.routers.analytics import create_analytics_router
from app.routers.ghost import create_ghost_router
from app.routers.media import create_media_router
from src.config_loader import load_config
from src.ecology.prior import _load_catalog_telemetry
from src.review.store import (
    append_review_action,
    export_reviews_payload,
    get_observation_history,
    get_review_queue,
    load_latest_review_statuses,
)
from src.schemas import (
    ID_REGEX,
    HealthResponse,
    ObservationHistoryResponse,
    ObservationPrediction,
    PipelineRunRequest,
    PipelineRunResponse,
    PipelineStatusResponse,
    PredictionsPage,
    ReviewQueueResponse,
    ReviewRequest,
    ReviewResponse,
    ReviewStatus,
    SpeakRequest,
    SpeakResponse,
    StateLiteral,
    sanitize_user_text,
)

cfg = load_config()
USE_MOCK = os.getenv("BEYOND_CANOPY_MOCK", "").strip().lower() in {"1", "true", "yes"} or bool(cfg.server.mock_mode)

if USE_MOCK:
    from app.mock_server import app
else:
    OUTPUTS_DIR = cfg.paths.resolve(cfg.paths.outputs_dir, ROOT)
    MEDIA_DIR = ROOT / "media"
    STATIC_DIR = ROOT / "app" / "static"
    REVIEWS_PATH = cfg.paths.resolve(cfg.paths.reviews_json, ROOT)

    _SPEAK_MAX_CHARS = 500
    _SPEAK_RATE_WINDOW_S = 60.0
    _SPEAK_RATE_LIMIT_MAX = 10
    _SPEAK_RATE_LOCK = threading.Lock()
    _SPEAK_RATE_LOG: dict[str, list[float]] = {}
    _POST_RATE_LIMIT_MAX = _DEFAULT_POST_RATE_LIMIT_MAX

    def reset_rate_limits() -> None:
        """Clear in-memory sliding-window rate-limit buckets."""
        _reset_all_rate_limits(_SPEAK_RATE_LOCK, _SPEAK_RATE_LOG)

    _JSON_CACHE_LOCK = threading.Lock()
    _JSON_CACHE: dict[Path, tuple[int, int, Any]] = {}

    def _resolve_etag_backing(path: str) -> Path | None:
        ghost_dir = cfg.paths.resolve(cfg.ghost.outputs_dir, ROOT)
        etag_map = {
            "/api/metrics": cfg.paths.resolve(cfg.paths.metrics_json, ROOT),
            "/api/unknown-proof": OUTPUTS_DIR / "unknown_proof.json",
            "/api/before-after": cfg.paths.resolve(cfg.twist.paths.before_after_json, ROOT),
            "/api/twist-u1": OUTPUTS_DIR / "twist_u1_eval.json",
            "/api/xc-openset": OUTPUTS_DIR / "xc_openset_eval.json",
            "/api/registry": cfg.paths.resolve(cfg.twist.paths.registry_json, ROOT),
            "/api/clusters": cfg.paths.resolve(cfg.paths.clusters_json, ROOT),
            "/api/ghost/summary": ghost_dir / "summary.json",
            "/api/ghost/cal-validation": ghost_dir / "cal_validation.json",
            "/api/ghost/audit": ghost_dir / "cleaning_log.json",
            "/api/ghost/detection-model": ghost_dir / "detection_model.json",
            "/api/ghost/optimizer": ghost_dir / "optimizer.json",
            "/api/media/attribution": MEDIA_DIR / "ATTRIBUTION.csv",
        }
        cand = etag_map.get(path)
        return cand if (cand is not None and cand.exists()) else None

    app = FastAPI(title="Beyond the Canopy v2 API", version=cfg.project.version)
    register_security_middleware(
        app,
        cfg,
        post_limit_getter=lambda: _POST_RATE_LIMIT_MAX,
        etag_resolver=_resolve_etag_backing,
    )
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    _JOBS_LOCK = threading.Lock()
    _JOBS: dict[str, PipelineStatusResponse] = {
        "latest_precomputed": PipelineStatusResponse(
            job_id="latest_precomputed",
            status="succeeded",
            stage="complete",
            progress=1.0,
            error=None,
        )
    }

    def _read_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            with _JSON_CACHE_LOCK:
                hit = _JSON_CACHE.get(path)
                if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
                    return hit[2]
            parsed = json.loads(path.read_text(encoding="utf-8"))
            with _JSON_CACHE_LOCK:
                _JSON_CACHE[path] = (sig[0], sig[1], parsed)
            return parsed
        except (OSError, json.JSONDecodeError):
            return default

    def _load_reviews() -> dict[str, ReviewStatus]:
        return load_latest_review_statuses(ROOT, legacy_reviews_path=REVIEWS_PATH)

    _PREDICTIONS_LOCK = threading.Lock()
    _PREDICTIONS_CACHE: list[ObservationPrediction] | None = None

    def _load_predictions(force_reload: bool = False) -> list[ObservationPrediction]:
        _demo_proxy_sites = frozenset({"Sigur", "Avalanche", "Ooty_Shola", "Pykara", "Coonoor", "Mudumalai"})
        _proxy_site_note = (
            "Assigned demo site label (not the true geographic recording location of ESC-50/Caltech proxy media)."
        )
        with _PREDICTIONS_LOCK:
            base_items = globals().get("_PREDICTIONS_CACHE")
            if base_items is None or force_reload:
                raw = _read_json(cfg.paths.resolve(cfg.paths.predictions_json, ROOT), [])
                loaded: list[ObservationPrediction] = []
                for rec in raw:
                    obj = ObservationPrediction.model_validate(rec)
                    is_proxy_site = (
                        obj.site_is_proxy
                        if obj.site_is_proxy is not None
                        else (obj.site in _demo_proxy_sites or cfg.project.data_mode != "official")
                    )
                    note = obj.site_label_note or (_proxy_site_note if is_proxy_site else None)
                    loaded.append(
                        obj.model_copy(
                            update={"review_status": None, "site_is_proxy": is_proxy_site, "site_label_note": note},
                            deep=True,
                        )
                    )
                base_items = loaded
                globals()["_PREDICTIONS_CACHE"] = base_items

        reviews = _load_reviews()
        return [obj.model_copy(update={"review_status": reviews.get(obj.obs_id)}, deep=False) for obj in base_items]

    def _state_counts(items: list[ObservationPrediction]) -> dict[StateLiteral, int]:
        counts: dict[StateLiteral, int] = {
            "known": 0,
            "potential_unknown": 0,
            "noise": 0,
            "ambiguous": 0,
        }
        for r in items:
            counts[r.state] = counts.get(r.state, 0) + 1
        return counts

    _GIT_COMMIT_LOCK = threading.Lock()
    _GIT_COMMIT_CACHE: str | None = None

    def _resolve_git_commit() -> str:
        with _GIT_COMMIT_LOCK:
            cached = globals().get("_GIT_COMMIT_CACHE")
            if cached is not None:
                return cached
        for env_key in ("RENDER_GIT_COMMIT", "GIT_COMMIT", "GITHUB_SHA"):
            val = os.getenv(env_key, "").strip()
            if val:
                res = val[:12]
                with _GIT_COMMIT_LOCK:
                    globals()["_GIT_COMMIT_CACHE"] = res
                return res
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"],
                cwd=str(ROOT),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if out:
                with _GIT_COMMIT_LOCK:
                    globals()["_GIT_COMMIT_CACHE"] = out
                return out
        except (OSError, subprocess.SubprocessError):
            pass
        with _GIT_COMMIT_LOCK:
            globals()["_GIT_COMMIT_CACHE"] = "clean-export"
        return "clean-export"

    @app.get("/")
    def root_index():
        idx = STATIC_DIR / "index.html"
        if idx.exists():
            return FileResponse(idx)
        return {
            "service": "Beyond the Canopy v2 API",
            "version": cfg.project.version,
            "docs": "/docs",
            "health": "/api/health",
        }

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        preds = _load_predictions()
        metrics_raw = _read_json(cfg.paths.resolve(cfg.paths.metrics_json, ROOT), {})
        before_after_raw = _read_json(cfg.paths.resolve(cfg.twist.paths.before_after_json, ROOT), {})
        ghost_sum_raw = _read_json(cfg.paths.resolve(cfg.ghost.outputs_dir, ROOT) / "summary.json", {})
        report_html_p = cfg.paths.resolve(cfg.twist.paths.investigation_report_html, ROOT)

        candidates: list[tuple[str, str]] = []
        if metrics_raw.get("timestamp_utc"):
            candidates.append((str(metrics_raw["timestamp_utc"]), str(metrics_raw.get("stage", "metrics"))))
        if before_after_raw.get("timestamp_utc"):
            candidates.append((str(before_after_raw["timestamp_utc"]), str(before_after_raw.get("run_id", "twist"))))
        if ghost_sum_raw.get("generated_at"):
            candidates.append((str(ghost_sum_raw["generated_at"]), str(ghost_sum_raw.get("run_id", "ghost"))))

        report_run_id: str | None = None
        if report_html_p.exists():
            rep_ts = datetime.fromtimestamp(report_html_p.stat().st_mtime, tz=UTC).isoformat(timespec="seconds")
            report_run_id = f"report@{rep_ts}"
            candidates.append((rep_ts, "report"))

        live_enabled = os.getenv("ENABLE_LIVE_ANALYZE", "0").strip().lower() in {"1", "true", "yes"}
        candidates.sort(key=lambda pair: pair[0])
        if candidates:
            last_run_at, latest_label = candidates[-1]
        else:
            last_run_at = datetime.now(UTC).isoformat(timespec="seconds")
            latest_label = "pipeline"

        twist_run_id = str(before_after_raw.get("run_id") or "").strip()
        ghost_run_id = str(ghost_sum_raw.get("run_id") or "").strip() or None
        run_id = f"{twist_run_id or latest_label}@{last_run_at}"
        return HealthResponse(
            status="ok",
            version=cfg.project.version,
            data_mode=cfg.project.data_mode,
            mock_mode=False,
            git_commit=_resolve_git_commit(),
            data_run_id=run_id,
            ghost_run_id=ghost_run_id,
            report_run_id=report_run_id,
            dashboard_url=os.getenv("DASHBOARD_URL", "").strip() or cfg.server.dashboard_url or None,
            models={
                "audio_primary": cfg.audio.primary.backend,
                "audio_gate": "birdnet_3_0",
                "vision_detector": cfg.vision.detector.backend,
                "vision_encoder": f"{cfg.vision.encoder.backend} ({cfg.vision.encoder.crop_mode})",
                "live_analyze": "enabled" if live_enabled else "disabled_precomputed_mode",
            },
            last_run_at=last_run_at,
            record_count=len(preds),
        )

    @app.get("/api/run/status", response_model=PipelineStatusResponse)
    @app.get("/api/pipeline/status", response_model=PipelineStatusResponse)
    def run_status(job_id: str | None = None) -> PipelineStatusResponse:
        with _JOBS_LOCK:
            if job_id is None:
                last_key = list(_JOBS.keys())[-1]
                return _JOBS[last_key]
            if job_id not in _JOBS:
                raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
            return _JOBS[job_id]

    @app.post("/api/pipeline/run", response_model=PipelineRunResponse, status_code=202)
    def trigger_pipeline(req: PipelineRunRequest) -> PipelineRunResponse:
        allow_bg = os.getenv("ENABLE_PIPELINE_RUN", "0").strip().lower() in {"1", "true", "yes"}
        job_id = f"run_{uuid.uuid4().hex[:8]}"
        if not allow_bg:
            st = PipelineStatusResponse(
                job_id=job_id,
                status="succeeded",
                stage="precomputed_read_only",
                progress=1.0,
                error=None,
            )
            with _JOBS_LOCK:
                _JOBS[job_id] = st
            return PipelineRunResponse(job_id=job_id, status="succeeded")

        with _JOBS_LOCK:
            _JOBS[job_id] = PipelineStatusResponse(
                job_id=job_id, status="running", stage="starting", progress=0.05, error=None
            )

        def _worker() -> None:
            try:
                from src.pipeline.run_all import run_all

                run_all(
                    config_path=req.config_path or "configs/default.yaml",
                    data_root=req.input_csv,
                    project_root=ROOT,
                    skip_data_build=(req.input_csv is None),
                )
                with _JOBS_LOCK:
                    _JOBS[job_id] = PipelineStatusResponse(
                        job_id=job_id, status="succeeded", stage="complete", progress=1.0, error=None
                    )
            except (OSError, ValueError, RuntimeError) as exc:  # pragma: no cover
                with _JOBS_LOCK:
                    _JOBS[job_id] = PipelineStatusResponse(
                        job_id=job_id, status="failed", stage="error", progress=1.0, error=repr(exc)
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return PipelineRunResponse(job_id=job_id, status="running")

    @app.get("/api/predictions", response_model=PredictionsPage)
    def list_predictions(
        state: StateLiteral | None = None,
        site: str | None = Query(default=None, max_length=100),
        modality: Literal["audio", "image", "both"] | None = None,
        cluster_id: str | None = Query(default=None, max_length=128, pattern=ID_REGEX),
        min_priority: float | None = Query(default=None, ge=0.0, le=1.0),
        search: str | None = Query(default=None, max_length=120),
        sort_by: Literal["priority", "confidence", "timestamp"] = "priority",
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0, le=100000),
    ) -> PredictionsPage:
        all_items = _load_predictions()
        filtered = list(all_items)
        if state is not None:
            filtered = [r for r in filtered if r.state == state]
        if site is not None:
            filtered = [r for r in filtered if r.site == site]
        if modality is not None:
            if modality == "both":
                filtered = [r for r in filtered if len(r.fusion.modalities_used) == 2]
            else:
                filtered = [r for r in filtered if modality in r.fusion.modalities_used]
        if cluster_id is not None:
            filtered = [r for r in filtered if r.cluster_id == cluster_id]
        if min_priority is not None:
            filtered = [r for r in filtered if r.investigation_priority >= min_priority]
        if search:
            q = search.lower()
            filtered = [
                r
                for r in filtered
                if q in r.obs_id.lower()
                or (r.species and q in r.species.lower())
                or q in r.site.lower()
                or q in r.explanation.lower()
            ]

        if sort_by == "confidence":
            filtered.sort(key=lambda r: r.confidence, reverse=True)
        elif sort_by == "timestamp":
            filtered.sort(key=lambda r: r.timestamp, reverse=True)
        else:
            filtered.sort(key=lambda r: r.investigation_priority, reverse=True)

        return PredictionsPage(
            total=len(filtered),
            counts_by_state=_state_counts(all_items),
            items=filtered[offset : offset + limit],
        )

    @app.get("/api/predictions/{obs_id}", response_model=ObservationPrediction)
    def get_prediction(obs_id: Annotated[str, PathParam(pattern=ID_REGEX)]) -> ObservationPrediction:
        items = _load_predictions()
        rec = next((r for r in items if r.obs_id == obs_id), None)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Observation {obs_id} not found")
        return rec

    @app.post("/api/analyze")
    async def analyze_upload(
        file: Annotated[UploadFile, File(...)],
        site: Annotated[str, Form(max_length=80)] = "Ooty_Shola",
        device: Annotated[str, Form(max_length=80)] = "UPLOAD_01",
    ) -> dict[str, Any]:
        """Single-observation live inference if models fit & are enabled; else clear unavailable flag."""
        site = sanitize_user_text(site) or "Ooty_Shola"
        device = sanitize_user_text(device) or "UPLOAD_01"
        live_enabled = os.getenv("ENABLE_LIVE_ANALYZE", "0").strip().lower() in {"1", "true", "yes"}
        bundle_path = cfg.paths.resolve(cfg.models.bundle_path, ROOT)
        if not live_enabled or not bundle_path.exists():
            return {
                "available": False,
                "status": "not available in this deployment",
                "detail": "Live model inference is not available in this deployment (running precomputed API mode).",
                "state": None,
                "confidence": None,
                "evidence": [],
            }

        ext = Path(file.filename or "").suffix.lower()
        is_audio = ext in set(cfg.input.supported_audio_ext)
        is_image = ext in set(cfg.input.supported_image_ext)
        if not (is_audio or is_image):
            raise HTTPException(status_code=400, detail=f"Unsupported media extension '{ext}'")

        raw_bytes = await file.read(MAX_REQUEST_BODY_BYTES + 1)
        if len(raw_bytes) > MAX_REQUEST_BODY_BYTES:
            raise HTTPException(
                status_code=413, detail=f"Uploaded file exceeds {MAX_REQUEST_BODY_BYTES // (1024 * 1024)} MB limit"
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            bundle = joblib.load(bundle_path)
            modality: Literal["audio", "image"] = "audio" if is_audio else "image"
            if modality == "audio":
                from src.audio.embed import embed_audio_observation

                feat = embed_audio_observation(tmp_path, cfg, save_spectrogram=False, root=ROOT)
                head, scorer = bundle["audio_head"], bundle["audio_scorer"]
                untrusted_empty, borderline_det = False, False
                p_bio, q_val = float(feat["p_biological"]), float(feat["quality"])
            else:
                from src.vision.embed import embed_visual_observation

                feat = embed_visual_observation(tmp_path, cfg, root=ROOT)
                head, scorer = bundle["vision_head"], bundle["vision_scorer"]
                untrusted_empty = bool(feat["untrusted_empty"])
                borderline_det = str(feat["decision_state"]) == "ambiguous" and not untrusted_empty
                p_bio = float(feat["detector_confidence"]) if feat["bio_gate_passed"] else 0.1
                q_val = float(feat["quality_score"])

            from src.models.heads import predict_head_probs
            from src.openset.decide import two_stage_decision

            emb = np.asarray(feat["embedding"], dtype=np.float32).reshape(1, -1)
            probs, _ = predict_head_probs(head, emb)
            raw_s = scorer.score_batch(emb)
            nov = float(scorer.rank_average(raw_s, methods=scorer.selected_methods)[0])
            top_i = int(np.argmax(probs[0]))
            top_sp, top_p = head.classes[top_i], float(probs[0][top_i])

            dec = two_stage_decision(
                modality=modality,
                p_biological=p_bio,
                bio_gate_passed=bool(feat["bio_gate_passed"]),
                is_noise_flag=bool(feat["is_noise"]),
                quality=q_val,
                top_species=top_sp,
                top_prob=top_p,
                novelty_fused=nov,
                threshold=float(scorer.threshold),
                cfg=cfg,
                untrusted_empty=untrusted_empty,
                borderline_detector=borderline_det,
            )
            return {
                "available": True,
                "status": "analyzed",
                "modality": modality,
                "site": site,
                "device": device,
                "state": dec.state,
                "species": dec.species,
                "candidate": dec.candidate,
                "confidence": dec.confidence,
                "evidence": [
                    f"Gate bio_passed={bool(feat['bio_gate_passed'])}, quality={q_val:.2f}.",
                    f"Open-set novelty ({','.join(scorer.selected_methods)})={nov:.3f} vs threshold={float(scorer.threshold):.3f}.",
                    f"Decision reason: {dec.reason} (top_candidate={top_sp}, p={top_p:.3f}).",
                ],
            }
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @app.post("/api/speak", response_model=SpeakResponse)
    def speak(req: SpeakRequest, request: Request) -> SpeakResponse:
        client_ip = (request.client.host if request.client else None) or "unknown"
        now = time.monotonic()
        with _SPEAK_RATE_LOCK:
            recent = [t for t in _SPEAK_RATE_LOG.get(client_ip, []) if now - t < _SPEAK_RATE_WINDOW_S]
            if len(recent) >= _SPEAK_RATE_LIMIT_MAX:
                _SPEAK_RATE_LOG[client_ip] = recent
                retry_s = max(1, int(_SPEAK_RATE_WINDOW_S - (now - recent[0])) + 1)
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for /api/speak",
                    headers={"Retry-After": str(retry_s)},
                )
            recent.append(now)
            _SPEAK_RATE_LOG[client_ip] = recent

        items = _load_predictions()
        rec = next((r for r in items if r.obs_id == req.obs_id), None)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Observation {req.obs_id} not found")

        text = (rec.explanation or "").strip()[:_SPEAK_MAX_CHARS]
        el_key = os.getenv(cfg.integrations.elevenlabs.api_key_env, "").strip()
        if not (cfg.integrations.elevenlabs.enabled and el_key):
            return SpeakResponse(
                mode="browser",
                status="disabled",
                url=None,
                text=text,
                reason="ElevenLabs TTS disabled (no API key configured or integration disabled); offline browser fallback.",
            )

        nar_dir = OUTPUTS_DIR / "narration"
        nar_dir.mkdir(parents=True, exist_ok=True)
        cache = nar_dir / f"{req.obs_id}.ogg"
        if cache.exists():
            return SpeakResponse(
                mode="elevenlabs",
                status="cached",
                url=f"/api/media/narration/{cache.name}",
                text=text,
                reason="Served cached server explanation narration.",
            )

        voice_id = (
            os.getenv(cfg.integrations.elevenlabs.voice_id_env, "").strip()
            or cfg.integrations.elevenlabs.default_voice_id
        )
        try:
            r = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={"xi-api-key": el_key, "Content-Type": "application/json"},
                json={"text": text, "model_id": cfg.integrations.elevenlabs.model_id},
                timeout=15,
            )
            if r.status_code == 200:
                cache.write_bytes(r.content)
                return SpeakResponse(
                    mode="elevenlabs",
                    status="synthesized",
                    url=f"/api/media/narration/{cache.name}",
                    text=text,
                    reason="Synthesized server explanation via ElevenLabs.",
                )
        except requests.RequestException:
            pass

        return SpeakResponse(
            mode="browser",
            status="disabled",
            url=None,
            text=text,
            reason="ElevenLabs request failed or unavailable; offline browser fallback.",
        )

    @app.post("/api/observations/{obs_id}/review", response_model=ReviewResponse)
    def review_observation(
        obs_id: Annotated[str, PathParam(pattern=ID_REGEX)],
        req: ReviewRequest,
        request: Request,
    ) -> ReviewResponse:
        expected_token = os.getenv("REVIEW_TOKEN", "").strip()
        if expected_token:
            auth_hdr = request.headers.get("authorization", "")
            bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
            supplied = (request.headers.get("x-review-token") or bearer).strip()
            if not supplied or not hmac.compare_digest(supplied, expected_token):
                raise HTTPException(status_code=401, detail="Valid review token required")

        items = _load_predictions()
        rec = next((r for r in items if r.obs_id == obs_id), None)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Observation {obs_id} not found")
        action_rec, status_obj = append_review_action(obs=rec, req=req, root=ROOT)
        return ReviewResponse(obs_id=obs_id, review_status=status_obj, action_record=action_rec)

    @app.get("/api/observations/{obs_id}/history", response_model=ObservationHistoryResponse)
    def observation_history(obs_id: Annotated[str, PathParam(pattern=ID_REGEX)]) -> ObservationHistoryResponse:
        items = _load_predictions()
        rec = next((r for r in items if r.obs_id == obs_id), None)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Observation {obs_id} not found")
        return get_observation_history(obs=rec, cfg=cfg, root=ROOT)

    @app.get("/api/review/queue", response_model=ReviewQueueResponse)
    def review_queue(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=100000),
        include_reviewed: bool = True,
        state: StateLiteral | None = None,
        include_artefacts: bool = True,
    ) -> ReviewQueueResponse:
        items = _load_predictions()
        return get_review_queue(
            predictions=items,
            cfg=cfg,
            root=ROOT,
            limit=limit,
            offset=offset,
            include_reviewed=include_reviewed,
            state=state,
            include_artefacts=include_artefacts,
        )

    @app.get("/api/reviews/export")
    def export_reviews(format: Literal["json", "csv"] = Query(default="json")) -> Response:
        body, media_type, fname = export_reviews_payload(ROOT, fmt=format)
        return Response(
            content=body,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    app.include_router(
        create_analytics_router(
            cfg=cfg,
            root=ROOT,
            outputs_dir=OUTPUTS_DIR,
            read_json_fn=_read_json,
            load_predictions_fn=_load_predictions,
            state_counts_fn=_state_counts,
            load_telemetry_fn=_load_catalog_telemetry,
        )
    )
    app.include_router(create_ghost_router(cfg.paths.resolve(cfg.ghost.outputs_dir, ROOT), _read_json))
    app.include_router(create_media_router(ROOT, OUTPUTS_DIR, lambda: MEDIA_DIR))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host=cfg.server.host, port=int(os.getenv("PORT") or "7860"), reload=False)
