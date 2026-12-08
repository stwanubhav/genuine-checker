"""FastAPI service for genuine-checker message moderation."""

import csv
import hmac
import json
import logging
import os
import shutil
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from ai_client import (
    DEFAULT_MODELS,
    AIConfig,
    AIResult,
    ProviderType,
    classify_with_ai,
    classify_with_ai_detailed,
    fetch_available_models,
    load_initial_ai_config,
    resolve_provider,
    save_ai_config_file,
)
from text_utils import is_always_genuine, is_blocked_by_rules, normalize_text
from train import (
    DATA_PATH,
    MODEL_PATH,
    TEST_PATH,
    evaluate_model,
    load_dataset,
    load_model,
    load_training_data,
    save_model,
    train_model,
)

load_dotenv()

logger = logging.getLogger("genuine_checker")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_DIR = Path(__file__).resolve().parent
NEW_DATA_PATH = BASE_DIR / "new_data.csv"
MODEL_BACKUP_PATH = BASE_DIR / "model_backup.pkl"
AI_CONFIG_PATH = BASE_DIR / "ai_config.json"
USAGE_STATS_PATH = BASE_DIR / "usage_stats.json"

HIGH_CONFIDENCE_THRESHOLD = 0.7
LOW_CONFIDENCE_THRESHOLD = 0.3
RETRAIN_INTERVAL = 50
MAX_F1_DROP = 0.01

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# Thread-safety primitives for model hot-swap, AI config, and new_data.csv / retrain state.
_model_lock = threading.RLock()
_data_lock = threading.Lock()
_ai_config_lock = threading.RLock()
_usage_lock = threading.Lock()
_model = None
_ai_config = load_initial_ai_config(AI_CONFIG_PATH)
_last_retrain_milestone = 0
_retrain_in_progress = False
_last_ai_error: str | None = None
_started_at = time.time()


def _default_usage_stats() -> dict:
    """Return a clean initial usage statistics structure."""
    return {
        "total_requests": 0,
        "genuine_count": 0,
        "blocked_count": 0,
        "by_source": {"rules": 0, "model": 0, "ai": 0, "fallback": 0},
        "ai_calls_succeeded": 0,
        "ai_calls_failed": 0,
        "ai_tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "total_latency_ms": 0.0,
        "last_request_at": None,
    }


def _load_usage_stats() -> dict:
    """Load persisted usage statistics from disk if available."""
    stats = _default_usage_stats()
    if USAGE_STATS_PATH.exists():
        try:
            saved = json.loads(USAGE_STATS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for key in ("total_requests", "genuine_count", "blocked_count", "ai_calls_succeeded", "ai_calls_failed"):
                    if isinstance(saved.get(key), int):
                        stats[key] = saved[key]
                if isinstance(saved.get("total_latency_ms"), (int, float)):
                    stats["total_latency_ms"] = float(saved["total_latency_ms"])
                if isinstance(saved.get("last_request_at"), str):
                    stats["last_request_at"] = saved["last_request_at"]
                if isinstance(saved.get("by_source"), dict):
                    for src in ("rules", "model", "ai", "fallback"):
                        if isinstance(saved["by_source"].get(src), int):
                            stats["by_source"][src] = saved["by_source"][src]
                if isinstance(saved.get("ai_tokens"), dict):
                    for tok in ("input_tokens", "output_tokens", "total_tokens"):
                        if isinstance(saved["ai_tokens"].get(tok), int):
                            stats["ai_tokens"][tok] = saved["ai_tokens"][tok]
        except Exception:
            pass
    return stats


def _save_usage_stats(stats: dict) -> None:
    """Persist usage statistics atomically to disk."""
    tmp_path = USAGE_STATS_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    os.replace(tmp_path, USAGE_STATS_PATH)


_usage_stats = _load_usage_stats()


class CheckRequest(BaseModel):
    """Incoming payload for POST /check."""

    text: str = Field(..., description="Message text sent to the coaching institute bot.")


class CheckResponse(BaseModel):
    """Classification result returned by POST /check."""

    label: Literal[0, 1]
    score: float
    source: Literal["rules", "model", "ai", "fallback"]


class AIConfigUpdate(BaseModel):
    """Payload to update runtime AI fallback configuration."""

    provider: ProviderType = "auto"
    base_url: str = ""
    model: str = Field(..., min_length=1)
    api_key: str | None = None
    clear_api_key: bool = False


class AIConfigStatus(BaseModel):
    """Non-secret view of active AI fallback configuration."""

    provider: ProviderType
    effective_provider: Literal["anthropic", "openai"]
    base_url: str
    model: str
    has_api_key: bool
    default_models: list[str]


class AITestRequest(BaseModel):
    """Payload to test an AI connection and classification directly."""

    text: str = Field(default="sir rotational motion me moment of inertia kaise yaad rkhe?", min_length=1)
    provider: ProviderType | None = None
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None


class AIModelsRequest(BaseModel):
    """Payload to fetch available models from a provider endpoint."""

    provider: ProviderType | None = None
    base_url: str | None = None
    api_key: str | None = None


def _count_csv_rows(csv_path: Path) -> int:
    """Return the number of data rows (excluding header) in a CSV file."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        # Skip header row if present.
        header = next(reader, None)
        if header is None:
            return 0
        return sum(1 for row in reader if row)


def _initialize_state() -> None:
    """Load model.pkl (or train if absent), reload AI config, and sync retrain counters."""
    global _model, _last_retrain_milestone, _ai_config, _usage_stats

    with _ai_config_lock:
        _ai_config = load_initial_ai_config(AI_CONFIG_PATH)
    with _usage_lock:
        _usage_stats = _load_usage_stats()

    with _model_lock:
        if MODEL_PATH.exists():
            try:
                _model = load_model(MODEL_PATH)
                logger.info("Loaded model from %s", MODEL_PATH)
            except Exception as exc:
                logger.warning("Failed to load %s (%s); retraining on CPU from %s", MODEL_PATH, exc, DATA_PATH)
                train_df = load_training_data(DATA_PATH)
                _model = train_model(train_df)
                save_model(_model, MODEL_PATH)
        else:
            logger.warning("model.pkl not found; training initial model from %s", DATA_PATH)
            train_df = load_training_data(DATA_PATH)
            _model = train_model(train_df)
            save_model(_model, MODEL_PATH)

    with _data_lock:
        existing_rows = _count_csv_rows(NEW_DATA_PATH)
        _last_retrain_milestone = existing_rows // RETRAIN_INTERVAL
        logger.info(
            "Startup new_data rows=%d, retrain milestone=%d",
            existing_rows,
            _last_retrain_milestone,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize model and retrain counters on FastAPI startup."""
    _initialize_state()
    yield


router = APIRouter()


def verify_api_key(
    api_key_header: str | None = Security(_api_key_header),
    api_key_query: str | None = Query(default=None, alias="api_key"),
) -> None:
    """Validate the X-API-Key header (or ?api_key= query) against the API_KEY env var."""
    expected_key = os.getenv("API_KEY", "")
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server API_KEY is not configured.",
        )
    provided = api_key_header or api_key_query
    if not provided or not hmac.compare_digest(provided, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def _get_ai_config() -> AIConfig:
    """Return a snapshot of the active AI configuration (reloading env key if unset)."""
    with _ai_config_lock:
        api_key = _ai_config.api_key or (os.getenv("AI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or "").strip()
        return AIConfig(
            provider=_ai_config.provider,
            base_url=_ai_config.base_url,
            model=_ai_config.model,
            api_key=api_key,
        )


def _classify_with_ai_detailed(raw_text: str) -> AIResult:
    """Call the active AI fallback model and include token usage."""
    return classify_with_ai_detailed(raw_text, _get_ai_config())


def _record_usage(
    label: int,
    source: str,
    latency_ms: float,
    ai_result: AIResult | None = None,
    ai_failed: bool = False,
) -> None:
    """Update usage counters and token totals in a thread-safe manner."""
    with _usage_lock:
        _usage_stats["total_requests"] += 1
        if label == 1:
            _usage_stats["genuine_count"] += 1
        else:
            _usage_stats["blocked_count"] += 1
        if source in _usage_stats["by_source"]:
            _usage_stats["by_source"][source] += 1
        if ai_result is not None:
            _usage_stats["ai_calls_succeeded"] += 1
            _usage_stats["ai_tokens"]["input_tokens"] += ai_result.input_tokens
            _usage_stats["ai_tokens"]["output_tokens"] += ai_result.output_tokens
            _usage_stats["ai_tokens"]["total_tokens"] += ai_result.total_tokens
        if ai_failed:
            _usage_stats["ai_calls_failed"] += 1
        _usage_stats["total_latency_ms"] += latency_ms
        _usage_stats["last_request_at"] = datetime.now(timezone.utc).isoformat()
        try:
            _save_usage_stats(_usage_stats)
        except Exception:
            logger.debug("Could not persist usage stats to %s", USAGE_STATS_PATH)


def _retrain_worker() -> None:
    """Retrain on data.csv + new_data.csv in the background and promote if F1 holds."""
    global _model, _retrain_in_progress

    try:
        if not TEST_PATH.exists():
            logger.warning("Skipping auto-retrain: %s not found.", TEST_PATH)
            return

        # Never train on test.csv; only combine data.csv and new_data.csv.
        train_df = load_training_data(DATA_PATH, extra_paths=[NEW_DATA_PATH])
        test_df = load_dataset(TEST_PATH)

        with _model_lock:
            current_model = _model

        if current_model is None:
            current_f1 = 0.0
        else:
            current_f1, _ = evaluate_model(current_model, test_df)

        candidate_model = train_model(train_df)
        candidate_f1, _ = evaluate_model(candidate_model, test_df)

        logger.info(
            "Auto-retrain evaluation on %s: current F1=%.4f, candidate F1=%.4f (rows=%d)",
            TEST_PATH.name,
            current_f1,
            candidate_f1,
            len(train_df),
        )

        if candidate_f1 >= current_f1 - MAX_F1_DROP:
            with _model_lock:
                if MODEL_PATH.exists():
                    shutil.copy2(MODEL_PATH, MODEL_BACKUP_PATH)
                save_model(candidate_model, MODEL_PATH)
                _model = candidate_model
            logger.info("Promoted retrained model to %s (backup saved to %s).", MODEL_PATH.name, MODEL_BACKUP_PATH.name)
        else:
            logger.warning(
                "Kept existing model: candidate F1 (%.4f) dropped more than %.2f below current F1 (%.4f).",
                candidate_f1,
                MAX_F1_DROP,
                current_f1,
            )
    except Exception:
        logger.exception("Background auto-retrain failed.")
    finally:
        with _data_lock:
            _retrain_in_progress = False


def _append_confident_sample(raw_text: str, label: int) -> None:
    """Append a confident AI-labeled sample to new_data.csv and trigger retrain every 50 rows."""
    global _last_retrain_milestone, _retrain_in_progress

    should_retrain = False
    with _data_lock:
        file_exists = NEW_DATA_PATH.exists() and NEW_DATA_PATH.stat().st_size > 0
        with open(NEW_DATA_PATH, "a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["text", "label"])
            writer.writerow([raw_text, label])

        total_rows = _count_csv_rows(NEW_DATA_PATH)
        current_milestone = total_rows // RETRAIN_INTERVAL
        if total_rows > 0 and current_milestone > _last_retrain_milestone and not _retrain_in_progress:
            _last_retrain_milestone = current_milestone
            _retrain_in_progress = True
            should_retrain = True

    if should_retrain:
        logger.info("Reached %d rows in %s; starting background retrain.", total_rows, NEW_DATA_PATH.name)
        thread = threading.Thread(target=_retrain_worker, daemon=True, name="auto-retrain")
        thread.start()


@router.get("/ui", include_in_schema=False)
def gui_index() -> FileResponse:
    """Serve the interactive web test UI."""
    return FileResponse(BASE_DIR / "static" / "index.html")


@router.get("/usage")
def get_usage() -> dict:
    """Return runtime usage counts, source breakdown, average latency, and AI token totals."""
    with _usage_lock:
        total = _usage_stats["total_requests"]
        avg_latency = round(_usage_stats["total_latency_ms"] / total, 2) if total > 0 else 0.0
        snapshot = {
            "total_requests": total,
            "genuine_count": _usage_stats["genuine_count"],
            "blocked_count": _usage_stats["blocked_count"],
            "genuine_rate": round(_usage_stats["genuine_count"] / total, 4) if total > 0 else 0.0,
            "by_source": dict(_usage_stats["by_source"]),
            "ai_calls_succeeded": _usage_stats["ai_calls_succeeded"],
            "ai_calls_failed": _usage_stats["ai_calls_failed"],
            "ai_tokens": dict(_usage_stats["ai_tokens"]),
            "avg_latency_ms": avg_latency,
            "last_request_at": _usage_stats["last_request_at"],
            "uptime_seconds": round(time.time() - _started_at, 1),
        }
    with _data_lock:
        snapshot["new_data_rows"] = _count_csv_rows(NEW_DATA_PATH)
    return snapshot


@router.post("/usage/reset", dependencies=[Depends(verify_api_key)])
def reset_usage() -> dict:
    """Reset accumulated usage counters."""
    global _usage_stats
    with _usage_lock:
        _usage_stats = _default_usage_stats()
        _save_usage_stats(_usage_stats)
    return {"ok": True, "message": "Usage statistics reset."}


@router.get("/health")
def health() -> dict:
    """Health check endpoint reporting service, model, and AI fallback readiness."""
    with _model_lock:
        model_loaded = _model is not None
    with _data_lock:
        new_rows = _count_csv_rows(NEW_DATA_PATH)
        retraining = _retrain_in_progress
    ai_cfg = _get_ai_config()

    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "new_data_rows": new_rows,
        "retraining": retraining,
        "ai_configured": bool(ai_cfg.api_key or ai_cfg.base_url),
        "ai_model": ai_cfg.model,
        "ai_provider": resolve_provider(ai_cfg.provider, ai_cfg.base_url),
        "ai_base_url": ai_cfg.base_url,
        "last_ai_error": _last_ai_error,
    }


def _build_ai_status(cfg: AIConfig) -> AIConfigStatus:
    """Build masked AI config response without exposing API keys."""
    return AIConfigStatus(
        provider=cfg.provider,
        effective_provider=resolve_provider(cfg.provider, cfg.base_url),
        base_url=cfg.base_url,
        model=cfg.model,
        has_api_key=bool(cfg.api_key),
        default_models=DEFAULT_MODELS,
    )


@router.get("/ai-config", response_model=AIConfigStatus, dependencies=[Depends(verify_api_key)])
def get_ai_config() -> AIConfigStatus:
    """Return the active AI fallback configuration (without secrets)."""
    return _build_ai_status(_get_ai_config())


@router.post("/ai-config", response_model=AIConfigStatus, dependencies=[Depends(verify_api_key)])
def update_ai_config(payload: AIConfigUpdate) -> AIConfigStatus:
    """Update the active AI fallback base URL, provider, model, and optional API key."""
    global _ai_config
    with _ai_config_lock:
        current_key = _get_ai_config().api_key
        if payload.clear_api_key:
            next_key = ""
        elif payload.api_key is not None and payload.api_key.strip():
            next_key = payload.api_key.strip()
        else:
            next_key = current_key

        updated = AIConfig(
            provider=payload.provider,
            base_url=payload.base_url.strip(),
            model=payload.model.strip(),
            api_key=next_key,
        )
        _ai_config = updated
        save_ai_config_file(updated, AI_CONFIG_PATH)

    return _build_ai_status(updated)


@router.post("/ai-models", dependencies=[Depends(verify_api_key)])
def list_ai_models(payload: AIModelsRequest) -> dict:
    """Fetch available models from the specified or active AI endpoint."""
    current = _get_ai_config()
    provider = payload.provider or current.provider
    base_url = payload.base_url.strip() if payload.base_url is not None else current.base_url
    api_key = payload.api_key.strip() if (payload.api_key and payload.api_key.strip()) else current.api_key

    try:
        models = fetch_available_models(provider=provider, base_url=base_url, api_key=api_key)
        return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "models": DEFAULT_MODELS, "error": str(exc)}


@router.post("/ai-test", dependencies=[Depends(verify_api_key)])
def test_ai_model(payload: AITestRequest) -> dict:
    """Test connecting to the AI model directly and return its 1/0 classification decision."""
    current = _get_ai_config()
    test_cfg = AIConfig(
        provider=payload.provider or current.provider,
        base_url=payload.base_url.strip() if payload.base_url is not None else current.base_url,
        model=payload.model.strip() if (payload.model and payload.model.strip()) else current.model,
        api_key=payload.api_key.strip() if (payload.api_key and payload.api_key.strip()) else current.api_key,
    )
    effective = resolve_provider(test_cfg.provider, test_cfg.base_url)

    started = time.perf_counter()
    try:
        label, confident = classify_with_ai(payload.text, test_cfg)
        latency_ms = round((time.perf_counter() - started) * 1000)
        return {
            "ok": True,
            "label": label,
            "confident": confident,
            "provider": effective,
            "model": test_cfg.model,
            "latency_ms": latency_ms,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "provider": effective,
            "model": test_cfg.model,
            "latency_ms": latency_ms,
            "error": str(exc),
        }


@router.get("/check", response_model=CheckResponse, dependencies=[Depends(verify_api_key)])
def check_message_get(text: str = Query(..., description="Message text sent to the coaching institute bot.")) -> CheckResponse:
    """GET convenience alias for /check using query parameters."""
    return check_message(CheckRequest(text=text))


@router.post("/check", response_model=CheckResponse, dependencies=[Depends(verify_api_key)])
def check_message(payload: CheckRequest) -> CheckResponse:
    """Classify a message using rules, the local ML model, and AI fallback when uncertain."""
    started = time.perf_counter()
    raw_text = payload.text
    norm_text = normalize_text(raw_text)

    # 1 & 2. Deterministic rule filters run first without invoking ML or AI.
    blocked, _reason = is_blocked_by_rules(raw_text, norm_text)
    if blocked:
        elapsed = (time.perf_counter() - started) * 1000
        _record_usage(0, "rules", elapsed)
        return CheckResponse(label=0, score=0.0, source="rules")

    # Always classify whitelisted greetings (gvn / GVN / G V N) as genuine (1).
    if is_always_genuine(raw_text, norm_text):
        elapsed = (time.perf_counter() - started) * 1000
        _record_usage(1, "model", elapsed)
        return CheckResponse(label=1, score=1.0, source="model")

    # 3. Local TF-IDF + LogisticRegression probability for class 1.
    with _model_lock:
        model = _model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    p = float(model.predict_proba([norm_text])[0][1])
    score = round(p, 4)

    if p >= HIGH_CONFIDENCE_THRESHOLD:
        elapsed = (time.perf_counter() - started) * 1000
        _record_usage(1, "model", elapsed)
        return CheckResponse(label=1, score=score, source="model")
    if p <= LOW_CONFIDENCE_THRESHOLD:
        elapsed = (time.perf_counter() - started) * 1000
        _record_usage(0, "model", elapsed)
        return CheckResponse(label=0, score=score, source="model")

    # 4. Model is in doubt (0.3 < p < 0.7): consult configured AI model.
    global _last_ai_error
    try:
        ai_res = _classify_with_ai_detailed(raw_text)
        _last_ai_error = None
    except Exception as exc:
        _last_ai_error = str(exc)
        logger.warning("AI fallback triggered (%s); returning label=1.", exc)
        elapsed = (time.perf_counter() - started) * 1000
        _record_usage(1, "fallback", elapsed, ai_failed=True)
        return CheckResponse(label=1, score=score, source="fallback")

    # 5. Persist confident AI verdicts to grow the training dataset.
    if ai_res.confident:
        _append_confident_sample(raw_text, ai_res.label)

    elapsed = (time.perf_counter() - started) * 1000
    _record_usage(ai_res.label, "ai", elapsed, ai_result=ai_res)
    return CheckResponse(label=ai_res.label, score=score, source="ai")


def create_api_app(include_root_ui: bool = True) -> FastAPI:
    """Create a FastAPI application exposing all genuine-checker endpoints."""
    api = FastAPI(
        title="genuine-checker",
        description="Classifies coaching institute bot messages as genuine (1) or spam/abuse (0).",
        version="1.0.0",
        lifespan=lifespan,
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    api.include_router(router)
    if include_root_ui:
        api.add_api_route("/", gui_index, methods=["GET"], include_in_schema=False)
    return api


app = create_api_app(include_root_ui=True)
