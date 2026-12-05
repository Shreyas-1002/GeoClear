"""GeoClear Web Application Server.

FastAPI-powered production web server providing REST APIs and serving a high-performance
HTML/CSS/JS frontend for multimodal satellite cloud removal and genuine demonstration exploration.
"""

from __future__ import annotations

import base64
import gc
import importlib.util
import io
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

# Windows PROJ environment isolation (harmless no-op on Linux)
if "PROJ_LIB" in os.environ and "PostgreSQL" in os.environ["PROJ_LIB"]:
    site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
    rasterio_proj = os.path.join(site_packages, "rasterio", "proj_data")
    if os.path.isdir(rasterio_proj):
        os.environ["PROJ_LIB"] = rasterio_proj
        os.environ["PROJ_DATA"] = rasterio_proj

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from geoclear.types import (
    DeclaredData,
    Modality,
    SensorType,
    S2_BANDS_13,
)
from geoclear.registry import ModelRegistry
from geoclear.compatibility import CompatibilityEngine
from geoclear.io import (
    RasterValidationError,
    read_raster_file,
    validate_spatial_alignment,
    export_npz_bytes,
    export_png_bytes,
)
from geoclear.metrics import compute_evaluation_metrics, EvaluationMetrics
from geoclear.demo_data import generate_synthetic_verification_patch
from geoclear.ingestion import (
    LocalPatchFiles,
    discover_local_patch,
    load_local_patch,
    save_inference_outputs,
    validate_local_patch,
    parse_manifest_metadata,
)

# ---------------------------------------------------------------------------
# Environment & Production Configuration
# ---------------------------------------------------------------------------

logger = logging.getLogger("geoclear.server")
if not logger.handlers:
    logging.basicConfig(
        level=os.environ.get("GEOCLEAR_LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}

PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "0.0.0.0")
GEOCLEAR_DEMO_ONLY = _env_flag("GEOCLEAR_DEMO_ONLY", False)
GEOCLEAR_ALLOW_LOCAL_PATHS = _env_flag("GEOCLEAR_ALLOW_LOCAL_PATHS", False)
GEOCLEAR_SAVE_OUTPUTS = _env_flag("GEOCLEAR_SAVE_OUTPUTS", False)
GEOCLEAR_MAX_UPLOAD_MB = max(1, int(os.environ.get("GEOCLEAR_MAX_UPLOAD_MB", "25")))
GEOCLEAR_MAX_UPLOAD_BYTES = GEOCLEAR_MAX_UPLOAD_MB * 1024 * 1024
GEOCLEAR_MAX_INFER_DIM = max(64, int(os.environ.get("GEOCLEAR_MAX_INFER_DIM", "256")))
GEOCLEAR_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("GEOCLEAR_ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]

_ALLOWED_DATA_ROOT = (_ROOT / "data").resolve()
_DEMO_ARTIFACTS_ROOT = (_ROOT / "demo_artifacts").resolve()

_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
_RASTERIO_AVAILABLE = importlib.util.find_spec("rasterio") is not None


def _get_live_capabilities() -> Dict[str, Any]:
    """Inspect real checkpoint availability and runtime mode without inventing readiness."""
    live_models: Dict[str, bool] = {}
    for card in ModelRegistry.list_models():
        live_models[card.model_id] = bool(
            (not GEOCLEAR_DEMO_ONLY) and _TORCH_AVAILABLE and card.checkpoint_present_locally
        )
    return {
        "demo_only": GEOCLEAR_DEMO_ONLY,
        "torch_available": _TORCH_AVAILABLE,
        "rasterio_available": _RASTERIO_AVAILABLE,
        "live_models": live_models,
        "live_inference_enabled": any(live_models.values()),
    }


# ---------------------------------------------------------------------------
# FastAPI App Initialization & Hardened Middleware
# ---------------------------------------------------------------------------

app = FastAPI(
    title="GeoClear — Earth Observation AI Platform",
    description="Multimodal Earth-Observation Satellite Cloud Removal Interface",
    version="2.0.0",
    debug=False,
)

if GEOCLEAR_ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=GEOCLEAR_ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-GeoClear-Session"],
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Prevent internal stack traces or filesystem paths from leaking to public clients."""
    logger.exception("Unhandled error while processing %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"status": "error", "detail": "An internal server error occurred."},
    )


# ---------------------------------------------------------------------------
# Bounded Multi-Session In-Memory State & Single-Inference Lock
# ---------------------------------------------------------------------------

class WorkingState:
    def __init__(self) -> None:
        self.sar_arr: Optional[np.ndarray] = None
        self.opt_arr: Optional[np.ndarray] = None
        self.ref_arr: Optional[np.ndarray] = None
        self.patch_meta: Optional[Dict[str, Any]] = None
        self.patch_files: Optional[LocalPatchFiles] = None
        self.data_source_mode: str = "none"  # "real_local", "synthetic", "upload", "precomputed_demo"
        self.selected_model_id: str = "ecrformer"
        self.last_result: Optional[Any] = None
        self.last_metrics: Optional[EvaluationMetrics] = None
        self.saved_paths: Optional[Dict[str, str]] = None
        self.dataset_title: str = "No Data Loaded"
        # Precomputed demonstration fields (strictly separated from live inference)
        self.is_precomputed_demo: bool = False
        self.demo_city: Optional[str] = None
        self.demo_reconstructed_ms: Optional[np.ndarray] = None
        self.demo_recon_png_bytes: Optional[bytes] = None
        self.demo_manifest: Optional[Dict[str, Any]] = None
        self.last_accessed: float = time.monotonic()

    def clear_demo(self) -> None:
        self.is_precomputed_demo = False
        self.demo_city = None
        self.demo_reconstructed_ms = None
        self.demo_recon_png_bytes = None
        self.demo_manifest = None


class SessionStore:
    """Bounded LRU/TTL session store protecting public deployments from cross-user collisions & OOM."""

    MAX_SESSIONS = 16
    TTL_SECONDS = 1800.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.default_state = WorkingState()
        self._sessions: Dict[str, WorkingState] = {}

    def get(self, session_id: Optional[str]) -> WorkingState:
        if not session_id or session_id == "default":
            self.default_state.last_accessed = time.monotonic()
            return self.default_state

        safe_id = session_id[:64]
        now = time.monotonic()
        with self._lock:
            expired = [
                k for k, v in self._sessions.items()
                if (now - v.last_accessed) > self.TTL_SECONDS
            ]
            for k in expired:
                del self._sessions[k]

            if safe_id not in self._sessions:
                if len(self._sessions) >= self.MAX_SESSIONS:
                    oldest_key = min(self._sessions.keys(), key=lambda k: self._sessions[k].last_accessed)
                    del self._sessions[oldest_key]
                self._sessions[safe_id] = WorkingState()

            st = self._sessions[safe_id]
            st.last_accessed = now
            return st


_sessions = SessionStore()
# Preserved as module-level alias for direct unit-test compatibility
state = _sessions.default_state

_INFERENCE_LOCK = threading.Lock()
_ADAPTER_CACHE_LOCK = threading.Lock()
_CACHED_ADAPTER: Tuple[Optional[str], Optional[Any]] = (None, None)


def _get_session_state(x_geoclear_session: Optional[str] = None, session_id: Optional[str] = None) -> WorkingState:
    return _sessions.get(x_geoclear_session or session_id)


def _get_or_load_adapter(model_id: str) -> Tuple[Any, str]:
    """Load and cache one model adapter at a time to prevent double-model RAM retention."""
    global _CACHED_ADAPTER
    with _ADAPTER_CACHE_LOCK:
        cached_id, cached_obj = _CACHED_ADAPTER
        if cached_id == model_id and cached_obj is not None:
            return cached_obj, ("ECRformer-Light" if model_id == "ecrformer" else "DSen2-CR (CARL)")

        # Release previous model before loading the next to keep peak RSS low
        if cached_obj is not None:
            _CACHED_ADAPTER = (None, None)
            del cached_obj
            gc.collect()

        if model_id == "ecrformer":
            from geoclear.adapters.ecrformer_adapter import ECRformerAdapter
            adapter = ECRformerAdapter(variant="light", device="cpu")
            name = "ECRformer-Light"
        else:
            from geoclear.adapters.dsen2cr_adapter import DSen2CRAdapter
            adapter = DSen2CRAdapter(device="cpu")
            name = "DSen2-CR (CARL)"

        _CACHED_ADAPTER = (model_id, adapter)
        return adapter, name


# ---------------------------------------------------------------------------
# Helper Functions: Path Guard, Bounded Uploads, Image Encoding
# ---------------------------------------------------------------------------

def _resolve_safe_local_folder(folder_path: str) -> Path:
    """Restrict local folder access to `_ROOT/data` unless explicitly unlocked for local dev."""
    raw = (folder_path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Folder path cannot be empty.")

    candidate = Path(raw)
    resolved = candidate.resolve() if candidate.is_absolute() else (_ROOT / candidate).resolve()

    if not GEOCLEAR_ALLOW_LOCAL_PATHS:
        if resolved != _ALLOWED_DATA_ROOT and not resolved.is_relative_to(_ALLOWED_DATA_ROOT):
            raise HTTPException(
                status_code=403,
                detail="Access outside the approved 'data/' directory is disabled in public mode.",
            )
    return resolved


async def _read_upload_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    """Stream upload in chunks and abort immediately if size exceeds `max_bytes`."""
    chunks: List[bytes] = []
    total = 0
    chunk_size = 1024 * 1024  # 1 MB
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} exceeds maximum allowed upload size of {GEOCLEAR_MAX_UPLOAD_MB} MB.",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail=f"{label} file is empty.")
    return b"".join(chunks)


def array_to_base64_png(arr_rgb_uint8: np.ndarray) -> str:
    """Encode an RGB uint8 array (H, W, 3) to a base64 PNG data URL."""
    img = Image.fromarray(arr_rgb_uint8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def png_file_to_base64_url(path: Path) -> str:
    """Read a PNG file from disk and encode as a base64 PNG data URL."""
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def array_greyscale_to_base64_png(arr_2d: np.ndarray) -> str:
    """Encode a 2D float array (H, W) to normalized greyscale base64 PNG data URL."""
    c_min, c_max = float(arr_2d.min()), float(arr_2d.max())
    denom = c_max - c_min if (c_max - c_min) > 1e-8 else 1.0
    norm = np.clip((arr_2d - c_min) / denom, 0.0, 1.0)
    uint8_img = (norm * 255.0).astype(np.uint8)
    img = Image.fromarray(uint8_img, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def get_optical_preview(opt_data: np.ndarray) -> str:
    """Generate 3x-brightness RGB preview for 13-band Sentinel-2 array."""
    rgb = opt_data[[3, 2, 1], :, :].transpose(1, 2, 0).copy()
    if rgb.max() > 1.5:
        rgb = np.clip(rgb / 10000.0, 0.0, 1.0)
    else:
        rgb = np.clip(rgb, 0.0, 1.0)
    stretched = np.clip(rgb * 3.0, 0.0, 1.0)
    uint8_rgb = (stretched * 255.0).astype(np.uint8)
    return array_to_base64_png(uint8_rgb)


def get_sar_preview(sar_data: np.ndarray) -> str:
    """Generate false-color RGB preview for 2-band Sentinel-1 SAR (VV, VH in dB)."""
    vv = sar_data[0].copy()
    vh = sar_data[1].copy()
    vv_norm = np.clip((vv - (-25.0)) / 25.0, 0.0, 1.0)
    vh_norm = np.clip((vh - (-32.5)) / 32.5, 0.0, 1.0)
    ratio = np.clip((vv - vh) / 15.0, 0.0, 1.0)
    composite = np.stack([vv_norm, vh_norm, ratio], axis=-1)
    uint8_sar = (composite * 255.0).astype(np.uint8)
    return array_to_base64_png(uint8_sar)


# ---------------------------------------------------------------------------
# API Endpoints: Health & Status
# ---------------------------------------------------------------------------

@app.get("/healthz")
def health_check():
    """Lightweight liveness/readiness endpoint for Cloud Run / container probes."""
    caps = _get_live_capabilities()
    return {
        "status": "ok",
        "live_inference_enabled": caps["live_inference_enabled"],
        "demo_available": _DEMO_ARTIFACTS_ROOT.is_dir(),
        "operational_live_models": [k for k, v in caps["live_models"].items() if v],
    }


@app.get("/api/status")
def get_system_status(x_geoclear_session: Optional[str] = Header(default=None)):
    """Return platform status, live-inference capabilities, and active session state."""
    sess = _get_session_state(x_geoclear_session)
    caps = _get_live_capabilities()

    has_sar = sess.sar_arr is not None
    has_opt = sess.opt_arr is not None
    has_ref = sess.ref_arr is not None

    shape = None
    if has_opt and sess.opt_arr is not None:
        shape = [int(x) for x in sess.opt_arr.shape]
    elif sess.demo_reconstructed_ms is not None:
        shape = [int(x) for x in sess.demo_reconstructed_ms.shape]

    return {
        "status": "ready",
        "data_source_mode": sess.data_source_mode,
        "dataset_title": sess.dataset_title,
        "has_sar": has_sar,
        "has_opt": has_opt,
        "has_ref": has_ref,
        "dimensions": shape,
        "selected_model_id": sess.selected_model_id,
        "has_result": (sess.last_result is not None) or (sess.demo_reconstructed_ms is not None),
        "is_precomputed_demo": sess.is_precomputed_demo,
        "demo_city": sess.demo_city,
        "live_inference_enabled": caps["live_inference_enabled"],
        "live_models": caps["live_models"],
        "demo_only": caps["demo_only"],
        "max_upload_mb": GEOCLEAR_MAX_UPLOAD_MB,
        "max_infer_dim": GEOCLEAR_MAX_INFER_DIM,
    }


@app.get("/api/models")
def get_available_models(x_geoclear_session: Optional[str] = Header(default=None)):
    """Return the operational models registered in GeoClear with honest runtime readiness."""
    sess = _get_session_state(x_geoclear_session)
    caps = _get_live_capabilities()
    models_data = []
    for card in ModelRegistry.list_models():
        live_ready = caps["live_models"].get(card.model_id, False)
        models_data.append({
            "model_id": card.model_id,
            "display_name": card.display_name,
            "description": card.description,
            "paper_citation": card.paper_citation,
            "paper_url": card.paper_url,
            "framework": card.framework,
            "framework_version": card.framework_version,
            "readiness_status": card.readiness_status.value,
            "verification_status": card.verification_status.value,
            "checkpoint_present": card.checkpoint_present_locally,
            "live_available": live_ready,
            "demo_available": (_DEMO_ARTIFACTS_ROOT / "mumbai" / card.model_id / "manifest.json").is_file(),
            "channels": card.input_requirements.expected_channels,
            "modalities": [m.value for m in card.input_requirements.required_modalities],
            "sensors": [s.value for s in card.input_requirements.required_sensors],
            "parameters": "~3.70M" if card.model_id == "ecrformer" else "~18.87M",
            "latency": "~3.9s CPU" if card.model_id == "ecrformer" else "~11.5s CPU",
            "family": "Vision Transformer" if card.model_id == "ecrformer" else "Deep ResNet (CARL)",
        })
    return {
        "models": models_data,
        "selected": sess.selected_model_id,
        "live_inference_enabled": caps["live_inference_enabled"],
    }


@app.post("/api/models/select")
def select_model(
    model_id: str = Form(...),
    x_geoclear_session: Optional[str] = Header(default=None),
):
    """Set the active operational model for inference or demonstration."""
    if model_id not in {"ecrformer", "dsen2_cr"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model ID '{model_id}'. Must be 'ecrformer' or 'dsen2_cr'.",
        )
    sess = _get_session_state(x_geoclear_session)
    sess.selected_model_id = model_id
    return {"status": "success", "selected_model_id": model_id}


@app.post("/api/declare")
def evaluate_data_declaration(
    has_s1: bool = Form(True),
    has_s2: bool = Form(True),
    optical_bands: str = Form("13"),  # "13" or "3"
    sar_vv: bool = Form(True),
    sar_vh: bool = Form(True),
    temporal_count: int = Form(1),
    has_reference: bool = Form(False),
    height: int = Form(256),
    width: int = Form(256),
):
    """Run strict compatibility check based on declared physics and sensors."""
    modalities = set()
    sensors = set()

    if has_s1:
        sensors.add(SensorType.SENTINEL_1)
    if has_s2:
        sensors.add(SensorType.SENTINEL_2)

    if optical_bands == "13":
        b_set = set(S2_BANDS_13)
        modalities.add(Modality.OPTICAL)
        modalities.add(Modality.MULTISPECTRAL)
    else:
        b_set = {"B4", "B3", "B2"}
        modalities.add(Modality.OPTICAL)

    pols = set()
    if has_s1:
        if sar_vv:
            pols.add("VV")
        if sar_vh:
            pols.add("VH")
        if pols:
            modalities.add(Modality.SAR)

    if temporal_count >= 2:
        modalities.add(Modality.MULTI_TEMPORAL)

    try:
        declared = DeclaredData(
            modalities=modalities,
            sensors=sensors,
            optical_bands=b_set,
            sar_polarizations=pols,
            temporal_observations=temporal_count,
            has_clear_optical_reference=has_reference,
            has_ground_truth_reference=has_reference,
            image_height=height,
            image_width=width,
        )
        report = CompatibilityEngine.evaluate(declared)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    compat_list = []
    for res in report.compatible_models:
        card = ModelRegistry.get_model(res.model_id)
        compat_list.append({
            "model_id": res.model_id,
            "display_name": card.display_name if card else res.model_name,
            "is_compatible": res.is_compatible,
            "is_executable": res.is_executable,
            "description": card.description if card else "",
            "blockers": res.execution_blockers,
        })

    incompat_list = []
    for res in report.incompatible_models:
        card = ModelRegistry.get_model(res.model_id)
        incompat_list.append({
            "model_id": res.model_id,
            "display_name": card.display_name if card else res.model_name,
            "reasons": res.exclusion_reasons,
            "missing_inputs": res.missing_inputs,
        })

    return {
        "status": "success",
        "compatible_count": len(report.compatible_models),
        "incompatible_count": len(report.incompatible_models),
        "compatible": compat_list,
        "incompatible": incompat_list,
    }


# ---------------------------------------------------------------------------
# API Endpoints: Genuine Precomputed Demonstration Mode
# ---------------------------------------------------------------------------

@app.get("/api/demo/list")
def list_demonstrations():
    """List genuine precomputed experimental demonstrations available for exploration."""
    demos: List[Dict[str, Any]] = []
    specs = [
        ("mumbai", "Mumbai Dadar, India", "256x256, 10m GSD, EPSG:32643", "99.58% Monsoon Overcast", "-10 days (2023-06-06)"),
        ("munich", "Munich, Germany", "256x256, 10m GSD, EPSG:32632", "100.0% Thick Cumulus Cover", "-17 days (2023-06-25)"),
    ]
    for city_key, label, grid, cloud_cover, temporal_offset in specs:
        city_dir = _DEMO_ARTIFACTS_ROOT / city_key
        if not city_dir.is_dir():
            continue
        avail_models = [
            mid for mid in ("ecrformer", "dsen2_cr")
            if (city_dir / mid / "manifest.json").is_file()
            and (city_dir / mid / "reconstructed_13bands.npz").is_file()
        ]
        if avail_models:
            demos.append({
                "city_id": city_key,
                "label": label,
                "grid": grid,
                "cloud_cover": cloud_cover,
                "temporal_offset": temporal_offset,
                "models": avail_models,
            })
    return {"status": "success", "demonstrations": demos}


@app.post("/api/demo/load")
def load_precomputed_demonstration(
    city: str = Form("mumbai"),
    model_id: str = Form("ecrformer"),
    x_geoclear_session: Optional[str] = Header(default=None),
):
    """Load genuine precomputed experimental outputs (never fabricated) into the session."""
    city_key = city.strip().lower()
    if city_key not in {"munich", "mumbai"}:
        raise HTTPException(status_code=404, detail="Unknown demonstration city. Choose 'munich' or 'mumbai'.")
    if model_id not in {"ecrformer", "dsen2_cr"}:
        raise HTTPException(status_code=400, detail="Invalid model ID. Choose 'ecrformer' or 'dsen2_cr'.")

    city_dir = _DEMO_ARTIFACTS_ROOT / city_key
    model_dir = city_dir / model_id
    manifest_path = model_dir / "manifest.json"
    npz_path = model_dir / "reconstructed_13bands.npz"
    recon_png_path = model_dir / "reconstructed_rgb.png"
    cloudy_png_path = city_dir / "cloudy_rgb.png"
    sar_png_path = city_dir / "sar_composite.png"
    ref_png_path = city_dir / "reference_rgb.png"

    required_paths = [manifest_path, npz_path, recon_png_path, cloudy_png_path, sar_png_path]
    if not all(p.is_file() for p in required_paths):
        raise HTTPException(status_code=404, detail="Precomputed demonstration artifacts are unavailable on disk.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as npz:
        key = "reconstructed" if "reconstructed" in npz.files else npz.files[0]
        recon_arr = np.asarray(npz[key], dtype=np.float32)

    recon_png_bytes = recon_png_path.read_bytes()
    recon_preview = f"data:image/png;base64,{base64.b64encode(recon_png_bytes).decode('ascii')}"
    cloudy_preview = png_file_to_base64_url(cloudy_png_path)
    sar_preview = png_file_to_base64_url(sar_png_path)
    ref_preview = png_file_to_base64_url(ref_png_path) if ref_png_path.is_file() else None

    eval_block = manifest.get("evaluation", {})
    raw_metrics = eval_block.get("metrics") if eval_block.get("reference_provided") else None
    metrics_dict = None
    if raw_metrics:
        metrics_dict = {
            "mae": raw_metrics.get("multispectral_mae"),
            "rmse": raw_metrics.get("multispectral_rmse"),
            "rgb_psnr": raw_metrics.get("rgb_psnr_db"),
            "rgb_ssim": raw_metrics.get("rgb_ssim"),
            "per_band_mae": raw_metrics.get("per_band_mae"),
            "per_band_rmse": raw_metrics.get("per_band_rmse"),
        }

    model_info = manifest.get("model", {})
    out_stats = manifest.get("output_statistics", {})
    city_label = "Munich, Germany" if city_key == "munich" else "Mumbai Dadar, India"
    model_display = "ECRformer-Light" if model_id == "ecrformer" else "DSen2-CR (CARL)"

    sess = _get_session_state(x_geoclear_session)
    sess.sar_arr = None
    sess.opt_arr = None
    sess.ref_arr = None
    sess.patch_meta = manifest.get("inputs")
    sess.patch_files = None
    sess.last_result = None
    sess.last_metrics = None
    sess.saved_paths = None
    sess.data_source_mode = "precomputed_demo"
    sess.selected_model_id = model_id
    sess.dataset_title = f"{city_label} — Precomputed Demo ({model_display})"
    sess.is_precomputed_demo = True
    sess.demo_city = city_key
    sess.demo_reconstructed_ms = recon_arr
    sess.demo_recon_png_bytes = recon_png_bytes
    sess.demo_manifest = manifest

    return {
        "status": "success",
        "is_precomputed_demo": True,
        "city": city_key,
        "city_label": city_label,
        "dataset_title": sess.dataset_title,
        "model_id": model_id,
        "model_name": model_display,
        "latency_ms": round(float(model_info.get("inference_time_ms", 0.0)), 2),
        "device": "PRECOMPUTED (Offline CPU Run)",
        "output_min": round(float(out_stats.get("output_min", float(recon_arr.min()))), 4),
        "output_max": round(float(out_stats.get("output_max", float(recon_arr.max()))), 4),
        "finite_valid": bool(np.all(np.isfinite(recon_arr))),
        "has_reference": ref_preview is not None,
        "cloudy_preview": cloudy_preview,
        "sar_preview": sar_preview,
        "reconstructed_preview": recon_preview,
        "ref_preview": ref_preview,
        "metrics": metrics_dict,
        "timestamp_utc": manifest.get("timestamp_utc"),
        "crs": manifest.get("inputs", {}).get("crs"),
        "dimensions": list(recon_arr.shape),
        "scientific_disclaimer": manifest.get("scientific_disclaimer"),
    }


# ---------------------------------------------------------------------------
# API Endpoints: Data Ingestion (Local Allowlisted / Synthetic / Upload)
# ---------------------------------------------------------------------------

@app.post("/api/ingest/inspect_local")
def inspect_local_folder(folder_path: str = Form("data/real_patch")):
    """Non-destructively inspect files, metadata, and manifest inside the allowlisted data directory."""
    dir_p = _resolve_safe_local_folder(folder_path)
    if not dir_p.is_dir():
        return {
            "status": "error",
            "message": "Requested data directory is not present on this server.",
            "is_valid": False,
        }

    if not _RASTERIO_AVAILABLE:
        return {
            "status": "error",
            "message": "Raster inspection requires rasterio/GDAL, which is disabled in demo-only mode.",
            "is_valid": False,
        }

    discovered = discover_local_patch(dir_p)
    val_report = validate_local_patch(discovered)

    manifest_info = None
    if discovered.manifest_data:
        parsed_m = parse_manifest_metadata(discovered.manifest_data)
        raw_m = discovered.manifest_data
        manifest_info = {
            "dataset_name": raw_m.get("dataset_name") or parsed_m.get("dataset_name", "Unknown"),
            "location": raw_m.get("location") or parsed_m.get("location", "N/A"),
            "crs": raw_m.get("crs") or parsed_m.get("crs", "N/A"),
            "s2_sensing_date": parsed_m.get("s2_sensing_date") or raw_m.get("target_date", "N/A"),
            "s1_sensing_date": parsed_m.get("s1_sensing_date") or raw_m.get("sar_date", "N/A"),
            "reference_date": parsed_m.get("reference_date") or raw_m.get("reference_date", "N/A"),
            "temporal_offset_hours": parsed_m.get("temporal_offset_hours"),
            "cloud_percent": raw_m.get("target_roi_cloud_percent") or parsed_m.get("cloud_assessment", {}).get("aoi_mean_cloud_probability_percent"),
            "reference_cloud_percent": raw_m.get("reference_roi_cloud_percent"),
        }

    try:
        rel_folder = str(dir_p.relative_to(_ROOT)).replace("\\", "/")
    except ValueError:
        rel_folder = dir_p.name

    return {
        "status": "success",
        "folder": rel_folder,
        "sar_file": discovered.sar_path.name if discovered.sar_path else None,
        "opt_file": discovered.opt_path.name if discovered.opt_path else None,
        "ref_file": discovered.ref_path.name if discovered.ref_path else None,
        "manifest_file": discovered.manifest_path.name if discovered.manifest_path else None,
        "is_valid": val_report.is_valid,
        "errors": val_report.errors,
        "warnings": val_report.warnings,
        "sar_meta": val_report.sar_meta,
        "opt_meta": val_report.opt_meta,
        "ref_meta": val_report.ref_meta,
        "manifest": manifest_info,
    }


@app.post("/api/ingest/load_local")
def load_local_folder_rasters(
    folder_path: str = Form("data/real_patch"),
    x_geoclear_session: Optional[str] = Header(default=None),
):
    """Load validated rasters from an allowlisted local data directory into session memory."""
    dir_p = _resolve_safe_local_folder(folder_path)
    if not dir_p.is_dir():
        raise HTTPException(status_code=404, detail="Requested local patch directory was not found.")
    if not _RASTERIO_AVAILABLE:
        raise HTTPException(status_code=503, detail="GeoTIFF ingestion is disabled in lightweight demo mode.")

    discovered = discover_local_patch(dir_p)
    val_report = validate_local_patch(discovered)

    if not val_report.is_valid:
        raise HTTPException(status_code=400, detail="; ".join(val_report.errors))

    sar_arr, opt_arr, ref_arr, patch_meta = load_local_patch(discovered)
    if max(opt_arr.shape[1], opt_arr.shape[2]) > GEOCLEAR_MAX_INFER_DIM:
        raise HTTPException(
            status_code=400,
            detail=f"Spatial dimensions {opt_arr.shape[1]}x{opt_arr.shape[2]} exceed limit ({GEOCLEAR_MAX_INFER_DIM}x{GEOCLEAR_MAX_INFER_DIM}).",
        )

    sess = _get_session_state(x_geoclear_session)
    sess.clear_demo()
    sess.sar_arr = sar_arr
    sess.opt_arr = opt_arr
    sess.ref_arr = ref_arr
    sess.patch_meta = patch_meta
    sess.patch_files = discovered
    sess.data_source_mode = "real_local"
    sess.dataset_title = (patch_meta.get("manifest") or {}).get("dataset_name", f"Local Patch ({dir_p.name})")
    sess.last_result = None
    sess.last_metrics = None
    sess.saved_paths = None

    cloudy_preview = get_optical_preview(opt_arr)
    sar_preview = get_sar_preview(sar_arr)
    ref_preview = get_optical_preview(ref_arr) if ref_arr is not None else None
    manifest_meta = parse_manifest_metadata(patch_meta.get("manifest", {})) if patch_meta else {}

    return {
        "status": "success",
        "is_precomputed_demo": False,
        "dataset_title": sess.dataset_title,
        "sar_shape": list(sar_arr.shape),
        "opt_shape": list(opt_arr.shape),
        "has_reference": ref_arr is not None,
        "cloudy_preview": cloudy_preview,
        "sar_preview": sar_preview,
        "ref_preview": ref_preview,
        "manifest": manifest_meta,
    }


@app.post("/api/ingest/synthetic")
def load_synthetic_demo(x_geoclear_session: Optional[str] = Header(default=None)):
    """Generate and load reproducible 128x128 synthetic verification tensors."""
    sar_arr, opt_arr, ref_arr = generate_synthetic_verification_patch(height=128, width=128, seed=42)
    sess = _get_session_state(x_geoclear_session)
    sess.clear_demo()
    sess.sar_arr = sar_arr
    sess.opt_arr = opt_arr
    sess.ref_arr = ref_arr
    sess.patch_meta = {
        "dataset_name": "Synthetic Verification Patch",
        "location": "Synthetic Demonstration (Deterministic Seed 42)",
        "crs": "EPSG:32632",
        "grid_x_min": 500000.0,
        "grid_y_max": 5000000.0,
        "pixel_size_m": 10.0,
        "height_pixels": 128,
        "width_pixels": 128,
    }
    sess.patch_files = None
    sess.data_source_mode = "synthetic"
    sess.dataset_title = "Synthetic Demonstration Patch (128x128)"
    sess.last_result = None
    sess.last_metrics = None
    sess.saved_paths = None

    cloudy_preview = get_optical_preview(opt_arr)
    sar_preview = get_sar_preview(sar_arr)
    ref_preview = get_optical_preview(ref_arr)

    return {
        "status": "success",
        "is_precomputed_demo": False,
        "dataset_title": sess.dataset_title,
        "sar_shape": list(sar_arr.shape),
        "opt_shape": list(opt_arr.shape),
        "has_reference": True,
        "cloudy_preview": cloudy_preview,
        "sar_preview": sar_preview,
        "ref_preview": ref_preview,
        "is_synthetic": True,
    }


@app.post("/api/ingest/upload")
async def upload_rasters(
    sar_file: UploadFile = File(...),
    opt_file: UploadFile = File(...),
    ref_file: Optional[UploadFile] = File(None),
    x_geoclear_session: Optional[str] = Header(default=None),
):
    """Upload bounded rasters via browser (GeoTIFF / NPZ / NPY) and load into session memory."""
    try:
        sar_bytes = await _read_upload_bounded(sar_file, GEOCLEAR_MAX_UPLOAD_BYTES, "Sentinel-1 SAR")
        opt_bytes = await _read_upload_bounded(opt_file, GEOCLEAR_MAX_UPLOAD_BYTES, "Sentinel-2 Optical")
        sar_arr, sar_meta = read_raster_file(sar_bytes, expected_channels=2, name="Sentinel-1 SAR")
        opt_arr, opt_meta = read_raster_file(opt_bytes, expected_channels=13, name="Sentinel-2 Optical")

        if max(opt_arr.shape[1], opt_arr.shape[2]) > GEOCLEAR_MAX_INFER_DIM:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Uploaded image dimensions ({opt_arr.shape[1]}x{opt_arr.shape[2]}) exceed the server limit "
                    f"of {GEOCLEAR_MAX_INFER_DIM}x{GEOCLEAR_MAX_INFER_DIM} pixels."
                ),
            )

        is_aligned, align_notes = validate_spatial_alignment(
            sar_meta, opt_meta, sar_shape=sar_arr.shape, opt_shape=opt_arr.shape
        )
        if not is_aligned:
            raise HTTPException(status_code=400, detail="Spatial alignment error: " + "; ".join(align_notes))

        ref_arr = None
        if ref_file is not None and ref_file.filename:
            ref_bytes = await _read_upload_bounded(ref_file, GEOCLEAR_MAX_UPLOAD_BYTES, "Clear Optical Reference")
            ref_arr, _ = read_raster_file(ref_bytes, expected_channels=13, name="Clear Optical Reference")
            if ref_arr.shape != opt_arr.shape:
                ref_arr = None

        sar_name = Path(sar_file.filename or "sar").name
        opt_name = Path(opt_file.filename or "optical").name

        sess = _get_session_state(x_geoclear_session)
        sess.clear_demo()
        sess.sar_arr = sar_arr
        sess.opt_arr = opt_arr
        sess.ref_arr = ref_arr
        sess.patch_meta = {
            "dataset_name": f"Uploaded ({opt_name})",
            "crs": opt_meta.get("crs", "Unknown") if opt_meta else "Unknown",
            "height_pixels": int(opt_arr.shape[1]),
            "width_pixels": int(opt_arr.shape[2]),
        }
        sess.patch_files = None
        sess.data_source_mode = "upload"
        sess.dataset_title = f"Uploaded Imagery ({sar_name} + {opt_name})"
        sess.last_result = None
        sess.last_metrics = None
        sess.saved_paths = None

        cloudy_preview = get_optical_preview(opt_arr)
        sar_preview = get_sar_preview(sar_arr)
        ref_preview = get_optical_preview(ref_arr) if ref_arr is not None else None

        return {
            "status": "success",
            "is_precomputed_demo": False,
            "dataset_title": sess.dataset_title,
            "sar_shape": list(sar_arr.shape),
            "opt_shape": list(opt_arr.shape),
            "has_reference": ref_arr is not None,
            "cloudy_preview": cloudy_preview,
            "sar_preview": sar_preview,
            "ref_preview": ref_preview,
            "align_notes": align_notes,
        }
    except HTTPException:
        raise
    except (RasterValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error during raster upload")
        raise HTTPException(status_code=400, detail="Could not parse uploaded raster files.")


# ---------------------------------------------------------------------------
# API Endpoints: Live Inference & Multispectral Inspection
# ---------------------------------------------------------------------------

@app.post("/api/reconstruct")
def execute_reconstruction(
    model_id: Optional[str] = Form(None),
    x_geoclear_session: Optional[str] = Header(default=None),
):
    """Execute real forward pass inference using the selected operational model."""
    sess = _get_session_state(x_geoclear_session)
    if sess.sar_arr is None or sess.opt_arr is None:
        raise HTTPException(
            status_code=400,
            detail="No live satellite arrays loaded in this session. Load synthetic data, upload rasters, or explore a Precomputed Demo.",
        )

    target_model_id = model_id or sess.selected_model_id
    if target_model_id not in {"ecrformer", "dsen2_cr"}:
        raise HTTPException(status_code=400, detail=f"Invalid model '{target_model_id}'.")

    caps = _get_live_capabilities()
    if caps["demo_only"]:
        raise HTTPException(
            status_code=503,
            detail=(
                "Live PyTorch inference is disabled in Demonstration-Only hosting mode to stay within memory limits. "
                "Please use the Munich & Mumbai Precomputed Demonstrations."
            ),
        )
    if not caps["torch_available"] or not caps["live_models"].get(target_model_id, False):
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model '{target_model_id}' is not operational on this host because its pretrained checkpoint "
                f"or PyTorch runtime is unavailable. Please explore the verified Precomputed Demonstrations."
            ),
        )

    if max(sess.opt_arr.shape[1], sess.opt_arr.shape[2]) > GEOCLEAR_MAX_INFER_DIM:
        raise HTTPException(
            status_code=400,
            detail=f"Input dimensions exceed maximum live inference cap ({GEOCLEAR_MAX_INFER_DIM}x{GEOCLEAR_MAX_INFER_DIM}).",
        )

    sess.selected_model_id = target_model_id

    acquired = _INFERENCE_LOCK.acquire(timeout=15.0)
    if not acquired:
        raise HTTPException(
            status_code=503,
            detail="Inference worker is currently busy processing another request. Please retry in a few seconds.",
        )

    try:
        t0 = time.perf_counter()
        adapter, model_name = _get_or_load_adapter(target_model_id)
        result = adapter.predict(sess.sar_arr, sess.opt_arr)
        latency_ms = (time.perf_counter() - t0) * 1000.0
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=f"Checkpoint for '{target_model_id}' is unavailable on disk.")
    except Exception:
        logger.exception("Inference failed for model %s", target_model_id)
        raise HTTPException(status_code=500, detail="Model inference failed due to an internal runtime error.")
    finally:
        _INFERENCE_LOCK.release()

    # Scientifically compute metrics if clear optical reference is available
    metrics = None
    metrics_dict = None
    if sess.ref_arr is not None:
        ref = sess.ref_arr
        if ref.shape == result.reconstructed_multispectral.shape and np.isfinite(ref).all():
            ref_norm = np.clip(ref, 0.0, 10000.0) / 10000.0 if ref.max() > 1.5 else ref
            metrics = compute_evaluation_metrics(result.reconstructed_multispectral, ref_norm)
            metrics_dict = {
                "mae": round(float(metrics.mae), 4),
                "rmse": round(float(metrics.rmse), 4),
                "rgb_psnr": round(float(metrics.rgb_psnr), 2),
                "rgb_ssim": round(float(metrics.rgb_ssim), 4),
                "per_band_mae": {k: round(float(v), 5) for k, v in metrics.per_band_mae.items()},
                "per_band_rmse": {k: round(float(v), 5) for k, v in metrics.per_band_rmse.items()},
            }

    # Persist outputs to disk ONLY when explicitly enabled (avoid container disk bloat)
    saved_paths = None
    if GEOCLEAR_SAVE_OUTPUTS and sess.data_source_mode == "real_local" and sess.patch_meta:
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        out_dir = _ROOT / "outputs" / f"run_{target_model_id}_{timestamp_str}"
        saved_paths = save_inference_outputs(
            output_dir=out_dir,
            result=result,
            patch_metadata=sess.patch_meta,
            patch_files=sess.patch_files,
            evaluation_metrics=metrics,
        )
        saved_paths = {k: Path(v).name for k, v in saved_paths.items()}

    sess.clear_demo()
    sess.last_result = result
    sess.last_metrics = metrics
    sess.saved_paths = saved_paths

    recon_preview = array_to_base64_png(result.reconstructed_rgb_preview)
    cloudy_preview = array_to_base64_png(result.input_cloudy_rgb_preview)
    sar_preview = array_to_base64_png(result.input_sar_preview)
    ref_preview = get_optical_preview(sess.ref_arr) if sess.ref_arr is not None else None

    return {
        "status": "success",
        "is_precomputed_demo": False,
        "model_id": target_model_id,
        "model_name": model_name,
        "latency_ms": round(latency_ms, 2),
        "device": str(result.device).upper(),
        "output_min": round(float(result.metadata["output_min"]), 4),
        "output_max": round(float(result.metadata["output_max"]), 4),
        "finite_valid": bool(np.all(np.isfinite(result.reconstructed_multispectral))),
        "reconstructed_preview": recon_preview,
        "cloudy_preview": cloudy_preview,
        "sar_preview": sar_preview,
        "ref_preview": ref_preview,
        "metrics": metrics_dict,
        "saved_paths": saved_paths,
    }


@app.get("/api/bands")
def get_multispectral_bands(x_geoclear_session: Optional[str] = Header(default=None)):
    """Return all 13 Sentinel-2 bands for the active live or precomputed reconstruction."""
    sess = _get_session_state(x_geoclear_session)
    if sess.last_result is not None:
        recon = sess.last_result.reconstructed_multispectral
    elif sess.demo_reconstructed_ms is not None:
        recon = sess.demo_reconstructed_ms
    else:
        raise HTTPException(
            status_code=400,
            detail="No reconstruction result available. Execute cloud removal or load a Precomputed Demo first.",
        )

    bands_data = []
    band_meta = [
        {"name": "B1", "desc": "Coastal Aerosol", "wl": "443 nm", "gsd": "60 m"},
        {"name": "B2", "desc": "Blue", "wl": "490 nm", "gsd": "10 m"},
        {"name": "B3", "desc": "Green", "wl": "560 nm", "gsd": "10 m"},
        {"name": "B4", "desc": "Red", "wl": "665 nm", "gsd": "10 m"},
        {"name": "B5", "desc": "Red Edge 1", "wl": "705 nm", "gsd": "20 m"},
        {"name": "B6", "desc": "Red Edge 2", "wl": "740 nm", "gsd": "20 m"},
        {"name": "B7", "desc": "Red Edge 3", "wl": "783 nm", "gsd": "20 m"},
        {"name": "B8", "desc": "Broad NIR", "wl": "842 nm", "gsd": "10 m"},
        {"name": "B8A", "desc": "Narrow NIR", "wl": "865 nm", "gsd": "20 m"},
        {"name": "B9", "desc": "Water Vapor", "wl": "945 nm", "gsd": "60 m"},
        {"name": "B10", "desc": "Cirrus (Tropospheric Absorption)", "wl": "1375 nm", "gsd": "60 m"},
        {"name": "B11", "desc": "SWIR 1", "wl": "1610 nm", "gsd": "20 m"},
        {"name": "B12", "desc": "SWIR 2", "wl": "2190 nm", "gsd": "20 m"},
    ]

    for idx in range(13):
        b_slice = recon[idx]
        b_info = band_meta[idx]
        b_img = array_greyscale_to_base64_png(b_slice)
        bands_data.append({
            "index": idx,
            "band_code": S2_BANDS_13[idx],
            "display_name": f"{S2_BANDS_13[idx]} — {b_info['desc']}",
            "wavelength": b_info["wl"],
            "gsd": b_info["gsd"],
            "description": b_info["desc"],
            "min": round(float(b_slice.min()), 5),
            "max": round(float(b_slice.max()), 5),
            "mean": round(float(b_slice.mean()), 5),
            "image": b_img,
        })

    return {"status": "success", "is_precomputed_demo": sess.is_precomputed_demo, "bands": bands_data}


@app.get("/api/benchmarks/{city}")
def get_benchmark_city(city: str):
    """Return historical verified experimental results for Munich or Mumbai Dadar."""
    city_lower = city.lower()
    if "munich" in city_lower:
        return {
            "city": "Munich, Germany",
            "grid": "256x256 pixels, 10m GSD, EPSG:32632",
            "cloud_cover": "100.0% (Thick Cumulus Cover)",
            "temporal_offset": "-17 days (2023-06-25)",
            "s2_target_date": "2023-07-12 10:17:35 UTC",
            "s1_sar_date": "2023-07-10 17:07:47 UTC (-41.2 hours)",
            "reference_date": "2023-06-25 10:27:30 UTC",
            "models": {
                "ecrformer": {
                    "name": "ECRformer-Light",
                    "latency_ms": 4373.17,
                    "mae": 0.0157,
                    "rmse": 0.0241,
                    "rgb_psnr": 32.95,
                    "rgb_ssim": 0.8604,
                    "output_range": [0.0011, 0.4686],
                },
                "dsen2_cr": {
                    "name": "DSen2-CR (CARL)",
                    "latency_ms": 10308.94,
                    "mae": 0.0201,
                    "rmse": 0.0297,
                    "rgb_psnr": 31.99,
                    "rgb_ssim": 0.8323,
                    "output_range": [0.0000, 0.6465],
                },
                "cloudy_vs_ref": {
                    "name": "Cloudy Input Baseline",
                    "mae": 0.0384,
                    "rmse": 0.0492,
                    "rgb_psnr": 24.12,
                    "rgb_ssim": 0.5412,
                },
            },
        }
    elif "mumbai" in city_lower:
        return {
            "city": "Mumbai Dadar, India",
            "grid": "256x256 pixels, 10m GSD, EPSG:32643",
            "cloud_cover": "99.58% (Monsoon Overcast)",
            "temporal_offset": "-10 days (2023-06-06)",
            "s2_target_date": "2023-06-16",
            "s1_sar_date": "2023-06-11 (5.2 days)",
            "reference_date": "2023-06-06",
            "models": {
                "ecrformer": {
                    "name": "ECRformer-Light",
                    "latency_ms": 3914.73,
                    "mae": 0.0258,
                    "rmse": 0.0357,
                    "rgb_psnr": 29.62,
                    "rgb_ssim": 0.6760,
                    "output_range": [0.0007, 0.6172],
                },
                "dsen2_cr": {
                    "name": "DSen2-CR (CARL)",
                    "latency_ms": 11686.86,
                    "mae": 0.0256,
                    "rmse": 0.0380,
                    "rgb_psnr": 29.08,
                    "rgb_ssim": 0.6579,
                    "output_range": [0.0000, 0.5685],
                },
                "cloudy_vs_ref": {
                    "name": "Cloudy Input Baseline",
                    "mae": 0.0412,
                    "rmse": 0.0561,
                    "rgb_psnr": 23.85,
                    "rgb_ssim": 0.4912,
                },
            },
            "per_band_mae": {
                "B1": {"cloudy": 0.035, "ecrformer": 0.0084, "dsen2_cr": 0.0102},
                "B2": {"cloudy": 0.038, "ecrformer": 0.0200, "dsen2_cr": 0.0200},
                "B3": {"cloudy": 0.041, "ecrformer": 0.0227, "dsen2_cr": 0.0222},
                "B4": {"cloudy": 0.045, "ecrformer": 0.0301, "dsen2_cr": 0.0296},
                "B5": {"cloudy": 0.042, "ecrformer": 0.0273, "dsen2_cr": 0.0246},
                "B6": {"cloudy": 0.046, "ecrformer": 0.0296, "dsen2_cr": 0.0316},
                "B7": {"cloudy": 0.048, "ecrformer": 0.0286, "dsen2_cr": 0.0418},
                "B8": {"cloudy": 0.051, "ecrformer": 0.0327, "dsen2_cr": 0.0408},
                "B8A": {"cloudy": 0.049, "ecrformer": 0.0302, "dsen2_cr": 0.0446},
                "B9": {"cloudy": 0.025, "ecrformer": 0.0199, "dsen2_cr": 0.0043},
                "B10": {"cloudy": 0.0015, "ecrformer": 0.0002, "dsen2_cr": 0.0011},
                "B11": {"cloudy": 0.055, "ecrformer": 0.0437, "dsen2_cr": 0.0317},
                "B12": {"cloudy": 0.052, "ecrformer": 0.0419, "dsen2_cr": 0.0302},
            },
        }
    else:
        raise HTTPException(status_code=404, detail="Benchmark not found. Choose 'munich' or 'mumbai'.")


# ---------------------------------------------------------------------------
# API Endpoints: Exports & Downloads
# ---------------------------------------------------------------------------

@app.get("/api/export/npz")
def export_npz(
    x_geoclear_session: Optional[str] = Header(default=None),
    session_id: Optional[str] = Query(default=None),
):
    """Download 13-band reconstructed multispectral array as NPZ."""
    sess = _get_session_state(x_geoclear_session, session_id)
    if sess.last_result is not None:
        arr = sess.last_result.reconstructed_multispectral
    elif sess.demo_reconstructed_ms is not None:
        arr = sess.demo_reconstructed_ms
    else:
        raise HTTPException(status_code=400, detail="No reconstruction result available.")

    data_bytes = export_npz_bytes(arr, "reconstructed_13bands")
    prefix = f"geoclear_demo_{sess.demo_city}" if sess.is_precomputed_demo and sess.demo_city else "geoclear_reconstructed"
    return Response(
        content=data_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f"attachment; filename={prefix}_s2_13bands.npz"},
    )


@app.get("/api/export/png")
def export_png(
    x_geoclear_session: Optional[str] = Header(default=None),
    session_id: Optional[str] = Query(default=None),
):
    """Download reconstructed true-color preview as PNG."""
    sess = _get_session_state(x_geoclear_session, session_id)
    if sess.last_result is not None:
        png_bytes = export_png_bytes(sess.last_result.reconstructed_rgb_preview)
    elif sess.demo_recon_png_bytes is not None:
        png_bytes = sess.demo_recon_png_bytes
    else:
        raise HTTPException(status_code=400, detail="No reconstruction result available.")

    prefix = f"geoclear_demo_{sess.demo_city}" if sess.is_precomputed_demo and sess.demo_city else "geoclear_reconstructed"
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": f"attachment; filename={prefix}_preview.png"},
    )


@app.get("/api/export/manifest")
def export_manifest(
    x_geoclear_session: Optional[str] = Header(default=None),
    session_id: Optional[str] = Query(default=None),
):
    """Download processing manifest JSON from memory (or saved outputs if enabled)."""
    sess = _get_session_state(x_geoclear_session, session_id)
    if sess.is_precomputed_demo and sess.demo_manifest is not None:
        return Response(
            content=json.dumps(sess.demo_manifest, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename=geoclear_demo_{sess.demo_city}_{sess.selected_model_id}_manifest.json"},
        )

    if sess.saved_paths and "manifest" in sess.saved_paths and GEOCLEAR_SAVE_OUTPUTS:
        # Only allow reading inside _ROOT/outputs
        p = (_ROOT / "outputs").resolve()
        candidate = list(p.glob(f"**/{sess.saved_paths['manifest']}"))
        if candidate and candidate[0].is_file():
            return FileResponse(candidate[0], filename="processing_manifest.json", media_type="application/json")

    meta: Dict[str, Any] = {
        "platform": "GeoClear v2.0",
        "execution_mode": "live_inference" if sess.last_result is not None else "idle",
        "dataset_name": sess.dataset_title,
        "data_source_mode": sess.data_source_mode,
        "model_id": sess.selected_model_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if sess.last_result is not None:
        meta["output_statistics"] = {
            "shape": list(sess.last_result.reconstructed_multispectral.shape),
            "output_min": float(sess.last_result.metadata.get("output_min", 0.0)),
            "output_max": float(sess.last_result.metadata.get("output_max", 1.0)),
        }
    if sess.last_metrics is not None:
        meta["evaluation"] = {
            "multispectral_mae": sess.last_metrics.mae,
            "multispectral_rmse": sess.last_metrics.rmse,
            "rgb_psnr_db": sess.last_metrics.rgb_psnr,
            "rgb_ssim": sess.last_metrics.rgb_ssim,
            "per_band_mae": sess.last_metrics.per_band_mae,
            "per_band_rmse": sess.last_metrics.per_band_rmse,
        }
    return Response(
        content=json.dumps(meta, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=processing_manifest.json"},
    )


@app.get("/api/export/report")
def export_report(
    x_geoclear_session: Optional[str] = Header(default=None),
    session_id: Optional[str] = Query(default=None),
):
    """Download markdown reconstruction report."""
    sess = _get_session_state(x_geoclear_session, session_id)
    if sess.is_precomputed_demo and sess.demo_manifest is not None:
        m = sess.demo_manifest
        ev = m.get("evaluation", {}).get("metrics", {})
        model_info = m.get("model", {})
        lines = [
            f"# GeoClear Precomputed Demonstration Report",
            f"",
            f"- **Mode**: Precomputed Experimental Benchmark (Not Newly Executed Live Inference)",
            f"- **Dataset**: {sess.dataset_title}",
            f"- **Model**: {model_info.get('model_name')} ({model_info.get('variant')})",
            f"- **Offline Execution Latency**: {model_info.get('inference_time_ms')} ms ({model_info.get('device')})",
            f"- **Offline Run Timestamp**: {m.get('timestamp_utc')}",
            f"- **CRS**: {m.get('inputs', {}).get('crs')}",
            f"",
        ]
        if ev:
            lines.extend([
                f"## Quantitative Evaluation (vs Temporal Reference)",
                f"- **Multispectral MAE**: {ev.get('multispectral_mae')}",
                f"- **Multispectral RMSE**: {ev.get('multispectral_rmse')}",
                f"- **True-Color RGB PSNR**: {ev.get('rgb_psnr_db')} dB",
                f"- **True-Color RGB SSIM**: {ev.get('rgb_ssim')}",
                f"",
            ])
        lines.append(f"## Scientific Disclaimer\n{m.get('scientific_disclaimer', '')}\n")
        content = "\n".join(lines)
        return Response(
            content=content,
            media_type="text/markdown",
            headers={"Content-Disposition": f"attachment; filename=geoclear_demo_{sess.demo_city}_report.md"},
        )

    lines = [
        "# GeoClear Reconstruction Report",
        f"- **Dataset**: {sess.dataset_title}",
        f"- **Model**: {sess.selected_model_id}",
        f"- **Execution Mode**: {'Live Inference' if sess.last_result is not None else 'No Inference Executed'}",
    ]
    if sess.last_metrics is not None:
        lines.extend([
            f"- **MAE**: {sess.last_metrics.mae}",
            f"- **RMSE**: {sess.last_metrics.rmse}",
            f"- **RGB PSNR**: {sess.last_metrics.rgb_psnr} dB",
            f"- **RGB SSIM**: {sess.last_metrics.rgb_ssim}",
        ])
    content = "\n".join(lines) + "\n"
    return Response(
        content=content,
        media_type="text/markdown",
        headers={"Content-Disposition": "attachment; filename=reconstruction_report.md"},
    )


# ---------------------------------------------------------------------------
# Static Frontend Mounting & SPA Entry Point
# ---------------------------------------------------------------------------

static_dir = _ROOT / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
def index_page():
    """Serve the single-page application entry point."""
    index_file = static_dir / "index.html"
    if not index_file.is_file():
        return HTMLResponse("<h1>GeoClear API is running. static/index.html is missing.</h1>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    reload_enabled = _env_flag("GEOCLEAR_RELOAD", False)
    print("=" * 70)
    print("GEOCLEAR WEB APPLICATION SERVER")
    print(f"Serving on http://{HOST}:{PORT}")
    print("=" * 70)
    uvicorn.run("server:app", host=HOST, port=PORT, reload=reload_enabled)
