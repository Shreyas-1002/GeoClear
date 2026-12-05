# GeoClear — Production Deployment Guide

This guide documents the verified production deployment configurations for **GeoClear** (`server.py` FastAPI backend + `static/` interactive GUI).

---

## 1. Deployment Modes Overview

| Mode | Environment Variable | RAM Footprint | Capabilities | Recommended Target |
| :--- | :--- | :---: | :--- | :--- |
| **Full Live Inference + Demo** | `GEOCLEAR_DEMO_ONLY=0` | **~1.0 – 1.7 GB peak RSS** | Live CPU inference (`ECRformer-Light`, `DSen2-CR`), GeoTIFF/NPZ uploads, + precomputed Munich & Mumbai demos | **Google Cloud Run** (`2 GiB–4 GiB RAM`, `1–2 vCPU`) |
| **Genuine Demonstration Mode** | `GEOCLEAR_DEMO_ONLY=1` | **< 120 MB RSS** | Full UI, precomputed Munich & Mumbai 13-band results, comparison slider, 13-band explorer, reference metrics, and exports | **Render Free** (`$0/mo`, 512 MB RAM, no credit card) |

---

## 2. Production Security & Runtime Configuration

The production backend (`server.py`) reads the following environment variables:

| Variable | Default | Production Recommendation | Purpose |
| :--- | :---: | :---: | :--- |
| `PORT` | `8000` | `8080` (Cloud Run) or `$PORT` (Render) | Listening port |
| `HOST` | `0.0.0.0` | `0.0.0.0` | Bind address inside container |
| `GEOCLEAR_DEMO_ONLY` | `0` | `0` (Cloud Run) / `1` (512 MB Free tiers) | Disables live PyTorch inference when RAM/weights are unavailable |
| `GEOCLEAR_ALLOW_LOCAL_PATHS` | `0` | `0` | Keeps local folder APIs restricted to `data/` only (`403` otherwise) |
| `GEOCLEAR_SAVE_OUTPUTS` | `0` | `0` | Prevents unbounded disk growth in `outputs/` |
| `GEOCLEAR_MAX_UPLOAD_MB` | `25` | `25` | Caps uploaded file size per raster (`413` if exceeded) |
| `GEOCLEAR_MAX_INFER_DIM` | `256` | `256` (2 GiB RAM) / `512` (4 GiB RAM) | Prevents oversized rasters from causing container OOM |
| `GEOCLEAR_ALLOWED_ORIGINS` | `""` | `""` (same-origin) or comma-separated origins | Restricts CORS; wildcard `*` is disabled |

**Startup Command**:
```bash
uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --proxy-headers
```
> Always run `--workers 1`: GeoClear uses a bounded in-memory session store and single-inference mutex (`_INFERENCE_LOCK`) to protect CPU RAM from concurrent PyTorch forward passes.

---

## 3. Local Docker Build & Verification

Build and test the production container locally on Linux or Docker Desktop:

```bash
# 1. Build the production image (excludes legacy models, tests, and raw TIFFs via .dockerignore)
docker build -t geoclear-web:prod .

# 2. Run in Demonstration + Live-Ready mode on Cloud Run's port 8080
docker run --rm -p 8080:8080 -e PORT=8080 geoclear-web:prod

# 3. Verify health and API endpoints
curl -f http://127.0.0.1:8080/healthz
curl -f http://127.0.0.1:8080/api/status
curl -f http://127.0.0.1:8080/api/demo/list
```

To test **live inference** inside the local Docker container without baking weights into the image, mount your local checkpoint folders read-only:

```bash
docker run --rm -p 8080:8080 -e PORT=8080 \
  -v "$(pwd)/models/ECRformer/ECRformer-master/pretrained:/app/models/ECRformer/ECRformer-master/pretrained:ro" \
  -v "$(pwd)/models/DSen2-CR/checkpoints:/app/models/DSen2-CR/checkpoints:ro" \
  geoclear-web:prod
```

---

## 4. Option A: Google Cloud Run Deployment (Live Inference + Demo)

Google Cloud Run supports **1–2 vCPU** and **2–4 GiB RAM**, scales to zero when idle, and stays within the **Always-Free** monthly quota (`180,000 vCPU-s`, `360,000 GiB-s`, `2M requests`) for typical academic reviewer traffic. *(Requires a GCP account with billing enabled.)*

### Step 1: Provision Checkpoints Securely (Private GCS Bucket)
Do **not** commit model checkpoints to GitHub or bake unlicensed weights into public images:
1. Create a **private** Google Cloud Storage bucket (e.g., `gs://<your-project>-geoclear-weights`).
2. Upload:
   - `models/ECRformer/ECRformer-master/pretrained/light.ckpt` → `gs://<bucket>/ecrformer/light.ckpt` *(verify author permission for public hosting since ECRformer has no explicit `LICENSE`)*
   - `models/DSen2-CR/checkpoints/dsen2cr_carl.pth` → `gs://<bucket>/dsen2cr/dsen2cr_carl.pth` *(subject to GNU GPLv3)*
3. Grant the Cloud Run service account `roles/storage.objectViewer` on that bucket.

### Step 2: Build & Push Image to Artifact Registry
```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com

gcloud artifacts repositories create geoclear-repo \
  --repository-format=docker \
  --location="$REGION"

gcloud builds submit --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/geoclear-repo/geoclear-web:latest" .
```

### Step 3: Deploy to Cloud Run
```bash
gcloud run deploy geoclear-web \
  --image "${REGION}-docker.pkg.dev/${PROJECT_ID}/geoclear-repo/geoclear-web:latest" \
  --region "$REGION" \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 2 \
  --memory 4Gi \
  --concurrency 4 \
  --min-instances 0 \
  --max-instances 2 \
  --timeout 120 \
  --set-env-vars "GEOCLEAR_DEMO_ONLY=0,GEOCLEAR_MAX_INFER_DIM=256,GEOCLEAR_MAX_UPLOAD_MB=25"
```
If using GCS FUSE volume mounts for checkpoints on Cloud Run (gen2):
```bash
  --execution-environment gen2 \
  --add-volume name=ecr-weights,type=cloud-storage,bucket=<bucket>,readonly=true \
  --add-volume-mount volume=ecr-weights,mount-path=/app/models/ECRformer/ECRformer-master/pretrained
```
*(Or omit checkpoints to run Cloud Run purely in Demonstration Mode with zero licensing redistribution.)*

---

## 5. Option B: Genuinely Free Deployment ($0/mo, No Credit Card) — Render Free (Demonstration Mode)

Because free no-card tiers (Render Free, Koyeb Free) cap RAM at **512 MB**, live PyTorch inference (`546–969 MB` peak RSS) cannot run there without OOM crashes. However, **GeoClear's Genuine Demonstration Mode** uses `requirements-demo.txt` (no PyTorch/GDAL) and runs comfortably under **120 MB RSS** on **Render Free** with zero credit card or billing setup:

1. Push the deployment branch (`deploy/cloud-run-prep`) to GitHub.
2. Sign in to [Render.com](https://render.com) with GitHub (**no credit card required**).
3. Click **New + → Blueprint** (select `render.yaml`) **or** **New + → Web Service**:
   - **Instance Type**: `Free` (`$0/month`, 512 MB RAM, 750 hrs/month)
   - **Build Command**: `pip install --no-cache-dir -r requirements-demo.txt`
   - **Start Command**: `uvicorn server:app --host 0.0.0.0 --port $PORT --workers 1 --proxy-headers`
   - **Health Check Path**: `/healthz`
   - **Environment Variables**:
     - `PYTHON_VERSION=3.12.6`
     - `GEOCLEAR_DEMO_ONLY=1`
     - `GEOCLEAR_ALLOW_LOCAL_PATHS=0`
     - `GEOCLEAR_SAVE_OUTPUTS=0`
4. Visitors receive the complete interactive UI, real precomputed **Munich** and **Mumbai Dadar** results (both `ECRformer-Light` and `DSen2-CR`), interactive comparison slider, 13-band multispectral explorer, reference-based metrics, and `.npz`/`.png`/`.json`/`.md` downloads—with live inference honestly marked as disabled.
