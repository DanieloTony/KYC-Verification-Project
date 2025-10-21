# KYC Verification Web App

A FastAPI-based web service and minimal UI for Aadhaar/PAN OCR and live selfie face match using `insightface`.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Run with Docker

```bash
docker build -t kyc-app .
docker run --rm -p 8000:8000 -v $(pwd)/storage:/app/storage kyc-app
```

## Endpoints
- `POST /files/upload` – upload a file, returns path under `storage/`
- `POST /kyc/verify` – body: `{ aadhaar_image_path, pan_image_path, selfie_image_path }`

## Notes
- This project uses OpenCV headless build for server environments.
- Tesseract OCR must be installed on the system and in PATH.
