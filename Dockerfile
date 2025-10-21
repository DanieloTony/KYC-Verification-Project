# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Install OS deps for tesseract and opencv
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN chmod +x /app/start.sh

EXPOSE 8000

# Create non-root user
RUN groupadd -g 1001 app && useradd -r -u 1001 -g app app \
  && mkdir -p /app/storage \
  && chown -R app:app /app

USER app

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/app/start.sh"]
