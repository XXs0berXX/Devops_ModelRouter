# syntax=docker/dockerfile:1.7
# Fake ModelRoute metrics for building dashboards on a laptop. Never deployed:
# CI only builds images from top-level folders, and this one lives in monitoring/.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

COPY requirements.txt .
# hadolint ignore=DL3013
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /srv --shell /usr/sbin/nologin app

COPY --chown=app:app exporter.py .

USER 10001:10001
EXPOSE 9200

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:9200/metrics', timeout=2).status == 200 else 1)"]

CMD ["python", "exporter.py"]
