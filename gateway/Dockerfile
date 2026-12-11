# syntax=docker/dockerfile:1.7
# ModelRoute gateway. Non-root with a health check. Outbound internet is only
# possible through the egress proxy (HTTPS_PROXY), set in deploy/docker-compose.yml.
#
# Built from the REPO ROOT, not gateway/, so the image can also see backends/
# and router/, which the gateway imports.
#   docker build -f gateway/Dockerfile -t gw-test .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# OS security updates on top of the base image (Trivy gates on fixable CVEs).
# hadolint ignore=DL3005,DL3008
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*

# One COPY per file: a multi-source COPY flattens the paths and these three
# files share a basename, so they would overwrite each other.
COPY gateway/requirements.txt  ./deps/gateway.txt
COPY backends/requirements.txt ./deps/backends.txt
COPY router/requirements.txt   ./deps/router.txt

# setuptools/wheel ship with the base image but are not needed at runtime.
# hadolint ignore=DL3013
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r deps/gateway.txt \
                               -r deps/backends.txt \
                               -r deps/router.txt \
 && pip uninstall -y setuptools wheel \
 && rm -rf /usr/local/lib/python3*/ensurepip \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /srv --shell /usr/sbin/nologin app

COPY --chown=app:app gateway/app ./app
COPY --chown=app:app backends ./backends
COPY --chown=app:app router ./router
COPY --chown=app:app rag/docs ./rag/docs

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*", "--no-server-header"]
