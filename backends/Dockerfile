# syntax=docker/dockerfile:1.7
# One-off jobs for the model backends (Ali Hamza), run on the VM by CD:
#   python -m backends.rag_ingest --docs /docs --reset   (load rag/docs into ChromaDB)
# Not a long-running service: rag/docs is mounted at run time by the `rag-ingest`
# compose service, so a docs change needs no rebuild.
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

COPY requirements.txt /tmp/requirements.txt
# setuptools/wheel ship with the base image but are not needed at runtime.
# hadolint ignore=DL3013
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r /tmp/requirements.txt \
 && pip uninstall -y setuptools wheel \
 && rm -rf /usr/local/lib/python3*/ensurepip /tmp/requirements.txt \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /srv --shell /usr/sbin/nologin app

# The package must be importable as `backends`.
COPY --chown=app:app . ./backends

USER 10001:10001

# A run-to-completion job, not a server: nothing to health-check.
HEALTHCHECK NONE

CMD ["python", "-m", "backends.rag_ingest", "--help"]
