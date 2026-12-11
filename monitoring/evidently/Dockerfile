# syntax=docker/dockerfile:1.7
# Drift report job (Evidently): run by deploy/scripts/drift.sh on the VM, inside the
# internal network next to Postgres. A one-off batch job, not a server.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DRIFT_OUT=/reports

WORKDIR /srv/drift

# OS security updates on top of the base image (Trivy gates on fixable CVEs).
# hadolint ignore=DL3005,DL3008
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# setuptools/wheel ship with the base image but are not needed at runtime.
# hadolint ignore=DL3013
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 && pip uninstall -y setuptools wheel \
 && rm -rf /usr/local/lib/python3*/ensurepip \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /srv/drift --shell /usr/sbin/nologin app \
 && mkdir -p /reports && chown app:app /reports

COPY --chown=app:app drift_report.py reference.csv ./

# Reports go to the drift-reports volume, which the frontend reads (Admin > Drift).
USER 10001:10001
VOLUME ["/reports"]

HEALTHCHECK NONE
CMD ["python", "drift_report.py"]
