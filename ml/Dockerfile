# syntax=docker/dockerfile:1.7
# Router trainer: a one-off job run by deploy/scripts/retrain.sh (retrain | promote).
# On the VM it sits on the internal network with no internet, so the public base data
# (Banking77, CLINC150, Bitext, generated RAG/handoff messages) is downloaded at build
# time, in CI.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /srv/ml

# OS security updates on top of the base image (Trivy gates on fixable CVEs).
# hadolint ignore=DL3005,DL3008
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# hadolint ignore=DL3013
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 && pip uninstall -y setuptools wheel \
 && rm -rf /usr/local/lib/python3*/ensurepip \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /srv/ml --shell /usr/sbin/nologin app \
 && mkdir -p /data && chown app:app /data

COPY . .

# Bake the base dataset into the image (read-only at run time).
RUN python collect_banking77.py \
 && python collect_cfpb.py --allow-fail \
 && python collect_clinc.py \
 && python collect_bitext.py \
 && python gen_rag_questions.py \
 && python gen_handoff.py \
 && rm -f data/raw/bitext_retail_banking.csv \
 && rm -rf reports models data/processed data/labelled.csv

# Labels, splits, models, reports and feedback corrections live on the ml-data volume.
ENV ML_STATE_DIR=/data
USER 10001:10001
VOLUME ["/data"]

# A batch job, not a server.
HEALTHCHECK NONE
CMD ["python", "retrain.py"]
