# The moderation engine on its own server (PamoStore calls it over HTTPS with X-API-Key).
#
#   docker build -t pamostore-moderation .                          # CPU
#   docker build -t pamostore-moderation --build-arg TORCH_INDEX= .  # NVIDIA GPU (CUDA wheels)
#   docker run -d --name moderation -p 8000:8000 \
#     -e MODERATION_API_KEY="$(openssl rand -hex 32)" \
#     -v moderation-data:/data pamostore-moderation               # add --gpus all for a GPU
#
# The pretrained models (~2.5 GB) are baked into the image, so a container starts offline.
# The audit log and the trained fraud model live in /data (a volume), so they outlive an upgrade.
# Put it behind HTTPS (a load balancer or a reverse proxy): the API key must not cross the
# internet in clear text.
FROM python:3.14-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    AUDIT_DB_PATH=/data/audit_logs.db \
    FRAUD_MODEL_PATH=/data/fraud_model.joblib \
    MODERATION_REQUIRE_API_KEY=1 \
    MODERATION_WARMUP=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN if [ -n "$TORCH_INDEX" ]; then pip install torch==2.12.1 torchvision==0.27.1 --index-url "$TORCH_INDEX"; fi \
 && pip install -r requirements.txt

COPY . .
# Models into the image; the cold-start fraud model is trained into /data on first start.
RUN python download_models.py && mkdir -p /data && useradd --uid 10001 --no-create-home engine \
 && chown -R engine /data /app/data /app/models /opt/hf
USER engine
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["sh", "-c", "[ -f \"$FRAUD_MODEL_PATH\" ] || python generate_synthetic_data.py; exec python -m uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1"]
