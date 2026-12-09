# Datavionics SDR fault-isolation assistant - inference image (no scikit-learn, no pickle)
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DV_MODEL_DIR=/srv/model DV_RECORD_DIR=/srv/records DV_MODE=shadow PORT=7860
RUN useradd --create-home --uid 1000 app
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/
RUN mkdir -p /srv/records && chown app:app /srv/records
COPY model/vocab.json model/weights.npz model/abbreviations.csv model/config.json model/model_card.json model/
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
# Mount /srv/records on persistent storage in a pilot. DV_API_KEYS must be supplied as a secret at runtime (never baked into the image)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY:-1} --proxy-headers"]
