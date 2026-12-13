# Credit card default scoring service.
# The model is trained at build time from the CSV in the repo, so the image is reproducible and no binary
# model has to live in git.  Build:  docker build -t credit-default .   Run:  docker run -p 8000:8000 credit-default
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY credit_default ./credit_default
COPY train_dataset_final1.csv .
RUN python -m credit_default.train --data train_dataset_final1.csv --out model \
    && rm train_dataset_final1.csv

RUN useradd --create-home app && chown -R app /app
USER app
ENV CREDIT_MODEL_DIR=/app/model PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "credit_default.api:app", "--host", "0.0.0.0", "--port", "8000"]
