# Vitrin API. Data (indexes, embeddings, models) is mounted from ./data,
# not baked into the image; see docker-compose.yml.
FROM python:3.12-slim

# LightGBM needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# CPU-only torch keeps the image a few GB smaller than the default CUDA build
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY api/ api/
COPY pipeline/ pipeline/
COPY search/ search/
COPY recommenders/ recommenders/
COPY embed/ embed/
COPY eval/ eval/
COPY dbt/dbt_project.yml dbt/dbt_project.yml

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
