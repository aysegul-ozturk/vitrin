# Real data: put All_Beauty.jsonl.gz and meta_All_Beauty.jsonl.gz in data/.
# Sample data: `make sample` writes a small synthetic set to data/sample/.
DATA_DIR ?= data

.PHONY: db sample load dbt test all

db:      ## start Postgres + pgvector on localhost:5433
	docker compose up -d db

sample:  ## generate synthetic data in data/sample/
	python scripts/make_sample_data.py data/sample

load:    ## load raw files into the raw schema (idempotent)
	VITRIN_DATA_DIR=$(DATA_DIR) python -m ingest.load_raw

dbt:     ## build staging, intermediate and marts, and run all dbt tests
	cd dbt && dbt build --profiles-dir .

test:    ## python tests
	VITRIN_DATA_DIR=$(DATA_DIR) python -m pytest -q

all: load dbt test
