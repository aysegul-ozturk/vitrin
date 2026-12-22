# Real data: put <CATEGORY>.jsonl.gz and meta_<CATEGORY>.jsonl.gz in data/.
# Sample data: `make sample` writes a small synthetic set to data/sample/.
CATEGORY ?= Video_Games
DATA_DIR ?= data
AMAZON_URL = https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw

.PHONY: db download sample reset load dbt eval index search label eval-search test all

db:        ## start Postgres + pgvector on localhost:5433
	docker compose up -d db

download:  ## download the review and metadata files for CATEGORY into data/
	mkdir -p data
	curl -fL -o data/$(CATEGORY).jsonl.gz $(AMAZON_URL)/review_categories/$(CATEGORY).jsonl.gz
	curl -fL -o data/meta_$(CATEGORY).jsonl.gz $(AMAZON_URL)/meta_categories/meta_$(CATEGORY).jsonl.gz

sample:    ## generate synthetic data in data/sample/
	python scripts/make_sample_data.py data/sample $(CATEGORY)

reset:     ## drop all project schemas (needed before loading a different category)
	docker compose exec db psql -U vitrin -c "DROP SCHEMA IF EXISTS raw, staging, intermediate, marts CASCADE;"

load:      ## load raw files into the raw schema (idempotent)
	VITRIN_CATEGORY=$(CATEGORY) VITRIN_DATA_DIR=$(DATA_DIR) python -m ingest.load_raw

dbt:       ## build staging, intermediate and marts, and run all dbt tests
	cd dbt && dbt build --profiles-dir .

MODEL ?= popularity
SPLIT ?= val
eval:      ## evaluate MODEL on SPLIT (val or test); writes results/
	python -m eval.run --model $(MODEL) --split $(SPLIT)

index:     ## build the BM25 search index from marts.dim_products
	python -m search.bm25 build

search:    ## try a query: make search Q="zelda switch"
	python -m search.bm25 query "$(Q)"

label:     ## hand-label search results for eval/search_queries.txt
	python -m eval.label_search

eval-search: ## score search systems against eval/search_judgments.csv
	python -m eval.search_run

test:      ## python tests
	VITRIN_CATEGORY=$(CATEGORY) VITRIN_DATA_DIR=$(DATA_DIR) python -m pytest -q

all: load dbt test
