# Real data: put <CATEGORY>.jsonl.gz and meta_<CATEGORY>.jsonl.gz in data/.
# Sample data: `make sample` writes a small synthetic set to data/sample/.
CATEGORY ?= Video_Games
DATA_DIR ?= data
AMAZON_URL = https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw

.PHONY: serving-model api api-local api-logs api-down recommend recommend-quick recommend-test db download sample reset load dbt eval index images embed load-vectors vectors systems search label export-pool audit eval-search test all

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

images:    ## download and resize one image per product (resumable, ~1-3 h)
	python -m embed.images

embed:     ## compute text and image vectors into data/embeddings/
	python -m embed.build text_title
	python -m embed.build text_full
	python -m embed.build image_clip

load-vectors: ## load vectors into Postgres (pgvector) with HNSW indexes
	python -m embed.load text_title
	python -m embed.load text_full
	python -m embed.load image_clip

vectors: embed load-vectors

systems:   ## list the search systems that are ready
	python -m search.systems list

S ?= bm25
search:    ## try a query: make search Q="zelda switch" S=dense_full
	python -m search.systems query $(S) "$(Q)"

recommend: ## step 6: generators + LambdaMART on the validation split (~15-30 min)
	python -m recommenders.experiment --split val

recommend-quick: ## same on 3,000 sampled users, to check the pipeline (~2 min)
	python -m recommenders.experiment --split val --max-users 3000 --max-train-users 3000

recommend-test: ## final numbers on the test split; run once, after choosing on val
	python -m recommenders.experiment --split test

serving-model: ## train the ranker the API serves (data/models/lambdamart_serving.txt)
	python -m recommenders.train_serving

api-local: ## run the API on the host (uses the Apple GPU if available)
	uvicorn api.main:app --port 8000

api:       ## build and start the API container on localhost:8000
	docker compose --profile api up -d --build api

api-logs:
	docker compose logs -f api

api-down:
	docker compose --profile api stop api

export-pool: ## write unjudged results of all systems to eval/search_pool.csv
	python -m eval.export_pool

audit:     ## hand-grade a random sample of the newest judgments
	python -m eval.audit_labels --pool

label:     ## hand-label search results for eval/search_queries.txt
	python -m eval.label_search

eval-search: ## score search systems against eval/search_judgments.csv
	python -m eval.search_run

test:      ## python tests
	VITRIN_CATEGORY=$(CATEGORY) VITRIN_DATA_DIR=$(DATA_DIR) python -m pytest -q

all: load dbt test
