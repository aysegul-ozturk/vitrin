# Real data: put <CATEGORY>.jsonl.gz and meta_<CATEGORY>.jsonl.gz in data/.
# Sample data: `make sample` writes a small synthetic set to data/sample/.
CATEGORY ?= Video_Games
DATA_DIR ?= data
AMAZON_URL = https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw

.PHONY: help gif agreement judge-audit judge-pool eval-search-sensitivity share demo models export-champion rollback mlflow-ui load-test load-report benchmark-ann benchmark-search serving-model api api-local api-logs api-down worker simulate simulate-small requeue-failed recommend recommend-quick recommend-test db download sample reset load dbt eval index images embed load-vectors vectors systems search label export-pool audit eval-search test all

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

REPLAY_FROM ?= 2023-04-01
serving-model: ## train, evaluate on the next 90 days, register; promote to @champion if not worse
	python -m recommenders.train_serving --cutoff $(REPLAY_FROM)

models:    ## list registered ranker versions and the champion
	python -m recommenders.tracking versions

export-champion: ## write the champion to data/models/ (what the API image reads)
	python -m recommenders.tracking export

rollback:  ## make an earlier version the champion: make rollback V=3
	python -m recommenders.tracking promote $(V)
	python -m recommenders.tracking export

mlflow-ui: ## browse runs and models at http://localhost:5001
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5001

api-local: ## run the API on the host (uses the Apple GPU if available)
	uvicorn api.main:app --port 8000

api:       ## API, worker, demo (:8501), Prometheus (:9090), Grafana (:3000); returns when ready
	docker compose --profile api up -d --build --wait api worker demo prometheus grafana

help:      ## list the targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:[^#]*## /\t/' | expand -t 18

gif:       ## screen recording -> docs/assets/demo.gif (make gif IN=~/Desktop/demo.mov [START=0 DUR=40])
	@test -n "$(IN)" || (echo "usage: make gif IN=path/to/recording.mov"; exit 1)
	mkdir -p docs/assets
	ffmpeg -y -ss $(or $(START),0) -t $(or $(DUR),40) -i "$(IN)" \
	  -vf "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
	  docs/assets/demo.gif
	@ls -lh docs/assets/demo.gif

share:     ## public https link to the demo running locally (Cloudflare quick tunnel)
	deploy/share.sh

demo:      ## run the Streamlit demo on the host against the API (default http://localhost:8000)
	streamlit run demo/app.py --client.toolbarMode=viewer

api-logs:
	docker compose logs -f api worker

api-down:
	docker compose --profile api stop api worker prometheus grafana

worker:    ## run the job worker on the host
	python -m pipeline.worker

simulate:  ## replay everything after REPLAY_FROM with injected faults, then verify
	python -m pipeline.simulator --wait

simulate-small: ## same with 2,000 interactions
	python -m pipeline.simulator --limit 2000 --wait

requeue-failed: ## give permanently failed jobs another round, then drain
	python -m pipeline.worker --retry-failed --once

USERS ?= 20
DURATION ?= 2m
load-test: ## Locust: USERS concurrent shoppers for DURATION against localhost:8000
	locust -f loadtest/locustfile.py --headless -u $(USERS) -r 5 -t $(DURATION) \
		--host http://localhost:8000 --csv results/load --html results/load.html --only-summary
	python -m loadtest.report results/load_stats.csv

benchmark-ann: ## HNSW ef_search vs recall and latency
	python -m search.benchmark ann

benchmark-search: ## p50/p95 and per-stage time for every search system
	python -m search.benchmark systems

export-pool: ## write unjudged results of all systems to eval/search_pool.csv
	python -m eval.export_pool

ROUND ?=
audit:     ## hand-grade a random sample of the newest judgments (new round: make audit ROUND=3 N=100)
	python -m eval.audit_labels --pool $(if $(ROUND),--round $(ROUND)) $(if $(N),--n $(N))

agreement: ## LLM labels vs the human audit: exact, kappa, quadratic kappa with CIs
	python -m eval.agreement

JUDGE ?= ollama
judge-audit: ## scripted LLM judge on the audited pairs vs the human (JUDGE=ollama|anthropic)
	python -m eval.llm_judge audit --backend $(JUDGE)

judge-pool: ## label eval/search_pool.csv with the scripted judge (JUDGE=ollama|anthropic)
	python -m eval.llm_judge pool --backend $(JUDGE)

label:     ## hand-label search results for eval/search_queries.txt
	python -m eval.label_search

SET ?= all
eval-search: ## score search systems against eval/search_judgments.csv (SET=dev|holdout|all)
	python -m eval.search_run --set $(SET)

eval-search-sensitivity: ## the holdout comparison under as-labelled, lenient and strict grades
	python -m eval.search_run --set holdout --grades as-labelled
	python -m eval.search_run --set holdout --grades lenient
	python -m eval.search_run --set holdout --grades strict

test:      ## python tests
	VITRIN_CATEGORY=$(CATEGORY) VITRIN_DATA_DIR=$(DATA_DIR) python -m pytest -q

all: load dbt test
