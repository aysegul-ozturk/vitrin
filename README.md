# Vitrin

Vitrin, Amazon Reviews 2023 verisi üzerinde Postgres + pgvector ile çalışan, Recall@K, NDCG@K ve p95 gecikme ile ölçülen uçtan uca bir ürün arama ve öneri (retrieval) sistemidir.

## Klasörler

| Klasör | İçerik |
|---|---|
| `ingest/` | Ham veriyi indirme ve Postgres'e idempotent yükleme |
| `dbt/` | dbt modelleri (raw → staging → mart) |
| `features/` | Özellik ve embedding üretimi |
| `eval/` | Değerlendirme (Recall@K, NDCG@K) |
| `api/` | Servis katmanı |
| `docs/` | Design doc ve notlar |
| `tests/` | pytest testleri |
