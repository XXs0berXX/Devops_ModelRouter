# Ollama benchmark on the class VM (AWS m7i-flex.large: 2 vCPU, 8 GiB, CPU only)

- Machine: Linux-7.0.0-1021-aws-x86_64-with-glibc2.41, x86_64
- Ollama: http://ollama:11434
- Date: 2026-12-11 19:47

## SLM

| metric | value |
|---|---|
| model | qwen2.5:3b |
| cold_load_s | 16.2 |
| p50_s | 12.33 |
| p95_s | 19.75 |
| tokens_per_s | 3.7 |
| intent_accuracy | 20/20 |

## Vision

| metric | value |
|---|---|
| model | qwen2.5vl:3b |
| first_call_incl_load_s | 142.7 |
| p50_s | 115.42 |
| p95_s | 117.05 |
| field_accuracy | 27/27 |

## Embeddings

| metric | value |
|---|---|
| model | nomic-embed-text:v1.5 |
| cold_load_s | 1.3 |
| p50_s | 0.075 |
