# Ollama benchmark on Hamza-Victus

- Machine: Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.43, x86_64
- Ollama: http://localhost:11434
- Date: 2026-12-11 17:46

## SLM

| metric | value |
|---|---|
| model | qwen2.5:3b |
| cold_load_s | 2.6 |
| p50_s | 0.72 |
| p95_s | 1.14 |
| tokens_per_s | 64.0 |
| intent_accuracy | 20/20 |

## Vision

| metric | value |
|---|---|
| model | qwen2.5vl:3b |
| first_call_incl_load_s | 16.2 |
| p50_s | 2.86 |
| p95_s | 2.89 |
| field_accuracy | 27/27 |

## Embeddings

| metric | value |
|---|---|
| model | nomic-embed-text:v1.5 |
| cold_load_s | 2.3 |
| p50_s | 0.054 |
