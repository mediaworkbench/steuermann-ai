# Performance Optimization Guide

This guide is intentionally short. It focuses on the runtime levers that matter in the current repository instead of hard-coded benchmark claims.

---

## Current Scope

Performance work in Steuermann currently centers on:

- Conversation compression and summarization to control token growth
- Prometheus metrics and targeted regression tests

This is an active tuning area. Exact gains depend on workload, prompt stability, model latency, and how aggressively profile overlays enable tools and retrieval.

---

## Main Levers

### 1. Token Control

The most reliable cost and latency reduction usually comes from token discipline:

- Lower retrieval fan-out before lowering model quality.
- Use conversation compression to bound long sessions instead of letting context grow indefinitely (threshold: `0.75 × context_window`, resolved from `llm.roles.chat.context_window_tokens` → capability probe → 32768; not `max_tokens`, the output cap). Older messages become notes that are carried over word for word; only new messages are summarized.
- Monitor real token counts via Prometheus or the SSE `metadata` event — `input_tokens` is the real LLM-reported value, not a local estimate.

### 2. Retrieval Cost

RAG cost grows with chunk count, `top_k`, payload size, and embedding latency.

Start here:

- Keep `rag.top_k` small unless the profile genuinely needs broad recall.
- Return only payload fields the runtime uses.
- Re-ingest after chunking changes so query behavior stays consistent.
- Keep ingestion and runtime embedding configuration aligned.

---

## Configuration Checklist

Review these settings first when the system feels slow:

```yaml
# config/profiles/<profile_id>/core.yaml
rag:
  top_k: 5
  pill_score_threshold: 0.72

tokens:
  default_budget: 10000    # tracked for observability, not enforced
  per_turn_budget_ratio: 0.4

memory:
  embeddings:
    batch_size: 32
```

---

## Operational Tuning Order

1. Confirm Qdrant and the LLM endpoint are healthy.
2. Check `/metrics` before changing config so you know whether latency comes from LLM calls or retrieval.
3. Tune retrieval breadth (`rag.top_k`, `rag.pill_score_threshold`) and compression thresholds.
4. Re-test with the same workload slice.

Changing several levers at once usually hides the real bottleneck.

---

## Advanced And Experimental Areas

The following remain worth exploring, but should be treated as workload-specific tuning rather than defaults:

- Conversation compression threshold changes for long-running sessions
- Wider Prometheus-based performance regression coverage

---

## Troubleshooting

### High Latency

- Verify retrieval settings are not pulling unnecessary context.
- Confirm the slow path is not the upstream LLM endpoint.

### Token Usage Keeps Growing

- Confirm summarization thresholds are reachable.
- Check whether attachments or retrieval payloads are dominating prompt size.
- Review node-level token metrics before tightening budgets blindly.

---

## Related Docs

- **[monitoring.md](monitoring.md)**
- **[configuration.md](configuration.md)**
- **[deployment_guide.md](deployment_guide.md)** — Docker topology and operational performance considerations
- **[technical_architecture.md](technical_architecture.md)**
