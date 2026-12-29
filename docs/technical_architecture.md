# Steuermann - Technical Architecture

## **1. Summary**

This document defines the technical architecture for the Steuermann - a domain-agnostic, on-premise agentic AI system designed for internal deployment across multiple specialized domains.

**Core Principles:**

- LangGraph orchestration (containerized, independent service)
- FastAPI adapter layer (settings management, metrics exposure, auth)
- Modern frontend (Next.js + React production stack)
- Profile-based customization via declarative overlays
- Unified technology stack (PostgreSQL, Qdrant, Prometheus, external LLM providers)
- Language-specific optimization per profile
- Separate but integrated RAG/ingestion pipeline
- Clear separation of concerns (orchestration, adaptation, presentation)

**Target Deployment:**

- On-premise Docker environments
- Small to medium internal teams
- Regulated domains (medical, financial, operational)

---

## **2. System Architecture Overview**

### **2.1 High-Level Component Diagram (Production)**

```text
┌────────────────────────────────────────────────────────────────────┐
│                           User Layer                               │
│  ┌────────────────────┐                                               │
│  │  Next.js UI        │                                               │
│  │  (Port 3000)       │                                               │
│  │  ├─ Chat           │                                               │
│  │  ├─ Settings       │                                               │
│  │  ├─ Metrics        │                                               │
│  │  └─ Dashboards     │                                               │
│  └────────┬───────────┘                                               │
└───────────┼────────────────────────────────────────────────────────┘
            │
┌───────────┼────────────────────────────────────────────────────────┐
│           │     Application Layer                                   │
│  ┌────────▼──────────┐             ┌──────────────────────┐   │
│  │  FastAPI Adapter  │             │  Prometheus Scraper  │   │
│  │  (Port 8001)      │             │  (Port 9090)         │   │
│  │  ├─ /api/chat     │             └──────────────────────┘   │
│  │  ├─ /api/settings │                                             │
│  │  ├─ /api/metrics  │─────────────┘                             │
│  │  ├─ /api/analytics│                                           │
│  │  ├─ /api/models   │                                           │
│  │  └─ /api/system-config │  supported_languages, profile UI     │
│  └────────┬──────────┘                                           │
│           │                                                      │
│  ┌────────▼──────────────┐                                       │
│  │ LangGraph Orchestrator │◄───────────► Prometheus metrics      │
│  │ (Port 8000, internal)  │              http://langgraph:8000   │
│  │ ├─ Graph execution     │              /metrics                │
│  │ ├─ Tool routing        │                                      │
│  │ ├─ Memory management   │                                      │
│  │ └─ RAG retrieval       │                                      │
│  └────────┬────────────────┘                                      │
│           │                                                      │
│  ┌────────▼──────────────┐                                       │
│  │  Ingestion Service    │  (Optional Module)                    │
│  │  (On-demand or sched) │                                       │
│  └────────┬────────────────┘                                      │
└───────────┼──────────────────────────────────────────────────────┘
            │
┌───────────┼──────────────────────────────────────────────────────┐
│           │         Data Layer                                    │
│  ┌────────▼──────────┐    ┌────────────────┐  ┌──────────────┐  │
│  │  PostgreSQL       │    │    Qdrant      │  │  MCP Tools   │  │
│  │  - Checkpoints    │    │  - Embeddings  │  │  - web_search│  │
│  │  - Users/Roles    │    │  - Memory      │  │  - extract   │  │
│  │  - Sessions       │    │  - RAG chunks  │  │  - datetime  │  │
│  │  - Audit Logs     │    └────────────────┘  └──────────────┘  │
│  └───────────────────┘                                           │
└───────────────────────────────────────────────────────────────────┘
            │
┌───────────┼──────────────────────────────────────────────────────┐
│           │         External Provider Endpoints                    │
│  ┌────────▼───────────────────────────────┐                       │
│  │  LLM Providers (configured per profile) │                       │
│  │  - LM Studio / Ollama / OpenRouter      │                       │
│  │  - Any OpenAI-compatible API endpoint    │                       │
│  └─────────────────────────────────────────┘                       │
└───────────────────────────────────────────────────────────────────┘
```

### **2.2 Technology Stack Summary**

- Orchestration: LangGraph (`>=1.1.0`) - Workflow engine (containerized)
- LLM Integration: LangChain + langchain-openai (`BaseChatOpenAI`-based `OpenAICompatibleChat`) - one client for every OpenAI-compatible endpoint
- Adapter: FastAPI (`>=0.135.0`) - Settings/auth/metrics API
- Frontend: Next.js + React (`>=16.0 + React 19`) - Modern chat and settings UI
- Vector Store: Qdrant (`>=1.7.0`) - RAG embeddings and Mem0 internal vector storage
- Database: PostgreSQL (`>=15.0`) - Structured data, checkpoints, users/roles
- Memory: Mem0 OSS embedded (`>=2.0.1`) - Memory abstraction with embedded Qdrant-backed storage
- Embeddings: Remote provider abstraction (Current) - Config-driven embeddings via remote OpenAI-compatible endpoint
- Monitoring: Prometheus (Latest) - Metrics collection and alerting
- LLM Providers: External provider endpoints (Latest) - Configured via profile-owned provider registry

---

## **3. Repository & Profile Model**

### **3.1 Repository Shape**

This repository is the shared template codebase. Domain behavior is added through profile overlays, prompt overrides, plugins, and deployment-specific environment settings.

### **3.2 Versioning**

- The package metadata currently reports version `0.4.3` in `pyproject.toml`.
- Public release positioning is still experimental beta.
- Treat profile overlays as configuration compatibility surfaces that should be validated against the exact repository revision you deploy.

### **3.3 Profile Overlay Structure**

```text
steuermann-ai/
├── pyproject.toml
├── config/
│   ├── core.yaml
│   ├── features.yaml
│   ├── tools.yaml
│   ├── prompts/
│   └── profiles/
│       └── <profile_id>/
│           ├── profile.yaml
│           ├── core.yaml
│           ├── features.yaml
│           ├── tools.yaml
│           ├── ui.yaml
│           └── prompts/
├── frontend/
├── backend/
├── monitoring/
├── tests/
└── universal_agentic_framework/
```

**Key principles:**

- Prefer profile overlays over direct edits to `universal_agentic_framework/orchestration/`.
- Keep tool descriptions and `tool_routing` configuration aligned.
- Keep prompt overrides close to the active profile instead of branching framework code.
- Validate profile behavior against the current repository revision after upgrades.

---

## **4. LangGraph Execution Architecture**

**Status note:** This section mixes implemented behavior with advanced or experimental extension paths. LangGraph orchestration, semantic tool routing, RAG retrieval, checkpointing, and frontend-backed operations are active in the current stack.

### **4.1 Deployment Mode**

**Container-Based Architecture** (production):

- LangGraph runs as standalone service (port 8000, internal)
- FastAPI adapter provides API layer (port 8001)
- Next.js frontend for user interface (port 3000)
- Services communicate via HTTP
- Independent scaling and deployment

### **4.2 Graph State Management**

**GraphState Schema** (defined in `universal_agentic_framework/orchestration/graph_builder.py`):

```python
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from langgraph.checkpoint.base import UntrackedValue

class GraphState(TypedDict, total=False):

    # Conversation / input
    messages: List[Dict[str, Any]]
    attachments: List[Dict[str, Any]]               # Uploaded conversation attachments from adapter
    attachment_context: List[Dict[str, Any]]         # Prompt-ready normalized attachment snippets
    workspace_documents: List[Dict[str, Any]]        # User workspace documents resolved by adapter
    workspace_document_context: List[Dict[str, Any]] # Prompt-ready normalized workspace snippets
    workspace_writeback_requested: bool
    workspace_writeback_document: Optional[Dict[str, Any]]  # Full document for writeback (never excerpted)

    # Session identity
    user_id: str
    session_id: str          # Session identifier for co-occurrence tracking
    language: str
    profile_name: str        # Profile identifier for Prometheus metrics label
    profile_id: str          # Active deployment profile identifier
    user_settings: Dict[str, Any]           # tool_toggles, rag_config, preferred_model, theme, language
    llm_capability_probes: List[Dict[str, Any]]  # Adapter-provided probe snapshots per provider

    # Memory / RAG
    loaded_memory: List[Dict[str, Any]]
    digest_context: List[Dict[str, Any]]     # Digest subset from loaded memory retrieval
    memory_analytics: Dict[str, Any]         # Importance scores, related count
    knowledge_context: List[Dict[str, Any]]  # RAG retrieved documents
    rag_attempted: bool  # True if Qdrant was queried this turn (False on all skip paths)
    rag_doc_count: int   # Docs above pill_score_threshold injected into prompt

    # Tools
    loaded_tools: Annotated[List[Any], UntrackedValue(list)]              # BaseTool instances — not checkpointed
    candidate_tools: Annotated[List[Dict[str, Any]], UntrackedValue(list)]  # Layer 1 output — not checkpointed
    tool_calling_mode: str          # "native" | "structured" | "react"
    tool_calling_mode_reason: str   # Why the mode was selected or downgraded
    prefilter_intents: Dict[str, Any]           # Intent detection results from Layer 1
    tool_results: Dict[str, str]                # Tool name → execution result
    tool_execution_results: Dict[str, Dict[str, Any]]  # Tool name → structured execution envelope
    routing_metadata: Dict[str, str]            # Tool name → reason for selection

    # Tokens / metrics
    tokens_used: int
    turn_tokens_used: int    # Current invocation token usage for per-turn budgeting
    input_tokens: int        # Input token count (separate tracking)
    output_tokens: int       # Output token count (separate tracking)
    provider_used: str       # Actual provider used for response generation
    model_used: str          # Actual model used for response generation
    summary_text: str
    digest_chain: List[Dict[str, Any]]  # Rolling conversation digest metadata
    sources: List[Dict[str, Any]]       # [{type: "web"|"rag", label: str, url: str|None}]
    query_embedding: List[float]        # Precomputed user-message embedding (reused by RAG)
```

### **4.3 Persistence Layer**

**Checkpoint Storage:**

- Backend: always PostgreSQL (`PostgresSaver`) — SQLite support and the `enabled` flag have been removed
- `CHECKPOINTER_POSTGRES_DSN` environment variable (or `checkpointing.postgres_dsn` in `config/core.yaml`) required at startup; raises `ValueError` if missing
- Load-at-edge pattern: both `/invoke` and `/stream` pre-fetch accumulated messages from the checkpoint via `aget_tuple()` and merge them with each new user message before graph invocation
- Per-session continuity via `configurable.thread_id = session_id`; ephemeral requests (no `conversation_id`) omit `thread_id` so no checkpoint rows are written
- Startup pruning + periodic fire-and-forget pruning every 100 invocations keep the checkpoint tables flat: keep-latest checkpoint per thread, plus deletion of superseded `checkpoint_blobs` channel versions (each turn writes a new full-history `messages` blob)
- Deleting a conversation or "reset my data" also deletes its checkpoint thread; Regenerate / Edit-and-resend rewind it (`rewind_user_turns`, applied when history is loaded)
- `GraphState.loaded_tools` and `candidate_tools` use `Annotated[..., UntrackedValue(list)]` to exclude non-serializable `BaseTool` instances from checkpoint writes

### **4.4 Graph Execution Flow (Three-Tier Tool Selection)**

```text
User Request (Next.js)
  │
  ├──> FastAPI Adapter
  │
  └──> LangGraph Service
  │
  ├──> Load checkpoint (if exists)
  ├──> Initialize GraphState
  ├──> Execute graph nodes
  │    │
  │    ├──> load_tools
  │    │    └──> Load all available tools from registry
  │    │
  │    ├──> prefilter_tools (LAYER 1 — Semantic Pre-filter)
  │    │    ├──> Embed user query (result stored as query_embedding — reused by RAG)
  │    │    ├──> Score query against tool descriptions (cosine similarity)
  │    │    ├──> Apply intent boosting (+0.2 for datetime, calc, URL, analyze_image,
  │    │    │     ocr, analyze_document, analyze_chart, read_barcodes patterns)
  │    │    ├──> Apply gates: min_top_score (0.7), min_spread (0.10)
  │    │    ├──> Filter by similarity_threshold (0.55), top-K (5)
  │    │    └──> Store candidate_tools in state (NO execution)
  │    │
  │    ├──> [route_tool_strategy] (conditional edge)
  │    │    ├──> call_tools_native     (LAYER 2 — bind_tools, LLM decides)
  │    │    ├──> call_tools_structured (LAYER 2 — JSON schema in prompt)
  │    │    ├──> call_tools_react      (LAYER 2 — ReAct loop)
  │    │    └──> no_tools              (0 candidates → skip Layer 2)
  │    │    Each Layer 2 node includes LAYER 3 — schema validation + retry
  │    │
  │    ├──> after_tool_call (convergence point — all Layer 2 paths merge here)
  │    │
  │    ├──> load_memory
  │    ├──> load_procedural   (active learned rules; no-op unless procedural_overrides_enabled)
  │    ├──> retrieve_knowledge  (RAG, pill_score_threshold: 0.72)
  │    │    Three skip layers before any Qdrant call:
  │    │      1. System: feature flag + rag.enabled config
  │    │      2. User: rag_config.enabled per-session toggle
  │    │      3. Intent: skip_rag heuristic (greeting/math/datetime/tool-meta)
  │    │    rag_attempted=True / rag_doc_count=N set only when Qdrant is queried
  │    │
  │    ├──> respond
  │    │    ├──> Inject tool_results into context
  │    │    ├──> Inject knowledge_context from RAG
  │    │    └──> Invoke LLM (chat role)
  │    │
  │    ├──> compress_conversation  (rolling digest, bounded history)
  │    ├──> summarize
  │    └──> update_memory
  │
  └──> Return response
        │
        └──> FastAPI Adapter
              │
              └──> Next.js (render to user)
```

#### Key Design: Three-Tier Tool Selection

The framework uses a three-tier architecture combining semantic scoring with model-driven decisions:

- **Layer 1** (always runs): Semantic pre-filter scores all tools, applies gates, returns top-K candidates. Model-agnostic — works with any embedding model.
- **Layer 2** (model-driven): The LLM receives candidate tools and decides which to call. Mode is configurable per provider: `native` (bind_tools), `structured` (JSON in prompt), or `react` (Thought→Action→Observation loop).
- **Layer 3** (validation + deterministic safety): Tool call arguments validated against schema. Parse failures trigger re-prompt with error feedback, up to `max_retries` attempts. Native mode also applies deterministic URL safety fallbacks for webpage extraction when model calls are malformed or omitted.

Benefits:

- ✅ Works with models that support tool_calling (GPT-4, LFM2, etc.) via native mode
- ✅ Works with models WITHOUT tool_calling (Gemma, Llama, etc.) via structured/react mode
- ✅ Semantic pre-filter reduces token cost (only relevant tools sent to model)
- ✅ Min-top-score gate skips Layer 2 entirely for conversational queries
- ✅ Deterministic extraction fallback prevents URL prompts from failing when native tool calls are missing/malformed
- ✅ No model-specific code — mode selection is configuration-driven

#### **4.4.1 Tool-Calling Mode Enforcement**

Mode validation and enforcement is implemented at all tool routing layers.

The framework validates that the resolved tool-calling mode matches the invoked Layer 2 node, ensuring consistency across the pipeline:

**Flow:**

1. **Prefilter Node** (`node_prefilter_tools`, Layer 1)
   - Resolves `tool_calling_mode` and `tool_calling_mode_reason` from probe data
   - Downgrades native → structured if probe shows capability_mismatch or error status
   - Stores mode and reason in GraphState

2. **Route Decision** (`route_tool_strategy`, conditional edge)
   - Routes to appropriate Layer 2 node based on `tool_calling_mode`
   - Logs routing decision with mode, reason, and candidate tool names
   - Fallback to structured mode if invalid mode detected

3. **Layer 2 Node Validation** (native/structured/react nodes)
   - Each node validates that `tool_calling_mode` matches expected invocation
   - `_validate_and_log_tool_calling_mode()` function checks mode consistency
   - Non-blocking enforcement: logs warnings on mismatch but proceeds gracefully
   - Ensures audit trail for debugging mode decisions

**Implementation Details:**

```python
# Mode validation at Layer 2 invocation
def _validate_and_log_tool_calling_mode(
    state: GraphState, 
    expected_mode: str, 
    node_name: str,
    profile_name: str
) -> Tuple[bool, str]:
    """Validate tool-calling mode matches expectations at invocation.
    
    Returns (is_valid, reason_string) tuple for audit logging.
    """
    actual_mode = state.get("tool_calling_mode", "structured")
    candidates = state.get("candidate_tools", [])
    
    # Skip validation if no candidates (mode irrelevant)
    if not candidates:
        return True, "no_candidates"
    
    is_valid = actual_mode == expected_mode
    reason = f"{actual_mode}_mode_valid" if is_valid else \
             f"mode_mismatch_expected_{expected_mode}_got_{actual_mode}"
    
    log_level = "info" if is_valid else "warning"
    logger.log(log_level, 
        f"Tool calling mode validation ({node_name})",
        expected_mode=expected_mode, actual_mode=actual_mode,
        is_valid=is_valid, candidates=len(candidates))
    
    return is_valid, reason
```

**Probe Lookup — Exact Match Required:**

`resolve_effective_tool_calling_mode()` requires an exact `(provider_id, model_name)` match from the probe results table. If probe data exists for the provider but not for the specific model, it falls back to `structured` rather than silently using a different model's probe results.

**Downgrade Logic:**

Mode is downgraded from native → structured when:

- `capability_mismatch` = true (probe detected `bind_tools()` not supported)
- `status` ∈ {"warning", "error"} (probe execution failed or found issues)
- `supports_bind_tools` = false (model doesn't support native tool binding)
- No probe data available for the exact `(provider_id, model_name)` pair

Downgrade reason: `probe_capability_mismatch_downgrade`

**Reason Tracking:**

Reason field propagates through entire pipeline:

- `configured_native_probe_ok` — probe shows capability OK, native mode safe
- `configured_non_native_mode` — provider configured for structured/react
- `configured_native_no_probe` — native configured but no probe data (risky, proceed cautiously)
- `probe_capability_mismatch_downgrade` — probe detected mismatch, downgraded to structured
- `configured_native_probe_provider_not_found` — provider not found in probe results
- `probe_model_not_found_forced_structured` — provider found in probe results but not the specific model

**Curated Reprobe:**

`LLMCapabilityProbeRunner.reprobe_for_model(model_name)` reprobes only the providers whose configured model matches the given name. The settings model-change trigger calls this instead of a full `run()`, avoiding unnecessary probes of unrelated models.

**Benefits:**

- ✅ Prevents mode mismatches at invocation (consistency across layers)
- ✅ Non-blocking validation (graceful degradation, never breaks chat flow)
- ✅ Comprehensive audit trail (reason field aids debugging)
- ✅ Automatic downgrade (safer than failing on unsupported models)
- ✅ Works across all provider types (LM Studio, Ollama, OpenAI-compatible)

**Provider as a soft dependency:**

The external LLM provider is treated as a *soft dependency* so the stack always boots to a serving state even when the provider (e.g. LM Studio) is unreachable:

- LangGraph's startup embedding probe (`probe_embedding_provider_nonfatal` in `server.py`) is best-effort, **never raises** and runs in a background thread, so the container becomes healthy regardless, even when the provider's host doesn't answer at all (about two minutes until the probe gives up). Runtime nodes connect lazily with their own retries once the provider returns.
- FastAPI's startup capability probe runs in a background task (`asyncio.to_thread`), so a slow/offline provider cannot delay readiness (and therefore Next.js, which gates on FastAPI being healthy).
- `GET /api/llm/health` exposes **live** reachability: it pings each distinct configured `api_base` (chat/embedding/vision/auxiliary, deduped) in parallel with a short timeout and returns `{status: online|degraded|offline, providers[], checked_at}` (`offline` when the chat endpoint is unreachable, `degraded` when only a secondary one is). Unlike `/api/llm/capabilities` (a stale DB read of the last capability probe), this is checked on demand. The frontend polls it to drive a global "Provider Offline" banner and to gate the chat composer's send button.

### **4.5 Response Handling**

**Streaming path (primary):** `POST /api/chat/stream` returns `text/event-stream`. LangGraph exposes a matching `POST /stream` endpoint using `GRAPH.astream_events(version="v2")`. SSE event types:

| Event | Payload | Description |
| --- | --- | --- |
| `turn` | `{"turn_id": "..."}` | First event once LangGraph accepted the message. The stored question and answer carry the same id in their metadata, so the client matches its messages to the saved rows by it (a refused message never gets one) |
| `token` | `{"delta": "..."}` | LLM output chunk |
| `thinking_start` | `{}` | Reasoning chain begins (model emitting chain-of-thought) |
| `thinking` | `{"delta": "..."}` | Reasoning token chunk |
| `thinking_end` | `{}` | Reasoning chain complete |
| `tool_call` | `{"name": "...", "status": "start"/"end"}` | Tool invocation boundary |
| `node` | `{"node": "...", "label": "..."}` | Graph node status (RAG, memory) |
| `node_state` | `{"node": "...", "sequence": N, "duration_ms": N, "status": "success"/"error"}` | Per-node execution trace for the workspace Inspector — emitted for every real graph node up to `respond` (on `on_chain_start`/`on_chain_end`/`on_chain_error`) |
| `metadata` | `{tokens_used, input_tokens, output_tokens, model_used, sources, thinking_content, context_breakdown, ...}` | Final response metadata. `context_breakdown` is a live-only chars/4 estimate split (`system`/`history`/`user`/`attachments`) shown under the context-window ring; not persisted, so it is absent after a reload |
| `warning` | `{"message": "..."}` | Non-fatal advisory (model fallback, writeback conflict, ineligible save target) |
| `writeback_pending` | `{mode, document_id, filename, version}` | Emitted before the upstream stream opens when a save (`mode:"update"`) or a new file (`mode:"create"`; `document_id`/`version` null, `filename` null unless the user named it) is planned; switches the chat bubble to compact summary view |
| `writeback` | `{status, document_id, filename, version, summary?, persisted_content?}` | Emitted after `metadata`, before `[DONE]`, when the document was updated (`status:"saved"`) or created (`status:"created"`, version 1); `persisted_content` is the exact (EN/DE-localized) text stored in the DB. A conflict, truncated answer or failed create sends a `warning` instead |
| `error` | `{"message": "..."}` | Error during generation |
| `[DONE]` | _(final data line)_ | Stream complete |

Reasoning tokens are intercepted in `server.py` before they reach the `token` event via two complementary paths: (1) a tag-parser state machine strips `<think>`, `<thinking>`, and `<reflection>` blocks from `chunk.content` and emits them as `thinking_*` events; (2) when `chunk.additional_kwargs["reasoning_content"]` is present (the provider's native reasoning field, copied there by `OpenAICompatibleChat`), tokens are emitted directly without tag parsing. Accumulated thinking text is included in the `metadata` event as `thinking_content` and persisted to the message's JSONB metadata column.

Workspace writeback requests (`save`/`rewrite` intent on open documents, or a request to write content into a **new** file) **always use the streaming path** — they are no longer routed to the sync endpoint. `_plan_workspace_writeback` (shared with the sync endpoint) picks the mode before the graph runs: the intent classifier (`edit`/`save`/`new_file`) runs when a document is in context or the message hints at a file; `new_file` creates a new document (never overwriting a document from an earlier turn), a regenerate of a create turn updates the document it created, and `save` with exactly one text document updates it. Writeback runs inline in `_proxy_stream` after the model's `[DONE]` arrives: `_do_writeback()` saves the normalized document (update) or stores the `DOCUMENT:` section as a new version-1 document with `source:"assistant"` (create; name from the request, the model's `FILENAME:` line or `note-<date>`, sanitized, extension forced, de-duplicated), then the `writeback` SSE is emitted before the proxy forwards `data: [DONE]`. Nothing is written when the respond node reports `finish_reason: "length"` (the answer was cut off by the output cap). The writeback passes the document's pre-stream `version` as `expected_version`; a 409 (concurrent edit) returns `{"status":"conflict"}` and emits a warning SSE instead of clobbering. Only text documents are eligible (`_writeback_eligible_documents` filters `image/*`). The `PUT /api/workspace/documents/{id}` endpoint also accepts an optional `expected_version` form field and returns 409 on mismatch (`WorkspaceVersionConflictError`). Version history rows carry a `source` field (`'user'` / `'assistant'` / `'restore'`). The Next.js proxy detects `text/event-stream` content-type and pipes the response body directly (no `arrayBuffer()` buffering). The frontend `useStreamingChat` hook reads `response.body` via `getReader()`, parses SSE blocks, and exposes `streamingContent`, `isStreaming`, `thinkingContent`, `isThinking`, `nodeStatus`, `nodeTrace`, `toolCallStatus`, `finalMetadata`, `wasCancelled`, `cancel()`. `nodeTrace` is the ordered list of `node_state` events accumulated for the current answer (drives the workspace Inspector tab; `streamOnActive`-gated like the other stream-derived values). The full trace is also included in the final `metadata` event and persisted into the assistant message's metadata (`_run_persistence` in `chat.py`), so the Inspector survives a full conversation reload (restored by `toUiMessage`).

The `useStreamingChat` hook is instantiated inside a persistent `ChatSessionProvider` (`frontend/src/context/ChatSessionContext.tsx`) mounted in `LayoutShell`, **not** in the route-scoped `ChatInterface`. This is what keeps an in-flight inference alive across both page navigation **and conversation switching**: the provider owns `messages`, the stream, `contextTokens`, and the send/commit/load lifecycle, so leaving the chat page (e.g. for `/memories`) or clicking another chat no longer unmounts the hook or aborts the fetch. `ChatInterface` is a `useChatSession()` consumer. Navigation **never** aborts the stream (only an explicit Stop/Escape does): it stays bound to its conversation (`streamConversationRef`; reactive mirror `streamConvId`), and the completed-message commit is gated on that conversation so a response can't be appended to a chat the user switched to. While a stream runs for a non-active conversation, all stream-derived values are gated to the active conversation (`streamOnActive` in the context `value`) so the background stream's bubble/status/toast/sound never bleed in, and the context-ring setter effect is likewise guarded (`streamConversationRef === activeIdRef`). The optimistic user bubble is snapshotted in `streamMsgsRef` and restored when the user returns to a still-live conversation (no refetch — persistence happens only on `[DONE]`). Because the client connection is no longer torn down on switch, the FastAPI proxy reaches `[DONE]` and persists normally. Limitation: only one concurrent stream — `useStreamingChat.sendMessage` aborts any in-flight request before starting a new one, so sending in another chat ends the backgrounded stream.

The provider also owns the **single-slot follow-up queue** (`queuedMessage` / `enqueueMessage` / `clearQueue`): the composer stays enabled during streaming and a follow-up typed mid-stream is queued instead of sent. The same commit effect that appends the assistant bubble on the `isStreaming` true→false transition auto-fires the queued message — but **only on a normal completion**. "Normal" is decided by a provider-owned `manualStopRef` (set before the hook's `cancel`, because the hook's `wasCancelled` flips asynchronously in `catch`/`finally` and is not yet true at the commit-effect render) plus `streamError` (which _is_ reliable there); the fire is deferred with `setTimeout(0)` to avoid a `loading` race with the finishing turn, and gated on `streamConversationRef === activeId`. The queue is preserved while its stream is backgrounded (`if (!isStreamingRef.current) clearQueue()`) and cleared only on an idle conversation switch. The pending bubble is rendered by `ChatInterface` outside the `messages` array (like the live streaming indicator) so it can't disturb ordering or the persisted-id backfill.

**User file context budget (attachments + workspace documents):** the `respond` node gives this turn's files one shared budget: `tokens.context_documents_ratio` (default 0.5) of the chat model's context window (profile `context_window_tokens` → capability probe; an *unknown* window is treated as 8192 here, since the 32768 compression fallback could overflow a smaller loaded window), optionally capped by `tokens.context_documents_max_tokens`, and never more than the room left after the system prompt, history, tool results and the `response_reserve_ratio` share (floor: 3000, the old fixed total). Sizes use `estimate_content_tokens` (`llm/budget.py`) — digit/punctuation-aware, because chars/4 undercounts numeric JSON/CSV by 2–3× on SentencePiece tokenizers. The budget is split across files by need (`allocate_token_budgets`, water-filling). A file that doesn't fit is excerpted format-aware by `orchestration/helpers/text_processing.py` — CSV by whole rows (header + first + last rows), JSON on element boundaries of its primary array (still valid JSON, sibling keys such as `meta` intact), anything else head + tail — always with an explicit `[… X omitted from the middle — that part is NOT visible to you …]` marker and an `EXCERPT — <range>` label, so logs and time series keep their newest entries. CSV/JSON documents carry a `[Full file at: <stored_path>]` hint for `csv_analyze_tool` (which reads CSV and JSON lists of records). The content is sent **once**, as a human turn placed right before the user's question; the system prompt only gets a `=== FILES IN THIS TURN ===` manifest (name + complete/EXCERPT). In writeback mode the target document is excluded from the excerpted set and injected whole (`[Document to revise: …]`) in that same turn. The attachment-refusal retry resends the original payload with only the system message swapped, and stands down when the reply correctly points at an excerpt's omitted part. For writeback targets that are CSV files, the `=== WORKSPACE WRITEBACK MODE ===` block appends "Output raw CSV only — preserve the exact delimiter, the header row, and every column; do not convert to a markdown table or add code fences."

**Synchronous path (fallback):** `POST /api/chat` blocks until the full LangGraph result is available and returns a single JSON `ChatResponse`. Writeback is no longer routed here — it runs inline on the streaming path (see §4.5).

### **4.6 Async Execution Reliability**

The graph runs under `ainvoke`; conversation compression is a native async node that is awaited on the event loop.

---

### **4.7 Authentication & Authorization**

Authentication is DB-backed and multi-user with three fixed roles — **user**, **researcher** (user
\+ RAG explorer), **administrator** (full access + user management).

**Trust model.** The FastAPI backend is internal-only and guarded by a shared `CHAT_ACCESS_TOKEN`
(`require_api_access`). The only legitimate caller is the Next.js proxy, which authenticates the
session JWT and forwards a _trusted_ identity to the backend via `x-authenticated-user-id` /
`x-authenticated-username` / `x-authenticated-role` headers. The proxy strips any client-supplied
copies of those headers (and `x-chat-token`) so they cannot be spoofed. The backend resolves the
current user from these headers (`resolve_current_user` in `backend/auth.py`) and **independently
enforces** role gates (`require_admin`, `require_researcher_or_admin`) and per-user data ownership —
defense in depth, not relying on the UI. When `AUTH_ENABLED=false`, the backend resolves to the
single env user with the administrator role (local dev bypass).

**Login.** `POST /api/auth/login` verifies username + password against the `users` table with
argon2id and returns `{user_id, username, email, role, must_change_password, token_version}`; the
Next.js login route mints the session JWT cookie (embedding `token_version` as the `tv` claim). The
bootstrap administrator is seeded from env (`AUTH_USERNAME` / `AUTH_PASSWORD_HASH` /
`AUTH_ADMIN_EMAIL`) on startup. Login and change-password are rate-limited (IP-keyed for the
unauthenticated login).

**Session revocation.** Each user row has a `token_version`; `resolve_current_user` rejects (401) a
request whose `tv` claim is behind the DB value. `POST /api/auth/logout` bumps it (so the cleared
cookie can't be replayed), as do change-password and admin role/status/password changes — all
existing sessions for that user are invalidated immediately. The optional `SESSION_EPOCH` (`se`
claim, validated in the frontend) forces a global re-login on redeploy.

**Perimeter.** The proxy↔backend shared secret (`CHAT_ACCESS_TOKEN`) is required when
`AUTH_ENABLED=true`; the backend fails closed (503) without it, since FastAPI's port is
host-published and it otherwise trusts the proxy's `x-authenticated-*` identity headers.

**Endpoints.**

- `POST /api/auth/login`, `POST /api/auth/logout` (bumps `token_version`),
  `POST /api/auth/change-password` (forced first-login change clears `must_change_password`).
- `GET /api/admin/roles`, `GET/POST /api/admin/users`, `PATCH/DELETE /api/admin/users/{id}` (deleting a user also deletes their chats, documents, files, memories and settings)
  (administrator-only; auto-generated temporary passwords; last-admin and self-action guardrails).
- `GET/POST /api/settings/me` (the authenticated user's settings; replaces the old
  `/api/settings/user/{id}`).

**Ownership.** Conversation reads/mutations (incl. attachments, messages, feedback, export,
compaction), workspace documents, memories, and settings are scoped to the authenticated user — a
non-owner request resolves to 404. Rate limiting buckets per authenticated user. The RAG corpus is
shared (collection locked to profile config); the RAG explorer is researcher + administrator.

---

## **5. Multi-Step Workflows**

Steuermann runs a single LangGraph orchestrator; there is no separate multi-agent framework. Multi-step or delegated work (for example plan → parallel search → synthesize) belongs in LangGraph itself — as nodes or subgraphs, with the `Send` API for parallel fan-out — so it inherits role-based tool permissions, Inspector `node_state` tracing, streaming, checkpointing, and circuit breakers.

---

## **6. Memory Architecture**

### **6.1 Three-Tier Memory Model**

```text
┌─────────────────────────────────────────────────────────┐
│  Tier 1: Operational State (GraphState)                 │
│  - Ephemeral, session-scoped                            │
│  - Current messages, node outputs                       │
│  - Checkpointed for resumability only                   │
└─────────────────────────────────────────────────────────┘
                        │
┌─────────────────────────────────────────────────────────┐
│  Tier 2: Semantic Long-Term Memory (Mem0 OSS)           │
│  - User facts, preferences, summaries                   │
│  - Vector similarity search via Qdrant-backed Mem0      │
│  - Loaded at session start, updated explicitly          │
└─────────────────────────────────────────────────────────┘
                        │
┌─────────────────────────────────────────────────────────┐
│  Tier 3: Artifacts & Knowledge (PostgreSQL + Qdrant)    │
│  - Documents, reports, decisions                        │
│  - Domain knowledge collections                         │
│  - Retrieved deterministically or via search            │
└─────────────────────────────────────────────────────────┘
```

### **6.2 Memory Operations as Graph Nodes**

Memory is loaded explicitly at graph start and written only by dedicated memory nodes — never automatic. The `load_memory_node` queries via the `Mem0MemoryBackend` adapter for user facts/preferences/history. The `update_memory_node` stores what the user reveals about themselves via Mem0; `node_summarize` names these facts first, and the assistant's answer is never used. Questions, one-time requests and calculations are filtered out, and Mem0's own store of earlier messages is switched off, so deleted memories can't come back from there.

Mem0 extraction behavior is profile-configurable through `memory.mem0.infer_enabled`. When enabled, Mem0 performs extraction/deduplication before persistence; when disabled, the pipeline stores summary text via verbatim fallback. Extraction model selection follows `llm.roles.auxiliary`.

**LLM role usage summary:** `llm.roles.chat` drives primary generation. `llm.roles.auxiliary` is used by `node_summarize`, Mem0 extraction, RAG query rewriting, and workspace intent classification. `llm.roles.vision` is invoked exclusively by `analyze_image_tool` — the chat model calls the tool explicitly when it needs to analyze an uploaded image or image URL; the tool makes a direct httpx POST to the vision provider's `/chat/completions` endpoint using the OpenAI vision message format. `llm.roles.embedding` drives semantic routing and RAG retrieval.

Mem0 API contract note: the adapter is aligned to Mem0's filters-based API shape (v3+). Entity scoping for memory search/list/delete is expected via `filters={"user_id": ...}` rather than legacy top-level entity kwargs. Direct item operations follow the canonical OSS SDK signatures: `get(memory_id)`, `delete(memory_id)`, and `update(memory_id, data=..., metadata=...)`.

Compression path includes rolling digest metadata on summary messages (`digest_id`, `previous_digest_id`, message counts) so older context can be chained across turns while retaining recent raw messages. The shared `compress_state` (`orchestration/performance_nodes.py`) backs both the auto-compression node and the manual `POST /compact` endpoint: it compresses when the real prompt size (`state["last_input_tokens"]`) exceeds `0.75 × context_window` and `len(messages) > 5`, generates the digest via `ConversationSummarizer.compress_conversation` (auxiliary-role `llm.ainvoke`), and reports `state["last_compression_status"]` (`ok`/`skipped`/`error`). On summary failure the history is left untouched (never truncated). The respond node folds `type="summary"` digests into the system prompt as a `=== CONVERSATION SUMMARY ===` block so compressed history still reaches the model. Manual `/compact` writes back via `GRAPH.aupdate_state(...)` (proper UUIDv6 checkpoint id); the conversation UI message log is intentionally untouched (only the checkpoint the model reads shrinks). Startup/periodic checkpoint pruning (`orchestration/checkpointing.py`) repairs any legacy `uuid4`-poisoned checkpoints (from the prior `/compact` implementation) before the keep-latest pass.

### **6.3 Context Priority Rules (Response Assembly)**

At response generation time, context is ordered by reliability:

- **Primary**: current-turn `tool_results` (fresh tool execution output)
- **Secondary**: `knowledge_context` from RAG
- **Tertiary**: `loaded_memory` as background (`PAST CONTEXT (LOW PRIORITY)` when web tools are used)

If prior memory conflicts with current-turn tool outputs, tool outputs take precedence. This prevents stale conversational memory from overriding fresh extraction/search results while preserving useful continuity.

### 6.4 Qdrant Collection Strategy

**Naming convention:** Memory and RAG use separate collections, named independently — there is no `_{language}` suffix.

- **Memory collection:** `{collection_prefix}_memory`, where `collection_prefix` defaults to `$PROFILE_ID` (`config/core.yaml` → `memory.vector_store.collection_prefix`). For profile `starter` this is `starter_memory` (built in `memory/mem0_backend.py`).
- **RAG collection:** named explicitly via `rag.collection_name` in the profile overlay (starter uses `framework`); it must match the collection used during ingestion.
- **Ingestion idempotency:** chunk IDs are deterministic UUID5s keyed on `source_key + "#" + chunk_index`, where `source_key` is the file path relative to `IngestionConfig.source_path`. All containers mount the corpus at `/data/rag-data`, making `file_path` payloads identical whether the chunk was written by the watcher or by `reingest-all`. Re-running ingest upserts over existing point IDs (no duplicates); deleted or shrunk files are fully cleaned up by an unconditional delete issued before each file's upsert batch.

Advanced memory behavior is integrated into this architecture: semantic similarity retrieval with recency, frequency of use and ratings as tie-breakers, and cross-session linking through metadata and retrieval patterns.

### 6.5 Memory Ownership And Durability (Concise)

- Short-memory digest chain source of truth: `GraphState.digest_context` (session-scoped, bounded).
- Long-memory source of truth: Mem0 OSS with Qdrant-backed storage, accessed via `Mem0MemoryBackend`.
- Co-occurrence links durable source: PostgreSQL `co_occurrence_edges` (user-partitioned, indexed by user+memory and user+updated_at).
- Co-occurrence retrieval path: durable-first reads with in-memory fallback, plus bounded fanout and periodic prune maintenance.

Digest flow used by memory updates:

1. Compression/summarization creates digest metadata.
2. `node_update_memory` passes digest chain to `update_memory_node`.
3. `Mem0MemoryBackend.upsert` stores digest metadata with memory records.
4. `load_memory_node` can surface digest context on later retrieval.

Critical verification expectation:

- End-to-end digest metadata persistence must be validated in tests.
- Co-occurrence persistence, restart durability, and index/schema checks are validated in tests.

### 6.6 Cognitive Memory & Dreaming Engine (optional, flagged off)

An opt-in layer (`plan-memory.md`) that upgrades flat memory into a **4-tier, self-evolving** store — applied to the **chat orchestrator**. It is gated by three `features.yaml` flags (`cognitive_memory_enabled`, `dreaming_engine_enabled`, `procedural_overrides_enabled`), all off by default except in the `starter` profile. It extends the existing Mem0 + Qdrant + heartbeat rather than replacing them, going *under* Mem0 to Qdrant directly only where the engine needs raw vectors.

Tiers map to storage as follows:

| Tier | Store | Mechanism |
| --- | --- | --- |
| Working | LangGraph checkpointer + `GraphState.digest_context` | Reuses existing per-session state (no new tier). |
| Episodic | Qdrant via Mem0, `cognitive_tier="episodic"` | The default respond-time write. |
| Semantic | Same collection, `cognitive_tier="semantic"`, `confidence:0..1` | Written **only** by the engine's promotion cycle (`infer=False`). |
| Procedural | Postgres `procedural_overrides` | Approved behavioural rules merged onto the YAML persona at prompt assembly. |

**Payload contract (every memory):** `{user_id, cognitive_tier, confidence, last_accessed}`; semantic-only adds `source_episodic_ids`, `epiphany_at`; forgetting reads `epiphany_contributor`. Read-defaulted in `_normalize_item` so legacy records never crash.

**Live retrieval path (`load_memory_node`, when `cognitive_memory_enabled`):** one blended Mem0 search split in Python into semantic (prepended, high-confidence) then episodic, de-duped and capped (`load_blended`). A best-effort, Redis-debounced retrieval-touch persists `access_count`/`last_accessed` for the injected memories so the forgetting predicate ("never retrieved") is trustworthy. Flag off → byte-identical to the legacy single `store.load()`. `node_load_procedural` then injects a `=== LEARNED USER PREFERENCES ===` block from the user's **active** rules (Redis-cached).

**The Dreaming Engine** — one per-user `DreamingEngineTask` (`heartbeat/tasks/dreaming.py`, `scope: per_user`), run by the heartbeat. An `asyncio.Semaphore(dreaming_max_concurrency=1)` wraps `observe → reason → act` so **one user dreams at a time** (privacy isolation: the engine never holds two users' data at once). It runs four cost-tiered sub-cycles, each gated by its own last-success (`last_cycle_run`) in `memory_audit_log`:

- **Forgetting (Cycle C, no LLM, every tick):** delete episodic where `created_at < now − forget_age_days AND access_count == 0 AND not epiphany_contributor` (capped, undo-audited).
- **Drift (Cycle B, capped auxiliary-LLM, daily):** for episodics created since the last drift run, find the nearest semantic (vector distance), ask the model whether it contradicts → lower the semantic's confidence; below `drift_confidence_floor` → open a `memory_conflict` (templated MCQ).
- **Promotion / Epiphany (Cycle A, expensive, every `promotion_interval_days`):** greedy-cosine cluster recurring episodics (raw vectors read directly from Qdrant) → synthesize one semantic (`infer=False`, moderate confidence, `source_episodic_ids`), flag each contributor. Skips clusters already covered.
- **Procedural (Cycle D, medium, 24h windows):** classify candidate rules by `rule_key` namespace (`format.*`→Tier 1, `style.*`→Tier 2, `logic.*`/`safety.*`→Tier 3). Tier 1/2 accumulate evidence (`observing`) and mature to `proposed`; **Tier 3 is locked** (never written). Approval to `active` is the only path to the prompt.

**Design guarantees:**

- **LLM-then-write separation** — `reason()` does all model work and writes nothing; `act()` does all writes and calls no model, so a provider death mid-cycle can't half-apply a mutation.
- **Degrade by cost** — one provider-reachability probe per tick; if offline, cheap forgetting still runs and the LLM cycles defer (`status: partial`, `reason: provider_offline`). A partial run does **not** advance `last_cycle_run`, so the cycle stays due and resumes next beat (cadence is the retry).
- **Per-user circuit breaker** over observe + each LLM call, so one user's flaky provider trips only their breaker.
- **Undo-safe ordering** — `act()` writes the audit `before_state` **before** any destructive op, with `reversible_until = now + undo_window_days`.
- **Resilience** — all engine batch reads route through `_safe_dreaming_read` (a missing Qdrant collection = "no memories", not an error). All three engine LLM calls use a generous `max_tokens` + reasoning-block stripping (a tight cap truncates reasoning models before they answer).

**Data contracts (Postgres, `backend/db.py`, mirroring `CoOccurrenceEdgeStore`):** `procedural_overrides` (PK `(user_id, rule_key)`), `memory_conflicts` (`UNIQUE(user_id, semantic_memory_id, episodic_memory_id)`, idempotent `open_conflict`), `memory_audit_log` (`before/after_state`, `reversible_until`, `last_cycle_run`). Every read filters `user_id`; each store's `aggregate_metrics()` is COUNT/GROUP-BY only (no text/ids) for the admin dashboard.

**Human-in-the-loop (`backend/routers/dreaming.py`):** user-scoped handlers take `user_id` from the session only (never the body) — conflicts list/resolve, procedural approve/reject, audit list/undo (entries name their memory; questions and entries about a deleted memory are closed) — surfaced on `/settings/memory-dreaming`. Admin `/api/admin/dreaming-metrics` (→ `/admin/dreaming-metrics`) returns only aggregate counts (cycles run, vector count, token cost, pending resolutions, deletion/promotion rates), structurally PII-safe. Cross-user access returns 404 (no existence leak).

---

## **7. LLM Integration Layer**

### **7.1 LLM Provider Abstraction**

All LLM access goes through `LLMFactory` (`universal_agentic_framework/llm/factory.py`). Every chat role (`chat`, `vision`, `auxiliary`) is served by `OpenAICompatibleChat` (`llm/chat_model.py`), a thin subclass of langchain-openai's `BaseChatOpenAI` that talks to any OpenAI-compatible endpoint: LM Studio, Ollama, OpenRouter, or a gateway such as the LiteLLM Proxy.

Why a subclass instead of `ChatOpenAI`:

- `ChatOpenAI` targets the official OpenAI API and drops non-standard fields, so a reasoning model's thinking text (`reasoning_content`, or `reasoning` on OpenRouter-style gateways) would never reach the stream. `OpenAICompatibleChat` copies it into `additional_kwargs["reasoning_content"]`, where `server.py` turns it into `thinking` SSE events (the same approach as `ChatDeepSeek`).
- `ChatOpenAI` rewrites `max_tokens` to `max_completion_tokens`; `BaseChatOpenAI` sends `max_tokens`, the field these servers document, so output caps are honored.
- `use_responses_api=False` is pinned, so a model name can never route a request to OpenAI's Responses API, which gateways may not implement.

```python
# llm/factory.py
def build_openai_compatible_chat(provider: ProviderSettings, model_name: str):
    return OpenAICompatibleChat(
        model=model_name,                           # the endpoint's own ID (see 7.2)
        base_url=provider.api_base,
        api_key=provider.api_key or "not-needed",   # the SDK requires one; local servers ignore it
        temperature=provider.temperature,
        max_tokens=provider.max_tokens,
        timeout=provider.timeout,
        max_retries=provider.max_retries,           # from llm.max_retries
        streaming=True,
        stream_usage=True,
        use_responses_api=False,
    )

DEFAULT_BUILDERS = {"openai_compatible": build_openai_compatible_chat}
```

**Builder registry:** each role has an optional `api_type` (default `openai_compatible`) that selects the builder via `build_chat_model()`. A provider without an OpenAI-compatible API would add an `api_type` value plus a builder (for example one based on `langchain-anthropic`); nothing else changes.

**Retries:** the OpenAI SDK retries connection errors, 408/409/429 and 5xx responses with exponential backoff, `llm.max_retries` times (default 3). Retries live in the client rather than in a wrapper such as `.with_retry()` so the model stays a `BaseChatModel` and native tool calling can call `bind_tools()` on it.

**Errors:** `_classify_error` in `orchestration/helpers/model_resolution.py` maps OpenAI-SDK exceptions to the error types the respond node reports to users: `context_window_exceeded` (a 400 with the `context_length_exceeded` code, or a message about the context length/window, which is how local servers phrase it), `rate_limit`, `auth_error`, and `service_unavailable` (connection errors, timeouts, 5xx).

### **7.2 Role Model Configuration**

Each role targets exactly one endpoint; the configuration is flat per role:

```yaml
# config/profiles/starter/core.yaml
llm:
  roles:
    chat:
      provider_id: "lmstudio"
      api_base: $LLM_PROVIDERS_LMSTUDIO_API_BASE
      model: "google/gemma-4-e4b"
      temperature: 0.7
      max_tokens: 16384
      timeout: 600
      # api_type: openai_compatible   # default
    embedding: { ... }
    vision: { ... }
    auxiliary: { ... }
  # Client-side retries per LLM request (connection errors, 408/409/429/5xx, with backoff).
  max_retries: 3
```

**Model IDs** are the endpoint's own IDs, sent verbatim: `google/gemma-4-e4b` (LM Studio), `llama3.1:8b` (Ollama), `openai/gpt-5` (OpenRouter). `normalize_model_id` only trims whitespace — it never requires, strips or case-folds a prefix, because a leading segment like `openai/` can be part of the real ID. (LiteLLM's `openai/` transport prefix was dropped together with LiteLLM.)

The former `llm.router` section (LiteLLM routing, fallbacks, cooldowns) is gone; a leftover `router:` block fails config validation. Since each role has a single endpoint, the router only ever contributed retries, which are now `llm.max_retries`.

### **7.3 Token Tracking**

**Model-Aware Input Counting:**

`node_summarize` estimates its input with `estimate_content_tokens(text)` from `universal_agentic_framework/llm/budget.py`, the same digit/punctuation-aware estimator used for the user-file budget (it errs on the high side for number-heavy text).

**Real LLM Usage Capture:**

Post-call token accounting uses the real LLM-reported `usage_metadata` (`input_tokens`, `output_tokens`) captured from the `on_chat_model_end` event in `server.py`. This event fires once per LLM call with the fully-merged `AIMessage`; it is the reliable source for real token counts. The captured values are forwarded to the frontend via the SSE `metadata` event as the numerator for the context ring indicator. A secondary capture path via `on_chat_model_stream` covers providers that embed usage in the final streaming chunk; `on_chat_model_end` values take precedence when non-zero.

If `usage_metadata` is absent, `_tokens_from_usage()` returns `(0, char/4 estimate)` for the output only; `state["input_tokens"]` accumulates `actual_input_tokens` (zero when unavailable) and serves as a fallback in the metadata payload.

**Observability Fields (no enforcement):**

`tokens_used`, `turn_tokens_used`, `input_tokens`, and `output_tokens` are retained in `GraphState` and exposed via Prometheus metrics and SSE metadata. The `tokens` configuration keys (`default_budget`, `per_turn_budget_ratio`, etc.) are still parsed from profile YAML but have no enforcement effect — no node raises `TokenBudgetExceeded` or discards responses based on token counts.

---

## **8. Three-Tier Tool Selection Architecture**

### **8.1 Design Philosophy**

The framework uses a **three-tier tool selection architecture** that combines semantic scoring (model-agnostic) with model-driven tool calling:

**Layer 1 — Semantic Pre-filter (always runs):**

1. Embed user query using configured embedding model
2. Score query against all tool descriptions (cosine similarity)
3. Apply intent boosting (+0.2 for detected datetime, calculation, URL, and image intents)
4. Apply gates: min_top_score (0.7) and min_spread (0.10)
5. Filter candidates by similarity_threshold (0.55) and top-K (5)
6. Store candidates in state — NO tools are executed at this layer

**Layer 2 — Model-Driven Tool Calling (configurable per provider):**

- `native`: Tools bound via `bind_tools()` — the LLM decides which to call (or none)
- `structured`: Tool JSON schemas injected into system prompt — LLM outputs a JSON tool call, or `{"tool": null}` when no tool fits. The call runs without the model's reasoning. Only an explicit web search (`force_tool_use` in `prefilter_intents`, with `web_search_mcp` among the candidates) obliges the model to call a tool: the prompt then says "You MUST call one of the available tools", and a declined call is repeated with a stricter message, up to `max_retries` (2), counted against the same budget as parse-failure retries. A high score never forces a tool.
- `react`: ReAct loop (Thought → Action → Observation) — for weaker models

**Layer 3 — Output Validation + Retry (built into Layer 2 nodes):**

- Validate tool call arguments against schema
- Re-prompt with error feedback on parse failure
- Retry on silent declination when `force_tool_use=True` (structured mode only)
- Max `max_retries` (2) attempts before falling back to no-tool response

**Benefits:** Semantic layer eliminates irrelevant tools before the model sees them (token savings). Model-driven layer lets the LLM make intelligent decisions. Validation layer handles parsing failures gracefully.

**Performance:** ~50-100ms overhead for Layer 1 (5 tools). Min-top-score gate skips Layer 2 entirely for non-tool queries (saves ~3s LLM call).

### **8.2 Design Decisions**

| Decision | Rationale |
| --- | --- |
| Default `structured` not `native` | Safe for all models; native is opt-in per provider |
| Semantic pre-filter always runs | Reduces token context even for capable models; prevents bloated tool lists |
| Intent detection → score boost (not forced execution) | Let the model decide; heuristics inform but don't override |
| Top-K default 5 (not 10) | Fewer tools = better model accuracy and less token cost |
| `react` mode as third tier | Covers weaker on-premise models that can't follow JSON schemas reliably |
| Three state fields preserved | `candidate_tools`, `tool_results`, `tool_execution_results` — downstream nodes stay compatible |

### **8.3 Model-Specific Notes**

**LFM2-24B-A2B (Liquid AI):**

- Supports native function calling via `<|tool_call_start|>` / `<|tool_call_end|>` special tokens
- Also supports JSON output via system prompt instruction
- LM Studio serves it under "default" tool support (not "native") — LM Studio injects a custom system prompt and parses generically
- Validated working with native mode via LM Studio's OpenAI-compatible `/v1/chat/completions` endpoint

**LM Studio Tool-Calling:**

- Full OpenAI-compatible tool-calling via `tools` parameter in `/v1/chat/completions`
- "Native" parser support: Qwen, Llama-3.1/3.2, Mistral (model must have chat template + LM Studio parser)
- "Default" parser: All other models (including LFM2) — LM Studio injects a system prompt and parses generically
- If a model's default parsing is unreliable, switch that model to `model_tool_calling: structured` in config

### **8.4 OpenAI-Compatible Client**

`LLMFactory` uses `OpenAICompatibleChat` (see 7.1) as the only chat-model client; `langchain-openai` is a dependency only for its `BaseChatOpenAI` base class, and only `llm/chat_model.py` may import it (guarded by `test_llm_client_imports_are_confined`). LiteLLM was removed.

- Every endpoint is reached over its OpenAI-compatible `/v1` API; there is no provider detection from the model string
- Native tool calling uses `bind_tools()` on the model directly; structured and ReAct modes bind no tools (and send no `tool_choice`)
- Retries come from the OpenAI SDK (`llm.max_retries`); the framework retains all orchestration logic (graph, routing, memory, RAG)
- **Preferred-model validation**: `_validate_preferred_model` in `backend/routers/chat.py` checks the requested ID verbatim against the chat endpoint's `/models` list (cached 60 s per endpoint); an unknown ID falls back to the default model with a warning, and validation fails open when the endpoint is unreachable.
- **Date anchoring**: `node_generate_response` appends a compact `[Today: YYYY-MM-DD...]` line to the system prompt.

→ **Implementation details:** [Tool Development Guide](tool_development_guide.md)

---

## **9. Tool & Plugin System**

Tools are discovered via a hybrid approach:

- **Core tools** are auto-discovered from `universal_agentic_framework/tools/` subdirectories with `tool.yaml` manifests
- **Profile tools** are explicitly registered in `config/profiles/<id>/tools.yaml`
- **MCP tools** are HTTP services wrapped with `MCPServerTool`

Each tool declares its type (`langchain_tool` or `mcp_server`), dependencies, permissions, and cost estimates in its `tool.yaml` manifest.

→ **Full guide (creating tools, manifests, MCP servers, routing, testing):** [Tool Development Guide](tool_development_guide.md)

---

## **9.5 Heartbeat (Proactive Scheduling)**

The heartbeat is a *virtual cron* — the foundation for proactive agent behavior. A single global "beat" fires every *N* minutes; each beat **enqueues** work — once per `global` task, once per active user for `per_user` tasks — and a worker pool runs each through a four-phase tick: **observe → reason → act → log**. Today the phases are no-op hooks (no external API calls or agent invocation); the scheduling, fan-out, persistence, and observability scaffolding is in place so future work plugs into the phases directly.

**Placement.** The scheduler (`universal_agentic_framework/heartbeat/scheduler.py`, `HeartbeatScheduler`) is embedded in the LangGraph service and started in `server.py`'s lifespan when the active profile sets `heartbeat.enabled`. It uses an in-memory `AsyncIOScheduler`; the schedule is rebuilt deterministically from config + the admin rate on every startup, so no durable jobstore is needed (a heartbeat must not "catch up" missed beats).

**Two jobs.**

- `heartbeat_beat` — `IntervalTrigger(minutes=rate)`, `max_instances=1` (a slow enqueue never overlaps the next beat). A non-blocking enqueuer: `global` tasks push one `(task, None)` item; `per_user` tasks push one `(task, user_id)` per active user (`UserStore.get_active_user_ids()`). A `QUEUE_HIGH_WATER` check skips the beat's enqueue when the previous beat is still draining.
- `heartbeat_control` — a fixed 30s poll that reads the admin-set rate from Postgres (written by FastAPI, a separate process) and reschedules the beat **only when the rate actually changed** (rescheduling resets `next_run_time`, so an unconditional reschedule would prevent the beat from ever firing), and periodically prunes `heartbeat_runs` to a retention window.

**Worker pool + queue.** The fan-out queue is an unbounded in-process `asyncio.Queue` drained by `HEARTBEAT_WORKERS` worker coroutines (spawned in `start()`, cancelled in `stop()`). The worker count is the throttle, so a large user set never blocks the beat or floods the LLM. A worker never dies on a tick error. The queue is **not durable**: on a restart mid-drain the next beat re-enqueues, and per-user cooldown prevents doubles.

**Task lifecycle** (`HeartbeatTask.tick(TickContext)`, `heartbeat/task.py`): each phase receives the `ctx` (carrying the per-user `user_id`, `None` for global). A `cooldown_seconds` idempotency check (scoped per user via `recent_runs(..., user_id=…)`); `observe()` wrapped in a **per-user** `AsyncCircuitBreaker` (`_breaker_for`) so one user's repeated failures don't trip the breaker for the fleet; `reason()`/`act()` skipped on observe failure. Every outcome (`ok` / `skipped` / `error`) is recorded to `heartbeat_runs` (with `user_id`) and emitted as a structured `heartbeat_tick` log. `tick()` never raises. The example `HealthHeartbeatTask` works as both a global liveness probe and a per-user fan-out demo.

**Admin rate + inspection.** A deployment-wide `global_settings` row (`heartbeat_rate_minutes`) overrides the profile's `heartbeat.default_rate_minutes`. Admins set it on `/admin/heartbeat` via `GET`/`PUT /api/admin/settings/heartbeat-rate` (range 1–1440 minutes; the LangGraph scheduler reads it through `GlobalSettingsStore` via `backend.db.init_db_pool()`, changes apply within ~30s). Each task's per-user `cooldown_seconds` is likewise runtime-overridable (`PUT /api/admin/heartbeat/tasks/{name}/cooldown`, stored in `global_settings["heartbeat_task_cooldowns"]`, 0–604800s); the control poll's `_sync_cooldowns()` applies overrides onto the live task instances within ~30s (setting a task back to its config default clears the override). The dedicated `/admin/heartbeat` page also inspects the heartbeat: `GET /api/admin/heartbeat/tasks` (configured tasks with scope, effective cooldown, and last run) and `GET /api/admin/heartbeat/runs?task=&user=&hours=&limit=` (the run log, default 24h window), backed by `HeartbeatRunStore.recent_runs_all(..., since=…)`; the UI loads the last 24h and filters client-side by task/user/status, paginated 25 rows per page. The **Cognitive Memory Dreaming Engine** (see §6.6) is the first substantial per-user task.

**Constraint.** The scheduler assumes a single LangGraph process (the default deployment). Multiple workers/replicas would double-fire beats; a single-instance guard (e.g. a Postgres advisory lock) would be required before scaling.

---

> For deployment, operations, ingestion, frontend, monitoring, Docker topology, security, and upgrade paths, see [Deployment Guide](deployment_guide.md).

---

## **10. Key Design Decisions Summary**

| Decision Area | Choice | Rationale |
| --- | --- | --- |
| Repository model | Shared template with profile overlays | Keeps domain customization declarative and local to profiles |
| Orchestration | LangGraph (dedicated internal service) | Clear service boundaries and independent scaling |
| Persistence | PostgreSQL | Unified storage, ACID guarantees |
| Vector Store | Qdrant | Purpose-built, self-hosted, performant |
| LLM Providers | LM Studio / Ollama / OpenRouter (or other compatible APIs) | Provider choice is deployment-owned, not part of app runtime |
| Embeddings | OpenAI-compatible endpoint | Keeps runtime and ingestion aligned on a single remote interface |
| Frontend | Next.js + FastAPI | Modern React stack, production-ready |
| Monitoring | Prometheus | Simple, proven metrics and alerting |
| Tool Discovery | Hybrid | Core auto, profile explicit |
| Ingestion | Optional built-in module | Complete solution, can be disabled |
| Language | Primary profile language with optional UI language list | Balances quality with multilingual support |

---

## **11. Open Questions & Future Considerations**

### **11.1 Current Scope**

This architecture covers:

- ✅ Single-user sessions (no multi-user collaboration)
- ✅ On-premise deployment only
- ✅ Trusted internal tools and agents
- ✅ German and English languages (extensible to others)
- ✅ Opt-in user-facing authentication (Next.js session cookies + rate limiting)

### **11.2 Potential Future Enhancements**

**Not in current scope, but architecturally possible:**

1. **Multi-user Collaboration** — shared graph states, real-time UI, conflict resolution
2. **Cloud Deployment** — Kubernetes manifests, managed services, auto-scaling
3. **Advanced Memory** — graph-based (Neo4j), temporal reasoning, cross-session sharing
4. **API-First Architecture** — public API, webhook support, SDK generation
5. **Compliance Certifications** — HIPAA, GDPR (data encryption at rest, audit tooling)

---

## **Appendix A: Technology Justifications**

### **Why Dedicated LangGraph Service (Current)?**

- **Clear boundaries**: Orchestration is isolated from API adapter and UI layers.
- **Independent scaling**: LangGraph, FastAPI, and Next.js can scale separately.
- **Operational visibility**: Internal service metrics and logs are easier to reason about.
- **Safer upgrades**: Adapter/frontend changes do not require orchestrator process coupling.

### **Why PostgreSQL for Checkpoints?**

- Already in stack (no additional service)
- ACID guarantees for critical state
- Audit trail capabilities
- Rich query capabilities for analysis

### **Why Qdrant vs Alternatives?**

- **vs Chroma**: Better performance, production-ready
- **vs Pinecone**: Self-hosted requirement
- **vs pgvector**: Dedicated vector search > Postgres extension

### **Why External Provider Endpoints vs Bundled Model Runtime?**

- Keeps the application runtime provider-agnostic and profile-driven
- Allows independent scaling/lifecycle of model infrastructure and app services
- Supports local providers (for example LM Studio or Ollama) and remote APIs (for example OpenRouter)
- Avoids coupling release cadence of provider runtimes to framework deployment

### **Why Next.js + FastAPI Architecture?**

- **Separation of Concerns**: Frontend, adapter, orchestration decoupled
- **Scalability**: Each service can scale independently
- **Modern UI**: React + TypeScript + Tailwind CSS v4 + shadcn/ui primitives + lucide-react icons for professional interfaces
- **API Flexibility**: FastAPI provides fast, documented REST endpoints
- **Deployment-oriented**: Proven stack choices with experimental-beta product maturity
- **Security Boundary**: Next.js owns user login, while FastAPI stays behind the trusted proxy boundary

---

## **Appendix B: Glossary**

| Term | Definition |
| --- | --- |
| Profile | Domain-specific deployment of the template (e.g., medical-ai-de) |
| Template | Base universal framework maintained in this repository |
| Graph | LangGraph workflow definition |
| Node | Single step in a graph execution |
| Checkpoint | Saved graph state for resumability |
| Collection | Qdrant vector store namespace |
| Plugin | Tool or MCP server registered with the framework |
| Ingestion | Process of loading documents into vector store |

_This document is complemented by:_

- **[README.md](../README.md)** (current runtime snapshot and recent changes)
- **[Configuration Reference](configuration.md)** (full schema documentation)
- **[Deployment Guide](deployment_guide.md)** (Docker topology, ingestion, security, operations)
