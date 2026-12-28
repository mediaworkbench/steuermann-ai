"use client";

import { apiFetch } from "@/lib/apiFetch";
import { ServerMessageError, responseError } from "@/lib/requestErrors";
import { useCallback, useRef, useState } from "react";
import type { ChatResponse, NodeTraceEntry } from "@/lib/types";

// ── Public API ────────────────────────────────────────────────────────

export interface StreamingChatParams {
  message: string;
  conversationId: string | null;
  attachmentIds: string[];
  documentIds: string[];
  /** Left out = the user's stored setting (also for memory). */
  ragEnabled?: boolean;
  memoryEnabled?: boolean;
  disabledTools: string[]; // tools quick-disabled for this chat (this inference only)
  /** Regenerate / edit: persisted id of the user message this turn replaces. */
  replaceFromMessageId?: number | null;
}

export type StreamOutcome = "done" | "rejected";

/** Signalled mid-stream when the model is about to write back to a document. */
export interface WritebackPending {
  /** update = revise an existing document; create = write a new one. */
  mode: "update" | "create";
  /** Null for a new document until it is saved. */
  documentId: string | null;
  /** Null when the model will choose the new document's name. */
  filename: string | null;
}

export interface UseStreamingChatReturn {
  streamingContent: string;
  isStreaming: boolean;
  streamError: Error | null;
  streamWarning: string | null;
  toolCallStatus: { name: string; status: "start" | "end"; label: string } | null;
  nodeStatus: string | null;
  nodeTrace: NodeTraceEntry[];
  finalMetadata: ChatResponse["metadata"] | null;
  writebackPending: WritebackPending | null;
  wasCancelled: boolean;
  thinkingContent: string;
  isThinking: boolean;
  /** Id the server stores this turn's question and answer under; null until accepted. */
  turnId: string | null;
  /** "rejected": the turn never reached the model and nothing was stored. */
  sendMessage: (params: StreamingChatParams) => Promise<StreamOutcome>;
  cancel: () => void;
  reset: () => void;
}

// ── Helpers ───────────────────────────────────────────────────────────

function buildMetadataFromSSE(parsed: Record<string, unknown>): ChatResponse["metadata"] {
  const toolResults = (parsed.tool_results as Record<string, unknown>) ?? {};
  const toolKeys = Object.keys(toolResults);
  const ragAttempted = parsed.rag_attempted as boolean | undefined;
  const knowledgeCtx = parsed.knowledge_context;
  if (ragAttempted || (Array.isArray(knowledgeCtx) && knowledgeCtx.length > 0)) {
    toolKeys.push("knowledge_base");
  }

  return {
    tokens_used: (parsed.tokens_used as number) ?? 0,
    input_tokens: parsed.input_tokens as number | undefined,
    output_tokens: parsed.output_tokens as number | undefined,
    model_used: parsed.model_used as string | undefined,
    tools_executed: toolKeys,
    tool_results_detail: parsed.tool_results_detail as ChatResponse["metadata"]["tool_results_detail"],
    sources: parsed.sources as ChatResponse["metadata"]["sources"],
    rag_attempted: parsed.rag_attempted as boolean | undefined,
    rag_doc_count: parsed.rag_doc_count as number | undefined,
    memories_used: parsed.loaded_memory as ChatResponse["metadata"]["memories_used"],
    workspace_document_writeback: null,
    map_data: parsed.map_data as ChatResponse["metadata"]["map_data"],
    weather_data: parsed.weather_data as ChatResponse["metadata"]["weather_data"],
    context_breakdown: parsed.context_breakdown as ChatResponse["metadata"]["context_breakdown"],
  };
}

/**
 * Parse one SSE event block per the spec: `field: value` lines where the single
 * space after the colon is optional, multiple `data:` lines join with "\n", and
 * lines starting with ":" are comments.
 */
export function parseSseBlock(block: string): { eventType: string; dataLine: string } {
  let eventType = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let fieldValue = colon < 0 ? "" : line.slice(colon + 1);
    if (fieldValue.startsWith(" ")) fieldValue = fieldValue.slice(1);
    if (field === "event") eventType = fieldValue.trim();
    else if (field === "data") data.push(fieldValue);
  }
  return { eventType, dataLine: data.join("\n").trim() };
}

// ── Hook ──────────────────────────────────────────────────────────────

export function useStreamingChat(): UseStreamingChatReturn {
  const [streamingContent, setStreamingContent] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamError, setStreamError] = useState<Error | null>(null);
  const [streamWarning, setStreamWarning] = useState<string | null>(null);
  const [toolCallStatus, setToolCallStatus] = useState<{ name: string; status: "start" | "end"; label: string } | null>(null);
  const [nodeStatus, setNodeStatus] = useState<string | null>(null);
  const [nodeTrace, setNodeTrace] = useState<NodeTraceEntry[]>([]);
  const [finalMetadata, setFinalMetadata] = useState<ChatResponse["metadata"] | null>(null);
  const [writebackPending, setWritebackPending] = useState<WritebackPending | null>(null);
  const [wasCancelled, setWasCancelled] = useState(false);
  const [thinkingContent, setThinkingContent] = useState("");
  const [isThinking, setIsThinking] = useState(false);
  const [turnId, setTurnId] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const readerRef = useRef<ReadableStreamDefaultReader<Uint8Array> | null>(null);
  const cancelledRef = useRef(false);

  const cancel = useCallback(() => {
    cancelledRef.current = true;
    abortControllerRef.current?.abort();
    readerRef.current?.cancel().catch(() => undefined);
    setIsStreaming(false);
    setNodeStatus(null);
  }, []);

  const reset = useCallback(() => {
    cancel();
    setStreamingContent("");
    setStreamError(null);
    setStreamWarning(null);
    setFinalMetadata(null);
    setWritebackPending(null);
    setWasCancelled(false);
    setToolCallStatus(null);
    setNodeStatus(null);
    setNodeTrace([]);
    setThinkingContent("");
    setIsThinking(false);
    setTurnId(null);
  }, [cancel]);

  const sendMessage = useCallback(
    async (params: StreamingChatParams): Promise<StreamOutcome> => {
      // Cancel any in-flight request first
      abortControllerRef.current?.abort();
      cancelledRef.current = false;

      // Reset streaming state
      setStreamingContent("");
      setIsStreaming(true);
      setStreamError(null);
      setStreamWarning(null);
      setToolCallStatus(null);
      setNodeStatus(null);
      setNodeTrace([]);
      setFinalMetadata(null);
      setWritebackPending(null);
      setWasCancelled(false);
      setThinkingContent("");
      setIsThinking(false);
      setTurnId(null);

      const controller = new AbortController();
      abortControllerRef.current = controller;

      let accepted = false;
      const apiBase = process.env.NEXT_PUBLIC_API_BASE || "/api/proxy";

      try {
        const response = await apiFetch(`${apiBase}/api/chat/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: params.message,
            // Fallback for users who haven't chosen a language in the settings.
            language: document.documentElement.lang || undefined,
            conversation_id: params.conversationId,
            attachment_ids: params.attachmentIds,
            document_ids: params.documentIds,
            rag_enabled: params.ragEnabled,
            memory_enabled: params.memoryEnabled,
            disabled_tools: params.disabledTools,
            ...(params.replaceFromMessageId != null
              ? { replace_from_message_id: params.replaceFromMessageId }
              : {}),
          }),
          signal: controller.signal,
        });

        if (!response.ok) {
          throw await responseError(response);
        }
        accepted = true;

        if (!response.body) {
          throw new Error("Response body is null");
        }

        const reader = response.body.getReader();
        readerRef.current = reader;
        const decoder = new TextDecoder(undefined, { fatal: false });
        let buffer = "";

        // ── SSE read loop ──────────────────────────────────────────────
        while (true) {
          const { done, value } = await reader.read();

          // On the final read, flush the decoder and parse whatever is left in the
          // buffer too (a last event without its trailing blank line).
          buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
          // CRLF → LF. A lone trailing "\r" may be half of a CRLF split across reads,
          // so it waits for the next chunk (or is normalized on the final one).
          buffer = buffer.replace(/\r\n/g, "\n");
          if (done) buffer = buffer.replace(/\r/g, "\n");

          // SSE events are delimited by double newline
          const parts = buffer.split("\n\n");
          buffer = done ? "" : (parts.pop() ?? "");

          // Accumulate token/thinking deltas across all events in this chunk so we
          // call setState once per network read rather than once per token event.
          // Each setStreamingContent call schedules a React re-render + full markdown
          // re-parse; batching per-chunk keeps the main thread free between reads.
          let tokenDelta = "";
          let thinkingDelta = "";
          let streamEnded = false;

          for (const part of parts) {
            const trimmed = part.trim();
            if (!trimmed) continue;

            const { eventType, dataLine } = parseSseBlock(trimmed);

            if (dataLine === "[DONE]") {
              streamEnded = true;
              break;
            }

            if (!dataLine) continue;

            let parsed: Record<string, unknown>;
            try {
              parsed = JSON.parse(dataLine) as Record<string, unknown>;
            } catch {
              continue;
            }

            switch (eventType) {
              case "turn":
                setTurnId((parsed.turn_id as string) ?? null);
                break;

              case "token":
                tokenDelta += (parsed.delta as string) ?? "";
                break;

              case "tool_call":
                setToolCallStatus({
                  name: parsed.name as string,
                  status: parsed.status as "start" | "end",
                  label: (parsed.label as string) || (parsed.name as string),
                });
                break;

              case "node":
                setNodeStatus((parsed.label as string) ?? null);
                break;

              case "node_state":
                setNodeTrace((prev) => [
                  ...prev,
                  {
                    node: parsed.node as string,
                    sequence: parsed.sequence as number,
                    durationMs: (parsed.duration_ms as number | null) ?? null,
                    status: (parsed.status as "success" | "error") ?? "success",
                  },
                ]);
                break;

              case "metadata":
                setFinalMetadata(buildMetadataFromSSE(parsed));
                setNodeStatus(null);
                // The graph's post-processed answer (LLM-error message, URL filter,
                // retries) is authoritative over the raw streamed tokens — including
                // any still batched in this chunk.
                if (typeof parsed.final_content === "string") {
                  tokenDelta = "";
                  setStreamingContent(parsed.final_content);
                }
                break;

              case "writeback_pending":
                setWritebackPending({
                  mode: parsed.mode === "create" ? "create" : "update",
                  documentId: (parsed.document_id as string | null) ?? null,
                  filename: (parsed.filename as string | null) ?? null,
                });
                break;

              case "writeback":
                // Merge even if `metadata` hasn't arrived yet — the writeback result
                // must never be dropped. Seed a minimal metadata object if needed.
                setFinalMetadata((prev) => ({
                  ...(prev ?? { tokens_used: 0, tools_executed: [] }),
                  workspace_document_writeback:
                    parsed as ChatResponse["metadata"]["workspace_document_writeback"],
                }));
                break;

              case "thinking_start":
                setIsThinking(true);
                break;

              case "thinking":
                thinkingDelta += (parsed.delta as string) ?? "";
                break;

              case "thinking_end":
                setIsThinking(false);
                break;

              case "warning":
                setStreamWarning((parsed.message as string) ?? null);
                break;

              case "error":
                if (parsed.rejected === true) accepted = false;
                throw typeof parsed.message === "string"
                  ? new ServerMessageError(parsed.message)
                  : new Error("Unknown stream error");
            }
          }

          // Flush accumulated deltas once per chunk — a single setState per read()
          if (tokenDelta) setStreamingContent((prev) => prev + tokenDelta);
          if (thinkingDelta) setThinkingContent((prev) => prev + thinkingDelta);

          if (streamEnded) {
            setIsStreaming(false);
            setNodeStatus(null);
            return "done";
          }
          if (done) break;
        }
      } catch (err) {
        // A newer sendMessage superseded (and aborted) this run: its state now
        // belongs to the new stream, so this stale run must not touch it.
        if (abortControllerRef.current !== controller) return "done";
        if (cancelledRef.current || (err instanceof DOMException && err.name === "AbortError")) {
          setWasCancelled(true);
        } else {
          setStreamError(err instanceof Error ? err : new Error("Unknown streaming error"));
          setThinkingContent(""); // stream errored before any content was committed
          if (!accepted) return "rejected";
        }
      } finally {
        // Same guard: never clear the refs / isStreaming of the stream that replaced us.
        if (abortControllerRef.current === controller) {
          if (cancelledRef.current) setWasCancelled(true);
          setIsStreaming(false);
          setNodeStatus(null);
          setToolCallStatus(null);
          setIsThinking(false);
          readerRef.current = null;
          abortControllerRef.current = null;
        }
      }
      return "done";
    },
    [],
  );

  return {
    streamingContent,
    isStreaming,
    streamError,
    streamWarning,
    toolCallStatus,
    nodeStatus,
    nodeTrace,
    finalMetadata,
    writebackPending,
    wasCancelled,
    thinkingContent,
    isThinking,
    turnId,
    sendMessage,
    cancel,
    reset,
  };
}
