"use client";

import {
  createContext,
  useContext,
  useState,
  useRef,
  useEffect,
  useLayoutEffect,
  useCallback,
} from "react";
import { toast } from "sonner";
import { useConversationContext } from "@/components/LayoutShell";
import { useI18n } from "@/hooks/useI18n";
import { useStreamingChat } from "@/hooks/useStreamingChat";
import { fetchConversation, loadConversation, loadEarlierMessages } from "@/lib/api";
import { toUiMessage } from "@/lib/messageMapping";
import { syncWithSaved } from "@/lib/messageSync";
import { isPostResponseNode } from "@/lib/nodeTrace";
import { describeError } from "@/lib/requestErrors";
import type { StreamOutcome, WritebackPending } from "@/hooks/useStreamingChat";
import type { ChatResponse, Message, MessagePage, NodeTraceEntry, PersistedMessage } from "@/lib/types";

// ── Helpers (moved from ChatInterface) ──────────────────────────────────

function generateTitle(message: string): string {
  const clean = message.replace(/\s+/g, " ").trim();
  if (!clean) return "New conversation";
  if (clean.length <= 50) return clean;
  const sentenceEnd = clean.substring(0, 60).search(/[.!?]\s/);
  if (sentenceEnd > 10) return clean.substring(0, sentenceEnd + 1);
  const truncated = clean.substring(0, 50);
  const lastSpace = truncated.lastIndexOf(" ");
  if (lastSpace > 20) return truncated.substring(0, lastSpace) + "…";
  return truncated + "…";
}

// ── Context ─────────────────────────────────────────────────────────────

export interface SendMessageOptions {
  attachmentIds?: string[];
  documentIds?: string[];
  /** Knowledge base and memory: left out = the user's stored setting. */
  ragEnabled?: boolean;
  memoryEnabled?: boolean;
  disabledTools?: string[]; // tools quick-disabled for this chat (this inference only)
  replaceFromIndex?: number;
}

/** A follow-up message queued by the user while an inference is still streaming. */
export interface QueuedMessage {
  text: string;
  opts: SendMessageOptions;
  /** Conversation it was typed in — it only shows / auto-fires there. */
  convId: string | null;
}

/** A message the server refused before storing anything; goes back into the message box. */
interface UnsentMessage {
  /** Empty when a regenerated question was refused: it is still in the chat. */
  text: string;
  documentIds: string[];
  /** Chat it belongs to; null = a new chat. */
  convId: string | null;
}

/** Whether the open chat's saved messages are on screen. Only "ready" allows sending. */
export type HistoryStatus = "ready" | "loading" | "error";

// Waits before looking for a finished turn's saved messages. They are there at once,
// except after Stop or a failed answer.
const TURN_SYNC_DELAYS_MS = [0, 1000, 2000, 4000];

interface ChatSessionValue {
  messages: Message[];
  setMessages: React.Dispatch<React.SetStateAction<Message[]>>;
  historyStatus: HistoryStatus;
  historyError: unknown;
  /** Loads the open chat again after it could not be loaded. */
  reloadHistory: () => void;
  /** The chat is longer than what is on screen. */
  hasEarlier: boolean;
  /** Puts the previous page of messages in front. Throws when it can't be loaded. */
  loadEarlier: () => Promise<void>;
  /** How many messages `loadEarlier` has put in front, i.e. how far the positions moved. */
  earlierCount: number;
  isStreaming: boolean;
  streamingContent: string;
  thinkingContent: string;
  isThinking: boolean;
  nodeStatus: string | null;
  nodeTrace: NodeTraceEntry[];
  toolCallStatus: { name: string; status: "start" | "end"; label: string } | null;
  streamError: Error | null;
  streamWarning: string | null;
  finalMetadata: ChatResponse["metadata"] | null;
  writebackPending: WritebackPending | null;
  wasCancelled: boolean;
  contextTokens: number;
  setContextTokens: React.Dispatch<React.SetStateAction<number>>;
  contextBreakdown: ChatResponse["metadata"]["context_breakdown"] | null;
  loading: boolean;
  /** True while ANY stream runs (incl. one backgrounded in another chat). Sends must
   *  queue rather than start a second stream — the runtime is single-slot. */
  streamBusy: boolean;
  queuedMessage: QueuedMessage | null;
  sendMessage: (userMessage: string, opts?: SendMessageOptions) => Promise<void>;
  enqueueMessage: (text: string, opts?: SendMessageOptions) => void;
  clearQueue: () => void;
  unsentMessage: UnsentMessage | null;
  /** The unsent message, once: a second call returns null. */
  takeUnsentMessage: () => UnsentMessage | null;
  ensureConversation: (seedText?: string) => Promise<string | null>;
  /** Removes a chat made by `ensureConversation` when nothing could be put into it. */
  discardConversation: (id: string) => Promise<boolean>;
  cancelStream: () => void;
  resetStream: () => void;
}

const ChatSessionContext = createContext<ChatSessionValue | null>(null);

export function useChatSession(): ChatSessionValue {
  const ctx = useContext(ChatSessionContext);
  if (!ctx) throw new Error("useChatSession must be used within ChatSessionProvider");
  return ctx;
}

/**
 * Owns the live chat runtime (messages + streaming) so it survives in-app
 * navigation. Mounted in the persistent LayoutShell, it is never unmounted on
 * route changes — an in-flight inference keeps running while the user is on
 * another page, and returning to the chat shows the streaming/completed result.
 */
export function ChatSessionProvider({ children }: { children: React.ReactNode }) {
  const { t, formatTime } = useI18n();
  const { activeId, create, remove, refresh, rename, activeConversation, setWorkspaceSidebarOpen } =
    useConversationContext();

  const [messages, setMessages] = useState<Message[]>([]);
  const [history, setHistory] = useState<{ convId: string; status: HistoryStatus; error?: unknown } | null>(null);
  const [historyReload, setHistoryReload] = useState(0);
  const reloadHistory = useCallback(() => setHistoryReload((n) => n + 1), []);
  const historyStatus: HistoryStatus = !activeId
    ? "ready"
    : history?.convId === activeId
      ? history.status
      : "loading";
  const [hasEarlier, setHasEarlier] = useState(false);
  const [earlierCount, setEarlierCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const [contextTokens, setContextTokens] = useState<number>(0);
  const [contextBreakdown, setContextBreakdown] = useState<ChatResponse["metadata"]["context_breakdown"] | null>(null);
  const [queuedMessage, setQueuedMessage] = useState<QueuedMessage | null>(null);
  // Reactive mirror of which conversation owns the live stream. Drives the
  // gate that hides a backgrounded stream's UI while the user views another
  // chat (the ref version below is the synchronous source of truth for guards).
  const [streamConvId, setStreamConvId] = useState<string | null>(null);

  const {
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
    sendMessage: startStream,
    cancel: rawCancel,
    reset: resetStream,
  } = useStreamingChat();

  // Flag: when true the next activeId change came from create() and the
  // message-fetch effect should skip reloading (no persisted messages yet).
  const skipNextFetchRef = useRef(false);
  const startTimeRef = useRef<number>(0);
  const wasStreamingRef = useRef(false);
  // Conversation a running stream belongs to — guards against committing a
  // response into a conversation the user has switched to.
  const streamConversationRef = useRef<string | null>(null);
  // Live activeId, so the deferred queue auto-fire can bail if the user
  // switched conversations during the setTimeout(0) window.
  const activeIdRef = useRef<string | null>(activeId);
  // Latest active-conversation title, read inside the post-response poll (a
  // useCallback that must not depend on activeConversation). Lets the poll detect
  // a backend-regenerated title and reconcile the sidebar without a stale capture.
  const activeConvTitleRef = useRef<string | undefined>(activeConversation?.title);
  // Latest isStreaming, read inside the activeId-only load effect (which must
  // not take isStreaming as a dependency).
  const isStreamingRef = useRef(false);
  // Sync the latest-value refs after every commit (not during render). Layout
  // effects run before any passive effect, so every reader sees fresh values.
  useLayoutEffect(() => {
    activeIdRef.current = activeId;
    activeConvTitleRef.current = activeConversation?.title;
    isStreamingRef.current = isStreaming;
    messagesRef.current = messages;
  });
  const messagesRef = useRef<Message[]>([]);
  // Snapshot of the streaming conversation's optimistic messages, restored when
  // the user navigates back to it mid-stream (messages state is single-slot).
  const streamMsgsRef = useRef<Message[]>([]);
  const streamHasEarlierRef = useRef(false);

  // ── Follow-up queue ────────────────────────────────────────────────────
  // One queued message the user typed while a stream was in flight. Read from
  // a ref inside the commit effect (latest value, no stale closure / extra dep).
  const queuedMessageRef = useRef<QueuedMessage | null>(null);
  // True when the just-finished stream ended via an explicit user cancel.
  // Set synchronously *before* the hook's cancel because the hook's own
  // `wasCancelled` is only set later (in catch/finally), too late for the
  // commit effect to read on the isStreaming true→false transition.
  const manualStopRef = useRef(false);
  // Always points at the latest sendMessage so the commit effect can fire the
  // queue without taking sendMessage as a dependency (correctness relies on the
  // setMessages(prev => …) updater form, not on this closure being fresh).
  const sendMessageRef = useRef<((text: string, opts?: SendMessageOptions) => Promise<void>) | undefined>(undefined);

  // Synchronous "a send is in flight" flag (state updates land a render later).
  const sendBusyRef = useRef(false);
  // Counts the sends, so a list requested before one is not applied after it.
  const sendCountRef = useRef(0);

  const unsentRef = useRef<UnsentMessage | null>(null);
  const [unsentMessage, setUnsentMessage] = useState<UnsentMessage | null>(null);
  const keepUnsent = useCallback((message: UnsentMessage) => {
    if (!message.text && message.documentIds.length === 0) return;
    unsentRef.current = message;
    setUnsentMessage(message);
  }, []);
  const takeUnsentMessage = useCallback(() => {
    const message = unsentRef.current;
    unsentRef.current = null;
    setUnsentMessage(null);
    return message;
  }, []);

  const enqueueMessage = useCallback((text: string, opts: SendMessageOptions = {}) => {
    const q: QueuedMessage = { text, opts, convId: activeIdRef.current };
    queuedMessageRef.current = q;
    setQueuedMessage(q);
  }, []);

  const clearQueue = useCallback(() => {
    queuedMessageRef.current = null;
    setQueuedMessage(null);
  }, []);

  // Wrap the hook's cancel so an explicit user stop is recorded before the
  // stream tears down (see manualStopRef rationale above).
  const cancelStream = useCallback(() => {
    manualStopRef.current = true;
    rawCancel();
  }, [rawCancel]);

  // ── Matching the screen with the saved messages ────────────────────────
  const toUi = useCallback((row: PersistedMessage) => toUiMessage(row, formatTime, t), [formatTime, t]);

  const showSaved = useCallback(
    (page: MessagePage) => {
      const matched = (shown: Message[]) => syncWithSaved(shown, page.messages, toUi).messages;
      setMessages(matched);
      // With earlier pages on screen, this page says nothing about what comes before them.
      if (matched(messagesRef.current)[0]?.persistedId === page.messages[0]?.id) {
        setHasEarlier(Boolean(page.has_earlier));
      }
    },
    [toUi],
  );

  const loadEarlier = useCallback(async () => {
    const convId = activeIdRef.current;
    const first = messagesRef.current[0]?.persistedId;
    if (!convId || first == null) return;
    const sends = sendCountRef.current;
    const page = await loadEarlierMessages(convId, first);
    // A message sent meanwhile counts on the positions staying as they are.
    if (
      activeIdRef.current !== convId ||
      sendBusyRef.current ||
      sendCountRef.current !== sends ||
      messagesRef.current[0]?.persistedId !== first
    ) {
      return;
    }
    setMessages((prev) => [...page.messages.map(toUi), ...prev]);
    setEarlierCount((n) => n + page.messages.length);
    setHasEarlier(Boolean(page.has_earlier));
  }, [toUi]);

  /** Fetches the chat and takes over the saved ids (and what other tabs added). Not
   *  while a message is being sent: a list from before would bring back replaced ones. */
  const syncMessages = useCallback(
    async (convId: string) => {
      const sends = sendCountRef.current;
      const idle = !sendBusyRef.current;
      const detail = await fetchConversation(convId);
      if (
        detail &&
        idle &&
        !sendBusyRef.current &&
        sendCountRef.current === sends &&
        activeIdRef.current === convId
      ) {
        showSaved(detail);
      }
      return detail;
    },
    [showSaved],
  );

  const syncTurn = useCallback(
    (convId: string, turn: string) => {
      const sends = sendCountRef.current;
      const attempt = (i: number) => {
        window.setTimeout(async () => {
          if (activeIdRef.current !== convId || sendCountRef.current !== sends) return;
          const detail = await syncMessages(convId);
          const saved = detail?.messages.some((m) => m.metadata?.turn_id === turn);
          if (!saved && i + 1 < TURN_SYNC_DELAYS_MS.length) attempt(i + 1);
        }, TURN_SYNC_DELAYS_MS[i]);
      };
      attempt(0);
    },
    [syncMessages],
  );

  // ── Post-response trace auto-refresh ───────────────────────────────────
  // The post-response nodes (compress/summarize/update_memory) run
  // after [DONE] in a ~43 s background drain; the backend persists their trace
  // onto the assistant message once done. Briefly poll for it so the Inspector
  // fills in without a manual reload. Stops on landing, conversation switch, or
  // when superseded by a newer turn (token guard). Reload restores it anyway.
  const postTraceTokenRef = useRef(0);
  const pollPostResponseTrace = useCallback(
    (convId: string) => {
      const token = ++postTraceTokenRef.current;
      // Steady ~10s cadence: the post-response drain (summarize + update_memory)
      // typically finishes within ~40s, so 8 attempts (~80s) comfortably covers it
      // while surfacing the timings promptly once they land.
      const intervalMs = 10000;
      const maxAttempts = 8;
      const attempt = (i: number) => {
        if (i >= maxAttempts) return;
        window.setTimeout(async () => {
          if (postTraceTokenRef.current !== token || activeIdRef.current !== convId) return;
          const detail = await syncMessages(convId);
          if (postTraceTokenRef.current !== token || activeIdRef.current !== convId) return;
          // Reconcile a backend-regenerated title (auto-title stages run in a
          // background task after [DONE], so the immediate refresh misses them).
          const polledTitle = detail?.conversation?.title;
          if (polledTitle && polledTitle !== activeConvTitleRef.current) {
            activeConvTitleRef.current = polledTitle; // avoid a duplicate refresh next tick
            refresh();
          }
          const lastDb = detail
            ? [...detail.messages].reverse().find((m) => m.role === "assistant")
            : undefined;
          const trace = lastDb ? toUi(lastDb).nodeTrace : undefined;
          if (lastDb && trace?.some((n) => isPostResponseNode(n.node))) {
            setMessages((prev) =>
              prev.map((m) => (m.persistedId === lastDb.id ? { ...m, nodeTrace: trace } : m)),
            );
            return; // landed — stop polling
          }
          attempt(i + 1);
        }, intervalMs);
      };
      attempt(0);
    },
    [refresh, syncMessages, toUi],
  );

  // ── Load messages when the active conversation changes ─────────────────
  useEffect(() => {
    if (!activeId) {
      setMessages([]);
      setHasEarlier(false);
      setEarlierCount(0);
      setWorkspaceSidebarOpen(false);
      setContextTokens(0);
      // Navigation never aborts an in-flight stream (only an explicit user Stop
      // does); keep a queued follow-up while its stream is still running.
      if (!isStreamingRef.current && queuedMessageRef.current?.convId !== null) clearQueue();
      return;
    }
    // When a conversation was just created the DB has no messages yet.
    // Skip the fetch so the optimistic user message is not overwritten.
    if (skipNextFetchRef.current) {
      skipNextFetchRef.current = false;
      setHistory({ convId: activeId, status: "ready" });
      return;
    }
    // Returning to a conversation whose stream is still live: restore its
    // optimistic messages and let the gated stream UI resume. Don't refetch —
    // the DB has no rows yet (persistence happens on [DONE]).
    if (activeId === streamConversationRef.current && isStreamingRef.current) {
      setMessages(streamMsgsRef.current);
      setHasEarlier(streamHasEarlierRef.current);
      setEarlierCount(0);
      setHistory({ convId: activeId, status: "ready" });
      return;
    }
    // Switching to a different conversation: show its messages. Any in-flight
    // stream keeps running in the background bound to its own conversation (its
    // UI is gated off here); only drop a queued follow-up when no stream owns it.
    if (!isStreamingRef.current && queuedMessageRef.current?.convId !== activeId) clearQueue();
    // Drop the previous conversation's messages before the (async) fetch so the
    // view never renders one conversation's history under another's id. The
    // scroll anchoring in ChatInterface keys off the first non-empty render, so
    // a stale in-between render would otherwise anchor against the wrong DOM.
    setMessages([]);
    setHasEarlier(false);
    setEarlierCount(0);
    setHistory({ convId: activeId, status: "loading" });
    let cancelled = false;
    (async () => {
      let detail;
      try {
        detail = await loadConversation(activeId);
      } catch (error) {
        if (cancelled) return;
        setContextTokens(0);
        setContextBreakdown(null);
        setHistory({ convId: activeId, status: "error", error });
        return;
      }
      if (cancelled) return;
      const loadedMessages = detail.messages.map(toUi);
      // Restore the ring to the most recent inference's prompt size (live fill).
      const lastAssistantTokens =
        [...loadedMessages]
          .reverse()
          .find((m) => m.role === "assistant" && (m.metrics?.input_tokens ?? 0) > 0)
          ?.metrics?.input_tokens ?? 0;
      setContextTokens(lastAssistantTokens);
      // The breakdown is live-only (never persisted), so a reloaded conversation
      // has no per-section split until its next turn.
      setContextBreakdown(null);
      setMessages(loadedMessages);
      setHasEarlier(Boolean(detail.has_earlier));
      setHistory({ convId: activeId, status: "ready" });
      if (detail.messages.length === 0) {
        setWorkspaceSidebarOpen(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeId, formatTime, historyReload]); // eslint-disable-line react-hooks/exhaustive-deps

  // ── Mark the question with its turn (before the commit effect, which clears it) ──
  useEffect(() => {
    if (!turnId) return;
    const mark = (list: Message[]) => {
      const last = list[list.length - 1];
      if (last?.role !== "user" || last.persistedId != null || last.turnId) return list;
      return [...list.slice(0, -1), { ...last, turnId }];
    };
    streamMsgsRef.current = mark(streamMsgsRef.current);
    if (streamConversationRef.current === activeIdRef.current) setMessages(mark);
  }, [turnId]);

  // ── Commit completed streaming message (durable — runs even while the chat
  //     view is unmounted) ────────────────────────────────────────────────
  useEffect(() => {
    const was = wasStreamingRef.current;
    wasStreamingRef.current = isStreaming;
    if (was && !isStreaming) {
      const belongsToActive = streamConversationRef.current === activeId;
      // manualStopRef is set synchronously on Stop; the hook's wasCancelled lands too
      // late for this transition (see manualStopRef), so it is only a fallback.
      const stopped = manualStopRef.current || wasCancelled;
      const interrupted = !stopped && streamError != null;
      if (belongsToActive && (streamingContent || stopped)) {
        // On a successful save/create, commit the clean confirmation the backend
        // persisted (not the raw FILENAME:/SUMMARY:/DOCUMENT: blob) so the bubble
        // survives a reload unchanged. A cancelled stream never wrote back.
        const wb = finalMetadata?.workspace_document_writeback;
        const committedContent =
          !stopped && (wb?.status === "saved" || wb?.status === "created") && wb.persisted_content
            ? wb.persisted_content
            : streamingContent;
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant" as const,
            // A stopped or errored stream is a partial answer — mark it as such
            // instead of presenting the truncated text as a finished reply.
            content: stopped
              ? streamingContent + (streamingContent ? "\n\n" : "") + t("chat.generationStopped")
              : interrupted
                ? committedContent + "\n\n" + t("chat.responseInterrupted")
                : committedContent,
            thinking: thinkingContent || undefined,
            timestamp: formatTime(new Date()),
            metrics: finalMetadata
              ? {
                  response_time_ms: Date.now() - startTimeRef.current,
                  input_tokens: finalMetadata.input_tokens,
                  output_tokens: finalMetadata.output_tokens,
                  finish_reason: "stop",
                  model: finalMetadata.model_used,
                  tools_executed: finalMetadata.tools_executed?.map((name) => ({
                    name,
                    status: "success" as const,
                  })),
                  tool_results_detail: finalMetadata.tool_results_detail,
                  sources: finalMetadata.sources,
                  memories_used: finalMetadata.memories_used,
                  rag_attempted: finalMetadata.rag_attempted,
                  rag_doc_count: finalMetadata.rag_doc_count,
                  map_data: finalMetadata.map_data,
                  weather_data: finalMetadata.weather_data,
                }
              : undefined,
            // Capture the live node trace before resetStream() clears it, so the
            // Inspector survives completion. (The server also persists it in the
            // message metadata; toUiMessage restores it on reload.)
            nodeTrace: nodeTrace.length > 0 ? nodeTrace : undefined,
            turnId: turnId ?? undefined,
          },
        ]);

        if (activeId) {
          // Briefly poll for the post-response node trace (persisted after
          // the ~43 s drain) so the Inspector fills in without a manual reload.
          pollPostResponseTrace(activeId);
        }
      }
      // Also after a failed turn without an answer: its question is stored.
      if (belongsToActive && activeId && turnId) syncTurn(activeId, turnId);
      resetStream();
      // Stream is done — reopen the gate (raw isStreaming is already false, so
      // nothing leaks). A queued auto-fire below re-sets this via sendMessage.
      setStreamConvId(null);

      // ── Auto-fire a queued follow-up ───────────────────────────────────
      // Only on a normal completion: an explicit Stop (manualStopRef) or a
      // stream error keeps the queued message pending so the user can decide.
      // streamError is reliable here (set in catch, batched with the finally's
      // setIsStreaming(false)); wasCancelled is NOT — hence manualStopRef.
      const completedNormally = !manualStopRef.current && !streamError;
      manualStopRef.current = false;
      if (
        completedNormally &&
        queuedMessageRef.current &&
        queuedMessageRef.current.convId === activeId
      ) {
        const q = queuedMessageRef.current;
        const convAtSchedule = activeId;
        queuedMessageRef.current = null;
        setQueuedMessage(null);
        // Defer to a macrotask so the assistant-bubble commit above and the
        // finishing turn's setLoading(false) flush first, then the queued turn
        // starts cleanly (avoids a loading-race where the new stream's
        // loading=true is clobbered by the prior turn's trailing setLoading).
        // Bail if the user switched conversations during the window.
        setTimeout(() => {
          if (activeIdRef.current !== convAtSchedule) return;
          sendMessageRef.current?.(q.text, q.opts);
        }, 0);
      }
    }
  }, [isStreaming, activeId]); // eslint-disable-line react-hooks/exhaustive-deps

  // ── Live context-window fill: latest inference's prompt size ───────────
  useEffect(() => {
    const tokens = finalMetadata?.input_tokens;
    // Only update the ring for the conversation on screen — a background stream
    // completing elsewhere must not overwrite the viewed conversation's count.
    if (
      !isStreaming &&
      tokens != null &&
      tokens > 0 &&
      streamConversationRef.current === activeIdRef.current
    ) {
      setContextTokens(tokens);
      setContextBreakdown(finalMetadata?.context_breakdown ?? null);
    }
  }, [isStreaming, finalMetadata]);

  const ensureConversation = useCallback(
    async (seedText: string = t("chat.newConversation")) => {
      if (activeId) return activeId;
      const autoTitle = generateTitle(seedText);
      skipNextFetchRef.current = true;
      const conv = await create(autoTitle);
      if (!conv) {
        skipNextFetchRef.current = false;
        return null;
      }
      return conv.id;
    },
    [activeId, create, t],
  );

  const discardConversation = useCallback((id: string) => remove(id, { silent: true }), [remove]);

  const sendMessage = useCallback(
    async (userMessage: string, opts: SendMessageOptions = {}) => {
      const { attachmentIds = [], documentIds = [], ragEnabled, memoryEnabled, disabledTools = [], replaceFromIndex } = opts;
      // Single-slot runtime: starting a stream while another runs (e.g. one left
      // running in a different chat) would abort it. Queue plain sends instead; a
      // regenerate/edit can't be queued meaningfully, so it is ignored while busy.
      if (sendBusyRef.current || isStreamingRef.current) {
        if (replaceFromIndex == null) enqueueMessage(userMessage, opts);
        return;
      }
      // Without the earlier messages on screen nobody can tell what is being continued.
      if (historyStatus !== "ready") {
        if (replaceFromIndex == null) keepUnsent({ text: userMessage, documentIds, convId: activeId });
        return;
      }
      sendBusyRef.current = true;
      sendCountRef.current++;
      const regenerated = replaceFromIndex != null && messages[replaceFromIndex]?.content === userMessage;
      // The persisted user message being replaced — the server deletes it and
      // everything after it, and rewinds the model's history to match. So look first
      // what is saved now: messages added in another tab must not go with it.
      let replaceFromMessageId: number | null = null;
      if (replaceFromIndex != null && activeId) {
        const giveBack = () => {
          sendBusyRef.current = false;
          keepUnsent({ text: regenerated ? "" : userMessage, documentIds, convId: activeId });
        };
        try {
          for (const wait of TURN_SYNC_DELAYS_MS.slice(0, 3)) {
            if (wait) await new Promise((resolve) => window.setTimeout(resolve, wait));
            const detail = await loadConversation(activeId);
            if (activeIdRef.current !== activeId) return giveBack();
            const synced = syncWithSaved(messages, detail.messages, toUi);
            if (synced.continuedElsewhere) {
              showSaved(detail);
              toast.info(t("chat.continuedElsewhere"));
              return giveBack();
            }
            const target = synced.messages[replaceFromIndex];
            replaceFromMessageId = target?.persistedId ?? null;
            // Not saved yet (right after Stop) or never stored at all.
            if (replaceFromMessageId != null || !target?.turnId) break;
          }
        } catch (error) {
          toast.error(t("chat.messageFailed"), { description: describeError(error, t) });
          return giveBack();
        }
      }
      let convId = activeId;
      const isFirstMessage = messages.length === 0 || replaceFromIndex === 0;
      if (!convId) {
        convId = await ensureConversation(userMessage);
        if (!convId) {
          sendBusyRef.current = false;
          toast.error(t("chat.messageFailed"), { description: t("requestErrors.serverProblem") });
          keepUnsent({ text: userMessage, documentIds, convId: null });
          return;
        }
      }
      streamConversationRef.current = convId;
      streamHasEarlierRef.current = hasEarlier;
      setStreamConvId(convId);

      // Seed a truncated client placeholder for an untitled conversation *before*
      // streaming. The backend auto-title (Stage 1) is written after [DONE], so
      // this ordering is deterministic — the LLM title always wins, no race — and
      // the sidebar gets an instant title. A genuine user rename is never touched
      // (this only fires while the title is still the default).
      if (
        isFirstMessage &&
        (activeConversation?.title === "New conversation" ||
          activeConversation?.title === t("chat.newConversation"))
      ) {
        const betterTitle = generateTitle(userMessage);
        if (betterTitle !== t("chat.newConversation")) rename(convId, betterTitle, false);
      }

      const optimisticUser: Message = {
        role: "user",
        content: userMessage,
        timestamp: formatTime(new Date()),
      };
      // Updater form (preserves the queued auto-fire's correctness) that also
      // snapshots the optimistic messages so they can be restored if the user
      // navigates away and back mid-stream. The snapshot is content-identical to
      // the committed state, so React's StrictMode double-invoke is harmless.
      let before: Message[] = [];
      let sent: Message[] | null = null;
      setMessages((prev) => {
        if (sent && prev === before) return sent;
        before = prev;
        sent =
          replaceFromIndex != null
            ? [...prev.slice(0, replaceFromIndex), optimisticUser]
            : [...prev, optimisticUser];
        streamMsgsRef.current = sent;
        return sent;
      });
      setLoading(true);
      startTimeRef.current = Date.now();
      // Every new inference starts clean: a prior manual stop must not bleed
      // into this turn's completion check.
      manualStopRef.current = false;

      // Transient preview only: show at least the prior turn's fill (or a rough
      // chars/4 estimate) while the LLM generates. The real per-inference
      // input_tokens overwrites this via direct set when metadata arrives.
      const _estTokens = Math.round(
        messages.reduce((s, m) => s + m.content.length, 0) / 4 + userMessage.length / 4,
      );
      setContextTokens((prev) => Math.max(prev, _estTokens));

      let outcome: StreamOutcome;
      try {
        outcome = await startStream({
          message: userMessage,
          conversationId: convId,
          attachmentIds,
          documentIds,
          ragEnabled,
          memoryEnabled,
          disabledTools,
          replaceFromMessageId,
        });
      } finally {
        sendBusyRef.current = false;
      }

      setLoading(false);
      if (outcome === "rejected") {
        // Nothing was stored: show the chat as it was and give the text back, so it can
        // be shortened or sent again. A regenerated question is still in the chat.
        // (Another chat may be on screen by now: its messages stay.)
        setMessages((prev) => (prev === sent ? before : prev));
        const texts = regenerated ? [] : [userMessage];
        const refusedIds = [...documentIds];
        let owner: string | null = convId;
        if (!activeId) {
          if (queuedMessageRef.current?.convId === convId) {
            texts.push(queuedMessageRef.current.text);
            refusedIds.push(...(queuedMessageRef.current.opts.documentIds ?? []));
            clearQueue();
          }
          if (await discardConversation(convId)) owner = null;
        }
        keepUnsent({ text: texts.join("\n\n"), documentIds: refusedIds, convId: owner });
      }
      refresh();
    },
    [
      activeId,
      messages,
      ensureConversation,
      refresh,
      rename,
      activeConversation?.title,
      startStream,
      t,
      formatTime,
      enqueueMessage,
      clearQueue,
      discardConversation,
      keepUnsent,
      historyStatus,
      hasEarlier,
      showSaved,
      toUi,
    ],
  );

  // Keep the ref pointing at the latest sendMessage for the commit effect's
  // deferred queue auto-fire.
  useLayoutEffect(() => {
    sendMessageRef.current = sendMessage;
  });

  // Gate stream-derived values to the active conversation so a background stream
  // (running for a conversation the user navigated away from) can't bleed its
  // bubble, toast, or sound into the chat currently on screen. contextTokens is
  // not gated — it belongs to the viewed conversation — but its setter effect is.
  const streamOnActive = streamConvId == null || streamConvId === activeId;

  const value: ChatSessionValue = {
    messages,
    setMessages,
    historyStatus,
    historyError: historyStatus === "error" ? history?.error : null,
    reloadHistory,
    hasEarlier,
    loadEarlier,
    earlierCount,
    isStreaming: streamOnActive && isStreaming,
    streamingContent: streamOnActive ? streamingContent : "",
    thinkingContent: streamOnActive ? thinkingContent : "",
    isThinking: streamOnActive && isThinking,
    nodeStatus: streamOnActive ? nodeStatus : null,
    nodeTrace: streamOnActive ? nodeTrace : [],
    toolCallStatus: streamOnActive ? toolCallStatus : null,
    streamError: streamOnActive ? streamError : null,
    streamWarning: streamOnActive ? streamWarning : null,
    finalMetadata: streamOnActive ? finalMetadata : null,
    writebackPending: streamOnActive ? writebackPending : null,
    wasCancelled: streamOnActive && wasCancelled,
    contextTokens,
    setContextTokens,
    contextBreakdown,
    loading: streamOnActive && loading,
    streamBusy: isStreaming || loading,
    // The queue is bound to the conversation it was typed in, not to the stream.
    queuedMessage: queuedMessage && queuedMessage.convId === activeId ? queuedMessage : null,
    sendMessage,
    enqueueMessage,
    clearQueue,
    unsentMessage,
    takeUnsentMessage,
    ensureConversation,
    discardConversation,
    cancelStream,
    resetStream,
  };

  return <ChatSessionContext.Provider value={value}>{children}</ChatSessionContext.Provider>;
}
