"use client";

import { apiFetch } from "@/lib/apiFetch";
import { useState, useRef, useEffect, useCallback } from "react";
import { toast } from "sonner";
import { ActiveDocumentPaneSlot } from "./workspace/ActiveDocumentPane";
import { ActiveDocumentProvider, type ActiveDocumentEditorApi } from "@/context/ActiveDocumentContext";
import { ChatComposer, type ChatComposerHandle } from "./chat/ChatComposer";
import { MessageList } from "./chat/MessageList";
import { WorkspaceSidebar } from "./WorkspaceSidebar";
import { useConversationContext } from "./LayoutShell";
import { useChatSession } from "@/context/ChatSessionContext";
import { useEdgeEffect } from "@/hooks/useEdgeEffect";
import { usePanelAnswer } from "@/hooks/usePanelAnswer";
import { useNextMessageDocuments } from "@/hooks/useNextMessageDocuments";
import { useWorkspaceDocuments } from "@/hooks/useWorkspaceDocuments";
import { useComposerSettings } from "@/hooks/useComposerSettings";
import { useConversationAttachments } from "@/hooks/useConversationAttachments";
import { useScrollToBottom } from "@/hooks/useScrollToBottom";
import { useI18n } from "@/hooks/useI18n";
import { useProviderHealth } from "@/context/ProviderHealthContext";
import { setMessageFeedback } from "@/lib/api";
import { MAX_CHAT_ATTACHMENTS, MAX_MESSAGE_CHARS, messageLength } from "@/lib/chatLimits";
import { describeError } from "@/lib/requestErrors";
import { splitWritebackStream, resolveCompactWriteback } from "@/lib/writeback";

export function ChatInterface() {
  const { t, formatNumber } = useI18n();
  const { status: providerStatus } = useProviderHealth();
  const [input, setInput] = useState("");
  const [activeWorkspaceDocId, setActiveWorkspaceDocId] = useState<string | null>(null);
  const [writebackSavedDocId, setWritebackSavedDocId] = useState<string | null>(null);
  const [attachMenuOpen, setAttachMenuOpen] = useState(false);
  const [toolsMenuOpen, setToolsMenuOpen] = useState(false);
  const [contextMenuOpen, setContextMenuOpen] = useState(false);
  const [isCompacting, setIsCompacting] = useState(false);
  const [hasNewMessage, setHasNewMessage] = useState(false);

  const activeDocEditorRef = useRef<ActiveDocumentEditorApi | null>(null);
  const composerApiRef = useRef<ChatComposerHandle | null>(null);
  const plopAudioRef = useRef<HTMLAudioElement | null>(null);

  const {
    messages,
    setMessages,
    historyStatus,
    historyError,
    reloadHistory,
    hasEarlier,
    loadEarlier,
    earlierCount,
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
    contextTokens,
    setContextTokens,
    contextBreakdown,
    loading,
    streamBusy,
    queuedMessage,
    sendMessage,
    enqueueMessage,
    clearQueue,
    unsentMessage,
    takeUnsentMessage,
    ensureConversation,
    discardConversation,
    cancelStream,
  } = useChatSession();

  const { activeId, refresh: refreshConversations, workspaceSidebarOpen, setWorkspaceSidebarOpen } =
    useConversationContext();

  const { documents, documentsLoading, documentsError, refresh: refreshDocs } =
    useWorkspaceDocuments();

  const nextMessageDocs = useNextMessageDocuments(documents);

  const {
    attachments,
    attachmentsStatus,
    reloadAttachments,
    uploadingAttachment,
    addAttachment,
    handleAttachmentUpload: _handleAttachmentUpload,
    handleAttachmentDelete,
  } = useConversationAttachments(activeId);

  const {
    settingsLoaded,
    ragEnabled,
    handleRagToggle,
    memoryEnabled,
    handleMemoryToggle,
    toolToggles,
    allowedTools,
    selectedChatModel,
    availableChatModels,
    handleModelChange,
    systemConfig,
    soundEnabled,
    showMetrics,
    maxContextTokens,
  } = useComposerSettings();

  const {
    focusedAnswerIndex,
    lastAssistantIndex,
    panelMetrics,
    panelNodeTrace,
    panelIsStreaming,
    isHistoricalAnswer,
    handleSelectEvidence,
    handleJumpToLatest,
  } = usePanelAnswer(messages, isStreaming, nodeTrace, earlierCount);

  const { scrollContainerRef, messagesEndRef, isAtBottom, unreadCount, scrollToBottom, shouldAutoScroll } =
    useScrollToBottom(messages.length - earlierCount); // earlier messages are not new ones

  // ── Compact writeback view ────────────────────────────────────────────
  const compactWriteback = resolveCompactWriteback({
    pending: writebackPending,
    isStreaming,
    streamingContent,
    activeDocFilename: activeWorkspaceDocId
      ? documents.find((d) => d.id === activeWorkspaceDocId)?.filename ?? null
      : null,
  });
  const writebackSummary = compactWriteback
    ? splitWritebackStream(streamingContent).summary
    : "";

  // ── Scroll behaviour ─────────────────────────────────────────────────

  // Opening a conversation anchors to the user's last question instead of the
  // absolute bottom: when a single answer already fills the viewport, pinning to
  // the bottom scrolls the question out of sight. Messages load asynchronously,
  // so this fires on the first NON-EMPTY render for a given conversation (tracked
  // per id) rather than on the activeId change, when the DOM is still empty.
  const prevConvRef = useRef<string | null>(null);
  const anchoredConvRef = useRef<string | null>(null);
  const justAnchoredRef = useRef(false);

  useEffect(() => {
    // Re-arm on every conversation change, including leaving the chat entirely
    // (activeId -> null -> same id), so returning to a chat anchors again.
    if (prevConvRef.current !== activeId) {
      prevConvRef.current = activeId;
      anchoredConvRef.current = null;
    }
    if (!activeId || messages.length === 0) return;
    if (anchoredConvRef.current === activeId) return;
    anchoredConvRef.current = activeId;
    justAnchoredRef.current = true;

    const container = scrollContainerRef.current;
    const rows = container?.querySelectorAll<HTMLElement>('[data-message-role="user"]');
    const lastUser = rows && rows.length > 0 ? rows[rows.length - 1] : undefined;
    if (!container || !lastUser) {
      scrollToBottom("instant");
      return;
    }
    // Bounding rects (not offsetTop) so a positioned ancestor can't skew the
    // target. 16px of breathing room above the bubble.
    const delta =
      lastUser.getBoundingClientRect().top - container.getBoundingClientRect().top - 16;
    container.scrollTop += delta;
  }, [activeId, messages]); // eslint-disable-line react-hooks/exhaustive-deps

  // Set when the user sends something: the view then moves to their question even if
  // they had scrolled up. Holds what was on screen at that moment, so the jump waits
  // until the new message is actually rendered.
  const ownSendRef = useRef<{ messages: typeof messages; queued: typeof queuedMessage } | null>(null);
  const followOwnSend = useCallback(() => {
    ownSendRef.current = { messages, queued: queuedMessage };
  }, [messages, queuedMessage]);

  // Streaming / new message: auto-scroll only when already at bottom. Skips the
  // render that just anchored — isAtBottom is still stale-true at that point, so
  // without this guard it would immediately yank the view back to the bottom and
  // undo the anchor.
  useEffect(() => {
    const sent = ownSendRef.current;
    if (sent && (sent.messages !== messages || sent.queued !== queuedMessage)) {
      ownSendRef.current = null;
      justAnchoredRef.current = false;
      // Instant: a smooth scroll would stop short when the answer grows meanwhile.
      scrollToBottom("instant");
      return;
    }
    if (justAnchoredRef.current) {
      justAnchoredRef.current = false;
      return;
    }
    if (shouldAutoScroll) {
      scrollToBottom("smooth");
    }
  }, [messages, loading, isStreaming, streamingContent, queuedMessage, shouldAutoScroll]); // eslint-disable-line react-hooks/exhaustive-deps

  // ── Tab title badge ──────────────────────────────────────────────────

  useEffect(() => {
    const BASE = "Steuermann";
    document.title = hasNewMessage ? `🔴 ${BASE}` : BASE;
  }, [hasNewMessage]);

  useEffect(() => {
    const clear = () => { if (!document.hidden) setHasNewMessage(false); };
    document.addEventListener("visibilitychange", clear);
    window.addEventListener("focus", clear);
    return () => {
      document.removeEventListener("visibilitychange", clear);
      window.removeEventListener("focus", clear);
    };
  }, []);

  // ── Stream-end UX (sound, unread badge, writeback toast/refresh) ─────
  // Fires only while the chat view is mounted. Durable effects (message
  // commit, persisted-id backfill, context-token update) live in
  // ChatSessionProvider so they run even when the user is on another page.
  useEdgeEffect(isStreaming, {
    onFalling: () => {
      if (!(streamingContent || wasCancelled)) return;
      if (finalMetadata?.workspace_document_writeback?.status === "saved") {
        const wb = finalMetadata.workspace_document_writeback;
        refreshDocs();
        setWritebackSavedDocId(wb.document_id ?? null);
        setTimeout(() => setWritebackSavedDocId(null), 200);
        toast.success(t("chat.workspaceDocumentSaved"), {
          description: t("chat.documentUpdatedTo", { name: wb.filename, version: wb.version ?? "" }),
        });
      }
      if (finalMetadata?.workspace_document_writeback?.status === "created") {
        // The assistant wrote a new document: list it and open it in the editor so
        // follow-ups ("add a conclusion") edit it directly. If the open document's
        // unsaved edits can't be saved first, the toast's Open action is the way in.
        const wb = finalMetadata.workspace_document_writeback;
        const openCreated = () => void activeDocEditorRef.current?.openDocument(wb.document_id);
        refreshDocs();
        toast.success(t("chat.workspaceDocumentCreated"), {
          description: wb.filename,
          action: { label: t("chat.openDocument"), onClick: openCreated },
        });
        openCreated();
      }
      if (soundEnabled) {
        plopAudioRef.current?.play().catch(() => {});
      }
      if (document.hidden || !document.hasFocus()) {
        setHasNewMessage(true);
      }
    },
  });

  // ── Stream error / warning toasts ────────────────────────────────────

  useEffect(() => {
    if (streamError) {
      toast.error(t("chat.messageFailed"), { description: describeError(streamError, t) });
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [streamError]);

  useEffect(() => {
    if (streamWarning) {
      toast.warning(streamWarning);
    }
  }, [streamWarning]);

  // Preload plop audio on mount
  useEffect(() => {
    plopAudioRef.current = new Audio("/plop.mp3");
    plopAudioRef.current.load();
  }, []);

  // Tab focuses the composer when nothing on the page has focus yet. Otherwise it
  // moves on as usual, so every control stays reachable by keyboard.
  useEffect(() => {
    const onTabKey = (e: KeyboardEvent) => {
      if (e.key !== "Tab" || e.shiftKey || e.defaultPrevented) return;
      if (document.activeElement && document.activeElement !== document.body) return;
      e.preventDefault();
      composerApiRef.current?.focus();
    };
    document.addEventListener("keydown", onTabKey);
    return () => document.removeEventListener("keydown", onTabKey);
  }, []);

  // ── Derived state ────────────────────────────────────────────────────

  const queueFull = queuedMessage != null;
  const userMessageCount = messages.filter((m) => m.role === "user").length;
  const assistantMessageCount = messages.filter((m) => m.role === "assistant").length;

  // ── Handlers ─────────────────────────────────────────────────────────

  // Memory toggle (memoryEnabled / handleMemoryToggle) is persisted to user
  // settings via useComposerSettings, mirroring the RAG toggle — it survives reload.

  // Per-chat quick-disabled tools (transient, in-memory): which of the user's
  // enabled tools are turned off for the current conversation. Kept per conversation
  // and applied to that chat's inferences only — it never touches saved Settings.
  const [disabledToolsByConv, setDisabledToolsByConv] = useState<Record<string, string[]>>({});
  const convKey = activeId ?? "";
  const chatDisabledTools = disabledToolsByConv[convKey] ?? [];

  const handleChatToolToggle = useCallback(
    (toolId: string) => {
      setDisabledToolsByConv((prev) => {
        const current = prev[convKey] ?? [];
        const next = current.includes(toolId)
          ? current.filter((id) => id !== toolId)
          : [...current, toolId];
        return { ...prev, [convKey]: next };
      });
    },
    [convKey],
  );

  const buildSendOptions = useCallback(
    () => ({
      attachmentIds: attachments.map((a) => a.id),
      documentIds: Array.from(
        new Set([...(activeWorkspaceDocId ? [activeWorkspaceDocId] : []), ...nextMessageDocs.chosen.map((d) => d.id)]),
      ),
      // Unknown until the settings are loaded: the server then uses the stored ones.
      ragEnabled: settingsLoaded ? ragEnabled : undefined,
      memoryEnabled: settingsLoaded ? memoryEnabled : undefined,
      disabledTools: disabledToolsByConv[convKey] ?? [],
    }),
    [attachments, activeWorkspaceDocId, nextMessageDocs.chosen, settingsLoaded, ragEnabled, memoryEnabled, disabledToolsByConv, convKey],
  );

  const flushActiveDocBeforeSend = useCallback(async (): Promise<boolean> => {
    const api = activeDocEditorRef.current;
    if (api?.isDirty) return api.flushSave();
    return true;
  }, []);

  const { clear: clearNextDocuments, putBack: putBackDocuments } = nextMessageDocs;

  // A message that wasn't sent comes back into the box, before anything typed since.
  useEffect(() => {
    if (!unsentMessage || unsentMessage.convId !== activeId) return;
    const unsent = takeUnsentMessage();
    if (!unsent) return;
    putBackDocuments(unsent.documentIds);
    const { text } = unsent;
    if (!text) return;
    setInput((prev) => (prev.trim() ? `${text}\n\n${prev}` : text));
    setTimeout(() => composerApiRef.current?.resize(), 0);
  }, [unsentMessage, activeId, takeUnsentMessage, putBackDocuments]);

  /** The server refuses what is over a limit; say so while the text can still be changed. */
  function fitsLimits(text: string): boolean {
    const length = messageLength(text);
    if (length > MAX_MESSAGE_CHARS) {
      toast.error(
        t("chat.messageTooLong", { count: formatNumber(length), max: formatNumber(MAX_MESSAGE_CHARS) }),
      );
      return false;
    }
    if (
      attachments.length > MAX_CHAT_ATTACHMENTS ||
      buildSendOptions().documentIds.length > MAX_CHAT_ATTACHMENTS
    ) {
      toast.error(t("chat.tooManyAttachments", { max: MAX_CHAT_ATTACHMENTS }));
      return false;
    }
    return true;
  }

  const uploadingDocument = nextMessageDocs.uploading;

  /** False while the chat's files are unknown: the model would answer without them. */
  const filesReady = useCallback((): boolean => {
    if (attachmentsStatus === "error") toast.error(t("chat.attachmentsLoadFailed"));
    return attachmentsStatus === "ready" && !uploadingDocument;
  }, [attachmentsStatus, uploadingDocument, t]);

  async function handleSend() {
    if (!input.trim()) return;
    if (!fitsLimits(input)) return;
    // The file must be stored first, or the question would go out without it.
    // Files that couldn't be loaded are reported right above the message box.
    if (uploadingAttachment || uploadingDocument || historyStatus !== "ready" || attachmentsStatus !== "ready") return;
    // Block new sends while the chat provider is unreachable (covers Enter-to-send;
    // the composer's send button is already disabled). Queueing during an active
    // stream is still allowed.
    if (providerStatus === "offline" && !streamBusy) return;
    if (!(await flushActiveDocBeforeSend())) return;
    const userMessage = input;
    setInput("");
    setTimeout(() => composerApiRef.current?.resize(), 0);
    followOwnSend();
    // streamBusy (not the view-gated isStreaming/loading): a reply still streaming
    // in another chat must not be aborted by sending here — queue behind it.
    if (streamBusy) {
      enqueueMessage(userMessage, buildSendOptions());
    } else {
      sendMessage(userMessage, buildSendOptions());
    }
    clearNextDocuments();
  }

  const handleRegenerate = useCallback(async () => {
    if (streamBusy || !filesReady()) return;
    if (!(await flushActiveDocBeforeSend())) return;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "user") {
        followOwnSend();
        sendMessage(messages[i].content, { ...buildSendOptions(), replaceFromIndex: i });
        clearNextDocuments();
        return;
      }
    }
  }, [messages, sendMessage, buildSendOptions, clearNextDocuments, flushActiveDocBeforeSend, streamBusy, followOwnSend, filesReady]);

  /** False = not sent, so the edit field stays open with the text. */
  function handleEditAndResend(index: number, newContent: string): boolean {
    if (streamBusy || !fitsLimits(newContent) || !filesReady()) return false;
    void flushActiveDocBeforeSend().then((saved) => {
      if (!saved) return;
      followOwnSend();
      sendMessage(newContent, { ...buildSendOptions(), replaceFromIndex: index });
      clearNextDocuments();
    });
    return true;
  }

  const handleFeedback = useCallback(
    async (index: number, value: "up" | "down") => {
      const msg = messages[index];
      if (!msg || !activeId) return;
      const id = msg.persistedId;
      if (id == null) {
        toast.error(t("chat.feedbackFailed"));
        return;
      }
      const newFeedback = msg.feedback === value ? undefined : value;
      const show = (feedback: "up" | "down" | undefined) =>
        setMessages((prev) => prev.map((m) => (m.persistedId === id ? { ...m, feedback } : m)));
      show(newFeedback);
      try {
        await setMessageFeedback(activeId, id, newFeedback ?? null);
        toast.success(newFeedback ? t("chat.feedbackSaved") : t("chat.feedbackRemoved"));
      } catch (error) {
        show(msg.feedback);
        toast.error(t("chat.feedbackFailed"), { description: describeError(error, t) });
      }
    },
    [messages, setMessages, activeId, t],
  );

  const handleCompactContext = useCallback(async () => {
    if (!activeId) return;
    setIsCompacting(true);
    try {
      const res = await apiFetch(`/api/proxy/api/conversations/${activeId}/compact`, {
        method: "POST",
      });
      if (res.ok) {
        const data = await res.json() as {
          status: string;
          estimated_tokens?: number;
          messages_before?: number;
          messages_after?: number;
        };
        if (data.status === "ok") {
          if ((data.estimated_tokens ?? 0) > 0) setContextTokens(data.estimated_tokens!);
          setContextMenuOpen(false);
          const removed =
            data.messages_before != null && data.messages_after != null
              ? data.messages_before - data.messages_after
              : 0;
          toast.success(
            removed > 0
              ? t("chat.compactDoneCount", { count: removed })
              : t("chat.compactDone"),
          );
        } else if (data.status === "skipped") {
          toast.info(t("chat.compactSkipped"));
        } else if (data.status === "error") {
          toast.error(t("chat.compactFailed"));
        } else {
          setContextMenuOpen(false);
        }
      } else {
        toast.error(t("chat.compactFailed"));
      }
    } finally {
      setIsCompacting(false);
    }
  }, [activeId, setContextTokens, t]);

  // Wrap the attachment upload handler to supply the options it needs.
  const handleAttachmentUpload = useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      void _handleAttachmentUpload(event, {
        loading,
        ensureConversation,
        discardConversation,
        onUploaded: () => setWorkspaceSidebarOpen(true),
        refresh: () => { refreshDocs(); refreshConversations(); },
      });
    },
    [_handleAttachmentUpload, loading, ensureConversation, discardConversation, setWorkspaceSidebarOpen, refreshDocs, refreshConversations],
  );

  const handleAttachmentPillClick = useCallback((attachment: { id: string; original_name: string }) => {
    const ref = `"${attachment.original_name}" (id: ${attachment.id})`;
    setInput((prev) => {
      // Can't access selectionStart here (no DOM access in state updater),
      // so just append — the full cursor-aware insertion is only possible via
      // an imperative textarea ref, which the composer owns.
      return prev + ref;
    });
  }, []);

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Escape" && isStreaming) {
      cancelStream();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSend();
    }
  }

  return (
    <ActiveDocumentProvider
      documents={documents}
      conversationId={activeId}
      writebackSavedDocId={writebackSavedDocId}
      editorApiRef={activeDocEditorRef}
      onActiveDocumentChange={setActiveWorkspaceDocId}
      onDocumentsRefresh={refreshDocs}
      onAttachmentUploaded={(attachment) => {
        addAttachment(attachment);
        setWorkspaceSidebarOpen(true);
      }}
    >
      <div className="group/chat relative flex h-full min-h-0">
        {/* ─── Main chat area ─── */}
        {/* Never narrower than 20rem beside an open document: the document pane gives
            way first, so the composer always stays usable. */}
        <div className="flex-1 flex flex-col min-w-0 min-h-0 lg:group-has-[[data-document-pane]]/chat:min-w-80">
          <MessageList
            messages={messages}
            historyStatus={historyStatus}
            historyError={historyError}
            onReloadHistory={reloadHistory}
            hasEarlier={hasEarlier}
            onLoadEarlier={loadEarlier}
            earlierCount={earlierCount}
            loading={loading}
            isStreaming={isStreaming}
            streamingContent={streamingContent}
            thinkingContent={thinkingContent}
            isThinking={isThinking}
            nodeStatus={nodeStatus}
            toolCallStatus={toolCallStatus}
            nodeTrace={nodeTrace}
            compactWriteback={compactWriteback}
            writebackSummary={writebackSummary}
            queuedMessage={queuedMessage}
            streamBusy={streamBusy}
            workspaceSidebarOpen={workspaceSidebarOpen}
            focusedAnswerIndex={focusedAnswerIndex}
            lastAssistantIndex={lastAssistantIndex}
            scrollContainerRef={scrollContainerRef}
            messagesEndRef={messagesEndRef}
            isAtBottom={isAtBottom}
            unreadCount={unreadCount}
            onScrollToBottom={() => scrollToBottom("smooth")}
            onSelectEvidence={handleSelectEvidence}
            onRegenerate={handleRegenerate}
            onFeedback={handleFeedback}
            onEditAndResend={handleEditAndResend}
            onClearQueue={() => {
              putBackDocuments(queuedMessage?.opts.documentIds ?? []);
              clearQueue();
            }}
            onSendQueuedNow={() => {
              const q = queuedMessage;
              if (!q || historyStatus !== "ready") return;
              clearQueue();
              followOwnSend();
              sendMessage(q.text, q.opts);
            }}
            onEditQueued={() => {
              if (input.trim()) return;
              if (!queuedMessage) return;
              setInput(queuedMessage.text);
              putBackDocuments(queuedMessage.opts.documentIds ?? []);
              clearQueue();
              setTimeout(() => {
                composerApiRef.current?.focus();
                composerApiRef.current?.resize();
              }, 0);
            }}
            showMetrics={showMetrics}
          />

          <ChatComposer
            input={input}
            onInputChange={setInput}
            onSend={() => void handleSend()}
            onCancel={cancelStream}
            onKeyDown={handleKeyDown}
            isStreaming={isStreaming}
            loading={loading}
            queueFull={queueFull}
            attachments={attachments}
            attachmentsStatus={attachmentsStatus}
            onRetryAttachments={reloadAttachments}
            uploadingAttachment={uploadingAttachment || uploadingDocument}
            nextMessageDocuments={nextMessageDocs.chosen}
            onNextMessageDocumentRemove={nextMessageDocs.remove}
            historyReady={historyStatus === "ready"}
            onAttachmentUpload={handleAttachmentUpload}
            onAttachmentDelete={handleAttachmentDelete}
            onAttachmentPillClick={handleAttachmentPillClick}
            ragEnabled={ragEnabled}
            onRagToggle={handleRagToggle}
            memoryEnabled={memoryEnabled}
            onMemoryToggle={handleMemoryToggle}
            workspaceSidebarOpen={workspaceSidebarOpen}
            onWorkspaceSidebarToggle={() => setWorkspaceSidebarOpen(!workspaceSidebarOpen)}
            toolToggles={toolToggles}
            onToolToggle={handleChatToolToggle}
            disabledTools={chatDisabledTools}
            allowedTools={allowedTools}
            systemConfig={systemConfig}
            selectedChatModel={selectedChatModel}
            availableChatModels={availableChatModels}
            onModelChange={handleModelChange}
            contextTokens={contextTokens}
            maxContextTokens={maxContextTokens}
            contextBreakdown={contextBreakdown}
            userMessageCount={userMessageCount}
            assistantMessageCount={assistantMessageCount}
            isCompacting={isCompacting}
            activeId={activeId}
            onCompactContext={handleCompactContext}
            attachMenuOpen={attachMenuOpen}
            onAttachMenuToggle={() => setAttachMenuOpen((v) => !v)}
            toolsMenuOpen={toolsMenuOpen}
            onToolsMenuToggle={() => setToolsMenuOpen((v) => !v)}
            contextMenuOpen={contextMenuOpen}
            onContextMenuToggle={() => setContextMenuOpen((v) => !v)}
            composerApiRef={composerApiRef}
          />
        </div>

        {/* ─── Active document split-view pane ─── */}
        {/* Mounts when a doc is open for editing OR its version history is open
            (the slot reads editor/history state from the provider it sits in). */}
        <ActiveDocumentPaneSlot isLoading={loading} />

        {/* ─── Workspace sidebar ─── */}
        <WorkspaceSidebar
          isOpen={workspaceSidebarOpen}
          onToggle={() => setWorkspaceSidebarOpen(!workspaceSidebarOpen)}
          conversationId={activeId}
          documents={documents}
          isLoading={loading}
          onDocumentsRefresh={refreshDocs}
          nextMessageDocuments={nextMessageDocs}
          onRetryDocuments={refreshDocs}
          documentsLoading={documentsLoading}
          documentsError={documentsError}
          onEnsureConversation={() => ensureConversation()}
          onDiscardConversation={(id) => void discardConversation(id)}
          answerMetrics={panelMetrics}
          nodeTrace={panelNodeTrace}
          isStreaming={panelIsStreaming}
          historicalAnswer={isHistoricalAnswer}
          onJumpToLatest={handleJumpToLatest}
          onAttachmentUploaded={(attachment) => {
            addAttachment(attachment);
            setWorkspaceSidebarOpen(true);
          }}
        />
      </div>
    </ActiveDocumentProvider>
  );
}
