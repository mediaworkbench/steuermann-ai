"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { Bot, ChevronUp, LoaderCircle } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { AssistantMessage } from "./AssistantMessage";
import { UserMessage } from "./UserMessage";
import { QueuedMessageBubble } from "./QueuedMessageBubble";
import { StreamingMessage } from "./StreamingMessage";
import { ScrollToBottomButton } from "@/components/ScrollToBottomButton";
import { useI18n } from "@/hooks/useI18n";
import type { Message, NodeTraceEntry } from "@/lib/types";
import type { WorkspaceTabId } from "@/components/workspace/types";
import type { HistoryStatus, QueuedMessage } from "@/context/ChatSessionContext";
import { WorkspaceTabState } from "@/components/workspace/WorkspaceTabState";
import { describeError } from "@/lib/requestErrors";
import type { CompactWriteback } from "@/lib/writeback";

interface MessageListProps {
  messages: Message[];
  historyStatus: HistoryStatus;
  historyError: unknown;
  onReloadHistory: () => void;
  hasEarlier: boolean;
  onLoadEarlier: () => Promise<void>;
  /** Messages put in front since the chat was opened. */
  earlierCount: number;
  loading: boolean;
  isStreaming: boolean;
  streamingContent: string;
  thinkingContent: string;
  isThinking: boolean;
  nodeStatus: string | null;
  toolCallStatus: { name: string; status: "start" | "end"; label: string } | null;
  nodeTrace: NodeTraceEntry[];
  compactWriteback: CompactWriteback | null;
  writebackSummary: string;
  queuedMessage: QueuedMessage | null;
  /** Any stream running (also one backgrounded in another chat) — "Send now" waits for it. */
  streamBusy?: boolean;
  /** Whether the workspace sidebar is currently open — used for the isFocused ring. */
  workspaceSidebarOpen: boolean;
  focusedAnswerIndex: number | null;
  lastAssistantIndex: number;
  scrollContainerRef: React.RefObject<HTMLDivElement | null>;
  messagesEndRef: React.RefObject<HTMLDivElement | null>;
  isAtBottom: boolean;
  unreadCount: number;
  onScrollToBottom: () => void;
  onSelectEvidence: (tab: WorkspaceTabId, index: number) => void;
  onRegenerate: () => void;
  onFeedback: (index: number, value: "up" | "down") => void;
  onEditAndResend: (index: number, newContent: string) => boolean;
  onClearQueue: () => void;
  onSendQueuedNow: () => void;
  onEditQueued: () => void;
  showMetrics?: boolean;
}

export function MessageList({
  messages,
  historyStatus,
  historyError,
  onReloadHistory,
  hasEarlier,
  onLoadEarlier,
  earlierCount,
  loading,
  isStreaming,
  streamingContent,
  thinkingContent,
  isThinking,
  nodeStatus,
  toolCallStatus,
  compactWriteback,
  writebackSummary,
  queuedMessage,
  streamBusy = false,
  workspaceSidebarOpen,
  focusedAnswerIndex,
  lastAssistantIndex,
  scrollContainerRef,
  messagesEndRef,
  isAtBottom,
  unreadCount,
  onScrollToBottom,
  onSelectEvidence,
  onRegenerate,
  onFeedback,
  onEditAndResend,
  onClearQueue,
  onSendQueuedNow,
  onEditQueued,
  showMetrics = true,
}: MessageListProps) {
  const { t } = useI18n();
  const [loadingEarlier, setLoadingEarlier] = useState(false);
  const earlierButtonRef = useRef<HTMLDivElement>(null);
  // The message that was on top when earlier ones were requested, and where it was.
  const topRef = useRef<{ element: Element; top: number } | null>(null);

  const showEarlier = async () => {
    const element = earlierButtonRef.current?.nextElementSibling;
    topRef.current = element ? { element, top: element.getBoundingClientRect().top } : null;
    setLoadingEarlier(true);
    try {
      await onLoadEarlier();
    } catch (error) {
      toast.error(t("chat.earlierFailed"), { description: describeError(error, t) });
    } finally {
      setLoadingEarlier(false);
    }
  };

  // Keep that message in place, so the earlier ones appear above it.
  useLayoutEffect(() => {
    const before = topRef.current;
    topRef.current = null;
    if (!before?.element.isConnected) return;
    scrollContainerRef.current?.scrollBy({
      top: before.element.getBoundingClientRect().top - before.top,
      behavior: "instant",
    });
  }, [earlierCount, scrollContainerRef]);

  return (
    <div
      ref={scrollContainerRef}
      className="flex-1 overflow-y-auto space-y-8 bg-surface p-4 scroll-smooth md:p-6 lg:px-12 max-2xl:group-has-[[data-document-pane]]/chat:px-4"
      id="chat-container"
      role="log"
      aria-live="polite"
      aria-label={t("sidebar.chatHistory")}
    >
      {historyStatus === "error" ? (
        <div className="flex h-full flex-col">
          <WorkspaceTabState
            tone="error"
            icon="error"
            title={t("chat.loadFailed")}
            hint={describeError(historyError, t)}
            action={{ label: t("common.retry"), onClick: onReloadHistory }}
          />
        </div>
      ) : messages.length === 0 && historyStatus === "loading" ? null : messages.length === 0 && !loading ? (
        <div className="flex h-full flex-col items-center justify-center text-muted-foreground">
          <Bot size={48} className="mb-4 opacity-50" />
          <p className="text-lg font-medium">{t("chat.noMessagesYet")}</p>
        </div>
      ) : (
        <>
          {hasEarlier && (
            <div ref={earlierButtonRef} className="flex justify-center">
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={loadingEarlier || loading || isStreaming}
                onClick={() => void showEarlier()}
              >
                {loadingEarlier ? <LoaderCircle size={16} className="animate-spin" /> : <ChevronUp size={16} />}
                {t("chat.showEarlier")}
              </Button>
            </div>
          )}
          {messages.map((msg, i) =>
            msg.role === "user" ? (
              <UserMessage
                key={i - earlierCount}
                message={msg}
                index={i}
                onEdit={onEditAndResend}
                loading={loading}
              />
            ) : (
              <AssistantMessage
                key={i - earlierCount}
                message={msg}
                index={i}
                isFocused={
                  workspaceSidebarOpen &&
                  focusedAnswerIndex !== null &&
                  i === focusedAnswerIndex &&
                  i !== lastAssistantIndex
                }
                onSelectEvidence={onSelectEvidence}
                onRegenerate={onRegenerate}
                onFeedback={onFeedback}
                loading={loading}
                showMetrics={showMetrics}
              />
            ),
          )}
        </>
      )}

      {/* Streaming / Typing indicator */}
      <StreamingMessage
        isStreaming={isStreaming}
        loading={loading}
        streamingContent={streamingContent}
        thinkingContent={thinkingContent}
        isThinking={isThinking}
        nodeStatus={nodeStatus}
        toolCallStatus={toolCallStatus}
        compactWriteback={compactWriteback}
        writebackSummary={writebackSummary}
      />

      {/* Queued follow-up (pending bubble) */}
      {queuedMessage && (
        <QueuedMessageBubble
          text={queuedMessage.text}
          idle={!isStreaming && !loading && !streamBusy}
          onDiscard={onClearQueue}
          onSendNow={onSendQueuedNow}
          onEdit={onEditQueued}
        />
      )}

      {/* Scroll-to-bottom floating button */}
      <div className="sticky bottom-4 z-10 flex justify-center pointer-events-none">
        <div className="pointer-events-auto">
          <ScrollToBottomButton
            visible={!isAtBottom}
            unreadCount={unreadCount}
            onClick={onScrollToBottom}
          />
        </div>
      </div>

      <div className="h-12" ref={messagesEndRef} />
    </div>
  );
}
