"use client";

import { useDeferredValue } from "react";
import {
  Brain,
  Calculator,
  Clock,
  Compass,
  ExternalLink,
  FileEdit,
  FilePlus,
  Search,
  Settings,
} from "lucide-react";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { ReasoningBox } from "@/components/ReasoningBox";
import { ChatMessageShell } from "@/components/product/ChatMessageShell";
import { useI18n } from "@/hooks/useI18n";
import type { CompactWriteback } from "@/lib/writeback";

function nodeStatusIcon(
  nodeStatus: string | null,
  toolCallStatus: { name: string; status: "start" | "end"; label: string } | null,
) {
  if (nodeStatus?.includes("knowledge")) return <Search size={13} className="shrink-0" />;
  if (nodeStatus?.includes("memor")) return <Brain size={13} className="shrink-0" />;
  if (toolCallStatus?.name?.includes("search") || toolCallStatus?.name?.includes("web"))
    return <Compass size={13} className="shrink-0" />;
  if (toolCallStatus?.name?.includes("calc")) return <Calculator size={13} className="shrink-0" />;
  if (toolCallStatus?.name?.includes("date") || toolCallStatus?.name?.includes("time"))
    return <Clock size={13} className="shrink-0" />;
  if (toolCallStatus?.name?.includes("file") || toolCallStatus?.name?.includes("workspace"))
    return <FileEdit size={13} className="shrink-0" />;
  if (toolCallStatus?.name?.includes("webpage") || toolCallStatus?.name?.includes("extract"))
    return <ExternalLink size={13} className="shrink-0" />;
  return <Settings size={13} className="shrink-0" />;
}

interface StreamingMessageProps {
  isStreaming: boolean;
  loading: boolean;
  streamingContent: string;
  thinkingContent: string;
  isThinking: boolean;
  nodeStatus: string | null;
  toolCallStatus: { name: string; status: "start" | "end"; label: string } | null;
  /** Document being updated or created, or null if not a writeback turn. */
  compactWriteback: CompactWriteback | null;
  /** Pre-split SUMMARY section for the compact writeback view. */
  writebackSummary: string;
}

export function StreamingMessage({
  isStreaming,
  loading,
  streamingContent,
  thinkingContent,
  isThinking,
  nodeStatus,
  toolCallStatus,
  compactWriteback,
  writebackSummary,
}: StreamingMessageProps) {
  const { t } = useI18n();
  // Defer the markdown re-parse so it runs at lower priority than the next token
  // arriving. React can skip intermediate renders when tokens arrive faster than
  // frames, preventing main-thread violations during fast-streaming responses.
  const deferredContent = useDeferredValue(streamingContent);
  const deferredWritebackSummary = useDeferredValue(writebackSummary);

  if (!isStreaming && !loading) return null;

  return (
    <ChatMessageShell messageRole="assistant">
        <div className="flex items-center gap-2 ml-1">
          <span className="text-sm font-bold text-foreground">
            {t("chat.aiAgent")}
          </span>
        </div>

        {/* Node / tool status indicator */}
        {(nodeStatus || toolCallStatus?.status === "start") && (
          <div className="mb-1 ml-1 flex items-center gap-1.5 text-xs text-muted-foreground animate-pulse">
            {nodeStatusIcon(nodeStatus, toolCallStatus)}
            <span>{nodeStatus ?? toolCallStatus?.label}</span>
          </div>
        )}

        {(thinkingContent || isThinking) && (
          <ReasoningBox content={thinkingContent} isStreaming={isThinking} />
        )}

        {isStreaming && streamingContent && compactWriteback ? (
          /* Compact writeback view: SUMMARY + "Updating/Creating document…" —
             the full DOCUMENT body is saved, not streamed into the chat. */
          <div
            className="px-1 text-base leading-relaxed text-foreground"
            aria-live="polite"
            aria-busy="true"
          >
            {deferredWritebackSummary && (
              <MarkdownMessage content={deferredWritebackSummary} />
            )}
            <div className="mt-2 flex items-center gap-1.5 text-xs text-muted-foreground animate-pulse">
              {compactWriteback.mode === "create" ? (
                <>
                  <FilePlus size={13} className="shrink-0" />
                  <span>
                    {t("chat.creatingDocument", {
                      name: compactWriteback.filename ?? t("chat.newDocument"),
                    })}
                  </span>
                </>
              ) : (
                <>
                  <FileEdit size={13} className="shrink-0" />
                  <span>
                    {t("chat.updatingDocument", { name: compactWriteback.filename ?? "" })}
                  </span>
                </>
              )}
            </div>
          </div>
        ) : isStreaming && streamingContent ? (
          /* Live streaming text with cursor */
          <div
            className="px-1 text-base leading-relaxed text-foreground"
            aria-live="polite"
            aria-busy="true"
          >
            <MarkdownMessage content={deferredContent} />
            <span
              className="ml-0.5 inline-block h-[1.15em] w-[0.55em] animate-cursor-blink rounded-[1px] bg-foreground/70 align-middle"
              aria-hidden="true"
            />
          </div>
        ) : (
          /* Fallback three-dot loader (before first token arrives) */
          <div
            className="flex items-center gap-1.5 rounded-2xl rounded-tl-sm border border-border bg-surface-muted px-4 py-3"
            role="status"
            aria-label={t("chat.aiThinking")}
          >
            <span className="typing-dot h-2 w-2 rounded-full bg-primary" />
            <span className="typing-dot h-2 w-2 rounded-full bg-primary" />
            <span className="typing-dot h-2 w-2 rounded-full bg-primary" />
          </div>
        )}
    </ChatMessageShell>
  );
}
