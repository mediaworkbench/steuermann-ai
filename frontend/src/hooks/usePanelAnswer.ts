"use client";

import { useState, useCallback, useMemo, useEffect } from "react";
import { useEdgeEffect } from "@/hooks/useEdgeEffect";
import { pickFocusedAnswer } from "@/lib/panelAnswer";
import { useWorkspacePanel } from "@/context/WorkspacePanelContext";
import { useConversationContext } from "@/components/LayoutShell";
import type { Message, MessageMetrics, NodeTraceEntry } from "@/lib/types";
import type { WorkspaceTabId } from "@/components/workspace/types";

interface UsePanelAnswerResult {
  focusedAnswerIndex: number | null;
  lastAssistantIndex: number;
  panelMetrics: MessageMetrics | null;
  panelNodeTrace: NodeTraceEntry[];
  panelIsStreaming: boolean;
  isHistoricalAnswer: boolean;
  handleSelectEvidence: (tab: WorkspaceTabId, index: number) => void;
  handleJumpToLatest: () => void;
}

export function usePanelAnswer(
  messages: Message[],
  isStreaming: boolean,
  nodeTrace: NodeTraceEntry[],
  earlierCount: number,
): UsePanelAnswerResult {
  const { activeId, setWorkspaceSidebarOpen } = useConversationContext();
  const { setActiveTab: setWorkspaceTab } = useWorkspacePanel();

  // Counted from the messages loaded first, so it stays on the same answer when earlier
  // messages are put in front (`earlierCount`).
  const [focusedPosition, setFocused] = useState<number | null>(null);
  const focusedAnswerIndex = focusedPosition === null ? null : focusedPosition + earlierCount;

  // Reset focus on conversation switch
  useEffect(() => setFocused(null), [activeId]);

  // Reset focus at the start of every new turn (rising edge of isStreaming)
  useEdgeEffect(isStreaming, { onRising: () => setFocused(null) });

  const lastAssistantIndex = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "assistant") return i;
    }
    return -1;
  }, [messages]);

  // Strictly the latest answer's own data: falling back to an older answer (when the
  // latest was stopped before metadata arrived) showed that answer's sources and
  // trace as if they belonged to the latest one.
  const latestAnswerMetrics = useMemo<MessageMetrics | null>(
    () => (lastAssistantIndex >= 0 ? (messages[lastAssistantIndex].metrics ?? null) : null),
    [messages, lastAssistantIndex],
  );

  const committedNodeTrace = useMemo<NodeTraceEntry[]>(
    () => (lastAssistantIndex >= 0 ? (messages[lastAssistantIndex].nodeTrace ?? []) : []),
    [messages, lastAssistantIndex],
  );

  const inspectorNodeTrace = isStreaming
    ? nodeTrace
    : committedNodeTrace.length > 0
      ? committedNodeTrace
      : nodeTrace;

  const focused = pickFocusedAnswer(messages, focusedAnswerIndex, lastAssistantIndex);
  const panelMetrics = focused.isHistorical ? focused.metrics : latestAnswerMetrics;
  const panelNodeTrace = focused.isHistorical ? focused.nodeTrace : inspectorNodeTrace;
  const panelIsStreaming = isStreaming && !focused.isHistorical;

  const handleSelectEvidence = useCallback(
    (tab: WorkspaceTabId, index: number) => {
      setWorkspaceTab(tab);
      setWorkspaceSidebarOpen(true);
      if (tab !== "documents") {
        setFocused(index === lastAssistantIndex ? null : index - earlierCount);
      }
    },
    [setWorkspaceTab, setWorkspaceSidebarOpen, lastAssistantIndex, earlierCount],
  );

  const handleJumpToLatest = useCallback(() => setFocused(null), []);

  return {
    focusedAnswerIndex,
    lastAssistantIndex,
    panelMetrics,
    panelNodeTrace,
    panelIsStreaming,
    isHistoricalAnswer: focused.isHistorical,
    handleSelectEvidence,
    handleJumpToLatest,
  };
}
