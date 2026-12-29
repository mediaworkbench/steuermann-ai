"use client";

import { useRef, useCallback, useLayoutEffect } from "react";
import { ArrowUp, Brain, Database, FileText, Mic, PanelRightClose, PanelRightOpen, StopCircle, X } from "lucide-react";
import { AttachMenu } from "./AttachMenu";
import { ToolsMenu } from "./ToolsMenu";
import { ContextWindowMenu } from "./ContextWindowMenu";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipTrigger, TooltipContent } from "@/components/ui/tooltip";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { LoadError } from "@/components/product/LoadError";
import { formatModelName } from "@/components/product/modelSelection";
import { useEdgeEffect } from "@/hooks/useEdgeEffect";
import { useI18n } from "@/hooks/useI18n";
import { useProviderHealth } from "@/context/ProviderHealthContext";
import type { NextMessageDocument } from "@/hooks/useNextMessageDocuments";
import type { SystemConfig } from "@/lib/api";
import type { ConversationAttachment, ContextBreakdown } from "@/lib/types";

/** Imperative handle for ChatComposer — follows the editorApiRef pattern. */
export interface ChatComposerHandle {
  focus: () => void;
  resize: () => void;
}

interface ChatComposerProps {
  input: string;
  onInputChange: (value: string) => void;
  onSend: () => void;
  onCancel: () => void;
  onKeyDown: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void;
  isStreaming: boolean;
  loading: boolean;
  queueFull: boolean;
  attachments: ConversationAttachment[];
  attachmentsStatus: "loading" | "ready" | "error";
  onRetryAttachments: () => void;
  uploadingAttachment: boolean;
  /** Freshly uploaded workspace documents that go along with the next message. */
  nextMessageDocuments: NextMessageDocument[];
  onNextMessageDocumentRemove: (id: string) => void;
  /** False until the open chat's messages are on screen. */
  historyReady: boolean;
  onAttachmentUpload: (event: React.ChangeEvent<HTMLInputElement>) => void;
  onAttachmentDelete: (id: string) => void;
  onAttachmentPillClick: (attachment: ConversationAttachment) => void;
  ragEnabled: boolean;
  onRagToggle: () => void;
  memoryEnabled: boolean;
  onMemoryToggle: () => void;
  workspaceSidebarOpen: boolean;
  onWorkspaceSidebarToggle: () => void;
  toolToggles: Record<string, boolean>;
  onToolToggle: (toolId: string) => void;
  disabledTools: string[];
  allowedTools: string[] | null;
  systemConfig: SystemConfig | null;
  selectedChatModel: string;
  availableChatModels: string[];
  onModelChange: (model: string) => void;
  contextTokens: number;
  maxContextTokens: number | null;
  contextBreakdown?: ContextBreakdown | null;
  userMessageCount: number;
  assistantMessageCount: number;
  isCompacting: boolean;
  activeId: string | null;
  onCompactContext: () => void;
  attachMenuOpen: boolean;
  onAttachMenuToggle: () => void;
  toolsMenuOpen: boolean;
  onToolsMenuToggle: () => void;
  contextMenuOpen: boolean;
  onContextMenuToggle: () => void;
  /** Populated via useLayoutEffect so ChatInterface can call focus()/resize(). */
  composerApiRef?: React.MutableRefObject<ChatComposerHandle | null>;
}

export function ChatComposer({
  input,
  onInputChange,
  onSend,
  onCancel,
  onKeyDown,
  isStreaming,
  loading,
  queueFull,
  attachments,
  attachmentsStatus,
  onRetryAttachments,
  uploadingAttachment,
  nextMessageDocuments,
  onNextMessageDocumentRemove,
  historyReady,
  onAttachmentUpload,
  onAttachmentDelete,
  onAttachmentPillClick,
  ragEnabled,
  onRagToggle,
  memoryEnabled,
  onMemoryToggle,
  workspaceSidebarOpen,
  onWorkspaceSidebarToggle,
  toolToggles,
  onToolToggle,
  disabledTools,
  allowedTools,
  systemConfig,
  selectedChatModel,
  availableChatModels,
  onModelChange,
  contextTokens,
  maxContextTokens,
  contextBreakdown,
  userMessageCount,
  assistantMessageCount,
  isCompacting,
  activeId,
  onCompactContext,
  attachMenuOpen,
  onAttachMenuToggle,
  toolsMenuOpen,
  onToolsMenuToggle,
  contextMenuOpen,
  onContextMenuToggle,
  composerApiRef,
}: ChatComposerProps) {
  const { t } = useI18n();
  // Block sending while the chat provider is unreachable; `degraded` (chat up,
  // a secondary endpoint down) still allows chat.
  const { status: providerStatus } = useProviderHealth();
  const providerOffline = providerStatus === "offline";
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);

  const autoResize = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    const maxH = 260; // ~10 lines
    el.style.height = Math.min(el.scrollHeight, maxH) + "px";
    el.style.overflowY = el.scrollHeight > maxH ? "auto" : "hidden";
  }, []);

  // Expose focus/resize to ChatInterface via a mutable ref (same pattern as
  // ActiveDocumentContext's editorApiRef).
  useLayoutEffect(() => {
    if (!composerApiRef) return;
    composerApiRef.current = {
      focus: () => textareaRef.current?.focus(),
      resize: autoResize,
    };
    return () => { composerApiRef.current = null; };
  }, [composerApiRef, autoResize]);

  // Refocus the textarea when a stream finishes so the user can type immediately.
  useEdgeEffect(isStreaming, { onFalling: () => textareaRef.current?.focus() });

  return (
    <div className="shrink-0 border-t border-border bg-surface p-4 md:px-6 md:pb-4 lg:px-12 max-2xl:group-has-[[data-document-pane]]/chat:px-4">
      <div className="max-w-5xl mx-auto">

        {attachmentsStatus === "error" && (
          <div className="mb-3 px-1">
            <LoadError message={t("chat.attachmentsLoadFailed")} onRetry={onRetryAttachments} />
          </div>
        )}

        {/* Attachment chips */}
        {(attachments.length > 0 || uploadingAttachment) && (
          <div className="flex flex-wrap gap-2 mb-3 px-1">
            {attachments.map((attachment) => (
              <div
                key={attachment.id}
                className="inline-flex items-center gap-1 rounded-full border border-border bg-surface-muted px-3 py-1.5 text-xs text-foreground transition-colors"
              >
                <Tooltip>
                  <TooltipTrigger
                    render={
                      <Button
                        type="button"
                        onClick={() => onAttachmentPillClick(attachment)}
                        variant="ghost"
                        size="sm"
                        className="inline-flex h-auto items-center gap-1 cursor-pointer rounded-full px-0 py-0 text-inherit hover:bg-transparent"
                      >
                        <FileText size={14} className="text-primary" />
                        <span className="font-medium">{attachment.original_name}</span>
                      </Button>
                    }
                  />
                  <TooltipContent>
                    {t("chat.insertReference")}
                  </TooltipContent>
                </Tooltip>
                <Tooltip>
                  <TooltipTrigger
                    render={
                      <Button
                        type="button"
                        onClick={() => onAttachmentDelete(attachment.id)}
                        variant="ghost"
                        size="sm"
                        className="rounded-full p-0.5 hover:bg-surface-muted cursor-pointer"
                        aria-label={`${t("chat.deleteAttachment")} ${attachment.original_name}`}
                      >
                        <X size={14} className="text-muted-foreground" />
                      </Button>
                    }
                  />
                  <TooltipContent>
                    {t("chat.deleteAttachment")}
                  </TooltipContent>
                </Tooltip>
              </div>
            ))}
            {uploadingAttachment && (
              <div className="inline-flex items-center gap-2 rounded-full border border-border bg-surface px-3 py-1.5 text-xs text-muted-foreground">
                <span className="typing-dot h-2 w-2 rounded-full bg-primary" />
                <span>{t("chat.uploadingAttachment")}</span>
              </div>
            )}
          </div>
        )}

        {nextMessageDocuments.length > 0 && (
          <div className="mb-3 flex flex-wrap items-center gap-2 px-1">
            <span className="text-xs text-muted-foreground">{t("chat.nextMessageDocuments")}</span>
            {nextMessageDocuments.map((doc) => (
              <span
                key={doc.id}
                className="inline-flex max-w-full items-center gap-1 rounded-full border border-border bg-surface-muted px-3 py-1.5 text-xs text-foreground"
              >
                <FileText size={14} className="shrink-0 text-primary" />
                <span className="min-w-0 truncate font-medium">{doc.filename}</span>
                <Button
                  type="button"
                  onClick={() => onNextMessageDocumentRemove(doc.id)}
                  variant="ghost"
                  size="sm"
                  className="rounded-full p-0.5 hover:bg-surface-muted cursor-pointer"
                  aria-label={t("chat.removeNextMessageDocument", { name: doc.filename })}
                >
                  <X size={14} className="text-muted-foreground" />
                </Button>
              </span>
            ))}
          </div>
        )}

        {/* Composer box */}
        <div className="flex flex-col rounded-xl border border-border bg-surface shadow-sm transition-all">

          {/* Textarea */}
          <label htmlFor="message-input" className="sr-only">{t("chat.message")}</label>
          <Textarea
            id="message-input"
            ref={textareaRef}
            value={input}
            onChange={(e) => { onInputChange(e.target.value); autoResize(); }}
            onKeyDown={onKeyDown}
            disabled={queueFull}
            // min-h-0 overrides the base Textarea's min-h-[60px] floor so rows={1}
            // + autoResize() actually govern the height (base would otherwise pin
            // the composer at 60px even when empty).
            className="min-h-0 resize-none rounded-none border-0 bg-transparent px-4 pb-2 pt-3 text-base text-foreground shadow-none focus:ring-0 focus-visible:ring-0"
            placeholder={queueFull ? t("chat.queuedSlotFull") : isStreaming ? t("chat.queuedHint") : providerOffline ? t("providerHealth.composerHint") : t("chat.typeYourMessage")}
            aria-label={t("chat.typeYourMessage")}
            // One row at rest; autoResize() grows it to the 260px cap while
            // typing, so the composer only claims the height it actually needs.
            rows={1}
          />

          {/* Bottom toolbar — wraps to a second row in a narrow chat column (phone, or
              beside an open document) so the send button is always visible. */}
          <div className="relative flex flex-wrap items-center gap-1 border-t border-border px-3 py-2">

            {/* Left group: +, tools, RAG, workspace toggle */}
            <div className="flex items-center gap-0.5">
              <AttachMenu
                open={attachMenuOpen}
                onToggle={onAttachMenuToggle}
                onClose={() => onAttachMenuToggle()}
                disabled={loading || uploadingAttachment || isStreaming}
                onFileClick={() => fileInputRef.current?.click()}
                onImageClick={() => imageInputRef.current?.click()}
              />

              <ToolsMenu
                open={toolsMenuOpen}
                onToggle={onToolsMenuToggle}
                onClose={() => onToolsMenuToggle()}
                systemConfig={systemConfig}
                toolToggles={toolToggles}
                onToolToggle={onToolToggle}
                disabledTools={disabledTools}
                allowedTools={allowedTools}
              />

              {/* RAG toggle */}
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Button
                      type="button"
                      onClick={onRagToggle}
                      disabled={isStreaming}
                      aria-label={t("chat.knowledgeBase")}
                      aria-pressed={ragEnabled}
                      variant="ghost"
                      size="sm"
                      className={`p-1.5 rounded-lg transition-colors disabled:opacity-40 ${
                        ragEnabled
                          ? "text-primary hover:bg-primary/10"
                          : "text-muted-foreground hover:bg-surface-muted hover:text-foreground"
                      }`}
                    >
                      <Database size={20} />
                    </Button>
                  }
                />
                <TooltipContent>
                  {ragEnabled ? t("chat.knowledgeBaseOn") : t("chat.knowledgeBaseOff")}
                </TooltipContent>
              </Tooltip>

              {/* Memory toggle */}
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Button
                      type="button"
                      onClick={onMemoryToggle}
                      disabled={isStreaming}
                      aria-label={t("chat.memory")}
                      aria-pressed={memoryEnabled}
                      variant="ghost"
                      size="sm"
                      className={`p-1.5 rounded-lg transition-colors disabled:opacity-40 ${
                        memoryEnabled
                          ? "text-primary hover:bg-primary/10"
                          : "text-muted-foreground hover:bg-surface-muted hover:text-foreground"
                      }`}
                    >
                      <Brain size={20} />
                    </Button>
                  }
                />
                <TooltipContent>
                  {memoryEnabled ? t("chat.memoryOn") : t("chat.memoryOff")}
                </TooltipContent>
              </Tooltip>

              {/* Workspace panel toggle */}
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Button
                      type="button"
                      onClick={onWorkspaceSidebarToggle}
                      aria-label={t("chat.toggleWorkspaceSidebar")}
                      aria-pressed={workspaceSidebarOpen}
                      variant="ghost"
                      size="sm"
                      className={`p-1.5 rounded-lg transition-colors ${
                        workspaceSidebarOpen
                          ? "text-primary hover:bg-primary/10"
                          : "text-muted-foreground hover:bg-surface-muted hover:text-foreground"
                      }`}
                    >
                      {workspaceSidebarOpen ? <PanelRightClose size={20} /> : <PanelRightOpen size={20} />}
                    </Button>
                  }
                />
                <TooltipContent>
                  {t("chat.toggleWorkspaceSidebar")}
                </TooltipContent>
              </Tooltip>
            </div>

            {/* Right group: context ring, model, mic, send */}
            <div className="ml-auto flex min-w-0 items-center gap-1.5">
              <ContextWindowMenu
                open={contextMenuOpen}
                onToggle={onContextMenuToggle}
                onClose={() => onContextMenuToggle()}
                contextTokens={contextTokens}
                maxContextTokens={maxContextTokens}
                contextBreakdown={contextBreakdown}
                userMessageCount={userMessageCount}
                assistantMessageCount={assistantMessageCount}
                isStreaming={isStreaming}
                isCompacting={isCompacting}
                activeId={activeId}
                onCompact={onCompactContext}
              />

              {/* Model selector */}
              <Select value={selectedChatModel} onValueChange={onModelChange}>
                <SelectTrigger
                  aria-label={t("chat.selectModel")}
                  className="max-w-35 rounded-lg px-2.5 py-2 text-xs text-foreground h-auto"
                >
                  <SelectValue placeholder={t("chat.selectModel")} />
                </SelectTrigger>
                <SelectContent>
                  {availableChatModels.map((model) => (
                    <SelectItem key={model} value={model} className="text-xs">
                      {formatModelName(model)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>

              {/* Microphone — inactive placeholder */}
              <Button
                type="button"
                disabled
                aria-label={t("chat.voiceInputUnavailable")}
                variant="ghost"
                size="sm"
                className="hidden cursor-not-allowed rounded-lg p-1.5 text-muted-foreground sm:inline-flex max-2xl:group-has-[[data-document-pane]]/chat:hidden"
              >
                <Mic size={20} />
              </Button>

              {/* Send / Cancel */}
              {isStreaming || loading ? (
                <>
                  <Button
                    type="button"
                    onClick={onCancel}
                    aria-label={t("chat.stopGenerating")}
                    variant="destructive"
                    size="sm"
                    className="h-8 w-8 rounded-lg p-0"
                  >
                    <StopCircle size={20} />
                  </Button>
                  {input.trim() && (
                    <Tooltip>
                      <TooltipTrigger
                        render={
                          <Button
                            type="button"
                            onClick={onSend}
                            aria-label={t("chat.queueMessage")}
                            variant="primary"
                            size="sm"
                            className="h-8 w-8 rounded-lg p-0"
                          >
                            <ArrowUp size={20} />
                          </Button>
                        }
                      />
                      <TooltipContent>
                        {t("chat.queueMessage")}
                      </TooltipContent>
                    </Tooltip>
                  )}
                </>
              ) : (
                <Button
                  type="button"
                  onClick={onSend}
                  disabled={!input.trim() || providerOffline || uploadingAttachment || !historyReady || attachmentsStatus !== "ready"}
                  aria-label={providerOffline ? t("providerHealth.composerHint") : t("chat.sendMessage")}
                  title={providerOffline ? t("providerHealth.composerHint") : undefined}
                  variant="primary"
                  size="sm"
                  className="h-8 w-8 rounded-lg p-0 disabled:opacity-30"
                >
                  <ArrowUp size={20} />
                </Button>
              )}
            </div>
          </div>
        </div>

        {/* Hidden file inputs */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".txt,.md,text/plain,text/markdown"
          aria-label={t("chat.addFile")}
          className="hidden"
          onChange={onAttachmentUpload}
        />
        <input
          ref={imageInputRef}
          type="file"
          accept=".jpg,.jpeg,.png,.gif,.webp,image/jpeg,image/png,image/gif,image/webp"
          aria-label={t("chat.addImage")}
          className="hidden"
          onChange={onAttachmentUpload}
        />
      </div>
    </div>
  );
}
