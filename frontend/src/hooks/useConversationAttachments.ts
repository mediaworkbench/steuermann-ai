"use client";

import { useState, useCallback, useEffect, useMemo } from "react";
import { toast } from "sonner";
import {
  deleteConversationAttachment,
  fetchConversationAttachments,
  uploadConversationAttachment,
} from "@/lib/api";
import type { ConversationAttachment } from "@/lib/types";
import { useI18n } from "@/hooks/useI18n";
import { describeError } from "@/lib/requestErrors";

interface UseConversationAttachmentsResult {
  attachments: ConversationAttachment[];
  /** Sending has to wait until this is "ready", or the message would go out without the files. */
  attachmentsStatus: "loading" | "ready" | "error";
  /** Loads the list again after it could not be loaded. */
  reloadAttachments: () => void;
  uploadingAttachment: boolean;
  addAttachment: (att: ConversationAttachment) => void;
  handleAttachmentUpload: (
    event: React.ChangeEvent<HTMLInputElement>,
    opts: {
      loading: boolean;
      ensureConversation: (seedText?: string) => Promise<string | null>;
      discardConversation: (id: string) => void;
      onUploaded?: (att: ConversationAttachment) => void;
      refresh?: () => void;
    },
  ) => Promise<void>;
  handleAttachmentDelete: (attachmentId: string) => Promise<void>;
}

export function useConversationAttachments(
  activeId: string | null,
): UseConversationAttachmentsResult {
  const { t } = useI18n();
  const [allAttachments, setAttachments] = useState<ConversationAttachment[]>([]);
  // Only this conversation's files: an upload that finishes after a switch, or the
  // previous chat's list during loading, must not be sent with the wrong chat.
  const attachments = useMemo(
    () => allAttachments.filter((a) => a.conversation_id === activeId),
    [allAttachments, activeId],
  );
  const [uploadingAttachment, setUploadingAttachment] = useState(false);
  const [list, setList] = useState<{ convId: string; status: "loading" | "ready" | "error" } | null>(null);
  const [reloadCount, setReloadCount] = useState(0);
  const reloadAttachments = useCallback(() => setReloadCount((n) => n + 1), []);
  const attachmentsStatus = !activeId ? "ready" : list?.convId === activeId ? list.status : "loading";

  // Re-fetch attachments whenever the active conversation changes.
  useEffect(() => {
    if (!activeId) {
      setAttachments([]);
      return;
    }
    let cancelled = false;
    setList({ convId: activeId, status: "loading" });
    (async () => {
      let data: ConversationAttachment[];
      try {
        data = await fetchConversationAttachments(activeId);
      } catch (error) {
        console.error("Error fetching attachments:", error);
        if (!cancelled) setList({ convId: activeId, status: "error" });
        return;
      }
      if (cancelled) return;
      setList({ convId: activeId, status: "ready" });
      // Keep files added while this request was running. The first upload of a new chat
      // creates the conversation, so this list can be read before the file is stored.
      setAttachments((prev) => [
        ...data,
        ...prev.filter(
          (a) => a.conversation_id === activeId && !data.some((item) => item.id === a.id),
        ),
      ]);
    })();
    return () => {
      cancelled = true;
    };
  }, [activeId, reloadCount]);

  // Dedup-safe setter — silently ignores duplicates by ID.
  const addAttachment = useCallback((att: ConversationAttachment) => {
    setAttachments((prev) => {
      if (prev.some((item) => item.id === att.id)) return prev;
      return [...prev, att];
    });
  }, []);

  const handleAttachmentUpload = useCallback(
    async (
      event: React.ChangeEvent<HTMLInputElement>,
      {
        loading,
        ensureConversation,
        discardConversation,
        onUploaded,
        refresh,
      }: {
        loading: boolean;
        ensureConversation: (seedText?: string) => Promise<string | null>;
        discardConversation: (id: string) => void;
        onUploaded?: (att: ConversationAttachment) => void;
        refresh?: () => void;
      },
    ) => {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file || uploadingAttachment || loading) return;

      setUploadingAttachment(true);
      let convId: string | null = null;
      try {
        convId = await ensureConversation(file.name);
        if (!convId) {
          toast.error(t("chat.attachmentUploadFailed"), {
            description: t("chat.couldNotCreateConversationForAttachment"),
          });
          return;
        }

        const uploaded = await uploadConversationAttachment(convId, file);
        addAttachment(uploaded);
        onUploaded?.(uploaded);
        refresh?.();
        toast.success(t("chat.attachmentUploaded"), { description: uploaded.original_name });
      } catch (error) {
        toast.error(t("chat.attachmentUploadFailed"), { description: describeError(error, t) });
        // Don't leave the chat behind that was only made for this file.
        if (convId && !activeId) discardConversation(convId);
      } finally {
        setUploadingAttachment(false);
      }
    },
    [activeId, uploadingAttachment, addAttachment, t],
  );

  const handleAttachmentDelete = useCallback(
    async (attachmentId: string) => {
      if (!activeId) return;
      const target = attachments.find((a) => a.id === attachmentId);
      try {
        await deleteConversationAttachment(activeId, attachmentId);
      } catch (error) {
        toast.error(t("chat.attachmentDeleteFailed"), { description: describeError(error, t) });
        return;
      }
      setAttachments((prev) => prev.filter((a) => a.id !== attachmentId));
      toast.success(t("chat.attachmentRemoved"), { description: target?.original_name || attachmentId });
    },
    [activeId, attachments, t],
  );

  return {
    attachments,
    attachmentsStatus,
    reloadAttachments,
    uploadingAttachment,
    addAttachment,
    handleAttachmentUpload,
    handleAttachmentDelete,
  };
}
