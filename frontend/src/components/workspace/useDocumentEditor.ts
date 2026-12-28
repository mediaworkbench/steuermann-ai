"use client";

import { apiFetch } from "@/lib/apiFetch";
import { describeError, responseError } from "@/lib/requestErrors";
import { useState, useCallback, useEffect, useRef } from "react";
import { toast } from "sonner";
import { uploadConversationAttachment } from "@/lib/api";
import { useI18n } from "@/hooks/useI18n";
import type { ConversationAttachment } from "@/lib/types";
import type { WorkspaceDocument } from "./types";
import { mimeTypeForFilename, workspaceAuthHeaders } from "./utils";

interface UseDocumentEditorArgs {
  documents: WorkspaceDocument[];
  conversationId?: string | null;
  writebackSavedDocId?: string | null;
  onActiveDocumentChange?: (docId: string | null) => void;
  onAttachmentUploaded?: (attachment: ConversationAttachment) => void;
  onDocumentsRefresh?: () => void;
  /** Called after a successful save (e.g. to refresh an open version-history panel). */
  onAfterSave?: (docId: string) => void;
  /** Shared processing token owned by the parent tab (preserves cross-action disable). */
  setProcessingAction: (value: string | null) => void;
}

async function fetchDocument(docId: string): Promise<ServerDocument> {
  const response = await apiFetch(`/api/proxy/api/workspace/documents/${docId}`, {
    method: "GET",
    headers: workspaceAuthHeaders({ "Content-Type": "application/json" }),
  });
  if (!response.ok) throw await responseError(response);
  const data = await response.json();
  return {
    content: data.content_text || "",
    version: typeof data.version === "number" ? data.version : null,
  };
}

function isUnsaved(doc: OpenDocument | null): boolean {
  return doc != null && doc.content !== doc.saved;
}

/** Why the open document's text can't simply be saved. */
export type EditorProblem =
  /** A newer version was saved elsewhere; the user picks which text to keep. */
  | { kind: "conflict" }
  | { kind: "failed"; reason: string };

interface OpenDocument {
  id: string;
  content: string;
  /** Text of the newest server version we know, and that version's number. */
  saved: string;
  version: number | null;
  problem: EditorProblem | null;
}

interface ServerDocument {
  content: string;
  version: number | null;
}

interface UnsavedDraft {
  content: string;
  version: number | null;
  problem: EditorProblem | null;
  /** The save started when the editor went away. */
  saving: Promise<unknown>;
}

/**
 * Text that was still unsaved when the editor unmounted (leaving the chat page).
 * Dropped once its save succeeds, otherwise put back when the document is reopened.
 */
const unsavedDrafts = new Map<string, UnsavedDraft>();

/**
 * Owns the document editor (open document, content, dirty tracking) plus the
 * editor-scoped actions: load, save, re-attach to chat, and download.
 *
 * Unsaved text is never dropped without the user asking for it: opening or closing
 * saves first and stops if that fails, and a newer version on the server (409 on
 * save, writeback by the assistant) becomes a `conflict` in which both texts are
 * kept until the user picks one. `isDirty` is `content !== saved`.
 */
export function useDocumentEditor({
  documents,
  conversationId,
  writebackSavedDocId,
  onActiveDocumentChange,
  onAttachmentUploaded,
  onDocumentsRefresh,
  onAfterSave,
  setProcessingAction,
}: UseDocumentEditorArgs) {
  const { t } = useI18n();
  const [open, setOpen] = useState<OpenDocument | null>(null);
  // The ref is the current state (updated synchronously), so async steps never
  // act on the content or version of an earlier render.
  const openRef = useRef<OpenDocument | null>(null);
  const loadSequenceRef = useRef(0);
  const savingRef = useRef<Promise<boolean> | null>(null);
  const goneRef = useRef(false);

  const apply = useCallback(
    (next: OpenDocument | null) => {
      const changed = (openRef.current?.id ?? null) !== (next?.id ?? null);
      openRef.current = next;
      setOpen(next);
      if (changed) onActiveDocumentChange?.(next?.id ?? null);
    },
    [onActiveDocumentChange],
  );

  const editorDocId = open?.id ?? null;
  const editorContent = open?.content ?? "";
  const isDirty = isUnsaved(open);

  const setEditorContent = useCallback(
    (content: string) => {
      if (openRef.current) apply({ ...openRef.current, content });
    },
    [apply],
  );

  const getDocumentName = useCallback(
    (docId: string) => documents.find((d) => d.id === docId)?.filename || docId,
    [documents],
  );

  const getDocument = useCallback(
    (docId: string) => documents.find((d) => d.id === docId),
    [documents],
  );

  /** Take over a version read from the server without touching unsaved text. */
  const mergeServerVersion = useCallback(
    (docId: string, server: ServerDocument) => {
      const current = openRef.current;
      if (current?.id !== docId) return;
      const isNewer =
        server.version == null || current.version == null || server.version > current.version;
      if (!isNewer) return;
      const base = { ...current, saved: server.content, version: server.version };
      if (!isUnsaved(current) || current.content === server.content) {
        apply({ ...base, content: server.content, problem: null });
      } else {
        apply({ ...base, problem: { kind: "conflict" } });
      }
    },
    [apply],
  );

  /** Show the newest server version of the open document (or a conflict, if there is unsaved text). */
  const reloadEditor = useCallback(
    async (docId: string) => {
      setProcessingAction(docId);
      try {
        mergeServerVersion(docId, await fetchDocument(docId));
      } catch (err) {
        toast.error(t("workspace.loadFailed"), { description: describeError(err, t) });
      } finally {
        setProcessingAction(null);
      }
    },
    [mergeServerVersion, setProcessingAction, t],
  );

  const saveOnce = useCallback(async (): Promise<boolean> => {
    const doc = openRef.current;
    if (!doc || !isUnsaved(doc)) return true;
    // The editor shows a new problem itself; a toast would only cover its buttons. It is
    // needed when nothing would change on screen: the problem was there, or the editor is gone.
    const notify = (title: string, description: string) => {
      if (doc.problem || goneRef.current) toast.error(title, { description });
    };
    if (doc.problem?.kind === "conflict") {
      notify(t("workspace.saveConflict"), t("workspace.conflictHint"));
      return false;
    }
    setProcessingAction(doc.id);
    try {
      const docName = getDocumentName(doc.id);
      const mime = mimeTypeForFilename(docName);
      const blob = new Blob([doc.content], { type: `${mime};charset=utf-8` });
      const formData = new FormData();
      formData.append("file", new File([blob], docName, { type: mime }));
      if (doc.version != null) formData.append("expected_version", String(doc.version));

      const response = await apiFetch(`/api/proxy/api/workspace/documents/${doc.id}`, {
        method: "PUT",
        headers: workspaceAuthHeaders(),
        body: formData,
      });
      if (response.status === 409) {
        mergeServerVersion(doc.id, await fetchDocument(doc.id));
        // Someone else may have saved exactly this text.
        if (openRef.current?.id === doc.id && !isUnsaved(openRef.current)) return true;
        notify(t("workspace.saveConflict"), t("workspace.conflictHint"));
        return false;
      }
      if (!response.ok) throw await responseError(response);
      const data = await response.json().catch(() => null);
      const version = data?.document?.version;
      // Text typed during the save stays unsaved: only the baseline moves.
      if (openRef.current?.id === doc.id) {
        apply({
          ...openRef.current,
          saved: doc.content,
          version: typeof version === "number" ? version : openRef.current.version,
          problem: null,
        });
      }
      toast.success(t("chat.workspaceDocumentSaved"), { description: docName });
      onDocumentsRefresh?.();
      onAfterSave?.(doc.id);
      return true;
    } catch (err) {
      const reason = describeError(err, t);
      if (openRef.current?.id === doc.id) {
        apply({ ...openRef.current, problem: { kind: "failed", reason } });
      }
      notify(t("workspace.saveFailed"), reason);
      return false;
    } finally {
      setProcessingAction(null);
    }
  }, [apply, getDocumentName, mergeServerVersion, onAfterSave, onDocumentsRefresh, setProcessingAction, t]);

  /**
   * Persist the current editor content (an emptied document is a real edit, too).
   * Returns true when nothing is left to save. Saves run one after the other, so a
   * second one never sends an outdated `expected_version`.
   */
  const flushSave = useCallback(async (): Promise<boolean> => {
    while (savingRef.current) await savingRef.current;
    const saving = saveOnce().finally(() => {
      savingRef.current = null;
    });
    savingRef.current = saving;
    return saving;
  }, [saveOnce]);

  /** Save until nothing is unsaved, including text typed meanwhile. */
  const saveBeforeLeaving = useCallback(
    async (docId: string): Promise<boolean> => {
      while (openRef.current?.id === docId && isUnsaved(openRef.current)) {
        if (!(await flushSave())) return false;
      }
      return true;
    },
    [flushSave],
  );

  /**
   * Open `docId`. Unsaved text in the document being replaced is saved first; if that
   * fails, the editor stays as it is and this resolves `false`.
   */
  const openEditor = useCallback(
    async (docId: string): Promise<boolean> => {
      const sequence = ++loadSequenceRef.current;
      const current = openRef.current;
      if (current?.id === docId) {
        if (!isUnsaved(current)) await reloadEditor(docId);
        return true;
      }
      if (current && !(await saveBeforeLeaving(current.id))) return false;
      if (sequence !== loadSequenceRef.current) return false;
      setProcessingAction(docId);
      try {
        await unsavedDrafts.get(docId)?.saving;
        const server = await fetchDocument(docId);
        const replaced = openRef.current;
        if (sequence !== loadSequenceRef.current) return false;
        if (replaced && !(await saveBeforeLeaving(replaced.id))) return false;
        if (sequence !== loadSequenceRef.current) return false;

        const draft = unsavedDrafts.get(docId);
        unsavedDrafts.delete(docId);
        const opened = { id: docId, saved: server.content, version: server.version };
        if (draft && draft.content !== server.content) {
          apply({
            ...opened,
            content: draft.content,
            problem: draft.version === server.version ? draft.problem : { kind: "conflict" },
          });
        } else {
          apply({ ...opened, content: server.content, problem: null });
        }
        return true;
      } catch (err) {
        toast.error(t("workspace.loadFailed"), { description: describeError(err, t) });
        return false;
      } finally {
        setProcessingAction(null);
      }
    },
    [apply, reloadEditor, saveBeforeLeaving, setProcessingAction, t],
  );

  /**
   * Close the editor, saving first; `false` = that failed and it stays open.
   * `force` discards unsaved text.
   */
  const closeEditor = useCallback(
    async (opts?: { force?: boolean }): Promise<boolean> => {
      const docId = openRef.current?.id;
      loadSequenceRef.current++;
      if (!docId) return true;
      if (opts?.force || !isUnsaved(openRef.current)) {
        apply(null);
        return true;
      }
      if (!(await saveBeforeLeaving(docId))) return false;
      if (openRef.current?.id === docId) apply(null);
      return true;
    },
    [apply, saveBeforeLeaving],
  );

  /** Conflict: save the user's text on top of the newer version (which stays in the history). */
  const keepMyText = useCallback(() => {
    if (!openRef.current) return;
    apply({ ...openRef.current, problem: null });
    void flushSave();
  }, [apply, flushSave]);

  /** Conflict: drop the user's text and show the newer version. */
  const showSavedText = useCallback(() => {
    const current = openRef.current;
    if (current) apply({ ...current, content: current.saved, problem: null });
  }, [apply]);

  /** The editor is going away for good (page left): save, and keep the text until that worked. */
  const saveOnUnmount = useCallback(() => {
    const doc = openRef.current;
    if (!doc || !isUnsaved(doc)) return;
    goneRef.current = true;
    const draft: UnsavedDraft = { ...doc, saving: Promise.resolve() };
    draft.saving = saveBeforeLeaving(doc.id).then((saved) => {
      if (saved) unsavedDrafts.delete(doc.id);
      else draft.problem = openRef.current?.problem ?? null;
    });
    unsavedDrafts.set(doc.id, draft);
  }, [saveBeforeLeaving]);

  // The assistant saved a new version of the open document.
  useEffect(() => {
    if (writebackSavedDocId && openRef.current?.id === writebackSavedDocId) {
      void reloadEditor(writebackSavedDocId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [writebackSavedDocId]);

  const saveEditor = useCallback(() => {
    void flushSave();
  }, [flushSave]);

  const reattachEditor = useCallback(async () => {
    if (!editorDocId || !editorContent.trim()) return;
    const docName = getDocumentName(editorDocId);
    const file = new File([editorContent], docName, { type: mimeTypeForFilename(docName) });

    if (!conversationId) {
      toast.error(t("workspace.reattachFailed"), { description: t("workspace.noActiveConversation") });
      return;
    }

    try {
      const uploaded = await uploadConversationAttachment(conversationId, file);
      onAttachmentUploaded?.(uploaded);
      toast.success(t("workspace.attachedToChat"), { description: uploaded.original_name });
    } catch (err) {
      toast.error(t("workspace.reattachFailed"), { description: describeError(err, t) });
    }
  }, [conversationId, editorDocId, editorContent, onAttachmentUploaded, getDocumentName, t]);

  const downloadEditor = useCallback(() => {
    if (!editorDocId || !editorContent) return;
    const docName = getDocumentName(editorDocId);
    const blob = new Blob([editorContent], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = docName;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success(t("workspace.downloaded"), { description: docName });
  }, [editorDocId, editorContent, getDocumentName, t]);

  return {
    editorDocId,
    editorContent,
    setEditorContent,
    isDirty,
    editorProblem: open?.problem ?? null,
    getDocumentName,
    getDocument,
    openEditor,
    reloadEditor,
    closeEditor,
    keepMyText,
    showSavedText,
    saveOnUnmount,
    saveEditor,
    flushSave,
    reattachEditor,
    downloadEditor,
  };
}
