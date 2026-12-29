"use client";

import { useCallback, useMemo, useState } from "react";
import type { WorkspaceDocument } from "@/components/workspace/types";

export interface NextMessageDocument {
  id: string;
  filename: string;
}

export interface NextMessageDocuments {
  /** Files that go along with the next message. */
  chosen: NextMessageDocument[];
  /** Sending waits for a running upload, or the question would go out without the file. */
  uploading: boolean;
  setUploading: (uploading: boolean) => void;
  add: (doc: NextMessageDocument) => void;
  remove: (id: string) => void;
  /** After sending: follow-up questions find the files through the chat. */
  clear: () => void;
  /** The message was not sent after all. Ids that were never added here are ignored. */
  putBack: (ids: string[]) => void;
  /** The document no longer exists (no id: none exists any more); the server refuses its id. */
  forget: (id?: string) => void;
}

/**
 * Freshly uploaded workspace documents. A question right after an upload is about that
 * file, but the server only looks at documents that are named, open or used before.
 */
export function useNextMessageDocuments(documents: WorkspaceDocument[]): NextMessageDocuments {
  // `known` keeps what was uploaded here, so a refused message can get its files back.
  const [{ ids, known }, setState] = useState<{ ids: string[]; known: Record<string, string> }>({ ids: [], known: {} });
  const [uploading, setUploading] = useState(false);

  const add = useCallback(
    (doc: NextMessageDocument) =>
      setState((prev) => ({
        ids: prev.ids.includes(doc.id) ? prev.ids : [...prev.ids, doc.id],
        known: { ...prev.known, [doc.id]: doc.filename },
      })),
    [],
  );
  const remove = useCallback(
    (id: string) => setState((prev) => ({ ...prev, ids: prev.ids.filter((other) => other !== id) })),
    [],
  );
  const clear = useCallback(() => setState((prev) => ({ ...prev, ids: [] })), []);
  const putBack = useCallback(
    (back: string[]) =>
      setState((prev) => ({
        ...prev,
        ids: Array.from(new Set([...back.filter((id) => id in prev.known), ...prev.ids])),
      })),
    [],
  );
  const forget = useCallback(
    (id?: string) =>
      setState((prev) => {
        if (id == null) return { ids: [], known: {} };
        const known = { ...prev.known };
        delete known[id];
        return { ids: prev.ids.filter((other) => other !== id), known };
      }),
    [],
  );

  return useMemo(
    () => ({
      // The list has the current name after a rename, but not yet a file uploaded just now.
      chosen: ids.map((id) => ({
        id,
        filename: documents.find((doc) => doc.id === id)?.filename ?? known[id],
      })),
      uploading,
      setUploading,
      add,
      remove,
      clear,
      putBack,
      forget,
    }),
    [ids, known, documents, uploading, add, remove, clear, putBack, forget],
  );
}
