"use client";

import { apiFetch } from "@/lib/apiFetch";
import { describeError, responseError } from "@/lib/requestErrors";
import { useI18n } from "@/hooks/useI18n";
import { useState, useCallback, useEffect } from "react";
import type { WorkspaceDocument } from "@/components/WorkspaceSidebar";

interface UseWorkspaceDocumentsResult {
  documents: WorkspaceDocument[];
  documentsLoading: boolean;
  documentsError: string | null;
  refresh: () => Promise<void>;
}

export function useWorkspaceDocuments(): UseWorkspaceDocumentsResult {
  const [documents, setDocuments] = useState<WorkspaceDocument[]>([]);
  const [documentsLoading, setDocumentsLoading] = useState(false);
  const { t } = useI18n();
  const [error, setError] = useState<unknown>(null);

  const refresh = useCallback(async () => {
    setDocumentsLoading(true);
    setError(null);
    try {
      // limit=1000 is the backend cap; the list is virtualized + client-side
      // searched, so loading the full set keeps search + active-doc restore
      // working. (True server-side pagination is deferred — see workspace-refactor.md.)
      const response = await apiFetch("/api/proxy/api/workspace/documents?limit=1000", {
        method: "GET",
        headers: {
          "Content-Type": "application/json",
        },
      });

      if (!response.ok) {
        throw await responseError(response);
      }

      const data = await response.json();
      setDocuments(data.documents || []);
    } catch (err) {
      // Documents are optional; surface the failure in the panel rather than crash.
      console.warn("Failed to load workspace documents:", err);
      setError(err);
    } finally {
      setDocumentsLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return { documents, documentsLoading, documentsError: error ? describeError(error, t) : null, refresh };
}
