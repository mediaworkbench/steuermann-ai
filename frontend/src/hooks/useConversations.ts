"use client";

import { useState, useEffect, useCallback, useRef, useMemo } from "react";
import { toast } from "sonner";
import { useI18n } from "@/hooks/useI18n";
import type { Conversation } from "@/lib/types";
import {
  createConversation,
  fetchConversations,
  fetchConversation,
  updateConversation,
  deleteConversation,
} from "@/lib/api";
import { describeError } from "@/lib/requestErrors";

// The shared context loads only a modest slice — enough for the sidebar's pinned + 5
// recent. The /chats page does its own server-side pagination/search via
// useConversationBrowser, so it does not depend on this list's size.
const SIDEBAR_LIMIT = 50;

/** Runs `action` for every id; reports which succeeded and the first reason for a failure. */
async function settleAll(ids: string[], action: (id: string) => Promise<unknown>) {
  const results = await Promise.allSettled(ids.map(action));
  const failure = results.find((r) => r.status === "rejected");
  if (failure) console.error("A bulk action failed for some conversations:", failure.reason);
  return {
    done: ids.filter((_, i) => results[i].status === "fulfilled"),
    error: failure?.reason as unknown,
  };
}

export function useConversations() {
  const { t: translate, locale } = useI18n();
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  // Whether `conversations` is what the server has, so "none yet" is never a guess.
  const [listStatus, setListStatus] = useState<"loading" | "ready" | "error">("loading");
  const [activeId, setActiveIdState] = useState<string | null>(null);
  // Fallback for activeConversation when the active chat isn't in the loaded slice
  // (e.g. opened from a later /chats page, deep link, or reload). Seeded from the
  // clicked row when available, otherwise fetched by id.
  const [activeConvCache, setActiveConvCache] = useState<Conversation | null>(null);
  // Monotonic counter bumped after every successful mutation. Other views (the
  // /chats browser) watch it to refetch so all surfaces stay consistent.
  const [revision, setRevision] = useState(0);
  const initialLoadDone = useRef(false);

  const bump = useCallback(() => setRevision((r) => r + 1), []);

  // ── Load conversations (sidebar slice) ─────────────────────────────

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchConversations(SIDEBAR_LIMIT, 0);
      setConversations(data.conversations);
      setTotal(data.total);
      setListStatus("ready");
    } catch (error) {
      console.error("Loading the conversations failed:", error);
      setListStatus("error");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!initialLoadDone.current) {
      initialLoadDone.current = true;
      refresh();
    }
  }, [refresh]);

  // ── Active conversation selection ──────────────────────────────────

  // Accepts an optional conversation to seed the cache (avoids a fetch when the
  // caller — sidebar/chats row — already has the full object).
  const setActiveId = useCallback((id: string | null, conv?: Conversation | null) => {
    setActiveIdState(id);
    if (conv) setActiveConvCache(conv);
    else if (id === null) setActiveConvCache(null);
  }, []);

  // Resolve activeConversation by id: prefer the loaded slice, else the seeded/fetched cache.
  const activeConversation = useMemo<Conversation | null>(() => {
    if (!activeId) return null;
    return (
      conversations.find((c) => c.id === activeId) ??
      (activeConvCache?.id === activeId ? activeConvCache : null)
    );
  }, [conversations, activeId, activeConvCache]);

  // When the active chat is neither in the loaded slice nor cached, fetch it once by id.
  useEffect(() => {
    if (!activeId) return;
    if (conversations.some((c) => c.id === activeId)) return;
    if (activeConvCache?.id === activeId) return;
    let cancelled = false;
    (async () => {
      const detail = await fetchConversation(activeId);
      if (!cancelled && detail?.conversation) setActiveConvCache(detail.conversation);
    })();
    return () => {
      cancelled = true;
    };
  }, [activeId, conversations, activeConvCache]);

  // ── Create ─────────────────────────────────────────────────────────

  const create = useCallback(
    async (title?: string, language?: string) => {
      const conv = await createConversation(title || "New conversation", language || locale);
      if (conv) {
        setConversations((prev) => [conv, ...prev]);
        setTotal((t) => t + 1);
        setActiveIdState(conv.id);
        setActiveConvCache(conv);
        bump();
      }
      return conv;
    },
    [bump, locale],
  );

  // ── Update (rename, pin, language) ─────────────────────────────────

  /** The updated conversation, or null when it was not saved (the user is told why). */
  const update = useCallback(
    async (
      id: string,
      updates: { title?: string; pinned?: boolean; language?: string; title_manual?: boolean },
      // `silent`: the app does this by itself, nothing the user asked for.
      { silent = false }: { silent?: boolean } = {},
    ): Promise<Conversation | null> => {
      try {
        const conv = await updateConversation(id, updates);
        setConversations((prev) => prev.map((c) => (c.id === id ? conv : c)));
        setActiveConvCache((prev) => (prev?.id === id ? conv : prev));
        bump();
        return conv;
      } catch (error) {
        console.error("Updating a conversation failed:", error);
        if (!silent) {
          toast.error(translate("sidebar.conversationUpdateFailed"), {
            description: describeError(error, translate),
          });
        }
        return null;
      }
    },
    [bump, translate],
  );

  // ── Delete ─────────────────────────────────────────────────────────

  const dropDeleted = useCallback((ids: string[]) => {
    const deleted = new Set(ids);
    setConversations((prev) => prev.filter((c) => !deleted.has(c.id)));
    setTotal((n) => Math.max(0, n - ids.length));
    // Updaters: the chat may have been opened after this callback was created.
    setActiveIdState((current) => (current && deleted.has(current) ? null : current));
    setActiveConvCache((current) => (current && deleted.has(current.id) ? null : current));
  }, []);

  const remove = useCallback(
    async (id: string, { silent = false }: { silent?: boolean } = {}) => {
      try {
        await deleteConversation(id);
      } catch (error) {
        console.error("Deleting a conversation failed:", error);
        if (!silent) {
          toast.error(translate("sidebar.conversationDeleteFailed"), {
            description: describeError(error, translate),
          });
        }
        return false;
      }
      dropDeleted([id]);
      bump();
      if (!silent) toast.success(translate("sidebar.conversationDeleted"));
      return true;
    },
    [bump, dropDeleted, translate],
  );

  /** Conversations were deleted by a data reset: leave the open one and load what is left. */
  const reloadAfterReset = useCallback(async () => {
    setActiveIdState(null);
    setActiveConvCache(null);
    await refresh();
    bump();
  }, [bump, refresh]);

  // ── Rename (convenience wrapper) ──────────────────────────────────

  // `manual` distinguishes a genuine user rename (locks the title against
  // auto-generation) from the auto-placeholder rename on first message.
  const rename = useCallback(
    async (id: string, title: string, manual = true) => {
      return update(id, { title, title_manual: manual }, { silent: !manual });
    },
    [update],
  );

  // ── Bulk actions: each returns the ids the server confirmed ─────────

  const bulkDelete = useCallback(
    async (ids: string[]) => {
      const { done, error } = await settleAll(ids, deleteConversation);
      dropDeleted(done);
      bump();
      if (done.length > 0) {
        toast.success(
          done.length === 1
            ? translate("sidebar.conversationsDeletedOne")
            : translate("sidebar.conversationsDeletedOther", { count: done.length }),
        );
      }
      const failed = ids.length - done.length;
      if (failed > 0) {
        toast.error(translate("sidebar.conversationsDeleteFailed", { count: failed }), {
          description: describeError(error, translate),
        });
      }
      return done;
    },
    [bump, dropDeleted, translate],
  );

  const bulkPin = useCallback(
    async (ids: string[], pinned: boolean) => {
      const { done, error } = await settleAll(ids, (id) => updateConversation(id, { pinned }));
      const changed = new Set(done);
      setConversations((prev) => prev.map((c) => (changed.has(c.id) ? { ...c, pinned } : c)));
      setActiveConvCache((prev) => (prev && changed.has(prev.id) ? { ...prev, pinned } : prev));
      bump();
      if (done.length > 0) {
        toast.success(
          translate(pinned ? "sidebar.conversationsPinned" : "sidebar.conversationsUnpinned", { count: done.length }),
        );
      }
      const failed = ids.length - done.length;
      if (failed > 0) {
        toast.error(
          translate(pinned ? "sidebar.conversationsPinFailed" : "sidebar.conversationsUnpinFailed", { count: failed }),
          { description: describeError(error, translate) },
        );
      }
      return done;
    },
    [bump, translate],
  );

  return {
    conversations,
    total,
    loading,
    listStatus,
    activeId,
    activeConversation,
    revision,
    setActiveId,
    create,
    update,
    remove,
    rename,
    bulkDelete,
    bulkPin,
    refresh,
    reloadAfterReset,
  };
}
