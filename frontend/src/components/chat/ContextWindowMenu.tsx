"use client";

import { Minimize2 } from "lucide-react";
import { ContextRingIndicator } from "@/components/ContextRingIndicator";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/hooks/useI18n";
import type { ContextBreakdown } from "@/lib/types";

function CtxRow({ label, value, approx = false }: { label: string; value: number; approx?: boolean }) {
  const { formatNumber } = useI18n();
  return (
    <div className="flex items-center justify-between text-xs">
      <span className="text-muted-foreground">{label}</span>
      <span className="tabular-nums text-foreground">
        {approx ? "≈ " : ""}{formatNumber(value)}
      </span>
    </div>
  );
}

interface ContextWindowMenuProps {
  open: boolean;
  onToggle: () => void;
  onClose: () => void;
  contextTokens: number;
  maxContextTokens: number | null;
  contextBreakdown?: ContextBreakdown | null;
  userMessageCount: number;
  assistantMessageCount: number;
  isStreaming: boolean;
  isCompacting: boolean;
  activeId: string | null;
  onCompact: () => void;
}

export function ContextWindowMenu({
  open,
  onToggle,
  onClose,
  contextTokens,
  maxContextTokens,
  contextBreakdown,
  userMessageCount,
  assistantMessageCount,
  isStreaming,
  isCompacting,
  activeId,
  onCompact,
}: ContextWindowMenuProps) {
  const { t, formatNumber } = useI18n();
  const ctxPct = maxContextTokens
    ? Math.min(100, Math.round((contextTokens / maxContextTokens) * 100))
    : 0;
  const ctxBarColor =
    ctxPct >= 85 ? "bg-destructive"
    : ctxPct >= 60 ? "bg-warning"
    : "bg-primary/70";

  return (
    // Not `relative`: the popup is anchored to the composer toolbar, because anchored
    // to the ring it would be cut off at the left edge of a narrow chat column.
    <div>
      <Button
        type="button"
        onClick={onToggle}
        variant="ghost"
        size="sm"
        className="rounded-lg p-1.5 transition-colors hover:bg-surface-muted"
        aria-label={t("chat.contextDetails")}
      >
        <ContextRingIndicator
          contextTokens={contextTokens}
          maxContextTokens={maxContextTokens}
        />
      </Button>

      {open && (
        <>
          <div aria-hidden="true" className="fixed inset-0 z-10" onClick={onClose} />
          <div className="absolute bottom-full right-3 z-20 mb-2 min-w-60 rounded-xl border border-border bg-surface py-2 shadow-lg">
            <p className="px-3 pb-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
              {t("chat.contextWindow")}
            </p>

            {/* Usage bar + numbers */}
            <div className="px-3 pb-2">
              <div className="mb-1 flex items-center justify-between text-xs text-foreground">
                <span>{t("chat.contextTokens", { count: formatNumber(contextTokens) })}</span>
                {maxContextTokens && <span className="text-muted-foreground">{ctxPct}%</span>}
              </div>
              {maxContextTokens ? (
                <>
                  <div className="h-1 overflow-hidden rounded-full bg-surface-muted">
                    <div
                      className={`h-full rounded-full transition-all ${ctxBarColor}`}
                      style={{ width: `${ctxPct}%` }}
                    />
                  </div>
                  <p className="mt-1 text-[10px] text-muted-foreground">{t("chat.contextMax", { count: formatNumber(maxContextTokens) })}</p>
                </>
              ) : (
                <p className="mt-1 text-[10px] text-muted-foreground">{t("chat.contextUnknown")}</p>
              )}
            </div>

            {/* Per-section breakdown (live estimate; omitted after reload) */}
            {contextBreakdown && (
              <>
                <div className="my-1 border-t border-border" />
                <div className="px-3 py-1 space-y-0.5">
                  <p className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">
                    {t("chat.contextBreakdown")}
                  </p>
                  <CtxRow label={t("chat.contextSystem")} value={contextBreakdown.system ?? 0} approx />
                  <CtxRow label={t("chat.contextHistory")} value={contextBreakdown.history ?? 0} approx />
                  <CtxRow label={t("chat.contextYourMessage")} value={contextBreakdown.user ?? 0} approx />
                  {(contextBreakdown.attachments ?? 0) > 0 && (
                    <CtxRow label={t("chat.contextFiles")} value={contextBreakdown.attachments ?? 0} approx />
                  )}
                </div>
              </>
            )}

            <div className="my-1 border-t border-border" />

            {/* Message counts */}
            <div className="px-3 py-1 space-y-0.5">
              <p className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">{t("chat.contextMessages")}</p>
              <CtxRow label={t("chat.contextUser")} value={userMessageCount} />
              <CtxRow label={t("chat.contextAssistant")} value={assistantMessageCount} />
            </div>

            <div className="my-1 border-t border-border" />

            {/* Compact button */}
            <div className="px-2 pt-1">
              <Button
                type="button"
                disabled={isStreaming || isCompacting || !activeId || contextTokens === 0}
                onClick={onCompact}
                variant="ghost"
                size="sm"
                className="w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-foreground transition-colors hover:bg-surface-muted disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Minimize2 size={16} className="text-muted-foreground" />
                {isCompacting ? t("chat.compacting") : t("chat.compact")}
              </Button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
