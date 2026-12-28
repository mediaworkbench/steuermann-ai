"use client";

import { Button } from "@/components/ui/button";
import { useI18n } from "@/hooks/useI18n";

interface LoadErrorProps {
  message: string;
  onRetry: () => void;
}

/** Shown in place of content that could not be loaded, so it is never mistaken for "nothing there". */
export function LoadError({ message, onRetry }: LoadErrorProps) {
  const { t } = useI18n();
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 text-sm text-destructive">
      <p>{message}</p>
      <Button type="button" size="sm" variant="outline" onClick={onRetry}>
        {t("common.retry")}
      </Button>
    </div>
  );
}
