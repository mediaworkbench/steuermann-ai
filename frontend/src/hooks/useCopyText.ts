"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { useI18n } from "@/hooks/useI18n";
import { copyText } from "@/lib/clipboard";

/** For copy buttons: `copied` is true for a moment after the text really was copied. */
export function useCopyText(): { copied: boolean; copy: (text: string) => Promise<void> } {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  const copy = useCallback(
    async (text: string) => {
      if (!(await copyText(text))) {
        toast.error(t("common.copyFailed"));
        return;
      }
      setCopied(true);
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => setCopied(false), 1500);
    },
    [t],
  );

  return { copied, copy };
}
