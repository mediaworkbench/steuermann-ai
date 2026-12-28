"use client";

import { useI18n } from "@/hooks/useI18n";
import type { SettingsError } from "@/hooks/useSettings";
import { LoadError } from "./LoadError";

interface SettingsErrorNoticeProps {
  error: SettingsError | null;
  onRetry: () => void;
}

/** What went wrong with the user's settings, for the settings and admin pages. */
export function SettingsErrorNotice({ error, onRetry }: SettingsErrorNoticeProps) {
  const { t } = useI18n();
  if (!error) return null;
  return (
    <div className="rounded-lg border border-destructive/35 bg-destructive/10 px-4 py-3 text-destructive">
      {error === "load" ? (
        <LoadError message={t("settingsPanel.failedToLoadSettings")} onRetry={onRetry} />
      ) : (
        <p role="alert" className="text-sm">{t("settingsPanel.failedToSaveSettings")}</p>
      )}
    </div>
  );
}
