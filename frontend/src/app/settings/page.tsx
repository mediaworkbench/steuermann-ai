"use client";

import { SettingsPanel } from "@/components/SettingsPanel";
import { useConversationContext } from "@/components/LayoutShell";
import { SettingsErrorNotice } from "@/components/product/SettingsErrorNotice";
import { useSettings } from "@/hooks/useSettings";
import { useI18n } from "@/hooks/useI18n";
import { useRole } from "@/context/RoleContext";
import { useCurrentUser } from "@/context/SessionContext";
import { roleLabel } from "@/lib/userLabels";

export default function SettingsPage() {
  const { t } = useI18n();
  const { role } = useRole();
  const { displayName, username } = useCurrentUser();
  const { settings, loading, error, saveSettings, refetch } = useSettings();
  const { reloadAfterReset } = useConversationContext();

  return (
    <div className="flex-1 overflow-y-auto bg-background">
      <div className="mx-auto w-full px-4 py-6 md:px-8 md:py-8 space-y-8 lg:px-12">
      <div className="flex items-start justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-3xl font-bold text-foreground">{t("settingsPage.title")}</h1>
          <p className="mt-1 text-muted-foreground">
            {displayName || username}
            <span className="ml-2 text-sm font-normal capitalize opacity-60">· {roleLabel(role, t)}</span>
          </p>
        </div>
      </div>

      <SettingsErrorNotice error={error} onRetry={() => void refetch()} />

      {/* Without the stored settings, saving would write the defaults over them. */}
      {(loading || settings) && (
        <SettingsPanel
          settings={settings}
          loading={loading}
          onSave={saveSettings}
          onConversationsDeleted={reloadAfterReset}
        />
      )}

      {process.env.NODE_ENV === "development" && settings && (
        <details className="mt-8 bg-card p-4 rounded-lg text-sm">
          <summary className="cursor-pointer font-semibold text-primary">{t("settingsPage.debugCurrentSettings")}</summary>
          <pre className="mt-2 overflow-auto max-h-[400px] text-xs">{JSON.stringify(settings, null, 2)}</pre>
        </details>
      )}
      </div>
    </div>
  );
}
