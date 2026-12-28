"use client";

import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import {
  UserSettings,
  UserResetOptions,
  fetchSystemConfig,
  resetMyData,
  type SystemConfig,
  type ToolCatalogItem,
} from "@/lib/api";
import { useI18n } from "@/hooks/useI18n";
import { useTheme } from "@/hooks/useTheme";
import { describeError } from "@/lib/requestErrors";
import { Button } from "@/components/ui/button";
import { DangerConfirmDialog } from "@/components/product/DangerConfirmDialog";
import { DangerOptionsList } from "@/components/product/DangerOptionsList";
import { DangerSelectionActions } from "@/components/product/DangerSelectionActions";
import { OptionCheckboxRow } from "@/components/product/OptionCheckboxRow";
import { GroupedToolChecklist } from "@/components/product/GroupedToolChecklist";
import { RoleModelSelectionSection } from "@/components/product/RoleModelSelectionSection";
import { updatePreferredModelSelection } from "@/components/product/modelSelection";
import { Card, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";

export interface SettingsPanelProps {
  settings: UserSettings | null;
  loading: boolean;
  onSave: (updates: Partial<Omit<UserSettings, "user_id" | "updated_at">>) => Promise<boolean>;
  /** Called after a reset that deleted conversations, so the sidebar shows what is left. */
  onConversationsDeleted?: () => void;
}

const LANGUAGE_LABELS: Record<string, string> = {
  en: "English",
  de: "Deutsch",
  fr: "Français",
  es: "Español",
};

const FALLBACK_TOOLS: ToolCatalogItem[] = [
  { id: "web_search_mcp", label: "Web Search", group: "text" },
  { id: "extract_webpage_mcp", label: "Extract Webpage", group: "text" },
  { id: "csv_analyze_tool", label: "CSV Analyze", group: "text" },
  { id: "analyze_image_tool", label: "Analyze Image", group: "vision" },
  { id: "ocr_tool", label: "OCR", group: "vision" },
  { id: "analyze_document_tool", label: "Analyze Document", group: "vision" },
  { id: "analyze_chart_tool", label: "Analyze Chart", group: "vision" },
  { id: "image_metadata_tool", label: "Image Metadata", group: "vision" },
  { id: "read_barcodes_tool", label: "Read Barcodes", group: "vision" },
  { id: "datetime_tool", label: "Datetime", group: "auxiliary" },
  { id: "calculator_tool", label: "Calculator", group: "auxiliary" },
  { id: "map_tool", label: "Map", group: "auxiliary" },
  { id: "weather_tool", label: "Weather", group: "auxiliary" },
];

const USER_MODEL_ROLES = ["chat"];

export function SettingsPanel({ settings, loading, onSave, onConversationsDeleted }: SettingsPanelProps) {
  const { t, formatDateTime, locale, setLocale } = useI18n();
  const { setTheme } = useTheme();
  const [toolToggles, setToolToggles] = useState<Record<string, boolean>>(
    settings?.tool_toggles || {}
  );
  const [ragConfig, setRagConfig] = useState<Record<string, unknown>>(
    settings?.rag_config || { top_k: 5, enabled: true }
  );
  const [preferredModels, setPreferredModels] = useState<Record<string, string | null>>(
    settings?.preferred_models || {}
  );
  const [language, setLanguage] = useState<string>(settings?.language || locale);
  const [analyticsPreferences, setAnalyticsPreferences] = useState<Record<string, unknown>>(
    settings?.analytics_preferences || {}
  );
  const [localTheme, setLocalTheme] = useState<string>(settings?.theme ?? "auto");
  const [saving, setSaving] = useState(false);
  const [systemConfig, setSystemConfig] = useState<SystemConfig | null>(null);
  const [configLoading, setConfigLoading] = useState(true);
  const [myDataOptions, setMyDataOptions] = useState<UserResetOptions>({
    conversations: true,
    workspace: true,
    memories: true,
  });
  const [myDataConfirmOpen, setMyDataConfirmOpen] = useState(false);
  const [myDataResetting, setMyDataResetting] = useState(false);

  // Read-modify-write: sync all fields from server so saves don't wipe admin-owned keys
  useEffect(() => {
    if (settings) {
      setToolToggles(settings.tool_toggles || {});
      const ragDefault = { top_k: systemConfig?.rag_defaults.top_k || 5 };
      setRagConfig(settings.rag_config || ragDefault);
      setPreferredModels(settings.preferred_models || {});
      setLanguage(settings.language || locale);
      setAnalyticsPreferences(settings.analytics_preferences || {});
      if (settings.theme === "light" || settings.theme === "dark" || settings.theme === "auto") {
        setLocalTheme(settings.theme);
      }
    }
  }, [settings, systemConfig, locale]);

  useEffect(() => {
    let cancelled = false;
    async function loadConfig() {
      setConfigLoading(true);
      const config = await fetchSystemConfig();
      if (!cancelled) {
        setSystemConfig(config);
        setConfigLoading(false);
      }
    }
    loadConfig();
    return () => { cancelled = true; };
  }, []);

  const handleToolToggle = useCallback((toolId: string) => {
    // A tool without a saved choice counts as on.
    setToolToggles((prev) => ({ ...prev, [toolId]: !(prev[toolId] ?? true) }));
  }, []);

  const handleRagConfigChange = useCallback((key: string, value: unknown) => {
    setRagConfig((prev) => ({ ...prev, [key]: value }));
  }, []);

  // Save: send the full settings object (read-modify-write — preserves admin-owned fields)
  const handleSave = useCallback(async () => {
    setSaving(true);
    try {
      const success = await onSave({
        tool_toggles: toolToggles,
        rag_config: ragConfig,
        preferred_model: preferredModels.chat || null,
        preferred_models: preferredModels,
        theme: localTheme,
        language,
        analytics_preferences: analyticsPreferences,
      });
      if (success) {
        // Show the interface in the chosen language right away.
        if (language === "en" || language === "de") setLocale(language);
        toast.success(t("settingsPanel.settingsSaved"));
      } else {
        toast.error(t("settingsPanel.failedToSaveSettings"));
      }
    } finally {
      setSaving(false);
    }
  }, [toolToggles, ragConfig, preferredModels, localTheme, language, analyticsPreferences, onSave, setLocale, t]);

  const handleMyDataReset = useCallback(async () => {
    setMyDataConfirmOpen(false);
    setMyDataResetting(true);
    try {
      const result = await resetMyData(myDataOptions);
      if (result.status === "ok") {
        toast.success(t("settingsPanel.myDataResetSuccess"));
      } else {
        console.error("reset_my_data failed", result.errors);
        toast.error(t("settingsPanel.myDataResetFailed"), { description: t("requestErrors.serverProblem") });
      }
    } catch (err) {
      console.error("reset_my_data failed", err);
      toast.error(t("settingsPanel.myDataResetFailed"), { description: describeError(err, t) });
    } finally {
      setMyDataResetting(false);
      // Also after a failure: part of the data may be gone.
      if (myDataOptions.conversations) onConversationsDeleted?.();
    }
  }, [myDataOptions, onConversationsDeleted, t]);

  if (loading) {
    return <div className="space-y-3 py-4"><Skeleton className="h-4 w-3/4" /><Skeleton className="h-4 w-1/2" /><p className="text-sm text-muted-foreground">{t("common.loading")}</p></div>;
  }

  const chatModelOptions = (systemConfig?.model_roles || []).filter((r) =>
    USER_MODEL_ROLES.includes(r.role)
  );

  const themeOptions: { value: string; labelKey: "themeLight" | "themeDark" | "themeAuto" }[] = [
    { value: "light", labelKey: "themeLight" },
    { value: "auto",  labelKey: "themeAuto" },
    { value: "dark",  labelKey: "themeDark" },
  ];

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">

      {/* Interface */}
      <Card>
        <CardHeader>
          <CardTitle>{t("settingsPanel.interfaceSection")}</CardTitle>
        </CardHeader>
        <div className="px-6 pb-6 space-y-6">
          {/* Color scheme */}
          <div>
            <p className="text-sm text-muted-foreground mb-2">{t("settingsPanel.themeLabel")}</p>
            <div className="flex gap-2">
              {themeOptions.map(({ value, labelKey }) => (
                <Button
                  key={value}
                  type="button"
                  variant={localTheme === value ? "default" : "outline"}
                  size="sm"
                  onClick={() => {
                    setLocalTheme(value);
                    setTheme(value as "light" | "dark" | "auto");
                  }}
                  className="flex-1"
                >
                  {t(`settingsPanel.${labelKey}`)}
                </Button>
              ))}
            </div>
          </div>
          {/* Language */}
          <div>
            <p className="text-sm text-muted-foreground mb-2">{t("settingsPanel.language")}</p>
            <Select value={language} onValueChange={setLanguage}>
              <SelectTrigger aria-label={t("settingsPanel.language")} className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {(systemConfig?.supported_languages || ["en"]).map((code) => (
                  <SelectItem key={code} value={code}>
                    {LANGUAGE_LABELS[code] || code.toUpperCase()}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          {/* Sounds */}
          <OptionCheckboxRow
            checked={(analyticsPreferences.sound_enabled as boolean) ?? true}
            onToggle={() =>
              setAnalyticsPreferences((prev) => ({
                ...prev,
                sound_enabled: !((prev.sound_enabled as boolean) ?? true),
              }))
            }
            label={t("settingsPanel.soundEnabled")}
            description={t("settingsPanel.soundEnabledDescription")}
          />
        </div>
      </Card>

      {/* Chat */}
      <Card>
        <CardHeader>
          <CardTitle>{t("settingsPanel.chatSection")}</CardTitle>
        </CardHeader>
        <div className="px-6 pb-6">
          <OptionCheckboxRow
            checked={(analyticsPreferences.show_metrics_panel as boolean) ?? true}
            onToggle={() =>
              setAnalyticsPreferences((prev) => ({
                ...prev,
                show_metrics_panel: !((prev.show_metrics_panel as boolean) ?? true),
              }))
            }
            label={t("settingsPanel.showMetricsLabel")}
            description={t("settingsPanel.showMetricsDescription")}
          />
        </div>
      </Card>

      {/* Tool Toggles */}
      <Card className="md:col-span-2">
        <CardHeader>
          <CardTitle>{t("settingsPanel.toolSettings")}</CardTitle>
        </CardHeader>
        <div className="px-6 pb-6">
        {configLoading ? (
          <p className="text-sm text-muted-foreground">{t("settingsPanel.loadingTools")}</p>
        ) : (
          <GroupedToolChecklist
            tools={(systemConfig?.available_tools || FALLBACK_TOOLS).filter(
              (tool) => !settings?.allowed_tools || settings.allowed_tools.includes(tool.id)
            )}
            isChecked={(toolId) => toolToggles[toolId] ?? true}
            onToggle={handleToolToggle}
          />
        )}
        </div>
      </Card>

      {/* RAG — user-scoped controls: enabled toggle + top_k */}
      <Card>
        <CardHeader>
          <CardTitle>{t("settingsPanel.ragConfiguration")}</CardTitle>
        </CardHeader>
        <div className="px-6 pb-6">
        {configLoading && <p className="text-sm text-muted-foreground">{t("settingsPanel.loadingDefaults")}</p>}
        <div className="space-y-4">
          <div>
            <OptionCheckboxRow
              checked={(ragConfig.enabled as boolean) !== false}
              onToggle={() =>
                handleRagConfigChange("enabled", !((ragConfig.enabled as boolean) !== false))
              }
              label={t("settingsPanel.ragEnabled")}
              alignment="center"
              checkboxClassName="w-4 h-4"
            />
          </div>
          <div>
            <Label className="mb-2 block">
              {t("settingsPanel.topKResults", {
                default: systemConfig?.rag_defaults.top_k || 5,
                value: (ragConfig.top_k as number) || systemConfig?.rag_defaults.top_k || 5,
              })}
            </Label>
            <Slider
              min="1"
              max="20"
              value={(ragConfig.top_k as number) || systemConfig?.rag_defaults.top_k || 5}
              onChange={(e) => handleRagConfigChange("top_k", parseInt(e.target.value))}
              aria-label={t("settingsPanel.topKResults", {
                default: systemConfig?.rag_defaults.top_k || 5,
                value: (ragConfig.top_k as number) || systemConfig?.rag_defaults.top_k || 5,
              })}
            />
          </div>
        </div>
        </div>
      </Card>

      {/* Chat Model Selection */}
      <RoleModelSelectionSection
        title={t("settingsPanel.modelSelection")}
        loading={configLoading}
        loadingLabel={t("settingsPanel.loadingModels")}
        emptyLabel={t("settingsPanel.noRoleModelsAvailable")}
        roleConfigs={chatModelOptions}
        preferredModels={preferredModels}
        onModelChange={(roleName, value, roleDefaultModel) =>
          setPreferredModels((prev) =>
            updatePreferredModelSelection(prev, roleName, value, roleDefaultModel)
          )
        }
        t={t}
      />

      {/* Save + Last updated */}
      <Card className="md:col-span-2">
        <div className="p-6 space-y-4">
          <Button onClick={handleSave} disabled={saving} className="w-full">
            {saving ? t("common.saving") : t("settingsPanel.saveSettings")}
          </Button>
          {settings?.updated_at && (
            <p className="text-sm text-muted-foreground">
              {t("settingsPage.lastUpdated", { value: formatDateTime(settings.updated_at) })}
            </p>
          )}
        </div>
      </Card>

      {/* My Data — danger zone */}
      <Card className="md:col-span-2 ring-destructive/30!">
        <CardHeader>
          <CardTitle className="text-destructive">{t("settingsPanel.myDataSection")}</CardTitle>
          <CardDescription>{t("settingsPanel.myDataDescription")}</CardDescription>
        </CardHeader>
        <div className="px-6 pb-6">
        <DangerOptionsList
          options={(
            [
              ["conversations", "myDataResetConversationsLabel", "myDataResetConversationsDescription"],
              ["workspace",    "myDataResetWorkspaceLabel",     "myDataResetWorkspaceDescription"],
              ["memories",     "myDataResetMemoriesLabel",      "myDataResetMemoriesDescription"],
            ] as const
          ).map(([key, labelKey, descKey]) => ({
            key,
            checked: myDataOptions[key],
            onToggle: () => setMyDataOptions((prev) => ({ ...prev, [key]: !prev[key] })),
            label: t(`settingsPanel.${labelKey}`),
            description: t(`settingsPanel.${descKey}`),
          }))}
        />
        <DangerSelectionActions
          hasSelection={Object.values(myDataOptions).some(Boolean)}
          hintText={t("settingsPanel.myDataResetNoneSelected")}
          onAction={() => setMyDataConfirmOpen(true)}
          loading={myDataResetting}
          loadingLabel={t("settingsPanel.myDataResetting")}
          actionLabel={t("settingsPanel.myDataResetButton")}
          disabled={myDataResetting}
        />
        </div>
      </Card>

      <DangerConfirmDialog
        isOpen={myDataConfirmOpen}
        title={t("settingsPanel.myDataSection")}
        message={t("settingsPanel.myDataResetConfirmMessage")}
        confirmLabel={t("settingsPanel.myDataResetButton")}
        checkboxLabel={t("confirmDialog.resetCheckboxLabel")}
        onConfirm={handleMyDataReset}
        onCancel={() => setMyDataConfirmOpen(false)}
      />
    </div>
  );
}
