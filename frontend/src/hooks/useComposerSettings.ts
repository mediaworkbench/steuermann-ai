"use client";

import { useState, useCallback, useEffect, useRef } from "react";
import { toast } from "sonner";
import { useI18n } from "@/hooks/useI18n";
import { fetchSystemConfig, fetchUserSettings, updateUserSettings } from "@/lib/api";
import type { SystemConfig } from "@/lib/api";
import { describeError } from "@/lib/requestErrors";

interface UseComposerSettingsResult {
  ragEnabled: boolean;
  ragConfig: Record<string, unknown>;
  handleRagToggle: () => Promise<void>;
  memoryEnabled: boolean;
  handleMemoryToggle: () => Promise<void>;
  toolToggles: Record<string, boolean>; // saved Settings preference (gates composer-menu membership)
  allowedTools: string[] | null; // role-allowed tool ids (null = not yet loaded / no restriction)
  selectedChatModel: string;
  availableChatModels: string[];
  handleModelChange: (model: string) => Promise<void>;
  systemConfig: SystemConfig | null;
  soundEnabled: boolean;
  showMetrics: boolean;
  maxContextTokens: number | null;
}

export function useComposerSettings(): UseComposerSettingsResult {
  const { t } = useI18n();
  const [ragEnabled, setRagEnabled] = useState<boolean>(true);
  const [ragConfig, setRagConfig] = useState<Record<string, unknown>>({ collection: "", top_k: 5, enabled: true });
  const [memoryEnabled, setMemoryEnabled] = useState<boolean>(true);
  // Full analytics_preferences blob — memory_enabled lives here alongside
  // sound_enabled / show_metrics_panel; kept so the toggle write doesn't wipe siblings.
  const analyticsPreferencesRef = useRef<Record<string, unknown>>({});
  const [toolToggles, setToolToggles] = useState<Record<string, boolean>>({});
  const [allowedTools, setAllowedTools] = useState<string[] | null>(null);
  const [chatModel, setChatModel] = useState<string | null>(null);
  const [availableChatModels, setAvailableChatModels] = useState<string[]>([]);
  const [systemConfig, setSystemConfig] = useState<SystemConfig | null>(null);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [showMetrics, setShowMetrics] = useState(true);
  const preferredModelsRef = useRef<Record<string, string | null>>({});

  const selectedChatModel = chatModel || systemConfig?.default_model || availableChatModels[0] || "";

  // Denominator for the context ring. Track the *selected* chat model's window
  // (falling back to the role default) so switching models updates the gauge.
  const chatRole = systemConfig?.model_roles?.find((r) => r.role === "chat");
  const maxContextTokens =
    chatRole?.context_windows?.[selectedChatModel] ??
    chatRole?.context_window_tokens ??
    null;

  // Load user settings on mount: RAG config, tool toggles, chat model, sound
  useEffect(() => {
    fetchUserSettings().then((s) => {
      if (!s) return;
      const cfg = (s.rag_config as Record<string, unknown>) || { top_k: 5, enabled: true };
      setRagConfig(cfg);
      setRagEnabled((cfg.enabled as boolean) !== false);
      if (s.tool_toggles) setToolToggles(s.tool_toggles);
      if (s.allowed_tools) setAllowedTools(s.allowed_tools);
      const model = s.preferred_models?.chat ?? s.preferred_model ?? null;
      setChatModel(model);
      preferredModelsRef.current = s.preferred_models ?? {};
      const prefs = s.analytics_preferences as Record<string, unknown> | undefined;
      analyticsPreferencesRef.current = prefs ?? {};
      setSoundEnabled((prefs?.sound_enabled as boolean) ?? true);
      setShowMetrics((prefs?.show_metrics_panel as boolean) ?? true);
      setMemoryEnabled((prefs?.memory_enabled as boolean) !== false);
    }).catch(() => {});
  }, []);

  // Load system config for tools list and available models
  useEffect(() => {
    fetchSystemConfig().then((config) => {
      if (!config) return;
      setSystemConfig(config);
      const chatRole = config.model_roles?.find((r) => r.role === "chat");
      if (chatRole) {
        setAvailableChatModels(
          Array.from(new Set([chatRole.default_model, ...chatRole.available_models].filter(Boolean)))
        );
      }
    });
  }, []);

  /** Saves a setting that is already shown as changed; undoes it when that fails. */
  const save = useCallback(
    async (updates: Parameters<typeof updateUserSettings>[0], undo: () => void) => {
      try {
        await updateUserSettings(updates);
      } catch (error) {
        console.error("Saving a chat setting failed:", error);
        undo();
        toast.error(t("settingsPanel.failedToSaveSettings"), { description: describeError(error, t) });
      }
    },
    [t],
  );

  const handleRagToggle = useCallback(async () => {
    const next = !ragEnabled;
    const updated = { ...ragConfig, enabled: next };
    setRagEnabled(next);
    setRagConfig(updated);
    await save({ rag_config: updated }, () => {
      setRagEnabled(ragEnabled);
      setRagConfig(ragConfig);
    });
  }, [ragEnabled, ragConfig, save]);

  const handleMemoryToggle = useCallback(async () => {
    const before = analyticsPreferencesRef.current;
    const updated = { ...before, memory_enabled: !memoryEnabled };
    setMemoryEnabled(!memoryEnabled);
    analyticsPreferencesRef.current = updated;
    await save({ analytics_preferences: updated }, () => {
      setMemoryEnabled(memoryEnabled);
      analyticsPreferencesRef.current = before;
    });
  }, [memoryEnabled, save]);

  const handleModelChange = useCallback(async (model: string) => {
    const before = preferredModelsRef.current;
    const merged = { ...before, chat: model };
    setChatModel(model);
    preferredModelsRef.current = merged;
    await save({ preferred_model: model, preferred_models: merged }, () => {
      setChatModel(chatModel);
      preferredModelsRef.current = before;
    });
  }, [chatModel, save]);

  return {
    ragEnabled,
    ragConfig,
    handleRagToggle,
    memoryEnabled,
    handleMemoryToggle,
    toolToggles,
    allowedTools,
    selectedChatModel,
    availableChatModels,
    handleModelChange,
    systemConfig,
    soundEnabled,
    showMetrics,
    maxContextTokens,
  };
}
