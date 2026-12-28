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
  /** False = the stored settings are unknown; the switches show their defaults. */
  settingsLoaded: boolean;
}

/** Waiting times before the settings are requested again after a failure. */
const LOAD_RETRY_DELAYS_MS = [2_000, 5_000, 15_000, 30_000];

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
  const ragConfigRef = useRef(ragConfig);
  const chatModelRef = useRef(chatModel);

  const selectedChatModel = chatModel || systemConfig?.default_model || availableChatModels[0] || "";

  // Denominator for the context ring. Track the *selected* chat model's window
  // (falling back to the role default) so switching models updates the gauge.
  const chatRole = systemConfig?.model_roles?.find((r) => r.role === "chat");
  const maxContextTokens =
    chatRole?.context_windows?.[selectedChatModel] ??
    chatRole?.context_window_tokens ??
    null;

  // The saves below send whole objects, so they need the stored ones first.
  const loadedRef = useRef(false);
  const [settingsLoaded, setSettingsLoaded] = useState(false);

  /** RAG config, tool toggles, chat model, sound. True once they are known. */
  const ensureLoaded = useCallback(async (): Promise<boolean> => {
    if (loadedRef.current) return true;
    const s = await fetchUserSettings();
    // A second request may have been faster; a switch may already have been changed.
    if (loadedRef.current) return true;
    if (!s) return false;
    const cfg = (s.rag_config as Record<string, unknown>) || { top_k: 5, enabled: true };
    ragConfigRef.current = cfg;
    setRagConfig(cfg);
    setRagEnabled((cfg.enabled as boolean) !== false);
    if (s.tool_toggles) setToolToggles(s.tool_toggles);
    if (s.allowed_tools) setAllowedTools(s.allowed_tools);
    chatModelRef.current = s.preferred_models?.chat ?? s.preferred_model ?? null;
    setChatModel(chatModelRef.current);
    preferredModelsRef.current = s.preferred_models ?? {};
    const prefs = s.analytics_preferences as Record<string, unknown> | undefined;
    analyticsPreferencesRef.current = prefs ?? {};
    setSoundEnabled((prefs?.sound_enabled as boolean) ?? true);
    setShowMetrics((prefs?.show_metrics_panel as boolean) ?? true);
    setMemoryEnabled((prefs?.memory_enabled as boolean) !== false);
    loadedRef.current = true;
    setSettingsLoaded(true);
    return true;
  }, []);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const attempt = async (retry: number) => {
      const loaded = await ensureLoaded();
      if (loaded || cancelled || retry >= LOAD_RETRY_DELAYS_MS.length) return;
      timer = setTimeout(() => void attempt(retry + 1), LOAD_RETRY_DELAYS_MS[retry]);
    };
    void attempt(0);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [ensureLoaded]);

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

  const canSave = useCallback(async (): Promise<boolean> => {
    if (await ensureLoaded()) return true;
    toast.error(t("settingsPanel.failedToLoadSettings"));
    return false;
  }, [ensureLoaded, t]);

  // What the user wants is the opposite of what the switch showed when they clicked.
  const handleRagToggle = useCallback(async () => {
    const next = !ragEnabled;
    if (!(await canSave())) return;
    const show = (config: Record<string, unknown>) => {
      ragConfigRef.current = config;
      setRagConfig(config);
      setRagEnabled(config.enabled !== false);
    };
    const before = ragConfigRef.current;
    const updated = { ...before, enabled: next };
    show(updated);
    await save({ rag_config: updated }, () => show(before));
  }, [ragEnabled, canSave, save]);

  const handleMemoryToggle = useCallback(async () => {
    const next = !memoryEnabled;
    if (!(await canSave())) return;
    const show = (preferences: Record<string, unknown>) => {
      analyticsPreferencesRef.current = preferences;
      setMemoryEnabled(preferences.memory_enabled !== false);
    };
    const before = analyticsPreferencesRef.current;
    const updated = { ...before, memory_enabled: next };
    show(updated);
    await save({ analytics_preferences: updated }, () => show(before));
  }, [memoryEnabled, canSave, save]);

  const handleModelChange = useCallback(async (model: string) => {
    if (!(await canSave())) return;
    const show = (chat: string | null, preferred: Record<string, string | null>) => {
      chatModelRef.current = chat;
      setChatModel(chat);
      preferredModelsRef.current = preferred;
    };
    const chatBefore = chatModelRef.current;
    const before = preferredModelsRef.current;
    const merged = { ...before, chat: model };
    show(model, merged);
    await save({ preferred_model: model, preferred_models: merged }, () => show(chatBefore, before));
  }, [canSave, save]);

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
    settingsLoaded,
  };
}
