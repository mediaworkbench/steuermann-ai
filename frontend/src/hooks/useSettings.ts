"use client";

import { useCallback, useEffect, useState } from "react";
import { UserSettings, fetchUserSettings, updateUserSettings } from "@/lib/api";

export type SettingsError = "load" | "save";

interface UseSettingsReturn {
  settings: UserSettings | null;
  loading: boolean;
  /** What failed; the pages have the text (this hook also feeds the i18n provider). */
  error: SettingsError | null;
  saveSettings: (updates: Partial<Omit<UserSettings, "user_id" | "updated_at">>) => Promise<boolean>;
  refetch: () => Promise<void>;
}

export function useSettings(): UseSettingsReturn {
  const [settings, setSettings] = useState<UserSettings | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<SettingsError | null>(null);

  const refetch = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchUserSettings();
      if (data) {
        setSettings(data);
      } else {
        setError("load");
      }
    } catch {
      setError("load");
    } finally {
      setLoading(false);
    }
  }, []);

  const saveSettings = useCallback(
    async (updates: Partial<Omit<UserSettings, "user_id" | "updated_at">>): Promise<boolean> => {
      try {
        const updated = await updateUserSettings(updates);
        if (updated) {
          setSettings(updated);
          return true;
        }
        setError("save");
        return false;
      } catch {
        setError("save");
        return false;
      }
    },
    []
  );

  useEffect(() => {
    refetch();
  }, [refetch]);

  return { settings, loading, error, saveSettings, refetch };
}

