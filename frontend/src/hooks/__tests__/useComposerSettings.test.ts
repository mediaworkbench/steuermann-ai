import { act, renderHook, waitFor } from "@testing-library/react";
import { toast } from "sonner";
import { fetchSystemConfig, fetchUserSettings, updateUserSettings } from "@/lib/api";
import { useComposerSettings } from "@/hooks/useComposerSettings";
import { RequestError } from "@/lib/requestErrors";

jest.mock("sonner", () => ({ toast: { error: jest.fn() } }));
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/lib/api", () => ({
  fetchSystemConfig: jest.fn(),
  fetchUserSettings: jest.fn(),
  updateUserSettings: jest.fn(),
}));

test("a chat setting that was not saved goes back and says so", async () => {
  jest.spyOn(console, "error").mockImplementation(() => undefined);
  jest.mocked(fetchSystemConfig).mockResolvedValue(null);
  jest.mocked(fetchUserSettings).mockResolvedValue({
    rag_config: { enabled: true, top_k: 5 },
    analytics_preferences: { memory_enabled: true, sound_enabled: false },
    preferred_models: { chat: "model-a" },
  } as unknown as Awaited<ReturnType<typeof fetchUserSettings>>);
  const { result } = renderHook(() => useComposerSettings());
  await waitFor(() => expect(result.current.selectedChatModel).toBe("model-a"));

  jest.mocked(updateUserSettings).mockRejectedValue(new RequestError(500));
  await act(async () => result.current.handleRagToggle());
  await act(async () => result.current.handleMemoryToggle());
  await act(async () => result.current.handleModelChange("model-b"));
  expect(result.current.ragEnabled).toBe(true);
  expect(result.current.memoryEnabled).toBe(true);
  expect(result.current.selectedChatModel).toBe("model-a");
  expect(toast.error).toHaveBeenCalledTimes(3);

  jest.mocked(updateUserSettings).mockResolvedValue({} as never);
  await act(async () => result.current.handleMemoryToggle());
  expect(result.current.memoryEnabled).toBe(false);
  expect(updateUserSettings).toHaveBeenLastCalledWith({
    analytics_preferences: { memory_enabled: false, sound_enabled: false },
  });
});

describe("when the settings could not be loaded", () => {
  const stored = {
    rag_config: { enabled: false, top_k: 9, collection: "mine" },
    analytics_preferences: { memory_enabled: false, sound_enabled: false },
    preferred_models: { chat: "model-a", vision: "eyes" },
  } as unknown as Awaited<ReturnType<typeof fetchUserSettings>>;

  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(fetchSystemConfig).mockResolvedValue(null);
    jest.mocked(updateUserSettings).mockResolvedValue({} as never);
    jest.mocked(fetchUserSettings).mockResolvedValue(null);
  });
  afterEach(() => jest.useRealTimers());

  test("no switch overwrites the stored ones with defaults", async () => {
    const { result } = renderHook(() => useComposerSettings());
    await act(async () => result.current.handleRagToggle());
    await act(async () => result.current.handleMemoryToggle());
    await act(async () => result.current.handleModelChange("model-b"));
    expect(updateUserSettings).not.toHaveBeenCalled();
    expect(toast.error).toHaveBeenCalledTimes(3);
    expect(result.current.settingsLoaded).toBe(false);

    // Reachable again: the click works, with everything else as stored.
    jest.mocked(fetchUserSettings).mockResolvedValue(stored);
    await act(async () => result.current.handleModelChange("model-b"));
    expect(updateUserSettings).toHaveBeenCalledWith({
      preferred_model: "model-b",
      preferred_models: { chat: "model-b", vision: "eyes" },
    });
    expect(result.current.memoryEnabled).toBe(false);
    expect(result.current.ragConfig).toEqual(stored?.rag_config);
  });

  test("they are requested again after a while", async () => {
    jest.useFakeTimers();
    const { result } = renderHook(() => useComposerSettings());
    await act(async () => undefined);
    jest.mocked(fetchUserSettings).mockResolvedValue(stored);
    await act(async () => jest.advanceTimersByTimeAsync(2_000));
    expect(result.current.settingsLoaded).toBe(true);
    expect(result.current.ragEnabled).toBe(false);
  });
});
