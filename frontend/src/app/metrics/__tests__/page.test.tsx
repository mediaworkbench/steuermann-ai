import { act, fireEvent, render, screen } from "@testing-library/react";
import MetricsPage from "@/app/metrics/page";
import { fetchUserSettings, updateUserSettings } from "@/lib/api";
import { testI18n } from "@/lib/testing/i18n";

jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/hooks/useProfile", () => ({ useProfile: () => ({ appName: "Test" }) }));
jest.mock("@/hooks/useMetrics", () => ({
  useMetrics: () => ({ metrics: null, loading: false, error: null, refetch: jest.fn() }),
}));
jest.mock("@/hooks/useAnalytics", () => ({
  useAnalytics: () => ({ loading: false, error: null, refetch: jest.fn() }),
}));
jest.mock("@/lib/api", () => ({ fetchUserSettings: jest.fn(), updateUserSettings: jest.fn() }));

const { t } = testI18n.en;
const stored = { memory_enabled: false, sound_enabled: false, show_metrics_panel: false };

beforeEach(async () => {
  jest.useFakeTimers();
  jest.clearAllMocks();
  jest.mocked(fetchUserSettings).mockResolvedValue({ analytics_preferences: stored } as never);
  render(<MetricsPage />);
  await act(async () => jest.advanceTimersByTimeAsync(1_000));
});
afterEach(() => jest.useRealTimers());

const chooseLastWeek = async () => {
  fireEvent.click(screen.getByRole("tab", { name: t("metrics.trendsTab") }));
  fireEvent.click(screen.getByRole("button", { name: t("metrics.last7Days") }));
  await act(async () => jest.advanceTimersByTimeAsync(600));
};

test("looking at the page saves nothing, a choice keeps the chat settings", async () => {
  expect(updateUserSettings).not.toHaveBeenCalled();

  jest.mocked(updateUserSettings).mockResolvedValue({ analytics_preferences: stored } as never);
  await chooseLastWeek();
  expect(updateUserSettings).toHaveBeenCalledTimes(1);
  const [{ analytics_preferences: saved }] = jest.mocked(updateUserSettings).mock.calls[0];
  expect(saved).toMatchObject(stored);
  expect(saved).toHaveProperty("dateRange");
  expect(screen.getByText(t("metrics.preferencesSaved"))).toBeInTheDocument();
});

test("a choice that was not saved is not reported as saved", async () => {
  jest.mocked(updateUserSettings).mockRejectedValue(new Error("offline"));
  await chooseLastWeek();
  expect(screen.getByText(t("metrics.preferencesFailed"))).toBeInTheDocument();
  expect(screen.queryByText(t("metrics.preferencesSaved"))).toBeNull();
});
