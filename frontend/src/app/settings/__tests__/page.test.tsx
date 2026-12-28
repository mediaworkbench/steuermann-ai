import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import SettingsPage from "@/app/settings/page";
import { fetchUserSettings, resetMyData } from "@/lib/api";
import { testI18n } from "@/lib/testing/i18n";

const mockReloadAfterReset = jest.fn();
jest.mock("@/components/LayoutShell", () => ({
  useConversationContext: () => ({ reloadAfterReset: mockReloadAfterReset }),
}));
jest.mock("@/context/RoleContext", () => ({ useRole: () => ({ role: "user" }) }));
jest.mock("@/context/SessionContext", () => ({
  useCurrentUser: () => ({ displayName: "Test", username: "test" }),
}));
jest.mock("@/hooks/useTheme", () => ({ useTheme: () => ({ theme: "auto", setTheme: jest.fn() }) }));
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/lib/api", () => ({
  fetchSystemConfig: jest.fn().mockResolvedValue(null),
  fetchUserSettings: jest.fn(),
  updateUserSettings: jest.fn(),
  resetMyData: jest.fn(),
}));

const { t } = testI18n.en;
const save = () => screen.queryByRole("button", { name: t("settingsPanel.saveSettings") });

test("settings that failed to load can't be overwritten, only loaded again", async () => {
  jest.mocked(fetchUserSettings).mockResolvedValueOnce(null);
  render(<SettingsPage />);
  expect(await screen.findByRole("alert")).toHaveTextContent(t("settingsPanel.failedToLoadSettings"));
  expect(save()).toBeNull();

  jest.mocked(fetchUserSettings).mockResolvedValue({ analytics_preferences: {} } as never);
  await act(async () => void fireEvent.click(screen.getByRole("button", { name: t("common.retry") })));
  await waitFor(() => expect(save()).toBeInTheDocument());
  expect(screen.queryByRole("alert")).toBeNull();
});

test("deleting one's chats updates the sidebar", async () => {
  jest.mocked(fetchUserSettings).mockResolvedValue({ analytics_preferences: {} } as never);
  jest.mocked(resetMyData).mockResolvedValue({ status: "ok", errors: [] });
  render(<SettingsPage />);
  fireEvent.click(await screen.findByRole("button", { name: t("settingsPanel.myDataResetButton") }));
  fireEvent.click(await screen.findByLabelText(t("confirmDialog.resetCheckboxLabel")));
  const buttons = await screen.findAllByRole("button", { name: t("settingsPanel.myDataResetButton") });
  await act(async () => void fireEvent.click(buttons[buttons.length - 1]));
  await waitFor(() => expect(mockReloadAfterReset).toHaveBeenCalledTimes(1));
});
