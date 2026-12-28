import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LoginScreen } from "@/components/LoginScreen";

jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.de,
}));
jest.mock("@/hooks/useProfile", () => ({ useProfile: () => ({}) }));
jest.mock("@/lib/runtime", () => ({ AUTH_ENABLED: true }));
jest.mock("@/lib/navigation", () => ({ hardNavigate: jest.fn() }));

async function submit() {
  render(<LoginScreen nextPath="/" />);
  fireEvent.change(screen.getByLabelText("Benutzername"), { target: { value: "alice" } });
  fireEvent.change(screen.getByLabelText("Passwort"), { target: { value: "secret-pass" } });
  fireEvent.click(screen.getByRole("button", { name: "Anmelden" }));
}

afterEach(() => {
  delete (global as Record<string, unknown>).fetch;
});

test.each([
  [401, /Passwort ist falsch/],
  [403, /nicht aktiv/],
  [429, /Zu viele Anmeldeversuche/],
  [503, /gerade nicht möglich/],
])("status %i is explained in the user's language", async (status, text) => {
  global.fetch = jest.fn().mockResolvedValue({ ok: false, status, json: async () => ({ detail: "English" }) });
  await submit();
  await waitFor(() => expect(screen.getByText(text)).toBeInTheDocument());
});

test("an unreachable server is not shown as a wrong password", async () => {
  global.fetch = jest.fn().mockRejectedValue(new TypeError("Failed to fetch"));
  await submit();
  await waitFor(() => expect(screen.getByText(/gerade nicht möglich/)).toBeInTheDocument());
});
