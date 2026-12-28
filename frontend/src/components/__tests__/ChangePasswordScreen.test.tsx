import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { axe } from "jest-axe";
import { ChangePasswordScreen } from "@/components/ChangePasswordScreen";
import { hardNavigate } from "@/lib/navigation";

jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/lib/navigation", () => ({ hardNavigate: jest.fn() }));
const mockNavigate = hardNavigate as jest.Mock;

describe("ChangePasswordScreen", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    global.fetch = jest.fn();
  });

  afterEach(() => {
    delete (global as Record<string, unknown>).fetch;
  });

  test("has no axe violations", async () => {
    const { container } = render(<ChangePasswordScreen />);
    expect(await axe(container)).toHaveNoViolations();
  });

  test("rejects mismatched new passwords without calling the API", async () => {
    render(<ChangePasswordScreen />);
    fireEvent.change(screen.getByLabelText(/current/i), { target: { value: "temp-pass" } });
    fireEvent.change(screen.getByLabelText("New password"), { target: { value: "longenough1" } });
    fireEvent.change(screen.getByLabelText(/confirm/i), { target: { value: "different1" } });
    fireEvent.click(screen.getByRole("button", { name: /change password/i }));

    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/do not match/i));
    expect(global.fetch).not.toHaveBeenCalled();
  });

  test("explains a wrong current password", async () => {
    (global.fetch as jest.Mock).mockResolvedValueOnce({
      ok: false,
      status: 401,
      json: async () => ({ detail: { code: "wrong_current_password", message: "x" } }),
    });
    render(<ChangePasswordScreen />);
    fireEvent.change(screen.getByLabelText(/current/i), { target: { value: "wrong-pass" } });
    fireEvent.change(screen.getByLabelText("New password"), { target: { value: "brand-new-pass" } });
    fireEvent.change(screen.getByLabelText(/confirm/i), { target: { value: "brand-new-pass" } });
    fireEvent.click(screen.getByRole("button", { name: /change password/i }));

    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/current password is incorrect/i));
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  test("explains a lost connection", async () => {
    (global.fetch as jest.Mock).mockRejectedValueOnce(new TypeError("Failed to fetch"));
    render(<ChangePasswordScreen />);
    fireEvent.change(screen.getByLabelText(/current/i), { target: { value: "temp-pass" } });
    fireEvent.change(screen.getByLabelText("New password"), { target: { value: "brand-new-pass" } });
    fireEvent.change(screen.getByLabelText(/confirm/i), { target: { value: "brand-new-pass" } });
    fireEvent.click(screen.getByRole("button", { name: /change password/i }));

    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/no connection/i));
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  test("submits and redirects on success", async () => {
    (global.fetch as jest.Mock).mockResolvedValueOnce({ ok: true, json: async () => ({ ok: true }) });
    render(<ChangePasswordScreen />);
    fireEvent.change(screen.getByLabelText(/current/i), { target: { value: "temp-pass" } });
    fireEvent.change(screen.getByLabelText("New password"), { target: { value: "brand-new-pass" } });
    fireEvent.change(screen.getByLabelText(/confirm/i), { target: { value: "brand-new-pass" } });
    fireEvent.click(screen.getByRole("button", { name: /change password/i }));

    await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/"));
    expect(global.fetch).toHaveBeenCalledWith(
      "/api/auth/change-password",
      expect.objectContaining({ method: "POST" })
    );
  });
});
