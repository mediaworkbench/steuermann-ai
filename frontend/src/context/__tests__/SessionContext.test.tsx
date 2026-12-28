import { render, screen, waitFor, act } from "@testing-library/react";
import { SessionProvider, useSession } from "@/context/SessionContext";
import { apiFetch } from "@/lib/apiFetch";
import { hardNavigate } from "@/lib/navigation";

jest.mock("@/lib/navigation", () => ({ hardNavigate: jest.fn() }));
const mockNavigate = hardNavigate as jest.Mock;

let fetchMock: jest.Mock;

beforeEach(() => {
  jest.clearAllMocks();
  fetchMock = jest.fn();
  global.fetch = fetchMock;
  window.history.replaceState(null, "", "/");
});

afterEach(() => {
  delete (global as Record<string, unknown>).fetch;
});

function sessionResponse(body: Record<string, unknown>) {
  return { json: async () => body };
}

function Probe() {
  const { role, userId } = useSession();
  return <div data-testid="probe">{`${userId}:${role}`}</div>;
}

function renderWithProvider() {
  return render(
    <SessionProvider>
      <Probe />
    </SessionProvider>
  );
}

test("resolves identity + role from the session endpoint", async () => {
  fetchMock.mockResolvedValueOnce(
    sessionResponse({ enabled: true, user: { userId: "u1", username: "u1", role: "researcher" } })
  );
  renderWithProvider();
  await waitFor(() => expect(screen.getByTestId("probe")).toHaveTextContent("u1:researcher"));
});

test("refetches on tab focus and reflects a role change without reload", async () => {
  fetchMock
    .mockResolvedValueOnce(
      sessionResponse({ enabled: true, user: { userId: "u1", username: "u1", role: "administrator" } })
    )
    .mockResolvedValueOnce(
      sessionResponse({ enabled: true, user: { userId: "u1", username: "u1", role: "user" } })
    );
  renderWithProvider();
  await waitFor(() => expect(screen.getByTestId("probe")).toHaveTextContent("u1:administrator"));

  await act(async () => {
    document.dispatchEvent(new Event("visibilitychange"));
  });

  await waitFor(() => expect(screen.getByTestId("probe")).toHaveTextContent("u1:user"));
  expect(mockNavigate).not.toHaveBeenCalled();
});

test("logs out (redirects to /login) when a refetch shows the session was revoked", async () => {
  fetchMock
    .mockResolvedValueOnce(
      sessionResponse({ enabled: true, user: { userId: "u1", username: "u1", role: "administrator" } })
    )
    .mockResolvedValueOnce(sessionResponse({ enabled: true, user: null }));
  renderWithProvider();
  await waitFor(() => expect(screen.getByTestId("probe")).toHaveTextContent("u1:administrator"));

  await act(async () => {
    document.dispatchEvent(new Event("visibilitychange"));
  });

  await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/login"));
});

test("a 401 from the API leads to the login page when the session has ended", async () => {
  fetchMock.mockResolvedValueOnce(
    sessionResponse({ enabled: true, user: { userId: "u1", username: "u1", role: "user" } })
  );
  renderWithProvider();
  await waitFor(() => expect(screen.getByTestId("probe")).toHaveTextContent("u1:user"));

  window.history.replaceState(null, "", "/chats");
  fetchMock
    .mockResolvedValueOnce({ status: 401 })
    .mockResolvedValueOnce(sessionResponse({ enabled: true, user: null }));
  await act(async () => {
    await apiFetch("/api/proxy/api/conversations");
  });

  await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/login?next=%2Fchats"));
});

test("a 401 while the session is still valid does not log out", async () => {
  const valid = sessionResponse({ enabled: true, user: { userId: "u1", username: "u1", role: "user" } });
  fetchMock.mockResolvedValue(valid);
  renderWithProvider();
  await waitFor(() => expect(screen.getByTestId("probe")).toHaveTextContent("u1:user"));

  fetchMock.mockResolvedValueOnce({ status: 401 });
  await act(async () => {
    await apiFetch("/api/proxy/api/conversations");
  });

  expect(fetchMock).toHaveBeenLastCalledWith("/api/auth/session", { cache: "no-store" });
  expect(mockNavigate).not.toHaveBeenCalled();
});

test("a cached page opened after signing out goes to login without showing the app", async () => {
  window.history.replaceState(null, "", "/admin/users");
  fetchMock.mockResolvedValueOnce(sessionResponse({ enabled: true, user: null }));
  renderWithProvider();

  await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/login?next=%2Fadmin%2Fusers"));
  expect(screen.queryByTestId("probe")).not.toBeInTheDocument();
});

test("the login page itself never redirects", async () => {
  window.history.replaceState(null, "", "/login");
  fetchMock.mockResolvedValueOnce(sessionResponse({ enabled: true, user: null }));
  renderWithProvider();

  await waitFor(() => expect(screen.getByTestId("probe")).toBeInTheDocument());
  expect(mockNavigate).not.toHaveBeenCalled();
});
