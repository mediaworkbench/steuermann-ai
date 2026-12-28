import { act, renderHook, waitFor } from "@testing-library/react";
import { useState } from "react";
import { ChatSessionProvider, useChatSession } from "@/context/ChatSessionContext";
import { fetchConversation } from "@/lib/api";

jest.mock("sonner", () => ({ toast: { error: jest.fn(), success: jest.fn() } }));
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/lib/api", () => ({ fetchConversation: jest.fn() }));

const mockRemove = jest.fn();
const mockCreate = jest.fn();
let mockInitialId: string | null = null;
const mockStable = { refresh: jest.fn(), rename: jest.fn(), setWorkspaceSidebarOpen: jest.fn() };

jest.mock("@/components/LayoutShell", () => ({
  useConversationContext: () => mockUseConversations(),
}));
function mockUseConversations() {
  // One provider uses this per test, so a plain state is enough.
  // eslint-disable-next-line react-hooks/rules-of-hooks
  const [activeId, setActiveId] = useState<string | null>(mockInitialId);
  return {
    ...mockStable,
    activeId,
    activeConversation: null,
    create: async (title: string) => {
      const conv = mockCreate(title);
      if (conv) setActiveId(conv.id);
      return conv;
    },
    remove: async (id: string, opts?: unknown) => {
      const ok = mockRemove(id, opts);
      if (ok) setActiveId((current) => (current === id ? null : current));
      return ok;
    },
  };
}

function answer(status: number) {
  global.fetch = jest.fn().mockResolvedValue({ ok: false, status, body: null, json: async () => ({}) });
}

beforeEach(() => {
  jest.clearAllMocks();
  mockInitialId = null;
  mockCreate.mockReturnValue({ id: "new" });
  mockRemove.mockReturnValue(true);
  answer(422);
});

test("a refused first message leaves no empty chat and gives the text back once", async () => {
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });

  await act(async () => result.current.sendMessage("Hello"));

  expect(mockRemove).toHaveBeenCalledWith("new", { silent: true });
  expect(result.current.messages).toEqual([]);
  expect(result.current.unsentMessage).toEqual({ text: "Hello", convId: null });
  act(() => {
    expect(result.current.takeUnsentMessage()).toBe("Hello");
    expect(result.current.takeUnsentMessage()).toBeNull();
  });
  expect(result.current.unsentMessage).toBeNull();
});

test("the text belongs to the chat when that chat could not be removed", async () => {
  mockRemove.mockReturnValue(false);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await act(async () => result.current.sendMessage("Hello"));
  expect(result.current.unsentMessage).toEqual({ text: "Hello", convId: "new" });
});

test("a chat that cannot be created gives the text back, too", async () => {
  mockCreate.mockReturnValue(null);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await act(async () => result.current.sendMessage("Hello"));
  expect(result.current.unsentMessage).toEqual({ text: "Hello", convId: null });
  expect(mockRemove).not.toHaveBeenCalled();
});

test("in an existing chat a refused edit or regeneration restores the conversation", async () => {
  mockInitialId = "c1";
  jest.mocked(fetchConversation).mockResolvedValue({
    conversation: { id: "c1", title: "Chat" },
    messages: [
      { id: 1, role: "user", content: "Question", created_at: "2026-12-28T10:00:00Z" },
      { id: 2, role: "assistant", content: "Answer", created_at: "2026-12-28T10:00:01Z" },
    ],
  } as unknown as Awaited<ReturnType<typeof fetchConversation>>);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.messages).toHaveLength(2));
  const contents = () => result.current.messages.map((m) => m.content);

  await act(async () => result.current.sendMessage("Question", { replaceFromIndex: 0 }));
  expect(contents()).toEqual(["Question", "Answer"]);
  expect(result.current.unsentMessage).toBeNull();

  await act(async () => result.current.sendMessage("Other question", { replaceFromIndex: 0 }));
  expect(contents()).toEqual(["Question", "Answer"]);
  expect(result.current.unsentMessage).toEqual({ text: "Other question", convId: "c1" });
  expect(mockRemove).not.toHaveBeenCalled();
});
