import { act, renderHook, waitFor } from "@testing-library/react";
import { useState } from "react";
import { ChatSessionProvider, useChatSession } from "@/context/ChatSessionContext";
import { toast } from "sonner";
import { fetchConversation, loadConversation, loadEarlierMessages } from "@/lib/api";
import { RequestError } from "@/lib/requestErrors";

jest.mock("sonner", () => ({ toast: { error: jest.fn(), success: jest.fn(), info: jest.fn() } }));
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/lib/api", () => ({
  fetchConversation: jest.fn(),
  loadConversation: jest.fn(),
  loadEarlierMessages: jest.fn(),
}));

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

type Row = { id: number; role: "user" | "assistant"; content: string; metadata?: { turn_id: string } };
const QUESTION: Row = { id: 1, role: "user", content: "Question" };
const ANSWER: Row = { id: 2, role: "assistant", content: "Answer" };

/** What the server has stored for the open chat. */
function saved(...rows: Row[]) {
  const detail = {
    conversation: { id: "c1", title: "Chat" },
    messages: rows.map((r) => ({ created_at: "2026-12-28T10:00:00Z", metadata: {}, ...r })),
  } as unknown as Awaited<ReturnType<typeof loadConversation>>;
  jest.mocked(loadConversation).mockResolvedValue(detail);
  jest.mocked(fetchConversation).mockResolvedValue(detail);
}

/** The server accepts the message as this turn and answers it. */
function streamAnswer(turnId: string, text: string) {
  const body = `event: turn\ndata: {"turn_id":"${turnId}"}\n\nevent: token\ndata: {"delta":"${text}"}\n\ndata: [DONE]\n\n`;
  const read = jest
    .fn()
    .mockImplementationOnce(async () => {
      await new Promise((resolve) => setTimeout(resolve, 20)); // "streaming" gets rendered
      return { done: false, value: new TextEncoder().encode(body) };
    })
    .mockResolvedValue({ done: true });
  global.fetch = jest.fn().mockResolvedValue({
    ok: true,
    status: 200,
    body: { getReader: () => ({ read, cancel: async () => undefined }) },
  });
}

const sentBody = () => JSON.parse(jest.mocked(global.fetch).mock.calls[0][1]!.body as string);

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
  expect(result.current.unsentMessage).toEqual({ text: "Hello", documentIds: [], convId: null });
  act(() => {
    expect(result.current.takeUnsentMessage()?.text).toBe("Hello");
    expect(result.current.takeUnsentMessage()).toBeNull();
  });
  expect(result.current.unsentMessage).toBeNull();
});

test("the text belongs to the chat when that chat could not be removed", async () => {
  mockRemove.mockReturnValue(false);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await act(async () => result.current.sendMessage("Hello"));
  expect(result.current.unsentMessage).toEqual({ text: "Hello", documentIds: [], convId: "new" });
});

test("a chat that cannot be created gives the text back, too", async () => {
  mockCreate.mockReturnValue(null);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await act(async () => result.current.sendMessage("Hello"));
  expect(result.current.unsentMessage).toEqual({ text: "Hello", documentIds: [], convId: null });
  expect(mockRemove).not.toHaveBeenCalled();
});

test("in an existing chat a refused edit or regeneration restores the conversation", async () => {
  mockInitialId = "c1";
  saved(QUESTION, ANSWER);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.messages).toHaveLength(2));
  const contents = () => result.current.messages.map((m) => m.content);

  await act(async () => result.current.sendMessage("Question", { replaceFromIndex: 0 }));
  expect(contents()).toEqual(["Question", "Answer"]);
  expect(result.current.unsentMessage).toBeNull();

  await act(async () => result.current.sendMessage("Other question", { replaceFromIndex: 0 }));
  expect(contents()).toEqual(["Question", "Answer"]);
  expect(result.current.unsentMessage).toEqual({ text: "Other question", documentIds: [], convId: "c1" });
  expect(mockRemove).not.toHaveBeenCalled();
});

test("a refused message gives its documents back, a regenerated one only them", async () => {
  mockInitialId = "c1";
  saved(QUESTION, ANSWER);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.messages).toHaveLength(2));

  await act(async () => result.current.sendMessage("New", { documentIds: ["d1"] }));
  expect(result.current.unsentMessage).toEqual({ text: "New", documentIds: ["d1"], convId: "c1" });

  await act(async () => result.current.sendMessage("Question", { replaceFromIndex: 0, documentIds: ["d2"] }));
  expect(result.current.unsentMessage).toEqual({ text: "", documentIds: ["d2"], convId: "c1" });
});

test("a chat that could not be loaded says so and takes no message until it is there", async () => {
  mockInitialId = "c1";
  jest.mocked(loadConversation).mockRejectedValueOnce(new RequestError(500));
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.historyStatus).toBe("error"));

  await act(async () => result.current.sendMessage("Next question"));
  expect(global.fetch).not.toHaveBeenCalled();
  expect(result.current.messages).toEqual([]);
  expect(result.current.unsentMessage).toEqual({ text: "Next question", documentIds: [], convId: "c1" });

  saved(QUESTION, ANSWER);
  act(() => result.current.reloadHistory());
  await waitFor(() => expect(result.current.historyStatus).toBe("ready"));
  expect(result.current.messages).toHaveLength(2);
});

test("a finished turn gets its own saved ids, also when another tab added messages", async () => {
  mockInitialId = "c1";
  saved(QUESTION, ANSWER);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.messages).toHaveLength(2));

  saved(
    QUESTION,
    ANSWER,
    { id: 3, role: "user", content: "Other tab", metadata: { turn_id: "other" } },
    { id: 4, role: "assistant", content: "Other answer", metadata: { turn_id: "other" } },
    { id: 5, role: "user", content: "Mine", metadata: { turn_id: "mine" } },
    { id: 6, role: "assistant", content: "My answer", metadata: { turn_id: "mine" } },
  );
  streamAnswer("mine", "My answer");
  act(() => void result.current.sendMessage("Mine"));
  await waitFor(() => expect(result.current.messages).toHaveLength(6));
  expect(result.current.messages.map((m) => m.persistedId)).toEqual([1, 2, 3, 4, 5, 6]);

  streamAnswer("again", "Better answer");
  act(() => void result.current.sendMessage("Mine", { replaceFromIndex: 4 }));
  await waitFor(() => expect(result.current.messages.map((m) => m.content)).toContain("Better answer"));
  expect(sentBody().replace_from_message_id).toBe(5);
});

test("regenerating or editing never removes messages from another tab", async () => {
  mockInitialId = "c1";
  saved(QUESTION, ANSWER);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.messages).toHaveLength(2));

  saved(QUESTION, ANSWER, { id: 3, role: "user", content: "Other tab" });
  await act(async () => result.current.sendMessage("Edited", { replaceFromIndex: 0 }));

  expect(global.fetch).not.toHaveBeenCalled();
  expect(result.current.messages.map((m) => m.content)).toEqual(["Question", "Answer", "Other tab"]);
  expect(result.current.unsentMessage).toEqual({ text: "Edited", documentIds: [], convId: "c1" });
  expect(toast.info).toHaveBeenCalled();
});

test("nothing is replaced when the saved messages cannot be checked", async () => {
  mockInitialId = "c1";
  saved(QUESTION, ANSWER);
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.messages).toHaveLength(2));

  jest.mocked(loadConversation).mockRejectedValueOnce(new TypeError("offline"));
  await act(async () => result.current.sendMessage("Question", { replaceFromIndex: 0 }));
  expect(global.fetch).not.toHaveBeenCalled();
  expect(result.current.messages).toHaveLength(2);
  expect(toast.error).toHaveBeenCalled();
});

test("earlier messages of a long chat are put in front", async () => {
  mockInitialId = "c1";
  saved({ ...QUESTION, id: 11 }, { ...ANSWER, id: 12 });
  const detail = await loadConversation("c1");
  jest.mocked(loadConversation).mockResolvedValue({ ...detail, has_earlier: true });
  const { result } = renderHook(() => useChatSession(), { wrapper: ChatSessionProvider });
  await waitFor(() => expect(result.current.hasEarlier).toBe(true));

  jest.mocked(loadEarlierMessages).mockRejectedValueOnce(new RequestError(500));
  await act(async () => {
    await expect(result.current.loadEarlier()).rejects.toBeInstanceOf(RequestError);
  });
  expect(result.current.hasEarlier).toBe(true);

  jest.mocked(loadEarlierMessages).mockResolvedValueOnce({
    messages: [{ ...detail.messages[0], id: 9 }, { ...detail.messages[1], id: 10 }],
    has_earlier: false,
  });
  await act(async () => result.current.loadEarlier());
  expect(loadEarlierMessages).toHaveBeenLastCalledWith("c1", 11);
  expect(result.current.messages.map((m) => m.persistedId)).toEqual([9, 10, 11, 12]);
  expect(result.current.earlierCount).toBe(2);
  expect(result.current.hasEarlier).toBe(false);
});
