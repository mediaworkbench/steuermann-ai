import { act, renderHook, waitFor } from "@testing-library/react";
import { useConversationAttachments } from "@/hooks/useConversationAttachments";
import { fetchConversationAttachments } from "@/lib/api";
import type { ConversationAttachment } from "@/lib/types";

jest.mock("sonner", () => ({ toast: { error: jest.fn(), success: jest.fn() } }));
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/lib/api", () => ({
  fetchConversationAttachments: jest.fn(),
  uploadConversationAttachment: jest.fn(),
  deleteConversationAttachment: jest.fn(),
}));

const mockList = fetchConversationAttachments as jest.MockedFunction<typeof fetchConversationAttachments>;

function file(id: string, conversationId: string): ConversationAttachment {
  return {
    id,
    conversation_id: conversationId,
    user_id: "u1",
    original_name: `${id}.txt`,
    mime_type: "text/plain",
    size_bytes: 1,
    status: "active",
    created_at: null,
    expires_at: null,
  };
}

test("a list read before the upload was stored does not drop the new file", async () => {
  let answer: (list: ConversationAttachment[]) => void = () => {};
  mockList.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
  const { result } = renderHook(() => useConversationAttachments("c1"));

  act(() => result.current.addAttachment(file("new", "c1")));
  await act(async () => answer([]));

  expect(result.current.attachments.map((a) => a.id)).toEqual(["new"]);
});

test("a file that is already in the list appears once", async () => {
  let answer: (list: ConversationAttachment[]) => void = () => {};
  mockList.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
  const { result } = renderHook(() => useConversationAttachments("c1"));

  act(() => result.current.addAttachment(file("new", "c1")));
  await act(async () => answer([file("old", "c1"), file("new", "c1")]));

  expect(result.current.attachments.map((a) => a.id)).toEqual(["old", "new"]);
});

test("files of another conversation are never shown", async () => {
  mockList.mockResolvedValueOnce([file("a", "c1")]).mockResolvedValueOnce([]);
  const { result, rerender } = renderHook(({ id }) => useConversationAttachments(id), {
    initialProps: { id: "c1" },
  });
  await waitFor(() => expect(result.current.attachments).toHaveLength(1));

  rerender({ id: "c2" });
  expect(result.current.attachments).toEqual([]);
  // An upload for the first chat finishes after the switch.
  await act(async () => result.current.addAttachment(file("late", "c1")));
  expect(result.current.attachments).toEqual([]);
});
