import { act, renderHook, waitFor } from "@testing-library/react";
import { useConversationAttachments } from "@/hooks/useConversationAttachments";
import { toast } from "sonner";
import {
  deleteConversationAttachment,
  fetchConversationAttachments,
  uploadConversationAttachment,
} from "@/lib/api";
import { RequestError } from "@/lib/requestErrors";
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

test("a refused upload says why and removes the chat made for it", async () => {
  jest
    .mocked(uploadConversationAttachment)
    .mockRejectedValue(new RequestError(413, "File too large", "file_too_large", { max_bytes: 10485760 }));
  mockList.mockResolvedValue([]);
  const discardConversation = jest.fn();
  const upload = async (activeId: string | null) => {
    const { result } = renderHook(() => useConversationAttachments(activeId));
    const event = { target: { files: [new File(["x"], "big.txt")], value: "big.txt" } };
    await act(async () =>
      result.current.handleAttachmentUpload(event as unknown as React.ChangeEvent<HTMLInputElement>, {
        loading: false,
        ensureConversation: async () => activeId ?? "new",
        discardConversation,
      }),
    );
  };

  await upload(null);
  expect(toast.error).toHaveBeenCalledWith("Attachment upload failed", {
    description: "The file is too large. The limit is 10 MB.",
  });
  expect(discardConversation).toHaveBeenCalledWith("new");

  // A chat the user already had stays.
  discardConversation.mockClear();
  await upload("c1");
  expect(discardConversation).not.toHaveBeenCalled();
});

test("a list that could not be loaded is reported and can be loaded again", async () => {
  mockList.mockRejectedValueOnce(new RequestError(500)).mockResolvedValueOnce([file("a", "c1")]);
  const { result } = renderHook(() => useConversationAttachments("c1"));
  expect(result.current.attachmentsStatus).toBe("loading");
  await waitFor(() => expect(result.current.attachmentsStatus).toBe("error"));

  act(() => result.current.reloadAttachments());
  await waitFor(() => expect(result.current.attachmentsStatus).toBe("ready"));
  expect(result.current.attachments.map((a) => a.id)).toEqual(["a"]);
});

test("without a chat there is nothing to wait for", () => {
  const { result } = renderHook(() => useConversationAttachments(null));
  expect(result.current.attachmentsStatus).toBe("ready");
});

test("a file that could not be removed stays, with the reason", async () => {
  mockList.mockResolvedValueOnce([file("a", "c1")]);
  jest.mocked(deleteConversationAttachment).mockRejectedValueOnce(new TypeError("Failed to fetch"));
  const { result } = renderHook(() => useConversationAttachments("c1"));
  await waitFor(() => expect(result.current.attachments).toHaveLength(1));

  await act(async () => result.current.handleAttachmentDelete("a"));
  expect(result.current.attachments).toHaveLength(1);
  expect(toast.error).toHaveBeenCalledWith("Attachment delete failed", {
    description: expect.stringContaining("No connection"),
  });
});
