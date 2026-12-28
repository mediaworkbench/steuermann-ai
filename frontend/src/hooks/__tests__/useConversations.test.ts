import { act, renderHook, waitFor } from "@testing-library/react";
import { toast } from "sonner";
import { useConversations } from "@/hooks/useConversations";

jest.mock("sonner", () => ({ toast: { error: jest.fn(), success: jest.fn() } }));
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));

const conv = (id: string) => ({ id, title: id, pinned: false });
let failing: Record<string, number>;

beforeEach(() => {
  jest.clearAllMocks();
  jest.spyOn(console, "error").mockImplementation(() => undefined);
  failing = {};
  global.fetch = jest.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
    const id = String(url).split("/conversations")[1].split("?")[0].slice(1);
    const status = failing[id || "list"] ?? 200;
    const body = id
      ? { ...conv(id), ...JSON.parse((init?.body as string) ?? "{}") }
      : { conversations: ["a", "b", "c"].map(conv), total: 3 };
    return { ok: status < 400, status, json: async () => (status < 400 ? body : {}) } as Response;
  });
});

async function loaded() {
  const { result } = renderHook(() => useConversations());
  await waitFor(() => expect(result.current.listStatus).toBe("ready"));
  return result;
}
const shown = (result: { current: ReturnType<typeof useConversations> }) =>
  result.current.conversations.map((c) => c.id);

test("a bulk deletion counts and removes only what the server deleted", async () => {
  const result = await loaded();
  failing = { b: 500, c: 404 };
  let done: string[] = [];
  await act(async () => void (done = await result.current.bulkDelete(["a", "b", "c"])));
  expect(done).toEqual(["a", "c"]); // already gone counts as deleted
  expect(shown(result)).toEqual(["b"]);
  expect(toast.success).toHaveBeenCalledWith("Deleted 2 conversations");
  expect(toast.error).toHaveBeenCalledWith("Conversations not deleted: 1", expect.anything());
});

test("nothing is reported as done when every request fails", async () => {
  const result = await loaded();
  failing = { a: 500, b: 500 };
  await act(async () => void (await result.current.bulkDelete(["a", "b"])));
  await act(async () => void (await result.current.bulkPin(["a", "b"], true)));
  expect(shown(result)).toEqual(["a", "b", "c"]);
  expect(result.current.conversations.some((c) => c.pinned)).toBe(false);
  expect(toast.success).not.toHaveBeenCalled();
  expect(toast.error).toHaveBeenCalledTimes(2);
});

test("a failed rename is reported, the automatic one stays quiet", async () => {
  const result = await loaded();
  failing = { a: 500 };
  await act(async () => void (await result.current.rename("a", "New", false)));
  expect(toast.error).not.toHaveBeenCalled();
  await act(async () => void (await result.current.rename("a", "New")));
  expect(toast.error).toHaveBeenCalledTimes(1);
});

test("a rename by the user locks the title", async () => {
  const result = await loaded();
  await act(async () => void (await result.current.rename("a", "Mine")));
  const [, init] = jest.mocked(global.fetch).mock.lastCall!;
  expect(JSON.parse(init!.body as string)).toEqual({ title: "Mine", title_manual: true });
});

test("a list that could not be loaded is not an empty list", async () => {
  failing = { list: 503 };
  const { result } = renderHook(() => useConversations());
  await waitFor(() => expect(result.current.listStatus).toBe("error"));
  failing = {};
  await act(async () => result.current.refresh());
  expect(result.current.listStatus).toBe("ready");
  expect(shown(result)).toEqual(["a", "b", "c"]);
});

test("after a data reset the open chat is left and the list is what the server has", async () => {
  const result = await loaded();
  act(() => result.current.setActiveId("a"));
  const { revision } = result.current;
  jest.mocked(global.fetch).mockResolvedValue({
    ok: true, status: 200, json: async () => ({ conversations: [], total: 0 }),
  } as Response);
  await act(async () => void (await result.current.reloadAfterReset()));
  expect(shown(result)).toEqual([]);
  expect(result.current.activeId).toBeNull();
  expect(result.current.revision).toBeGreaterThan(revision);
});
