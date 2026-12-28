import { useLayoutEffect } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { toast } from "sonner";
import { ActiveDocumentPaneSlot } from "@/components/workspace/ActiveDocumentPane";
import type { WorkspaceDocument } from "@/components/workspace/types";
import { ActiveDocumentProvider, useActiveDocument } from "@/context/ActiveDocumentContext";
import { testI18n } from "@/lib/testing/i18n";

jest.mock("sonner", () => ({ toast: { error: jest.fn(), success: jest.fn(), warning: jest.fn() } }));
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/components/workspace/utils", () => ({
  ...jest.requireActual("@/components/workspace/utils"),
  workspaceAuthHeaders: () => ({}),
}));

const { t } = testI18n.en;

/** A document server with versions, like the real one. `failSaves` answers every save with that status. */
let server: Record<string, { text: string; version: number }>;
let failSaves: number | null;

const reply = (status: number, body: unknown = {}) =>
  ({ ok: status < 400, status, json: async () => body }) as Response;

const readFile = (file: File) =>
  new Promise<string>((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.readAsText(file);
  });

beforeEach(() => {
  jest.clearAllMocks();
  localStorage.clear();
  failSaves = null;
  server = { a: { text: "text a", version: 1 }, b: { text: "text b", version: 1 } };
  global.fetch = jest.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
    const id = String(url).split("/documents/")[1];
    const doc = server[id];
    if (init?.method !== "PUT") {
      return doc ? reply(200, { content_text: doc.text, version: doc.version }) : reply(404);
    }
    if (failSaves) return reply(failSaves);
    const form = init.body as FormData;
    if (Number(form.get("expected_version")) !== doc.version) return reply(409);
    server[id] = { text: await readFile(form.get("file") as File), version: doc.version + 1 };
    return reply(200, { document: { version: server[id].version } });
  }) as jest.Mock;
});

const DOCUMENTS: WorkspaceDocument[] = ["a", "b"].map((id) => ({
  id,
  filename: `${id}.txt`,
  mime_type: "text/plain",
  size_bytes: 6,
  version: 1,
}));

let editor: ReturnType<typeof useActiveDocument>;
function Probe() {
  const current = useActiveDocument();
  useLayoutEffect(() => {
    editor = current;
  });
  return null;
}

type Props = { conversationId?: string | null; documents?: WorkspaceDocument[]; writebackSavedDocId?: string | null };
const tree = ({ conversationId = "c1", documents = DOCUMENTS, writebackSavedDocId = null }: Props) => (
  <ActiveDocumentProvider
    documents={documents}
    conversationId={conversationId}
    writebackSavedDocId={writebackSavedDocId}
  >
    <Probe />
    <ActiveDocumentPaneSlot />
  </ActiveDocumentProvider>
);
const open = (id: string) => act(async () => void (await editor.openEditor(id)));
const type = (text: string) => fireEvent.change(screen.getByRole("textbox"), { target: { value: text } });
const click = (name: string) => act(async () => void fireEvent.click(screen.getByRole("button", { name })));

test("opening another document saves the unsaved text of the first", async () => {
  render(tree({}));
  await open("a");
  type("my text");
  await open("b");
  expect(server.a.text).toBe("my text");
  expect(screen.getByRole("textbox")).toHaveValue("text b");
});

test("a failed save keeps the document open, whatever would have replaced it", async () => {
  const { rerender } = render(tree({}));
  await open("a");
  type("my text");
  failSaves = 500;

  await open("b");
  expect(screen.getByRole("textbox")).toHaveValue("my text");
  expect(screen.getByRole("alert")).toHaveTextContent(t("workspace.saveFailed"));

  await act(async () => rerender(tree({ conversationId: "c2" }))); // another chat
  await click(t("workspace.closeSplitView"));
  expect(screen.getByRole("textbox")).toHaveValue("my text");
  expect(JSON.parse(localStorage.getItem("workspace.activeDoc")!)).toEqual({ c1: "a", c2: "a" });

  failSaves = null;
  fireEvent.click(screen.getByRole("button", { name: new RegExp(t("workspace.saveChanges")) }));
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  expect(server.a.text).toBe("my text");
});

test("text that can't be saved can be given up on purpose", async () => {
  render(tree({}));
  await open("a");
  type("my text");
  failSaves = 404;
  await act(async () => void (await editor.flushSave()));
  await click(t("workspace.closeWithoutSaving"));
  expect(screen.queryByRole("textbox")).toBeNull();
});

describe("a newer version on the server", () => {
  const conflict = async () => {
    render(tree({}));
    await open("a");
    type("my text");
    server.a = { text: "their text", version: 5 };
    await act(async () => void expect(await editor.flushSave()).toBe(false));
    expect(screen.getByRole("textbox")).toHaveValue("my text");
    expect(screen.getByRole("alert")).toHaveTextContent(t("workspace.saveConflict"));
    expect(toast.error).not.toHaveBeenCalled(); // the notice says it already
    expect(server.a.text).toBe("their text");
  };

  test("the user can keep their own text", async () => {
    await conflict();
    // Until then nothing is saved over it.
    await act(async () => void expect(await editor.flushSave()).toBe(false));
    expect(server.a.version).toBe(5);
    expect(toast.error).toHaveBeenCalledTimes(1);

    await click(t("workspace.keepMyText"));
    await waitFor(() => expect(server.a).toEqual({ text: "my text", version: 6 }));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(editor.isDirty).toBe(false);
  });

  test("the user can take the new one", async () => {
    await conflict();
    await click(t("workspace.loadNewVersion"));
    expect(screen.getByRole("textbox")).toHaveValue("their text");
    expect(editor.isDirty).toBe(false);
  });

  test("the same text on both sides is no conflict", async () => {
    render(tree({}));
    await open("a");
    type("my text");
    server.a = { text: "my text", version: 5 };
    await act(async () => void expect(await editor.flushSave()).toBe(true));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(editor.isDirty).toBe(false);
  });

  test("the assistant's new version asks as well", async () => {
    const { rerender } = render(tree({}));
    await open("a");
    type("my text");
    server.a = { text: "assistant text", version: 2 };
    await act(async () => rerender(tree({ writebackSavedDocId: "a" })));
    expect(screen.getByRole("textbox")).toHaveValue("my text");
    expect(screen.getByRole("alert")).toHaveTextContent(t("workspace.saveConflict"));
    await click(t("workspace.loadNewVersion"));
    expect(screen.getByRole("textbox")).toHaveValue("assistant text");
  });
});

test("two saves in a row don't conflict with each other", async () => {
  render(tree({}));
  await open("a");
  type("one");
  await act(async () => {
    const first = editor.flushSave();
    editor.setEditorContent("two");
    const second = editor.flushSave();
    expect(await Promise.all([first, second])).toEqual([true, true]);
  });
  expect(server.a).toEqual({ text: "two", version: 3 });
  expect(toast.error).not.toHaveBeenCalled();
});

test("an emptied document can be saved with the button", async () => {
  render(tree({}));
  await open("a");
  type("");
  await click(`${t("workspace.saveChanges")} • ${t("workspace.unsavedChanges")}`);
  await waitFor(() => expect(server.a.text).toBe(""));
});

describe("leaving the chat page", () => {
  test("the open document is remembered, also while the list is still loading", async () => {
    const first = render(tree({}));
    await open("a");
    first.unmount();

    const { rerender } = render(tree({ documents: [] }));
    expect(screen.queryByRole("textbox")).toBeNull();
    await act(async () => rerender(tree({})));
    expect(await screen.findByRole("textbox")).toHaveValue("text a");
  });

  test("a closed document stays closed", async () => {
    const first = render(tree({}));
    await open("a");
    await click(t("workspace.closeSplitView"));
    first.unmount();
    await act(async () => void render(tree({})));
    expect(screen.queryByRole("textbox")).toBeNull();
  });

  test("unsaved text is saved, and comes back if that failed", async () => {
    const first = render(tree({}));
    await open("a");
    type("my text");
    first.unmount();
    const second = render(tree({}));
    expect(await screen.findByRole("textbox")).toHaveValue("my text");
    expect(server.a.text).toBe("my text");
    expect(editor.isDirty).toBe(false);

    type("more text");
    failSaves = 500;
    second.unmount();
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(t("workspace.saveFailed"), expect.anything()));
    render(tree({}));
    expect(await screen.findByRole("textbox")).toHaveValue("more text");
    expect(editor.isDirty).toBe(true);
    failSaves = null;
    await act(async () => void (await editor.flushSave()));
    expect(server.a.text).toBe("more text");
  });
});
