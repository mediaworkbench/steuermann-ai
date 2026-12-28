import { copyText } from "@/lib/clipboard";

function setClipboard(value: unknown) {
  Object.defineProperty(navigator, "clipboard", { configurable: true, value });
}

const execCommand = jest.fn();

beforeEach(() => {
  execCommand.mockReset();
  document.execCommand = execCommand;
  document.body.innerHTML = '<div id="dialog"><button>Copy</button></div>';
  document.querySelector("button")!.focus();
});

test("uses the browser's clipboard", async () => {
  const writeText = jest.fn().mockResolvedValue(undefined);
  setClipboard({ writeText });
  expect(await copyText("a")).toBe(true);
  expect(writeText).toHaveBeenCalledWith("a");
  expect(execCommand).not.toHaveBeenCalled();
});

test.each([
  ["missing (plain http)", undefined],
  ["not allowed", { writeText: jest.fn().mockRejectedValue(new Error("denied")) }],
])("copies the selected text when the clipboard is %s", async (_name, clipboard) => {
  setClipboard(clipboard);
  let selected = "";
  let parent = "";
  execCommand.mockImplementation(() => {
    const field = document.activeElement as HTMLTextAreaElement;
    selected = field.value;
    parent = field.parentElement!.id;
    return true;
  });
  expect(await copyText("secret")).toBe(true);
  expect(selected).toBe("secret");
  expect(parent).toBe("dialog"); // inside the open dialog, which keeps the focus to itself
  expect(document.querySelector("textarea")).toBeNull();
  expect(document.activeElement).toBe(document.querySelector("button"));
});

test("says when nothing was copied", async () => {
  setClipboard(undefined);
  execCommand.mockReturnValue(false);
  expect(await copyText("a")).toBe(false);
});
