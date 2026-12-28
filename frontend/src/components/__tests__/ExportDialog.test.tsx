import { fireEvent, render, screen } from "@testing-library/react";
import { ExportDialog, exportFilename } from "@/components/ExportDialog";
import { exportConversation } from "@/lib/api";

jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/lib/api", () => ({ exportConversation: jest.fn() }));

describe("exportFilename", () => {
  it.each([
    ["Übersicht für März", "Übersicht für März.md"],
    ["Was ist 1/2? Und: a*b", "Was ist 1_2_ Und_ a_b.md"],
    ["..", "chat.md"],
    ["   ", "chat.md"],
  ])("turns %j into %j", (title, expected) => {
    expect(exportFilename(title, "md")).toBe(expected);
  });
});

test("a failed export says why", async () => {
  jest.mocked(exportConversation).mockRejectedValue(new TypeError("Failed to fetch"));
  render(<ExportDialog conversationId="c1" conversationTitle="Chat" onClose={jest.fn()} />);
  fireEvent.click(screen.getByRole("button", { name: "Export" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Export failed. No connection to the server.");
});
