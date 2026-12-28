import { exportFilename } from "@/components/ExportDialog";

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
