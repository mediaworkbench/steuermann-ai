import { act, renderHook } from "@testing-library/react";
import { useNextMessageDocuments } from "../useNextMessageDocuments";
import type { WorkspaceDocument } from "@/components/workspace/types";

const listed = (id: string, filename: string): WorkspaceDocument => ({
  id,
  filename,
  mime_type: "text/csv",
  size_bytes: 1,
  version: 1,
});

function setup() {
  const view = renderHook(({ documents }) => useNextMessageDocuments(documents), {
    initialProps: { documents: [] as WorkspaceDocument[] },
  });
  return { ...view, names: () => view.result.current.chosen.map((d) => d.filename) };
}

test("an uploaded file goes along once, and shows its current name", () => {
  const { result, rerender, names } = setup();
  act(() => {
    result.current.add({ id: "a", filename: "a.csv" });
    result.current.add({ id: "a", filename: "a.csv" });
  });
  expect(names()).toEqual(["a.csv"]);
  rerender({ documents: [listed("a", "orders.csv")] });
  expect(names()).toEqual(["orders.csv"]);
  act(() => result.current.clear());
  expect(names()).toEqual([]);
});

test("files of a refused message come back, others and deleted ones don't", () => {
  const { result, names } = setup();
  act(() => {
    result.current.add({ id: "a", filename: "a.csv" });
    result.current.add({ id: "b", filename: "b.csv" });
    result.current.clear();
    result.current.forget("b");
    result.current.add({ id: "c", filename: "c.csv" });
  });
  act(() => result.current.putBack(["a", "b", "open-in-editor"]));
  expect(names()).toEqual(["a.csv", "c.csv"]);
  act(() => result.current.remove("a"));
  expect(names()).toEqual(["c.csv"]);
  act(() => result.current.forget());
  act(() => result.current.putBack(["a", "c"]));
  expect(names()).toEqual([]);
});
