import { fireEvent, render, screen } from "@testing-library/react";
import { axe } from "jest-axe";
import type { ColumnDef } from "@tanstack/react-table";
import { DataTable, type DataTableFeatures } from "@/components/ui/data-table";

jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.de,
}));

type Row = { text: string };
const columns: ColumnDef<DataTableFeatures, Row>[] = [{ accessorKey: "text", header: "Text" }];
const rows = (count: number): Row[] => Array.from({ length: count }, (_, i) => ({ text: `Eintrag ${i + 1}.` }));
const table = (data: Row[]) => <DataTable columns={columns} data={data} searchColumn="text" pageSize={2} />;

describe("DataTable", () => {
  it("pages through all rows and stays on the page when a row changes", async () => {
    const { container, rerender } = render(table(rows(5)));
    expect(screen.getByText("Seite 1 von 3 (5 gesamt)")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Weiter" }));
    fireEvent.click(screen.getByRole("button", { name: "Weiter" }));
    expect(screen.getByText("Eintrag 5.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Weiter" })).toBeDisabled();

    rerender(table(rows(5).map((row) => ({ ...row }))));
    expect(screen.getByText("Seite 3 von 3 (5 gesamt)")).toBeInTheDocument();

    // deleting the only row of the last page shows the page before
    rerender(table(rows(4)));
    expect(screen.getByText("Seite 2 von 2 (4 gesamt)")).toBeInTheDocument();
    expect(screen.getByText("Eintrag 4.")).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("searches all pages and says when nothing matches", () => {
    render(table(rows(5)));
    fireEvent.click(screen.getByRole("button", { name: "Weiter" }));

    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "Eintrag 1" } });
    expect(screen.getByText("Eintrag 1.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Weiter" })).not.toBeInTheDocument();

    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "xyz" } });
    expect(screen.getByText("Keine Einträge entsprechen deinem Filter.")).toBeInTheDocument();
  });
});
