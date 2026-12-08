import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { FundusGradeView } from "@/components/FundusGradeView";
import { SAMPLE_CASES } from "@/lib/dr-data";

function renderGradeView() {
  render(
    <FundusGradeView
      cases={SAMPLE_CASES.slice(0, 1)}
      selectedId="1001_left"
      clinicianName="Dr. Sandu"
      doctorId="DR-001"
      gradesByImage={{}}
      onSelectId={() => {}}
      onSaveGrade={vi.fn()}
    />,
  );
}

describe("image quality and grading workflow", () => {
  it("places image quality before DR grading", () => {
    renderGradeView();

    const quality = screen.getByLabelText("Image quality");
    const grading = screen.getByRole("heading", { name: "Clinical DR Grading" });

    expect(quality.compareDocumentPosition(grading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("locks every grading option while the photograph is ungradable", () => {
    renderGradeView();

    fireEvent.change(screen.getByLabelText("Image quality"), {
      target: { value: "ungradable" },
    });

    expect(screen.getByLabelText("Image quality")).toBeEnabled();
    expect(screen.getByRole("checkbox", { name: "Referable DR (grade 2 or higher)" })).toBeDisabled();
    for (const radio of screen.getAllByRole("radio")) {
      expect(radio).toBeDisabled();
    }
    expect(screen.getByRole("checkbox", { name: "Microaneurysms" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Select all" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Deselect all" })).toBeDisabled();
    expect(screen.getByLabelText("Clinical comment")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reset" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Save ungradable assessment" })).toBeEnabled();

    fireEvent.change(screen.getByLabelText("Image quality"), {
      target: { value: "good" },
    });

    expect(screen.getAllByRole("radio")[0]).toBeEnabled();
    expect(screen.getByRole("checkbox", { name: "Microaneurysms" })).toBeEnabled();
    expect(screen.getByLabelText("Clinical comment")).toBeEnabled();
  });
});
