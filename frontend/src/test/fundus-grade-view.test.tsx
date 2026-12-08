import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { FundusGradeView } from "@/components/FundusGradeView";
import { SAMPLE_CASES } from "@/lib/dr-data";

function renderGradeView(props: { canGrade?: boolean; onSaveGrade?: () => void } = {}) {
  render(
    <FundusGradeView
      cases={SAMPLE_CASES.slice(0, 1)}
      selectedId="1001_left"
      clinicianName="Dr. Sandu"
      doctorId="DR-001"
      gradesByImage={{}}
      onSelectId={() => {}}
      onSaveGrade={props.onSaveGrade ?? vi.fn()}
      canGrade={props.canGrade ?? true}
    />,
  );
}

const follows = (a: Element, b: Element) =>
  Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);

describe("image quality and grading workflow", () => {
  it("numbers the steps in order: 3a quality, 3b ICDR grade, 3c lesions, 3d referral, 3e submit, 4 AI", () => {
    renderGradeView();

    const steps = [
      screen.getByRole("heading", { name: /Step 3a: Image quality/ }),
      screen.getByLabelText("Image quality"),
      screen.getByRole("heading", { name: /Step 3b: DR severity/ }),
      screen.getByRole("heading", { name: /Step 3c: Lesions/ }),
      screen.getByRole("heading", { name: /Step 3d: Referral/ }),
      screen.getByRole("checkbox", { name: "Referable DR (grade 2 or higher)" }),
      screen.getByRole("heading", { name: /Step 3e: Comment and submit/ }),
      screen.getByRole("button", { name: "Submit grade & reveal AI score" }),
      screen.getByRole("heading", { name: /Step 4: Compare with AI/ }),
    ];
    for (let i = 1; i < steps.length; i++) expect(follows(steps[i - 1]!, steps[i]!)).toBe(true);
  });

  it("cannot submit until the clinician's details are saved", () => {
    const onSave = vi.fn();
    renderGradeView({ canGrade: false, onSaveGrade: onSave });

    expect(screen.getByRole("status")).toHaveTextContent(/Save your name and doctor ID/);
    const submit = screen.getByRole("button", { name: "Submit grade & reveal AI score" });
    expect(submit).toBeDisabled();
    fireEvent.click(submit);
    expect(onSave).not.toHaveBeenCalled();
  });

  it("submits once the details are saved", () => {
    const onSave = vi.fn();
    renderGradeView({ onSaveGrade: onSave });
    fireEvent.click(screen.getByRole("radio", { name: /Moderate NPDR/ }));
    fireEvent.click(screen.getByRole("button", { name: "Submit grade & reveal AI score" }));
    expect(onSave).toHaveBeenCalledWith(expect.objectContaining({ grade: 2, referable: true, doctorId: "DR-001" }));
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
