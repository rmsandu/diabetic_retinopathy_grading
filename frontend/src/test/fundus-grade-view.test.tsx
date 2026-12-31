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
    expect(onSave).toHaveBeenCalledWith(
      expect.objectContaining({ grade: 2, referable: true, doctorId: "DR-001" }),
    );
  });

  it("locks every grading option while the photograph is ungradable", () => {
    renderGradeView();

    fireEvent.change(screen.getByLabelText("Image quality"), {
      target: { value: "ungradable" },
    });

    expect(screen.getByLabelText("Image quality")).toBeEnabled();
    expect(
      screen.getByRole("checkbox", { name: "Referable DR (grade 2 or higher)" }),
    ).toBeDisabled();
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

describe("collapsible grading form", () => {
  const GRADED = {
    imageId: "1001_left",
    doctorId: "DR-001",
    clinicianName: "Dr. Sandu",
    grade: 2 as const,
    lesions: [],
    imageQuality: "good" as const,
    referable: true,
    comment: "",
    gradedAt: "2026-12-08T10:00:00Z",
    modifications: [],
  };

  it("never shows a check mark on 'Grade the photo', only the step number", () => {
    render(
      <FundusGradeView
        cases={SAMPLE_CASES.slice(0, 1)}
        selectedId="1001_left"
        clinicianName="Dr. Sandu"
        doctorId="DR-001"
        gradesByImage={{ "1001_left": GRADED }}
        onSelectId={() => {}}
        onSaveGrade={vi.fn()}
      />,
    );
    const heading = screen.getByRole("heading", { name: /Step 3: Grade the photo/ });
    expect(heading.parentElement!.parentElement!.firstElementChild).toHaveTextContent("3");
  });

  it("starts collapsed on a graded photo with a summary, and the user can open and close it", () => {
    render(
      <FundusGradeView
        cases={SAMPLE_CASES.slice(0, 1)}
        selectedId="1001_left"
        clinicianName="Dr. Sandu"
        doctorId="DR-001"
        gradesByImage={{ "1001_left": GRADED }}
        onSelectId={() => {}}
        onSaveGrade={vi.fn()}
      />,
    );
    expect(screen.getByTestId("grade-summary")).toHaveTextContent("Grade 2");
    expect(screen.queryByLabelText("Image quality")).not.toBeVisible();
    expect(screen.getByRole("heading", { name: /Step 4: Compare with AI/ })).toBeInTheDocument();

    const toggle = screen.getByRole("button", { name: /Edit grade/ });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);
    expect(screen.getByLabelText("Image quality")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: /Hide form/ }));
    expect(screen.queryByLabelText("Image quality")).not.toBeVisible();
  });

  it("collapses the form after submit so the AI result is next to the grade", () => {
    const onSave = vi.fn();
    renderGradeView({ onSaveGrade: onSave });
    const toggle = screen.getByRole("button", { name: /Hide form/ });
    expect(toggle).toHaveAttribute("aria-expanded", "true");

    fireEvent.click(screen.getByRole("radio", { name: /Moderate NPDR/ }));
    fireEvent.click(screen.getByRole("button", { name: "Submit grade & reveal AI score" }));
    expect(onSave).toHaveBeenCalled();
    expect(screen.getByLabelText("Image quality")).not.toBeVisible();
    expect(toggle).toHaveAttribute("aria-expanded", "false");
  });
});
