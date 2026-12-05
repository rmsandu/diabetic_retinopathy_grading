# Diabetic Retinopathy Grading Workbench

A clinician tool for viewing retinal photos, grading diabetic retinopathy, and comparing each grade with an AI grade that stays hidden until the clinician has submitted theirs.

## Core flow
```text
Upload fundus images -> Case list -> Viewer + grading panel -> Submit grade
   -> AI grade revealed -> Agreement shown -> Dashboard stats
```

## Features
1. **Sign-in**: clinician accounts with email and password, so each grade belongs to a named clinician.
2. **Image upload**: drag and drop one or many photos (JPG/PNG), with optional patient/eye label (left/right) and notes.
3. **Case list**: table of images with status (Not graded / Graded), the clinician's grade, and filters by status and grade.
4. **Image viewer**: large dark canvas with zoom, pan, brightness/contrast, a green-channel toggle (helps spot microaneurysms and haemorrhages), and reset.
5. **Grading panel** (international 5-level scale):
   - 0 No DR, 1 Mild NPDR, 2 Moderate NPDR, 3 Severe NPDR, 4 Proliferative DR
   - Checkboxes for findings: microaneurysms, haemorrhages, hard exudates, cotton wool spots, venous beading, IRMA, neovascularisation
   - Referable flag (auto-set for grade 2+), image quality (good / adequate / ungradable), free-text comment
6. **Blinded AI grade**: the AI grades each image in the background on upload, but its result is never shown or sent to the browser until that clinician submits their own grade. After submission, the panel reveals the AI grade, its confidence, its noted findings and a short rationale, with an agree / off-by-N badge.
7. **Dashboard**: number graded, exact agreement rate, agreement within one grade, weighted kappa, a 5x5 confusion matrix (clinician vs AI), and referable-DR agreement.
8. **Export**: download all grades as CSV.

## Visual direction
Clinical dark workspace: near-black viewer so images read accurately, slate panels, one teal accent, colour-coded grade chips (green to red), monospaced figures for stats.

## Technical details
- Lovable Cloud: tables `images`, `clinician_grades`, `ai_grades` (row-level security; `ai_grades` readable only by the server); private storage bucket for images.
- AI grading via Lovable AI Gateway vision model (default Gemini model), structured output {grade, confidence, findings[], rationale}; run in a server function at upload.
- Blinding enforced on the server: a server function returns the AI grade only if the requesting clinician already has a grade for that image.
- Kappa (quadratic weighted) and confusion matrix computed in a tested utility.
- Routes: `/login`, `/cases`, `/cases/$id`, `/dashboard`, `/upload`.

## Disclaimer
The AI grade is from a general-purpose vision model, not a validated medical device; shown as a research/comparison aid only.

## Optional ideas
- Plug in your own trained DR model through an API instead of the built-in AI.
- Multiple clinicians grading the same image with inter-grader agreement.
- Macular oedema grading.
