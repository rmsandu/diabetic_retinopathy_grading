# Deploying the DR grading workbench with IDRiD, Cloud Run model and Google sign-in

## Overview
```text
Clinician (browser) --Google sign-in--> Lovable web app (published)
                                   |-- Lovable Cloud database (cases, grades, AI scores, true labels)
                                   |-- Lovable Cloud private storage (IDRiD images)
                                   '-- server function --token--> Cloud Run: Swin V2 FastAPI/ONNX
```

## 1. Images: IDRiD in private cloud storage
- Upload the IDRiD "Disease Grading" images (413 training + 103 test) to a private storage bucket `fundus-images`.
- Clinicians who are signed in see images through short-lived links. Nothing is public.
- IDRiD has no patient ID, eye or age. The table shows image ID and dataset split, and those three columns become optional. Filters adapt to match.

## 2. True labels: stored, never shown to graders
- Import the IDRiD label CSV (retinopathy grade 0–4, macular edema risk 0–2) into a `ground_truth` table.
- Clinicians can't read it. Only admins see it on the dashboard (clinician vs truth, AI vs truth).

## 3. Database (Lovable Cloud)
- `cases`: image_id, split, storage path, optional patient_id/eye/age.
- `grades`: per clinician per image, with quality first, grade, lesions, referable flag and comment. An ungradable image stores no grade.
- `grade_modifications`: append-only audit trail (doctor ID, UTC timestamp, full snapshot).
- `ai_scores`: grade, confidence, model version. A clinician can read a score only after saving their own grade for that image.
- `profiles` (name, doctor ID) and `user_roles` (clinician, admin).
- The current browser-only storage is replaced by these tables.

## 4. Model: Swin V2 on Cloud Run
- Export the model to ONNX and serve it with FastAPI + onnxruntime (CPU) in the Dockerfile already in the package's `model_service/`. Endpoint: `POST /predict` returns grade, confidence and model version.
- Deploy to Cloud Run with min instances 0, 2 vCPU / 4 GB and a bearer token required.
- Scores are computed in advance: an admin "Score all images" action, or a one-off script, fills `ai_scores` before grading starts. The clinician never waits for the model, and blinding stays simple.
- The Cloud Run URL and token are stored as project secrets (`MODEL_API_URL`, `MODEL_API_TOKEN`).

## 5. Sign-in: Google
- One-click "Continue with Google" on a sign-in page. Every grading page requires sign-in.
- On first sign-in, a profile is created and the clinician confirms their doctor ID once. After that it's filled in automatically on every save.
- Admin role assigned to you. Optional: allow only invited emails or one hospital domain.

## 6. Publish
- Publish the web app from Lovable; a custom domain is optional.
- Database changes and uploads apply immediately. App changes go live at each publish.

## Build order
1. Turn on Lovable Cloud and create the tables, roles and access rules.
2. Add Google sign-in, the profile/doctor ID step and route protection.
3. Create the storage bucket and import the IDRiD images and label CSV (you upload them).
4. Switch the app from sample data to the database.
5. You deploy the Cloud Run model, add its URL and token, then run batch scoring.
6. Add admin ground-truth metrics, then test as clinician and admin, then publish.

## What you'll need to provide
- IDRiD images and grading CSV.
- The ONNX model file, preprocessing details (input size, normalisation) and class order. Then the Cloud Run URL and token.

## Technical details
- Blinding and truth hiding are enforced by row-level security, not just the UI: `ai_scores` SELECT requires an existing `grades` row for (auth.uid(), image_id); `ground_truth` SELECT requires `has_role(auth.uid(),'admin')`.
- Model calls go through a server function using a service client after an admin role check; the token never reaches the browser.
- Signed image URLs come from a server function, with a 1-hour expiry.
- Cloud Run: `gcloud run deploy --no-allow-unauthenticated` isn't used. The token is checked in FastAPI, so the app can call it without GCP credentials.

## Optional ideas
- Restrict sign-in to an email domain allowlist.
- A second-reader / adjudication workflow for disagreements.
