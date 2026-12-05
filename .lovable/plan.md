# DR Grading Workbench — Streamlit source package

The live preview here can't run a Streamlit app. Instead I'll write the full Streamlit (Python) project and give it to you as a downloadable zip. You run it on your own computer or deploy it to Google Cloud.

## What the app does
1. **Image list**: a simple table with image ID, patient ID, eye (left/right) and age, loaded from the open dataset's label file.
2. **Filters** in the sidebar: eye, age range, patient ID search, grading status (graded / not graded), clinician grade, AI grade, agreement (agree / disagree).
3. **Viewer**: large image with zoom, brightness/contrast and a green-channel toggle.
4. **Grading form** (5-level international scale, 0 No DR to 4 Proliferative DR): checkboxes for lesions, image quality, referable flag set automatically for grade 2 and up, comment.
5. **Blinded AI score**: your model's grade is hidden until the clinician saves their own grade, then shown with its confidence and an agree / off-by-N badge.
6. **Dashboard**: exact agreement, agreement within one grade, quadratic weighted kappa, clinician-vs-AI confusion matrix, referable-DR agreement.
7. **CSV export** of all grades.
8. **Clinician name** entered at start, so each grade is tied to a clinician.

## Your model
Your model runs as its own small web service on Google Cloud Run. The package includes `model_service/` (a FastAPI wrapper with a Dockerfile). You put your saved model file in it and fill in one function, `predict(image) -> (grade, confidence)`. The README gives the deploy commands. The Streamlit app sends each image to the service's web address, which you set in the settings, and saves the score. That score stays hidden until the clinician has saved their own grade for that image. Importing scores from a CSV is also supported as a backup.

## Storage
SQLite by default (`dr_grading.db`), with tables `images`, `clinician_grades` and `ai_grades`. Images are read from a local folder. There's a setting to read images from a Google Cloud Storage bucket instead.

## Deliverable
```text
dr_streamlit/
  app.py              main page: list + filters
  pages/1_Grade.py    viewer + grading
  pages/2_Dashboard.py
  db.py               SQLite schema and queries
  model_client.py     calls your Cloud Run model service
  model_service/      main.py, Dockerfile, requirements.txt (your model goes here)
  metrics.py          kappa, confusion matrix (with tests)
  load_dataset.py     imports the dataset's label CSV
  requirements.txt
  README.md           setup, dataset download, Cloud Run deploy steps
```
Dataset: ODIR-5K. Its label file gives patient ID, age and left/right images; each eye becomes its own row. I'll check it by running the app headless here with a few sample images and a dummy model, then put the zip in your Files.

## Technical details
- Streamlit ≥1.35, pandas, Pillow, scikit-learn (kappa), plotly (matrix), sqlite3 from the standard library; google-cloud-storage is optional.
- Blinding is enforced in `db.py`: the AI grade query returns nothing unless that clinician has a saved grade for the image.
- pytest for `metrics.py`.
