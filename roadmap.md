# Roadmap

- [x] Build core Streamlit modules (`db.py`, `metrics.py`, `storage.py`, `model_client.py`, `load_dataset.py`)
- [x] Build Streamlit UI pages (`app.py`, `pages/1_Grade.py`, `pages/2_Dashboard.py`), `model_service/`, `tests/`, `requirements.txt`, and `README.md`
- [x] Verify Streamlit package with `pytest`, live FastAPI dummy model service, and headless Streamlit check
- [x] Assemble clean ZIP deliverable in `/mnt/documents/dr-grading-workbench-streamlit.zip`
- [x] Build interactive UI preview in Lovable (`/`) matching the Streamlit clinical dark workbench so user can preview and interact with it live
- [x] Verify Lovable preview in browser and commit changes

- [x] Add full-screen fundus viewing with mobile-compatible controls and verify desktop/mobile interactions
- [x] Add grading form Reset button, Observed lesions Select all / Deselect all controls, and Doctor ID + timestamp audit trail for every saved modification
- [x] Put image quality before DR grading, lock grading options for ungradable images, and make referable status prominent
