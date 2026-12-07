# Cloud demo: one link for the doctors (Google Cloud, Google sign-in)

Goal for 9 Dec: doctors open one HTTPS link, click "Sign in with Google", and grade IDRiD images.
No Lovable: the React UI from `retina-review` is built by us and served by our own container.
The Mac stack (`docs/local_stack_guide.md`) stays as the offline fallback and uses the same code.

```
SHIP  your Mac --gcloud builds submit--> Cloud Build --> Artifact Registry --> Cloud Run
RUN   browser --HTTPS--> Cloud Run "dr-workbench" (FastAPI + web UI + model, own service account)
                           |--> Cloud SQL for PostgreSQL 16   cases, grades, edit history, AI scores
                           |--> Cloud Storage bucket          fundus images (mounted at /data/images)
                           |--> Secret Manager                database URL, token signing key
                           '--> Google sign-in                ID token verified by the API
```

Same shape as the usual Cloud Run blueprint: Firestore becomes Cloud SQL (we want SQL), and the
LLM API becomes our own model inside the container.

## 0. What you need (once)

- A Google Cloud project with billing, and the gcloud CLI on the Mac: `gcloud auth login`.
- On the Mac: this repo with `models/clean_v1_A_ce_512/` copied from the 4090 (with
  `model.safetensors`), the IDRiD download in `data/idrid/`, the `retina-review` repo next to this
  one (branch `claude/own-sql-backend`), and [bun](https://bun.sh) to build the UI.

## 1. Google sign-in client (console, 3 minutes)

1. Google Cloud console → **APIs & Services → OAuth consent screen** (now called *Google Auth
   Platform*): app name "DR grading workbench", user type **External**, your email as support
   and developer contact. While the app is in *Testing*, add the doctors' Gmail addresses as
   **test users** (or publish it; the button only asks for name and email).
2. **Credentials → Create credentials → OAuth client ID → Web application.**
   Authorized JavaScript origins: `http://localhost:8080` for now (the Cloud Run URL is added in
   step 3). No redirect URIs are needed.
3. Copy the **Client ID** (`....apps.googleusercontent.com`). It is not a secret.

## 2. Deploy (one script, ~15 minutes the first time, mostly Cloud SQL creation)

```bash
cd ~/develop/retina_DR
bash deploy/build_web.sh ../retina-review          # UI -> ./web

export PROJECT_ID=your-project-id
export GOOGLE_CLIENT_ID=1234-abc.apps.googleusercontent.com
export ADMIN_EMAILS=you@gmail.com                   # admins (comma-separated)
export ALLOWED_EMAILS=doc1@gmail.com,doc2@gmail.com  # optional: who may sign in at all
# export ALLOWED_DOMAINS=hospital.ch                 # optional, instead of / besides the list
bash deploy/gcp_deploy.sh
```

The script is safe to re-run (it reuses what exists; every run deploys a new revision). It creates:
service account `dr-workbench`, private bucket `PROJECT_ID-dr-images`, Cloud SQL instance `dr-pg`
(PostgreSQL 16, smallest shared-core tier `db-f1-micro`), secrets `dr-database-url` and
`dr-secret-key`, Artifact Registry repo `dr`, Cloud Run service `dr-workbench` (region
`europe-west6`, Zurich; change with `REGION=`) and Cloud Run job `dr-import`. It ends by printing
the service URL.

## 3. Add the service URL to the sign-in client

Console → Credentials → your OAuth client → add the printed URL (e.g.
`https://dr-workbench-xxxxx.europe-west6.run.app`) to **Authorized JavaScript origins**. It can
take a few minutes before the Google button works there.

## 4. Load IDRiD

```bash
PROJECT_ID=your-project-id bash deploy/gcp_import.sh data/idrid
```

This uploads the original IDRiD folder to the bucket and runs the import job: the same validated
import as on the Mac (510 unique photos, synthetic patient ID/age flagged, labels, AI scores on CPU).
**Check the agreement it prints** in the job log (the script shows the command): it should be close
to the offline numbers (QWK 0.815, referable sens/spec 0.898/0.943 on all 516). A large gap means
something is wrong; don't show the demo until it matches.

## 5. Accounts

- Open the URL and sign in with Google using an `ADMIN_EMAILS` address → you are admin.
- Doctors sign in with Google and become clinicians automatically. If `ALLOWED_EMAILS` /
  `ALLOWED_DOMAINS` is set, anyone else gets "not on the list of demo users". If both are empty,
  **any Google account can sign in** (IDRiD is public data, but grades would be mixed with strangers').
- Email + password stays as a fallback (link under the Google button) for accounts you create
  yourself; there is no public sign-up in the cloud (`ALLOW_SIGNUP=0`).
- To change the lists later: `gcloud run services update dr-workbench --region europe-west6
  --update-env-vars '^;^ALLOWED_EMAILS=a@gmail.com,b@gmail.com'`.

## 6. Demo day

- Avoid a cold start (model load, several seconds) while you present:
  `gcloud run services update dr-workbench --region europe-west6 --min-instances 1`.
  Set it back to `0` afterwards (an always-on instance is billed all the time).
- Fallback if the network or Google fails: the Mac stack at http://localhost:8080 with email +
  password (`docs/local_stack_guide.md`).
- SQL access to the cloud data: `gcloud sql connect dr-pg --user dr --database dr` (the password
  is inside secret `dr-database-url`), or export with `gcloud sql export sql`.

## 7. Cost and clean-up

What costs money: Cloud SQL runs 24/7 while it exists (the biggest item for a demo), Cloud Run
only while it handles requests (unless `--min-instances 1`), plus small amounts for storage,
Artifact Registry and Cloud Build. Check current prices in the
[Google Cloud pricing calculator](https://cloud.google.com/products/calculator); I have not
put numbers here because they change. After the demo, delete everything:

```bash
PROJECT_ID=your-project-id bash deploy/gcp_teardown.sh
```

## 8. Security notes (demo vs. hospital)

- Images are in a private bucket and reach the browser only through signed links that expire.
- Sign-in: Google ID token checked by the API (signature, expiry, audience = your client ID,
  verified email, allow-list). The API then issues its own 12-hour token.
- AI blinding, admin-only ground truth and the append-only edit history are enforced in the API
  (tests in `tests/test_data_api.py`).
- Not for real patient data as is: a hospital deployment needs the hospital's SSO, network
  restrictions, a data-processing agreement for the cloud region, backups and audit retention.

## 9. What was tested (7 Dec)

Tested here: the backend tests (Google sign-in with a mocked token, UI serving), and the one-URL
app in a headless browser (Google button renders, email fallback, workbench, signed images over
`https`). **Not tested:** any real Google Cloud resource or a real Google sign-in (that needs your
project and OAuth client), and the real model weights. The scripts' gcloud flags were checked
against the gcloud CLI help, not by running them.
