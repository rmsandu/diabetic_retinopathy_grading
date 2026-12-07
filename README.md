# AI Assisted Workflow for Retina Diseases

build an app for visualization and classification of diabetic retinopathy grades on eye fundus photography images. the app is intended for clinicians to analyze the images and give them a DR score agaisnt a blinded AI classification model score

This project was built with [Lovable](https://lovable.dev).

**Live app**: https://retina-review.lovable.app

## Backend: own SQL database (not Lovable Cloud)

Data, login, images and the model now come from the FastAPI + PostgreSQL backend in
[rmsandu/diabetic_retinopathy_grading](https://github.com/rmsandu/diabetic_retinopathy_grading)
(`docs/local_stack_guide.md`). It runs on a laptop, a hospital server or the cloud.

```sh
# backend running on http://localhost:8080 (docker compose up, see the guide)
bun install
VITE_API_URL=http://localhost:8080 bunx vite dev --port 5173   # 8080 is taken by the API
```

Sign in with email + password; the first account created becomes admin. All backend calls go
through `src/lib/api-client.ts` and `src/lib/workbench-data.ts`.

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/dd393f57-a7cf-4e9d-b856-5ebaf5eba0a8).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
