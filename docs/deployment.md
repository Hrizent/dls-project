# Deployment guide

## Required weights

Place trained weights here before running predictions:

- `artifacts/weights/visdrone-fast.pt`
- `artifacts/weights/visdrone-accurate.pt`
- `artifacts/weights/visdrone-extreme.pt`

## Supabase setup

1. Create a Supabase project.
2. Enable email/password auth in Supabase Auth.
3. Run `sql/supabase_prediction_history.sql` in the Supabase SQL editor.
4. Copy these values from your Supabase project:
   - project URL
   - anon/public key
   - service role key
   - JWT secret

## Environment variables

Set these for local backend/frontend runs:

```bash
VISDRONE_MVP_BACKEND_HOST=127.0.0.1
VISDRONE_MVP_BACKEND_PORT=8000
VISDRONE_MVP_FRONTEND_BACKEND_URL=http://127.0.0.1:8000
VISDRONE_MVP_MODEL_MANIFEST_PATH=configs/models.yaml
VISDRONE_MVP_SUPABASE_URL=https://your-project.supabase.co
VISDRONE_MVP_SUPABASE_ANON_KEY=your-anon-key
VISDRONE_MVP_SUPABASE_SERVICE_ROLE_KEY=your-service-role-key
VISDRONE_MVP_SUPABASE_JWT_SECRET=your-jwt-secret
```

## Local backend

Run:

```bash
uv run uvicorn backend.app:app --reload
```

## Local frontend

Run in a second terminal:

```bash
uv run streamlit run streamlit_app.py
```

## Streamlit Cloud entrypoint

Use `streamlit_app.py` as the main file.

## Streamlit Cloud secrets

Add the same Supabase keys and backend URL in the app secrets panel so the hosted app can sign users in and call the protected FastAPI API.
