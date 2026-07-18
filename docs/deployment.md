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
VISDRONE_BACKEND_HOST=127.0.0.1
VISDRONE_BACKEND_PORT=8000
VISDRONE_FRONTEND_BACKEND_URL=http://127.0.0.1:8000
VISDRONE_MODEL_MANIFEST_PATH=configs/models.yaml
VISDRONE_SUPABASE_URL=https://your-project.supabase.co
VISDRONE_SUPABASE_ANON_KEY=your-anon-key
VISDRONE_SUPABASE_SERVICE_ROLE_KEY=your-service-role-key
VISDRONE_SUPABASE_JWT_SECRET=your-jwt-secret
```

## Local Streamlit secrets

For local Streamlit development, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and fill in the values. The frontend reads
`st.secrets` first and falls back to `.env`.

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

Paste TOML like this into the Streamlit app secrets panel:

```toml
frontend_backend_url = "https://your-fastapi-host.example.com"
supabase_url = "https://your-project.supabase.co"
supabase_anon_key = "your-anon-key"
```

These values are only for the Streamlit frontend. Keep
`VISDRONE_SUPABASE_SERVICE_ROLE_KEY` and `VISDRONE_SUPABASE_JWT_SECRET` on the
FastAPI deployment only.
