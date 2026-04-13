# Atandra Internship – Monorepo

This repo contains multiple small projects (Rasa bots, RAG experiments, time-series, etc.) collected during the internship.

## Projects

- `Rasa_example/pdf_chatbot/` – Rasa + actions for PDF QA (uses local Ollama).
- `Rasa_example/psycologist_ai/` – Rasa bot (uses `OPENAI_API_KEY` from env).
- `RAG/atandra_rag_system/` – RAG + prediction app (uses `GEMINI_API_KEY` and Postgres env vars).
- `MoM/` – meeting-minutes pipeline (expects `SARVAM_API_KEY` from env).

## Secrets / local artifacts

- Do **not** commit real keys or passwords. Use `.env.example` as a template and put real values in `.env` (ignored).
- Large/generated folders are ignored by default: virtualenvs, `uploaded_pdfs/`, Rasa `models/` + `.rasa/`, `chroma_db/`, `node_modules/`, logs, etc.

## Dependency check (venv)

From the repo root, verify that any project with a local `venv/` also satisfies its `requirements.txt`:

```bash
python check_venv_requirements.py
```

If a project has a `venv/` but no `requirements.txt`, generate it from the venv before deleting the venv:

```bash
python check_venv_requirements.py --freeze-missing
```

## GitHub push (quick)

```bash
git add .
git commit -m "Initial commit"
git remote add origin <your-repo-url>
git push -u origin main
```

