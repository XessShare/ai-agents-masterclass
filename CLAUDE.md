# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A collection of **independent, self-contained example projects** for the "AI Agents Masterclass" (XessShare/ai-agents-masterclass; originally a fork, the original repo is the `upstream` remote). Numbered folders (`1-first-agent` … `10-deploy-ai-agent-langserve`) map to masterclass videos in order; un-numbered folders are supplemental videos. The code in each folder is meant to match what was shown in its video, so avoid sweeping refactors or "modernizing" across folders unless asked.

There is no root build system, no shared package, no test suite, and no linter config (except `next lint` in the Next.js frontend). Each folder has its own `requirements.txt` / `package.json` and `.env.example`.

## Running a project

Python projects (most folders):

```bash
python -m venv ai-agents-masterclass   # one venv for the whole repo is the documented approach
# Windows: .\ai-agents-masterclass\Scripts\activate   |  macOS/Linux: source ai-agents-masterclass/bin/activate
cd <folder>
cp .env.example .env                    # then fill in keys
pip install -r requirements.txt         # per folder
python <script>.py                      # CLI scripts
streamlit run <script>.py               # any script that imports streamlit (most UI agents)
```

Scripts load config via `python-dotenv` from the folder's `.env`, so run them from inside their folder.

Other project types:
- `local-ai-packaged/` — Docker Compose stack (n8n, Ollama, Open WebUI, Qdrant, Postgres; Flowise removed on `modernize-2026`, Ollama/Postgres/Qdrant bound to 127.0.0.1): `docker compose --profile cpu up` or `--profile gpu-nvidia up` (plain `docker compose up` on Mac/no Ollama container). See its README.
- `v0-agent-frontend/v0-agent-frontend/` — Next.js + Supabase auth: `npm run dev | build | lint`; env in `.env.local.example`.
- `gohighlevel-saas-backend/functions/` — Firebase Cloud Functions (Node 18): `npm run serve` (emulator), `npm run deploy`.
- `n8n-*`, `supabase-n8n-rag-agent/`, `9-n8n-rag-agent/` etc. — `.json` files are n8n workflow exports to import into n8n, not code to run. The accompanying Python/Streamlit files call these workflows via webhook.

## Recurring architecture patterns

Understanding these makes most folders quick to read:

- **Model selection via `LLM_MODEL` env var.** Many scripts pick the provider by inspecting the model name, e.g. `ChatOpenAI(...) if "gpt" in model.lower() else ChatAnthropic(...)` (or Groq/HuggingFace/Ollama in others). The `.env.example` comments say which API key is needed for which model family.
- **Tool registry dict `available_functions`.** Tools are LangChain `@tool` functions collected into a `{name: tool}` dict; the model is given `bind_tools(list(available_functions.values()))`, and the tool-execution step looks up `call['name']` in that dict and wraps results in `ToolMessage`. Seen in `1-`, `2-`, `3-`, `4-`, `6-`, `7-`, and the `tools/` packages.
- **LangGraph runnable + thin frontends.** From `7-langgraph-agent` onward, the agent graph lives in `runnable.py` (`GraphState` with `add_messages`, `call_model` node, `tool_node`, conditional edge back to the model, `AsyncSqliteSaver` checkpointer) and exposes `get_runnable()`. Separate files consume it:
  - a Streamlit chat UI (e.g. `langgraph-task-management-agent.py`, `langserve-chatbot.py`),
  - `10-deploy-ai-agent-langserve/langserve-endpoints.py`, which serves the runnable via FastAPI + `langserve.add_routes` on port 8000.
  `llm-agent-evaluation-framework/` reuses the folder-10 structure (`runnable.py` + `tools/{asana,google_drive,vector_db}_tools.py`).
- **RAG** uses Chroma persisted to a local `chroma_db/` directory (`5-rag-agent`, `6-rag-task-agent` with a separate `rag-document-loader.py` ingest step over `meeting_notes/`) or Supabase/Qdrant/Korvus in other folders.
- **n8n as the agent backend.** n8n-based folders keep agent logic in the workflow JSON; the Python side (`n8n-streamlit-agent`, `n8n-langchain-agent*`, `local-ai-packaged/n8n_pipe.py` for Open WebUI) just POSTs to an n8n webhook with a session id and bearer token from env.

## Bibliothek (Lernpfad / Tool-Radar / Newsletter / Video)

`bibliothek/` is the single, verified source for all published content. Every file carries a frontmatter header (`id`, `typ`, `status`, `verifiziert_am`, `review_bis`, `bezug`, `repo_ordner`, `quellen`); IDs (`LP-`, `TR-`, `NL-`, `YT-`, `RD-`) are never reused. Validation rules are in `bibliothek/00-redaktion/RD-01-validierungsregeln.md` (primary sources only, dated versions, licences flagged, tested or marked `ungetestet`). `INDEX.md` is generated, so never edit it by hand: run `python bibliothek/build_index.py` (or `--check` to validate IDs, references, repo folders and overdue reviews). Newsletter and video files must not state facts that are not already in a `LP-`/`TR-` entry. Content is written in German.

`11-claude-agent-2026/` is the current-state counterpart of `1-first-agent` (official `anthropic` SDK, `claude-opus-5-5`, strict tools, manual loop).

## Notes

- `.gitignore` excludes `.env`, `chroma_db`, `credentials.json`, `token.json`, `creds/`, `data/`, `*.db`, `test.py`, `prep/` — Google Drive tools expect OAuth `credentials.json`/`token.json` in the folder at runtime.
- `.devcontainer/devcontainer.json` uses the generic `mcr.microsoft.com/devcontainers/universal:2` image with no extra setup.
