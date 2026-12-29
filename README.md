# BelgeNavi — Technical README (RAG Assistant for TR Admin Workflows)

**BelgeNavi** answers questions about Turkish paperwork in Turkish, English and Arabic.
A fixed **LangGraph** pipeline turns a question into a checklist and names the source file behind it. Retrieval runs on **FAISS**, with one index per language. Every step is traced in **Langfuse**. There is a **FastAPI** service, a **Streamlit** page and a command line chat.

> **Disclaimer**: Informational guidance only — **not** legal advice. Always verify with official sources.

---

## Architecture

```mermaid
flowchart LR
  Q[Question] --> C[Classifier]
  C --> R[Retriever: FAISS search]
  R --> T[Citer]
  T --> K[Checklist composer]
  K --> F[Form preview]
  F --> G[Guardrails]
  G --> S[Summary]
```

1. **Classifier** finds the language and the service.
2. **Retriever** searches the index of that language and keeps the 5 closest chunks with their source files.
3. **Citer** answers only from those chunks. Code removes any source that was not retrieved, and adds the links itself.
4. **Checklist composer** and **form preview** reshape that answer.
5. **Guardrails** compares the answer with the retrieved chunks and lists its problems.
6. **Summary** writes up to 12 short bullets.

Qwen3-4B runs steps 1, 3, 4 and 5 locally, in 4-bit when there is a GPU. GPT-4o writes the summary if `OPENAI_API_KEY` is set; otherwise the code builds it from the cited answer.

---

## Data & Retrieval

The indexes in `belge_vector_dbs_ops/belge_vdbs_store/` are built from every PDF and Word file in `data/`. To rebuild them after changing a file:

```bash
python belge_vector_dbs_ops/belge_air_flow.py        # all three
python belge_vector_dbs_ops/belge_air_flow.py ar     # one language
```

Each chunk is machine-translated for the search, and keeps its original text, which is what the model reads. Embeddings use `multilingual-e5-small`, which runs locally.

`VB_handler.py` is an interface for other vector databases. Its providers are placeholders and the pipeline does not use them.

---

## API

`GET /health` returns `{"status": "ok"}`.

`POST /ask` takes a question. `lang` can be `auto`, `tr`, `en` or `ar`.

```json
{ "query": "How do I register my address in Istanbul?", "lang": "auto" }
```

The response has one part per step: `summary`, `citer`, `checklist_composer`, `form_filler`, `guardrails`, `classifier` and `retriever`.

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # every value is optional

python BelgeNavi.py                          # chat in the terminal
uvicorn belge_fastapi:app --port 8000        # API
streamlit run belge_streamlit.py             # page, in a second terminal
```

The first question is slow because it loads the model. A GPU is strongly recommended. Without one, set `MODEL_NAME=Qwen/Qwen3-1.7B` in `.env` for faster, weaker answers.

Tests need no GPU, key or model download:

```bash
pip install pytest && pytest
```

---

## Known limits

- Files that were not saved from a web page (for example the Word files) are cited by file name only.
- Some documents are old (for example 2023 announcements and a 2024 fee page next to the 2025 one). Check dates and fees on the official sites.
- `data/Kapali_Mahalleler-_31082022_.xlsx` (closed neighbourhoods) is not in the indexes.
- There is no evaluation set yet, so answer quality has not been measured.

---

## Credits
Thanks to the open‑source ecosystem behind Qwen, M2M100, E5, FAISS, LangChain, LangGraph, Langfuse, and FastAPI.
