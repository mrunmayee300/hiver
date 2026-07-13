# Email AI Suggested Response System

Production-quality **RAG-grounded email reply generation** with a research-grade **hybrid accuracy evaluation framework**.

> The primary objective is not just generating replies — it is measuring **how good** those replies are, and explaining **why**.

---

## Highlights

- Realistic **1,000-email** multi-category dataset with ground-truth replies
- **BAAI/bge-large-en-v1.5** embeddings + **FAISS** top-k retrieval
- Structured prompts (system / developer / user / few-shot / retrieved context)
- Hybrid evaluation: BERTScore, embedding cosine, BLEU, ROUGE-L, LLM-as-judge, tone, completeness, hallucination, grammar, readability, retrieval quality, safety
- Weighted **0–100 final accuracy score** with human-readable explanation
- FastAPI (`/generate`, `/evaluate`, `/health`)
- Validation reports (CSV/JSON), Matplotlib + Plotly dashboards
- Offline mode when `OPENAI_API_KEY` is unset (full pipeline still runs)
- Pytest suite + Docker Compose

---



## Architecture

```text
                    ┌─────────────────────────────────────────────┐
                    │              Incoming Email                   │
                    │         (subject + body + metadata)           │
                    └───────────────────┬─────────────────────────┘
                                        │
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │         Embedding Model (BGE-large)           │
                    └───────────────────┬─────────────────────────┘
                                        │
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │     FAISS Semantic Search (Top-K = 5)         │
                    │     Historical email → reply pairs            │
                    └───────────────────┬─────────────────────────┘
                                        │
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │  Prompt Assembly                              │
                    │  System + Developer + Few-shot + Retrieved     │
                    └───────────────────┬─────────────────────────┘
                                        │
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │         LLM Generator (GPT-4o-mini / 4.1)     │
                    └───────────────────┬─────────────────────────┘
                                        │
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │         Hybrid Evaluation Framework           │
                    │  Deterministic metrics + LLM-as-Judge         │
                    │  → Final Accuracy Score (0–100) + Explanation │
                    └─────────────────────────────────────────────┘
```



### Pipeline Diagram

```mermaid
flowchart LR
  A[Dataset CSV] --> B[Train / Test Split]
  B --> C[Embed Train Corpus]
  C --> D[FAISS Index]
  E[New Email] --> F[Query Embedding]
  F --> D
  D --> G[Top-K Examples]
  G --> H[Structured Prompt]
  E --> H
  H --> I[LLM Reply]
  I --> J[Hybrid Evaluator]
  G --> J
  E --> J
  J --> K[Score + Explanation + Reports]
```



---



## Why RAG?

Email replies are **highly context-dependent**. Similar past tickets encode:

- Resolution patterns (refund windows, escalation paths)
- Tone conventions by department
- Domain vocabulary (order IDs, SLAs, policy language)

Retrieval grounds the LLM in **organization-specific precedent**, reducing hallucination and improving intent coverage versus zero-shot generation.

## Why BGE Embeddings?

**BAAI/bge-large-en-v1.5** is a strong general English retrieval embedding model with:

- High MTEB retrieval quality
- Native cosine / Inner-Product FAISS indexing via L2-normalized vectors
- Query instruction prefix support for asymmetric retrieval

Optional backend: **Instructor embeddings** (`embeddings/instructor_embedder.py`) for instruction-conditioned vectors.

## Why This Metric Mix?


| Metric                                         | Role                            | Limitation                               |
| ---------------------------------------------- | ------------------------------- | ---------------------------------------- |
| BERTScore / Embedding Cosine                   | Semantic closeness to reference | Can reward fluent but incomplete replies |
| BLEU / ROUGE-L                                 | Lexical overlap baselines       | Punish valid paraphrases                 |
| LLM Judge (intent/tone/coverage/hallucination) | Task-level quality              | Judge bias / cost / non-determinism      |
| Completeness heuristic                         | Question coverage               | Keyword brittle                          |
| Retrieval quality                              | Context usefulness              | High similarity ≠ helpful reply          |
| Safety                                         | Toxicity / secret leakage       | Pattern-based, not full red-teaming      |
| Grammar / Readability / Length                 | Form quality                    | Weak proxies for correctness             |


**Weighted final score** balances semantic fidelity with task success — lexical metrics are intentionally low weight (2.5% each).

---



## Project Layout

```text
email-ai/
  dataset/          # generator + emails.csv
  embeddings/       # BGE + FAISS + optional Instructor
  rag/              # retriever + pipeline
  llm/              # client, prompts, generator
  evaluation/       # metrics, judge, scorer, validator
  experiments/      # retrieval-k / model comparisons
  api/              # FastAPI schemas, routes, service
  notebooks/        # experiments.ipynb
  reports/          # CSV/JSON/plots
  tests/            # unit + integration
  app.py            # CLI + server entrypoint
  config.py         # env-driven settings
```

---



## Installation



### Prerequisites

- Python **3.12** (via `uv` recommended)
- OpenAI API key (optional for offline demo)



### Setup with uv

```bash
cd email-ai
uv python install 3.12
uv venv --python 3.12
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

uv pip install -r requirements.txt
copy .env.example .env   # Windows
# cp .env.example .env   # Unix
```

Edit `.env` and set:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
OPENAI_JUDGE_MODEL=gpt-4o-mini
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
```



### Bootstrap

```bash
python app.py --bootstrap
```

This generates `dataset/emails.csv` (if missing) and builds the FAISS index under `embeddings/store/`.

### Demo (generate + evaluate)

```bash
python app.py --demo
```



### API Server

```bash
python app.py
```

Open docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Docker

```bash
cp .env.example .env   # set OPENAI_API_KEY
docker compose up --build
```

---



## API Usage



### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```



### `POST /generate`

```bash
curl -X POST http://127.0.0.1:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"subject\":\"Refund for order 55221\",\"body\":\"I was charged twice. Please refund one charge and confirm timing.\",\"top_k\":5,\"evaluate\":true,\"response_style\":\"empathetic\"}"
```

**Response includes:** generated reply, retrieved examples, similarity scores, token usage, evaluation report (final score + explanation).

### `POST /evaluate`

```bash
curl -X POST http://127.0.0.1:8000/evaluate ^
  -H "Content-Type: application/json" ^
  -d "{\"subject\":\"Refund\",\"body\":\"Charged twice for 55221\",\"generated_reply\":\"I've processed a refund...\",\"reference_reply\":\"Your refund is processed...\",\"similarity_scores\":[0.81,0.76]}"
```

---



## Evaluation Weights


| Component                                 | Weight |
| ----------------------------------------- | ------ |
| Semantic Similarity                       | 25%    |
| Intent Preservation                       | 20%    |
| Completeness                              | 15%    |
| Tone Matching                             | 10%    |
| Hallucination (higher = fewer inventions) | 10%    |
| Grammar                                   | 5%     |
| Readability                               | 5%     |
| Retrieval Quality                         | 5%     |
| BLEU                                      | 2.5%   |
| ROUGE-L                                   | 2.5%   |


Safety is enforced as a **hard gate** (very unsafe replies are capped).

### LLM-as-Judge JSON

```json
{
  "intent": 9,
  "tone": 8,
  "coverage": 10,
  "grammar": 9,
  "hallucination": 10,
  "overall": 9,
  "reason": "..."
}
```

---



## Validation (200 held-out emails)

```bash
python app.py --validate 200
# faster without judge calls:
python app.py --validate 50 --skip-judge
```

Artifacts land in `reports/<timestamp>/`:

- `evaluation_results.csv` / `.json`
- `summary.json`
- Histograms, box plots, radar chart, scatter, category bars, difficulty heatmap
- `reports/latest_dashboard.html` (Plotly)



### Example Output (shape)

```json
{
  "generated_reply": "Hi,\n\nI've confirmed the duplicate charge...",
  "similarity_scores": [0.84, 0.79, 0.77, 0.74, 0.71],
  "evaluation": {
    "final_accuracy_score": 81.4,
    "explanation": "Final accuracy score is 81.4/100. Strongest contributors: ...",
    "metrics": {
      "semantic_similarity": 78.2,
      "intent_preservation": 90.0,
      "completeness": 86.0
    }
  }
}
```

---



## Tests

```bash
# Fast test embeddings (MiniLM) are set in tests/conftest.py
pytest -q
```

Coverage includes dataset, FAISS/RAG, hybrid evaluation, and API endpoints.

---



## Experiments Notebook

```bash
jupyter notebook notebooks/experiments.ipynb
```

Compares:

- No Retrieval vs Top-3 / Top-5 / Top-10
- `gpt-4o-mini` vs `gpt-4.1` (when available on your key)

---





