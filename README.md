# Adaptive Viva System — Embedding-Based Answer Routing with an LLM Fallback

An adaptive oral examination (viva) that chooses each follow-up question from what the
student's previous answer shows they understand. The viva is a **tree of questions**:
every answer is matched to one of five *understanding states* at the current node, and
that state decides the next question.

Matching is done locally and cheaply in two stages — **sentence-embedding similarity**
to shortlist, then an **NLI cross-encoder** to verify — and **Claude** is called only for
answers that no known state fits. Claude's decision is written back into the tree, so the
same kind of answer is recognised locally next time.

The current topic is **binary search**: 15 question nodes, 75 answer clusters, depth 0–3.

---

## How an answer is routed

```
student answer
   │
   ▼
1. Embed (all-MiniLM-L6-v2, 384-d, L2-normalised)
   │
   ▼
2. Cosine shortlist against the node's 5 clusters
   │   top score < 0.45 (floor) ─────────────────────────┐
   ▼                                                     │
3. Cross-encoder (nli-MiniLM2-L6-H768) on clusters       │
   within 0.15 of the top score                          │
   │   exactly one with entailment ≥ 0.25                │
   │   and entailment > contradiction?                   │
   ├── yes ──► CACHE HIT → follow cluster.next_node_id   │
   └── no (0 or 2+) ─────────────────────────────────────┤
                                                         ▼
                              4. Claude fallback (structured output)
                                 grades correct / partial / wrong,
                                 writes feedback, and decides:
                                 • existing state, new wording → store phrasing
                                 • new state → create cluster, route to an
                                   existing follow-up question
```

Cosine similarity alone cannot tell *"the array must be sorted"* from *"the array must be
unordered"*; the cross-encoder reads both sentences together and catches the contradiction.

## Answer clusters

Clusters are **not** the five most likely answers — each is a distinct understanding state,
so each leads to a different, diagnostic follow-up:

| # | Understanding state | Example at the root |
|---|---|---|
| 1 | Full correct understanding | Explains halving **and** the sorted prerequisite |
| 2 | Correct mechanism, missing a key insight | Halving, but treats sorting as optional |
| 3 | Procedural only | Lists the steps, no insight into efficiency |
| 4 | Specific misconception | Confuses binary search with a hash table |
| 5 | No knowledge | Vague or off-topic |

Each cluster is also graded correct / partial / wrong (15 / 29 / 31 across the tree).

## Results (offline calibration, `calibrate_reranker.py`)

- **Leave-one-out:** 68 / 75 seeded answers (90.7%) route back to their own cluster;
  the 7 misses fall through to the LLM — **none is routed to a wrong cluster**.
- **Reference answers:** a cosine-only rule (≥ 0.65) accepts all 7, four of them wrongly;
  the two-stage matcher decides all 7 correctly.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.13, FastAPI, Uvicorn, Pydantic |
| Database | PostgreSQL 18 + pgvector, SQLAlchemy 2.0 |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (via `transformers` + PyTorch) |
| Verification | `cross-encoder/nli-MiniLM2-L6-H768` |
| LLM fallback | Claude via the Anthropic Python SDK (`messages.parse` + Pydantic schema) |
| Testing UI | Single-page HTML/JS (`viva_demo.html`) |

## Project structure

```
backend/
  main.py                FastAPI app: viva + inspection endpoints
  database.py            engine, session, start-up migration
  models.py              questions, answer_clusters, cluster_phrasings
  seed.py                the 15-node binary search tree + seeding
  embedder.py            sentence embeddings (mean pooling + L2 norm)
  reranker.py            NLI cross-encoder
  cluster_texts.py       label → all known phrasings
  cluster_categories.py  label → correct / partial / wrong
  llm_classifier.py      Claude fallback (Phase A)
  tree_writer.py         write-back to the tree (Phase B)
  calibrate_reranker.py  offline threshold calibration
  requirements.txt
  .env.example           copy to .env and fill in
viva_demo.html           testing interface (not the viva environment)
install_pgvector_admin.bat
```

## Setup (Windows)

Prerequisites: Python 3.10+, PostgreSQL 18 with pgvector, an Anthropic API key.

```bat
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Install pgvector into PostgreSQL 18 (run `install_pgvector_admin.bat` as administrator),
then create the database:

```bat
psql -U postgres -c "CREATE DATABASE adaptive_viva;"
```

Copy `backend/.env.example` to `backend/.env` and set `DATABASE_URL` and
`ANTHROPIC_API_KEY`. Then seed and run:

```bat
set OMP_NUM_THREADS=1 & python seed.py
set OMP_NUM_THREADS=1 & set TOKENIZERS_PARALLELISM=false & python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API runs at `http://localhost:8000` (Swagger UI at `/docs`). The two models download
automatically on first run.

## Testing interface

Open `viva_demo.html` in a browser while the server runs. **This page is a testing tool,
not the actual viva environment**: it shows every similarity and entailment score, the
database tables and the full tree so the backend can be verified. A student-facing viva
interface is still to be built on the same REST API.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Health check: models, thresholds, enabled features |
| `GET /viva/start` | Root question |
| `POST /viva/answer` | `{ "node_id", "answer" }` → scores, routing, next question |
| `GET /viva/test-answers` | Six sample root answers (1 correct, 2 partial, 3 wrong) |
| `GET /tables/questions`, `/tables/questions/{id}` | Question nodes (`?depth=` filter) |
| `GET /tables/answer_clusters` | Clusters with embedding preview |
| `GET /tables/categories`, `/tables/phrasings` | Category and all phrasings per cluster |
| `GET /tables/tree` | Full tree nested by depth |

## Configuration (`backend/.env`)

| Variable | Default | Meaning |
|---|---|---|
| `USE_RERANKER` | `true` | `false` = legacy cosine-only matching |
| `SIMILARITY_THRESHOLD` | `0.65` | cosine threshold used only in legacy mode |
| `RERANKER_FLOOR` | `0.45` | below this, skip verification → fallback |
| `RERANKER_MARGIN` | `0.15` | clusters this close to the top score are verified |
| `RERANKER_ENTAILMENT_THRESHOLD` | `0.25` | minimum entailment for a confident match |
| `USE_LLM_FALLBACK` | `false` | call Claude on cache misses |
| `LLM_CLASSIFIER_MODEL` / `_EFFORT` | `claude-opus-5` / `medium` | model and thinking effort |
| `USE_LLM_WRITEBACK` | `true` | let Claude's decisions change the tree |

## Database

- **`questions`** — one row per node: text, topic, depth (0–4), difficulty, `is_root`, source, status.
- **`answer_clusters`** — 5 per node: label, `VECTOR(384)` embedding of a representative
  answer, `next_node_id` (NULL at leaves = viva ends), category for LLM-created clusters.
- **`cluster_phrasings`** — extra wordings learned from Claude; text only, read by the
  cross-encoder at request time (no re-embedding).

Seeding is idempotent: it clears the tables, inserts all nodes with pre-assigned UUIDs,
embeds all 75 representative answers in one batch, then inserts the clusters.

## Limitations and next steps

- Single topic, hand-authored tree; text only.
- The testing interface is not the student-facing viva environment; no authentication,
  session history or final score report yet.
- New clusters are committed automatically when write-back is on (no review queue yet).
- Thresholds are calibrated on the seeded answers; re-tune on real student traffic.

## Team

Athira Lonappan (MT2025027) · Kirti Nigam (MT2025066) · Vini Singh Rajput (MT2025131)
