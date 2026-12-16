# Smart Search Engine for CyberFaCES platform

The main Branch is for Product Deployment on Anvil and can be accessed via `https://www.cyberfaces.org/smartsearch?search=`

Smart Search for Cyberfaces is an advanced search system designed to evaluate a diverse range of information retrieval architectures—from traditional indexing to state-of-the-art AI strategies—and deploy the most optimal, high-performance solution for Cyberfaces.

It employs a two-stage retrieval architecture. The initial fast-retrieval stage combines semantic and keyword search, while the secondary stage refines these results using multiple re-ranker models, including conditional RRF, cross-encoders and LLMs, to score and rank candidate courses.

# Directory Layout

```text
├── analysis/               # Evaluation of different re-rankers 
├── prompts/                # Query Expansion Prompts & Cross Encoder Instructions
├── app/                    # API script
├── data.jsonl              # course description from CyberFaCES database
├── ...
├── gemini_generate_dataset_updateByHuman.jsonl # validation dataset comprising 35 queries and their corresponding ground-truth courses (defaulted evaluation: "test_mode = False" in app/main.py)
├── test.jsonl # test dataset comprising 17 queries and their corresponding ground-truth courses (to use it in evaluation, change to "test_mode = True" in app/main.py)
└── course_unit_map.jsonl   # the mapping for unit_to_course logic from CyberFaCES database
```

# Getting Started 

After cloning the repository and navigating into the project directory, run the command below to start the Docker container on your machine:

Once you have cloned the repository, navigate into the directory and run the command below to start the Docker container on your machine:
 
```docker compose up --build```

When the Docker container is up, you will see:

```
cyberface-rag  | INFO:     Application startup complete.
cyberface-rag  | INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```
Now, open your browser and go to `http://localhost:8000/docs` to get started.

# API Usage

## API endpoints

- `POST /search_semantic`
    - Description: semantic search for user query
    - Parameter: user query
- `POST /search_lexical`
    - Description: keyword search for user query
    - Parameter: user query
- `POST /search_RRF`
    - Description: hybrid search combining semantic and keyword search with conditional Reciprocal Rank Fusion (RRF) Reranker
        - "conditional" means Global variable `keyword_threshold` can be changed in `app/main.py`
    - Parameter: user query
- `POST /search_RRF_all_candidates`
    - Description: hybrid search combining semantic and keyword search with Reciprocal Rank Fusion (RRF) Reranker
    - Parameter: user query
- `POST /search_RRF_unit2course`
    - Description: hybrid search combining semantic and keyword search with conditional Reciprocal Rank Fusion (RRF) and unit_to_course logic
        - "conditional" means Global variable `keyword_threshold` can be changed in `app/main.py
        - "unit_to_course" means for any instructional unit matched, the logic will include its broader parent course.
    - Parameter: user query
- `POST /search_reranking_base`
    - Description: hybrid search combining semantic and keyword search with base Cross-encider Reranker: `ms-marco-MiniLM-L-6-v2`
    - Parameter: user query
    - Note: Query Expansion is on, so AnvilGPT API is required.
- `POST /search_reranking_advance`
    - Description: hybrid search combining semantic and keyword search with advanced Cross-encider Reranker: `jina-reranker-v3`
    - Parameter: user query
    - Note: Query Expansion is on, so AnvilGPT API is required.
- `POST /search_llm_scores`
    - Description: hybrid search combining semantic and keyword search with LLM-based scoring (gpt-oss:120b)
    - Parameter: user query
    - Note: AnvilGPT API is required.
- `POST /evaluate`
    - Description: evaluation with a test dataset comprising 35 queries and their corresponding ground-truth courses: `gemini_generate_dataset_updateByHuman.jsonl`
    - Parameter: 
        - "RRF"
            - evaluating conditional RRF reranker
        - "RRF_QE"
            - evaluating conditional RRF reranker with query expansion for keyword search
        - "CrossEncoder"
            - evaluating advanced cross-encoder `jina-reranker-v3`
        - "LLMs"
            - evaluating LLM reranker
        - "RRF_unit2course"
            - evaluating conditional RRF reranker with "unit_to_course" logic
        - "CrossEncoder_unit2course"
            - evaluating advanced CrossEncoder reranker with "unit_to_course" logic
        - "LLMs_unit2course"
            - evaluating the LLM reranker with "unit_to_course" logic

## Run endpoints

- Find the Endpoint: Browse the list of controllers and click on the specific endpoint you want to use (e.g., POST /evaluate, POST /search_RRF).

- Enable Editing: Click the "Try it out" button located on the right side of the endpoint panel.

- Enter Parameters: Fill in any required fields, such as query parameters "RRF", or user query "Anvil S3 storage".

- Execute: Click the large blue "Execute" button.

- View Response: Scroll down to the Responses section to view the HTTP status code, response headers, and the JSON payload returned by the server.
# Material Summaries

Summaries of each unit's materials help SmartSearch match the right units. They are used for matching only and are never shown on result cards.

**Flow**
1. The CyberFaCES (Laravel) nightly command `courses:summarize-materials` sends each changed unit's materials to `POST /summarize`.
2. `/summarize` summarizes them with AnvilGPT and returns `{"summary", "model"}`. It does not touch any database.
3. Laravel saves the result in `course_unit_summaries`. Laravel owns this table, so the RAG side never writes to it.
4. The data-sync CronJob exports `summaries.jsonl` next to `data.jsonl`, with one row for every searchable unit (joined on `course_unit_summaries.unit_id = course_units.id`): `unit_id`, `title`, `description`, `summary` (`""` when the unit has none), `generator`, `summary_updated_at`. Searchable means `deleted_at IS NULL AND parent_id = 0 AND state = 1 AND visibility = 1 AND display_on_browse = 1 AND access IN (1, 2)`, so deleted, unpublished, hidden and restricted units and lessons inside modules are left out. This is enabled with `EXPORT_SUMMARIES=true` in `k8s-cronjob.yaml`.
5. Search does not use the summaries at the moment: semantic search (ChromaDB) and keyword search (BM25) both index the units only (`title | description` from `data.jsonl`). `summaries.jsonl` is still exported, but the search app does not read it.

**`POST /summarize`** (code: `app/summarize.py`)

```json
{
  "unit_id": 216,
  "title": "Geospatial & Hydrological Science: DEM Processing",
  "kind": "module",
  "materials": [
    {"type": "notebook", "name": "DEM processing", "text": "..."},
    {"type": "pdf", "name": "Lecture slides", "text": "..."}
  ]
}
```

Response: `{"summary": "...", "model": "gpt-oss:120b"}`. Errors return a non-200 status with a short `{"detail": "..."}`:

| Status | Meaning |
|---|---|
| 422 | Bad payload, or no text in materials |
| 413 | Materials over the input limit |
| 502 | AnvilGPT failed after 3 tries |

Material text is treated as untrusted: each material is wrapped in `<material>` delimiters, any delimiter tags inside the text are neutralized, the system prompt tells the model never to follow instructions found in the material, and the output length is capped.

Settings (environment variables; the values are still to be agreed with the Laravel team):

| Variable | Default | Meaning |
|---|---|---|
| `SUMMARY_MODEL` | `gpt-oss:120b` | AnvilGPT model |
| `SUMMARY_MAX_INPUT_CHARS` | `200000` | Max total material characters per unit (413 above this) |
| `SUMMARY_CHUNK_CHARS` | `24000` | Characters per model call; longer input is summarized in parts, then merged |
| `SUMMARY_MAX_WORDS` | `250` | Target summary length (hard cap 1.5x) |
| `SUMMARIES_FILE_PATH` | `summaries.jsonl` next to `DATA_FILE_PATH` | Summaries export read by search |

**Run locally**

```bash
uvicorn app.summarize:app --port 8001     # /summarize only, no search models
curl -X POST http://localhost:8001/summarize -H "Content-Type: application/json"      -d @examples/summarize_payload.json
```
