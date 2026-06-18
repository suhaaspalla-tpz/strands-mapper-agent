# Strands Mapper Agent

A robust multi-agent framework for normalizing student answer sheets. Uses three specialized agents orchestrated in a pipeline:

```
┌─────────────────────────────────────────────────────────────────┐
│                    Normalizer Agent (Orchestrator)               │
│                                                                  │
│  ┌──────────────────────┐    ┌──────────────────────┐           │
│  │  QA Mapping Agent    │    │  VLM Analyzer Agent   │           │
│  │  - Fetch refs        │    │  - Fetch VLM pages    │           │
│  │  - Fetch OCR chunks  │    │  - Build page lookup  │           │
│  │  - Embed + match     │    │  - Match diagrams     │           │
│  │  - GPT extraction    │    │  - Enrich QA mapping  │           │
│  └──────────┬───────────┘    └──────────┬───────────┘           │
│             │                           │                        │
│             └───────────┬───────────────┘                        │
│                         ▼                                        │
│              ┌─────────────────────┐                             │
│              │   Normalize answers  │                             │
│              │   (fix OCR, format)  │                             │
│              └─────────────────────┘                             │
└─────────────────────────────────────────────────────────────────┘
```

## Agents

| Agent | Model | Role |
|-------|-------|------|
| **QA Mapping** | `gpt-4o` | Matches student OCR text to reference questions via embedding similarity + LLM extraction |
| **VLM Analyzer** | — (data only) | Fetches VLM page data, enriches QA mapping with diagrams/equations/tables |
| **Normalizer** | `gpt-4o-mini` | Orchestrates pipeline, fixes OCR artifacts without adding content |

## Setup

```bash
cd strands-mapper-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Edit with your API keys
```

## Usage

```bash
python3 app.py
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/normalize` | Full pipeline: QA map → VLM → normalize |
| `POST` | `/normalize-only` | Normalize existing QA mapping |
| `POST` | `/qa-mapping` | Run QA Mapping Agent only |
| `POST` | `/vlm-analyze` | Run VLM Analyzer Agent only |
| `GET` | `/health` | Health check |

### Request Body (all POST endpoints)

```json
{
  "sid": "session-uuid",
  "question_paper_uuid": "qp-uuid",
  "subid": "subject-uuid",
  "roll_no": "student-roll",
  "auto_update": false,
  "top_k": 3
}
```

## Guardrails

The normalizer strictly follows these rules:
- **Never** add content from the reference answer
- **Never** complete partial or incomplete answers
- **Never** correct spelling, grammar, logic, or factual errors
- **Never** add titles, headings, labels, or preambles
- Output **only** what the student actually wrote
