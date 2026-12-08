---
title: Genuine Checker
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: gradio_app.py
pinned: false
---

# genuine-checker

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Gradio](https://img.shields.io/badge/Gradio-6.33.0-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-CPU--only-F7931E)

A hybrid **rules + CPU machine learning + configurable AI fallback** moderation service for coaching institute support bots. It filters abusive, promotional, link-spam, and gibberish messages while preserving genuine student questions — even when written in **Hinglish** or with heavy spelling mistakes.

## Labels

| Label | Meaning | Action |
| :---: | :--- | :--- |
| **`1`** | Genuine student question, greeting (`gvn` / `G V N`), or request | Reply needed |
| **`0`** | Abusive, profanity, spam, promotional ads, links, or gibberish | Ignore / no reply |

---

## Classification Pipeline

```mermaid
flowchart LR
    A["Incoming Message"] --> B["Normalize Text<br/>(lowercase, leetspeak @ $ 0 1,<br/>collapse 3+ repeats, trim)"]
    B --> C{"Rule Filters<br/>(links, <2 chars, symbols, profanity)"}
    C -- "Blocked" --> D["label: 0<br/>source: rules"]
    C -- "Allowlisted Greeting (gvn)" --> E["label: 1, score: 1.0<br/>source: model"]
    C -- "Pass" --> F["CPU TF-IDF (char_wb 1-2)<br/>+ LogisticRegression"]
    F -- "p >= 0.7" --> G["label: 1<br/>source: model"]
    F -- "p <= 0.3" --> H["label: 0<br/>source: model"]
    F -- "0.3 < p < 0.7 (In Doubt)" --> I{"Configured AI Fallback<br/>(Anthropic / OpenAI-compatible)"}
    I -- "Success" --> J["label: 0 or 1<br/>source: ai"]
    I -- "Error / Unavailable" --> K["label: 1<br/>source: fallback"]
    J -- "confident = true" --> L["Append to new_data.csv<br/>Auto-retrain every 50 rows"]
```

---

## Key Features

- **CPU-Only ML Core**: `TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2))` + `LogisticRegression(class_weight="balanced")` runs with sub-millisecond inference and zero GPU requirements (`CUDA_VISIBLE_DEVICES=""`).
- **Deterministic Guardrails**: Normalizes leetspeak (`@ -> a`, `$ -> s`, `0 -> o`, `1 -> i`), catches links/short spam/symbol floods/Hinglish & English profanity, and always allows coaching greeting shorthand (`gvn`, `GVN`, `G V N`).
- **Multi-Provider AI Uncertainty Escalation**: Calls Anthropic Messages API or any OpenAI-compatible `/chat/completions` endpoint (OpenAI, OpenRouter, Groq, Ollama, etc.) only when `0.3 < p < 0.7`.
- **Safe Auto-Retraining**: Every 50 confident AI-labeled rows in `new_data.csv`, retrains in a background thread on `data.csv + new_data.csv` (deduplicated), backs up `model.pkl` to `model_backup.pkl`, and promotes only if macro F1 on `test.csv` does not drop by more than `0.01`.
- **Live Usage & Token Analytics**: `GET /usage` tracks total checks, genuine/blocked counts, source breakdown, average latency, and AI token consumption.
- **Dual Interfaces**: FastAPI REST API (`POST /check`, `GET /check`, `GET /health`, `GET /usage`, `/docs`, `/ui`) and a full Gradio UI (`gradio_app.py`) ready for Hugging Face Spaces.

---

## Project Structure

```text
genuine-checker/
├── app.py              # FastAPI server, auth, /check pipeline, /usage, auto-retraining
├── gradio_app.py       # Gradio UI + mounted FastAPI routes (/docs, /check, /health, /usage)
├── ai_client.py        # Configurable Anthropic & OpenAI-compatible fallback client
├── text_utils.py       # Text normalization, rule filters, and greeting allowlist
├── train.py            # Model training, evaluation on test.csv, and atomic model persistence
├── static/index.html   # Standalone browser tester for FastAPI (/ and /ui)
├── tests/test_app.py   # Pytest suite (unit, integration, auto-retrain, Gradio)
├── data.csv            # Primary labeled training dataset
├── test.csv            # Held-out evaluation set (never used for training)
├── requirements.txt    # Python dependencies
└── .env.example        # Environment variable template
```

---

## Quickstart (Local)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Initial Model

```bash
python train.py
```

This evaluates on `test.csv`, prints the `classification_report`, and writes `model.pkl`.

### 3. Configure Environment Variables

Copy `.env.example` to `.env` (or export variables directly):

| Variable | Required | Description |
| :--- | :---: | :--- |
| `API_KEY` | Yes (for REST API) | Secret key checked via `X-API-Key` header or `?api_key=` query param |
| `AI_PROVIDER` | No | `auto` (default), `anthropic`, or `openai` |
| `AI_BASE_URL` | No | Custom Anthropic or OpenAI-compatible `/v1` base URL |
| `AI_MODEL` | No | Model ID (default: `claude-haiku-5-5`) |
| `ANTHROPIC_API_KEY` / `AI_API_KEY` | No | API key for the fallback AI provider |

### 4. Run the Server

**FastAPI + Web Tester (`http://localhost:8000`)**:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

**Gradio UI + FastAPI REST API (`http://localhost:7860`)**:
```bash
python gradio_app.py
```

### 5. Run Tests

```bash
python -m pytest -v
```

---

## API Usage Examples

### Endpoints

- `POST /check` (or `GET /check?text=...`) — Classify a message (`X-API-Key` required)
- `GET /health` — Service, model, and AI fallback status
- `GET /usage` — Request counts, source breakdown, latency, and AI token usage
- `POST /usage/reset` — Reset usage counters (`X-API-Key` required)
- `GET /ai-config` / `POST /ai-config` / `POST /ai-test` — Runtime AI fallback management (`X-API-Key` required)
- `GET /docs` — Interactive OpenAPI / Swagger UI

### cURL

```bash
curl -X POST http://localhost:8000/check \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-api-key" \
  -d '{"text": "sir rotational motion me moment of inertia kaise yaad rkhe?"}'
```

Response:
```json
{"label": 1, "score": 0.8836, "source": "model"}
```

### PHP cURL

```php
<?php

$url = "http://localhost:8000/check";
$apiKey = getenv("API_KEY") ?: "your-secret-api-key";

$ch = curl_init($url);
curl_setopt_array($ch, [
    CURLOPT_POST => true,
    CURLOPT_RETURNTRANSFER => true,
    CURLOPT_HTTPHEADER => [
        "Content-Type: application/json",
        "X-API-Key: " . $apiKey,
    ],
    CURLOPT_POSTFIELDS => json_encode([
        "text" => "sir batch ki fees kitni hai aur scholarship milegi kya?"
    ]),
    CURLOPT_TIMEOUT => 20,
]);

$response = curl_exec($ch);
$httpCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);

if ($response === false) {
    throw new RuntimeException("cURL error: " . curl_error($ch));
}

curl_close($ch);

$result = json_decode($response, true);
echo "HTTP {$httpCode}: label={$result['label']}, score={$result['score']}, source={$result['source']}\n";
```

### Python (`requests`)

```python
import requests

resp = requests.post(
    "http://localhost:8000/check",
    headers={"X-API-Key": "your-secret-api-key"},
    json={"text": "sir batch ki fees kitni hai?"},
    timeout=20,
)
print(resp.json())
```

---

## Deploying to Hugging Face Spaces

1. Create a Space with **SDK = Gradio** (`gradio_app.py` is set via `app_file` in the YAML header above).
2. Push this repository (`gradio_app.py`, `app.py`, `train.py`, `text_utils.py`, `ai_client.py`, `static/index.html`, `data.csv`, `test.csv`, `requirements.txt`, `README.md`). If `model.pkl` is omitted, `app.py` trains it automatically from `data.csv` on CPU at startup.
3. Add `API_KEY` (and optionally `AI_API_KEY` / `AI_BASE_URL` / `AI_MODEL`) in **Space Settings → Variables and secrets**.
