# AI-Powered Client Fraud Detection & Investigation

Detect, explain, and investigate suspicious client activity with **neural-network scoring**, **continuous learning**, and LLM-powered SAR/PDF reports.

## Features

- **Neural fraud scoring** — Events scored by a PyTorch deep neural network; alerts when above threshold.
- **LLM explanations** — Per-flagged-event and case-level narrative via Google Gemini (e.g. account takeover, limit abuse, session hijack).
- **Priority tiers** — Cases ranked as critical / high / medium / low from risk score (0–100).
- **Case investigation** — Per-user case view with merged transaction + activity timeline and linked-account detection (shared device).
- **Formal letter PDF** — One-click export of a compliance-style report (SAR summary, timeline, linked accounts, recommendation).
- **Investigation copilot** — Case page shows AI-generated SUMMARY + KEY RISK SIGNALS + RECOMMENDED NEXT STEPS for each alert.
- **AI Fraud Analyst chatbot** — RAG over indexed cases (Pinecone + Gemini embeddings); ask questions about fraud cases from the dashboard and case page.

## Tech stack

- **Python** — Flask (web), pandas (data), PyTorch (deep neural networks), joblib (model persistence), scikit-learn (preprocessing).
- **LLM** — Google Gemini ( `gemini-2.5-flash )` for explanations and report summaries.
- **Vector store** — Pinecone for chatbot RAG.

## Prerequisites

- Python 3.x
- Google Gemini API key (required for LLM explanations, report summaries, and chatbot embeddings)

## Environment

Create `src/.env` (copy from `src/.env.example`). Variables:

| Variable                | Description                                      | Required for         |
| ----------------------- | ------------------------------------------------ | -------------------- |
| `GEMINI_API_KEY`      | Your Google Gemini API key                       | App, ingest, chatbot |
| `PINECONE_API_KEY`    | Pinecone API key                                 | Chatbot RAG only     |
| `PINECONE_INDEX_NAME` | Pinecone index name (e.g.`fraud-cases-gemini`) | Chatbot RAG only     |

Example `src/.env`:

```env
GEMINI_API_KEY=your_key_here
PINECONE_API_KEY=
PINECONE_INDEX_NAME=fraud-cases-gemini
```

## Quick start

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```
2. **Create `src/.env`** with at least `GEMINI_API_KEY` (and Pinecone vars if using the chatbot).
3. **Generate event data**

   ```bash
   cd src && python generate_dataset.py
   ```

   Writes `src/data/fraud_event_stream.csv`.
4. **Train the neural model and save artifacts**

   ```bash
   cd src && python neural_network_fraud.py
   ```

   Reads `src/data/fraud_event_stream.csv`, trains the PyTorch model, and writes:

   - `src/data/best_fraud_model.pth` — model weights
   - `src/data/fraud_preprocessor.joblib` — fitted preprocessor
   - `src/data/fraud_prob_threshold.json` — decision threshold (used by the app)

   Run from `src` so paths resolve correctly. A matplotlib window may open with training curves.
5. **Run the app**

   ```bash
   cd src && python app.py
   ```

   Open the dashboard; the app will load `fraud_event_stream.csv`, score events with the saved model, and produce `src/data/prioritized_alerts.json`. Case pages and PDF export use this file and the event stream.

## Pinecone (chatbot knowledge base)

The AI Fraud Analyst chatbot uses **Pinecone** as a vector store to answer questions from indexed case data.

**Checklist:**

1. Create a Pinecone index (e.g. in the [Pinecone console](https://app.pinecone.io/)):

   - **Dimensions:** `1024` (must match Gemini embedding size used in `chatbot_service`).
   - Set in `src/.env`:
2. ```env
   PINECONE_API_KEY=your_pinecone_key
   PINECONE_INDEX_NAME=fraud-cases-gemini
   ```
3. After you have `src/data/prioritized_alerts.json` (from running the app and triggering detection, or from a previous run), ingest cases into Pinecone:

   ```bash
   cd src && python ingest_alerts.py
   ```

   This embeds each case with Gemini and upserts to the index. The chatbot uses this index for RAG.

## Project layout

- `src/app.py` — Flask app: dashboard, case view, feedback, PDF export, chatbot API.
- `src/alert_service.py` — Loads model/preprocessor, scores events, builds prioritized alerts, LLM explanations.
- `src/neural_network_fraud.py` — Train PyTorch model on `fraud_event_stream.csv`; saves model, preprocessor, threshold.
- `src/generate_dataset.py` — Generate synthetic `fraud_event_stream.csv`.
- `src/data_service.py` — Case data, timeline merge, linked-account detection.
- `src/report_engine.py` — HTML-to-PDF and report generation.
- `src/chatbot_service.py` — Gemini embeddings and chat (RAG over Pinecone).
- `src/ingest_alerts.py` — Embed cases and upsert to Pinecone for chatbot.

Data and model artifacts live under `src/data/` (e.g. `fraud_event_stream.csv`, `prioritized_alerts.json`, `best_fraud_model.pth`, `fraud_preprocessor.joblib`, `fraud_prob_threshold.json`).
