# Moroccan Agriculture Assistant

A Retrieval-Augmented Generation (RAG) assistant for querying official Moroccan agricultural, livestock, and fisheries statistics. The project combines a **FastAPI + ChromaDB + Google Gemini** backend with an **Expo (React Native)** mobile and web chat frontend.

---

## Features

- **Grounded RAG Pipeline**: Answers questions strictly from indexed Moroccan agricultural datasets, preserving original values, units, and source citations (`source`, `year`, `product`).
- **Conversational Context**: Rewrites follow-up questions into standalone search queries using recent conversation history (up to the last 6 messages).
- **Persistent Vector Store**: Uses ChromaDB (`backend/chroma_db/`) with Google Gemini embeddings (`gemini-embedding-001`) and automatic resume support during indexing.
- **Cross-Platform Chat UI**: Expo / React Native app supporting Web, Android, and iOS with local multi-conversation history persisted via `AsyncStorage`.
- **RAG Evaluation**: Includes RAGAS benchmark scripts (`eval_rag.py` and `eval_rag2.py`) measuring Faithfulness, Answer Relevancy, Context Precision, and Context Recall.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Backend API** | Python, FastAPI, Uvicorn, Pydantic |
| **RAG & AI** | Google Gen AI SDK (`google-genai`), `gemini-3.5-flash-lite`, `gemini-embedding-001`, ChromaDB (`1.5.9`) |
| **Data Processing** | `pandas`, `openpyxl`, `xlrd` |
| **Frontend** | React Native (`0.88.1`), Expo (`~58.1.1`), React (`19.3.0`), `AsyncStorage` |
| **Evaluation** | RAGAS (`ragas`), Hugging Face `datasets` |

---

## Project Structure

```text
moroccan-agriculture-assistant/
├── architecture.html                  # Interactive system architecture diagram
├── data/
│   └── raw/                           # Raw Excel datasets
│       ├── 20230714-cheptel-2010-2021.xls
│       ├── 20230714-production-vegetale-2010-2022(1).xlsx
│       └── indicateurs-sectoriels-agriculture-peche.xlsx
├── backend/
│   ├── main.py                        # FastAPI application & endpoints (/health, /chat)
│   ├── rag.py                         # ChromaDB indexing, retrieval & Gemini generation
│   ├── preprocessing.py               # Excel-to-document loaders & text formatters
│   ├── preprocessing/
│   │   └── inspect_datasets.py        # Dataset inspection helper
│   ├── eval_rag.py                    # RAGAS evaluation script
│   ├── eval_rag2.py                   # RAGAS evaluation with rate-limit retries
│   └── requirements.txt               # Python dependencies
└── frontend/
    ├── App.js                         # Expo React Native chat interface
    ├── app.json                       # Expo configuration
    ├── index.js                       # App entry point
    └── package.json                   # Node dependencies & scripts
```

---

## Datasets

The knowledge base is built from three raw Excel files located in `data/raw/`:

1. **Livestock (`20230714-cheptel-2010-2021.xls`)**: Annual livestock headcounts (in thousands of heads) by sector and product from 2010 to 2021.
2. **Crop Production (`20230714-production-vegetale-2010-2022(1).xlsx`)**: Seasonal crop production (tonnes) and cultivated area (hectares) from 2010 to 2022.
3. **Sectoral Indicators (`indicateurs-sectoriels-agriculture-peche.xlsx`)**: Macro-level agriculture and fisheries indicators across 2010–2020.

---

## Getting Started

### Prerequisites

- **Python** 3.10+
- **Node.js** 18+ and **npm**
- A **Google Gemini API key**

### 1. Backend Setup

```bash
cd backend
python -m venv ../venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  ..\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source ../venv/bin/activate
  ```

Install dependencies and configure your environment:

```bash
pip install -r requirements.txt
```

Create a `backend/.env` file with your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Start the FastAPI server (ChromaDB will automatically index the datasets on first startup if the collection is empty):

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

You can also pre-index and test semantic search directly:

```bash
python rag.py
```

### 2. Frontend Setup

```bash
cd frontend
npm install
```

> **Note for physical Android devices (Expo Go):** Update `API_BASE_URL` in `frontend/App.js` to point to your machine's local IP address (e.g., `http://192.168.1.x:8000`) instead of `localhost` or the hardcoded LAN IP. On an Android emulator, `10.0.2.2:8000` maps to the host machine's `localhost:8000`.

Start the Expo development server:

```bash
npm start
```

Or launch a specific target directly:

```bash
npm run web       # Open in browser
npm run android   # Open on Android emulator / device
npm run ios       # Open on iOS simulator / device
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Basic API status check |
| `GET` | `/health` | Returns API health and the number of indexed documents in ChromaDB |
| `POST` | `/chat` | Runs the RAG pipeline and returns an answer with cited sources |

### Example `POST /chat` Request

```json
{
  "question": "Quelle était la production des oranges au Maroc en 2020 ?",
  "history": []
}
```

### Example `POST /chat` Response

```json
{
  "question": "Quelle était la production des oranges au Maroc en 2020 ?",
  "answer": "...",
  "sources": [
    {
      "source": "production_vegetale",
      "year": "2019/2020",
      "product": "Oranges"
    }
  ]
}
```

---

## Evaluation

To run the RAGAS benchmark (outputs `backend/ragas_benchmark.csv`):

```bash
cd backend
python eval_rag2.py
```

`eval_rag2.py` includes configurable pacing (`EVAL_SLEEP_SECONDS`, default `4.0`) and retries (`EVAL_MAX_RETRIES`, default `5`) to handle Gemini API rate limits.
