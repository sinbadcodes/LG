# LawGuard

LawGuard is an experimental, retrieval-augmented AI assistant for exploring Tanzanian legal materials. It provides a FastAPI backend with English and Swahili chat support, PDF ingestion, Chroma vector search, and OpenAI-powered responses.

> **Important:** LawGuard is a research/demo project, not a lawyer or a substitute for advice from a qualified Tanzanian legal professional. AI-generated answers can be incomplete or incorrect. Verify legal information against authoritative, current sources before relying on it. Do not submit confidential or sensitive personal information.

## What it does

- Accepts questions in English or Swahili and responds using retrieved legal text.
- Exposes regular chat and WebSocket streaming endpoints.
- Processes uploaded PDF documents into text chunks and stores embeddings in Chroma.
- Returns source document names with chat responses, and provides a health endpoint.

The repository also contains Tanzanian legal text files and a checked-in Chroma data store. Confirm that you have the right to redistribute all included materials before publishing them.

## Technology

- Python and FastAPI / Uvicorn
- LangChain and Chroma
- OpenAI chat and embedding models
- Pydantic and `python-dotenv`

## Repository layout

```text
.
├── process_pdfs.py          # Separate PDF-to-text and LlamaIndex indexing script
└── project/
    ├── requirements.txt     # API dependencies
    ├── src/
    │   ├── main.py          # FastAPI application
    │   ├── routes.py        # HTTP and WebSocket routes
    │   ├── services.py      # PDF processing, retrieval, and chat chains
    │   └── prompts.py       # English/Swahili system prompt
    ├── texts/               # Legal text corpus
    └── lawguard_db/         # Chroma vector-store data
```

## Getting started

### Prerequisites

- Python installed
- An OpenAI API key with access to the models configured by the application (`gpt-4-turbo-preview` and `text-embedding-3-large`)

### Install dependencies

Run from the `project` directory:

```bash
cd project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Configure credentials

Set `OPENAI_API_KEY` in your shell or in a local `.env` file in `project/`:

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

Never commit `.env` files or API keys. The application loads this variable at startup.

### Start the API

From `project/`, after addressing the configuration note below:

```bash
uvicorn src.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API documentation is normally available at `http://127.0.0.1:8000/docs` when the server starts successfully.

### Configuration note before running

The current source has a hard-coded PDF directory (`/home/sinbad/Downloads/bad/pdfs`) in `project/src/routes.py`, and attempts to mount that directory during import. This path will not exist on most machines and can prevent the API from starting. Configure a valid local PDF directory (ideally through an environment variable) before running. The static PDF mount is also attached to a separate FastAPI instance in `routes.py`, rather than the application created in `main.py`; verify/fix that wiring if you need PDF URLs to be served. These paths and wiring should be made configurable before deployment.

## API overview

The API routes are defined in `project/src/routes.py`:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Welcome message |
| `POST` | `/chat` | Ask a question and receive an answer with source document names |
| `WS` | `/chat/stream` | Stream answer chunks over WebSocket |
| `GET` | `/health` | Report vector-store connectivity and indexed counts |

Example chat request:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What does the law say about freedom of speech?","session_id":"demo"}'
```

A WebSocket client should connect to `ws://127.0.0.1:8000/chat/stream` and send JSON messages with a `message` field; `session_id` is optional.

## Data and indexing

- The API's PDF upload processing and the root-level `process_pdfs.py` script are separate workflows. The latter uses its own hard-coded local input/output paths and LlamaIndex; it is not the API's startup or indexing command.
- The API uses `project/texts/` and `project/lawguard_db/` as relative paths, so run it with `project/` as the working directory unless you update the configuration.
- The checked-in vector store may be tied to the corpus and embedding configuration used to create it. For reproducible deployments, document how it was built and rebuild it from sources you are permitted to use.

## Security and public-release checklist

Before making this repository public:

1. **Revoke and rotate any API keys that have ever been committed.** Removing a key from the latest file is not enough; secrets can remain in Git history. Purge the secret from history, then verify every branch and tag before publishing.
2. Remove `.env` and other credentials, private documents, personal data, and machine-specific files from the repository and its history.
3. Review the legal corpus and vector database for redistribution rights, attribution requirements, and sensitive content.
4. Replace hard-coded local filesystem paths and review CORS, file-upload handling, and deployment settings. The current app allows all CORS origins and is not production-hardened.
5. Add a license only after deciding what license applies to your code and confirming that you can license every included asset and dataset.

## Limitations

This project is an early-stage prototype. It relies on external OpenAI services, its chat history is held in process memory, and the current paths/configuration are machine-specific. It has not been documented here as production-ready or as a source of authoritative legal advice.

## Contributing

Issues and pull requests are welcome. Please avoid including secrets, private legal documents, or personal data in contributions. For significant changes, open an issue first to discuss the approach.

## License

No license is currently specified. Unless a license is added, standard copyright applies; do not assume that reuse, redistribution, or modification is permitted.
