# AI Customer Support Chatbot Widget

A production-ready, embeddable AI customer support chatbot built with **FastAPI**, **Google GenAI (`google-genai`)**, **SQLite**, and a zero-dependency **HTML/CSS/JavaScript** widget.

## Features

- **Real-Time SSE Streaming:** Streams responses token-by-token over Server-Sent Events (`text/event-stream`) with animated typing indicators and UI action triggers.
- **Hybrid BM25 Retrieval:** Indexes `knowledge.txt` and optional PDFs (`docs/*.pdf`) so answers stay strictly grounded in your business knowledge base.
- **Model Routing & FAQ Caching:** Routes simple queries to `gemini-3.5-flash-lite` and complex/multi-turn queries to `gemini-3.8-flash`, with an in-memory TTL cache for repeat FAQs.
- **Multilingual Support:** Automatically detects and replies in the visitor's language.
- **Voice Input & Output:** Supports browser Speech-to-Text (`🎤`) and natural Indian English (`en-IN`) Text-to-Speech (`🔊`).
- **Lead Capture & Analytics:** Stores visitor leads, `👍/👎` feedback, and unanswered questions in SQLite (`leads.db`), with optional webhook alerts and CSV export.
- **Zero-Framework Embed:** Self-contained `widget.html` snippet with an animated avatar, starter chips, `sessionStorage` persistence, and isolated CSS.

## Project Structure

```text
├── main.py              # FastAPI backend, BM25 retrieval, SSE streaming, SQLite & rate limiting
├── widget.html          # Self-contained embeddable chat widget
├── demo.html            # Local test page with the widget
├── knowledge.example.txt # Sample business knowledge base (copy to knowledge.txt)
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
├── .gitignore            # Excludes .env, .venv, knowledge.txt, and leads.db
└── assets/
    └── avatar.webm      # Animated floating avatar
```

## Quick Start (Local)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:5500,http://localhost:8000
   ```

3. **Run the backend:**
   ```powershell
   uvicorn main:app --reload --port 8000
   ```

4. **Test the widget:**
   In a second terminal, serve the static HTML and open `http://127.0.0.1:5500/demo.html`:
   ```powershell
   python -m http.server 5500
   ```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check and indexed chunk/cache counts |
| `POST` | `/chat` | Streams SSE (`delta`, `meta`, `action`, `done`) with rate limiting |
| `POST` | `/lead` | Validates and stores visitor contact details in SQLite |
| `POST` | `/feedback` | Records `up` / `down` answer ratings |
| `POST` | `/handoff` | Sends conversation transcript to `LEAD_WEBHOOK_URL` |
| `GET` | `/admin/leads` | Returns captured leads (`?format=json` or `?format=csv`, requires `X-Admin-Token`) |

## Embedding on Your Website

1. Deploy the backend (`uvicorn main:app --host 0.0.0.0 --port $PORT`) and set `GEMINI_API_KEY` and `ALLOWED_ORIGINS` to your live domain.
2. Upload `assets/avatar.webm` to your website's public `assets/` directory.
3. Update `API_URL` and `AVATAR_VIDEO_PATH` in `widget.html`, then paste the snippet before `</body>`.
