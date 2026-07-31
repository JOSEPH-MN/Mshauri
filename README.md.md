# 🌍 Mshauri AI

**AI operating system for African SMEs — dashboard first, consultant second, WhatsApp-style when it matters.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)]()
[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B)]()
[![Powered by Gemma 4](https://img.shields.io/badge/Reasoning%20Engine-Gemma%204-4285F4)]()
[![LangChain](https://img.shields.io/badge/Orchestration-LangChain-1C3C3C)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-green)]()

Built for **Build with Gemma**, a Kaggle hackathon under **Track 1 — Agentic Workflows and Knowledge RAG**.

---

## 📖 Description

**Mshauri AI** ("mshauri" is Swahili for *advisor*) is an intelligent business assistant that turns the scattered, unstructured records of a Small or Medium Enterprise — receipts, invoices, bank statements, sales sheets — into grounded, plain-language business guidance.

Nairobi's SMEs generate a constant stream of unorganized, fast-moving business data, but rarely have the time, tooling, or technical background to turn it into a decision. Mshauri AI closes that gap: it uses **Gemma 4** as its core reasoning engine, wrapped in a **Retrieval-Augmented Generation (RAG)** pipeline, so that every answer is grounded in the business owner's *own* documents rather than generic advice.

Instead of behaving like a generic chatbot, Mshauri AI is built around four cooperating capabilities:

1. **A reasoning layer** (Gemma 4 via Hugging Face, with a Groq fallback) that explains trends and answers questions in natural language — including English, Swahili, Sheng, or mixed-language input.
2. **A retrieval layer** (Chroma + sentence-transformer embeddings) that grounds every answer in the business's own uploaded documents.
3. **An analytics layer** (pandas-driven financial summaries, alerts, and a lightweight forecast) that turns raw CSV/Excel records into a live dashboard.
4. **An agentic dashboard layer** that greets the owner each session with a business health score, prioritized actions, and a running "agent activity" log — the entry point into the app's day-to-day use.

The result functions less like a chatbot and more like a virtual business strategist, data analyst, and financial advisor rolled into one interface.

---

## 🏆 Hackathon Alignment — Track 1: Agentic Workflows and Knowledge RAG

> *"Applications that use Gemma 4 as a reasoning engine to execute multi-step workflows, parse complex data, or query specialized knowledge bases using Retrieval-Augmented Generation."*

Mshauri AI was designed and built specifically to answer that brief for the Nairobi business context:

| Track requirement | How Mshauri AI delivers it |
|---|---|
| Gemma 4 as a reasoning engine | `google/gemma-4-31B-it` is the primary model, served through a Hugging Face `HuggingFaceEndpoint` and wrapped in `ChatHuggingFace` |
| Multi-step workflows | The Dashboard tab runs a simulated **Agent Activity Timeline** (profile analysis → document review → recommendation drafting → risk flagging) each session |
| Parsing complex data | PDF reports, receipts, invoices, bank statements, CSV/Excel ledgers, and Word documents are all parsed, chunked, and indexed automatically |
| Querying specialized knowledge bases via RAG | A Chroma vector store, built from the owner's own documents, is retrieved against on every question before Gemma 4 generates an answer |

---

## ✨ Key Features

### 🧠 AI Business Strategist
A conversational tab where Mshauri AI reasons over the business's uploaded documents and conversation history to explain financial trends, operational challenges, and strategic opportunities in plain language — in English, Swahili, Sheng, or mixed-language input.

### 📱 WhatsApp-Style Assistant
A second, more casual conversational surface using the same reasoning engine, designed for the quick, familiar tone African SME owners already use with trusted advisors — separate history, same brain.

### 📁 Intelligent Document Analysis
Upload PDFs, CSV files, Excel spreadsheets, Word documents, or plain text. Each file is parsed with the right loader (`PyPDFLoader`, `pandas`, `python-docx`), split into overlapping chunks, embedded, and indexed for retrieval — all from the sidebar, with no technical steps required from the user.

### 🔍 Retrieval-Augmented Generation (RAG)
Rather than answering from general knowledge, every strategist and WhatsApp query is run through a `create_retrieval_chain` pipeline: the top-matching chunks from the owner's own documents are retrieved from Chroma and fed to Gemma 4 alongside the running conversation history, so recommendations stay grounded in the business's actual records.

### 📊 Interactive Financial Dashboard
Upload a CSV or Excel file with recognizable revenue/expense columns (`revenue`, `sales`, `income`, `amount` / `expense`, `expenses`, `cost`, `costs`) and Mshauri AI automatically computes:
- Total revenue, expenses, profit, and margin
- Period-by-period revenue vs. expense and profit trend charts
- Smart alerts (thin margins, expenses eating too much of revenue, a profit dip in the latest period)
- A simple next-period forecast
- A 0–100 business health score
- An AI-generated plain-language narrative summarizing all of the above

### 🤖 Agentic Daily Briefing
The Dashboard tab greets the owner by business name each session with a business health score, a risk signal, prioritized actions (derived from keyword analysis of the owner's own documents), a Daily Strategic Brief, an Opportunity Radar, and a transparent **Agent Activity Timeline** showing the steps the assistant just took.

### 🎙️ Voice Interaction
Record a voice note directly in the browser (`audio_recorder_streamlit`) and Mshauri AI transcribes it automatically — via the **xAI Speech-to-Text API** (`grok-stt`) by default, or a **local `faster-whisper`** model for fully offline transcription — then feeds the transcript straight into the same chat workflow. Failures surface a specific, human-readable reason (missing key, bad key, network error) instead of a silent failure.

### 📰 Live Business News Radar
Pulls real-time headlines from Reuters Business, BBC Business, and a Kenya-business Google News query, and generates a short note connecting the top headline to the owner's specific industry and location.

### 💬 Conversation Memory
Chat history is preserved per tab and passed back into the RAG chain on every turn, so follow-up questions build naturally on what was already discussed.

### 🌐 Resilient by Design (Offline Mode)
If no LLM credentials are configured, a request fails, or **Offline Mode** is toggled on, Mshauri AI never breaks or shows a blank error — it falls back to a local, rules-based advisor that still reasons over document keywords (supplier, inventory, expenses) to produce a useful recommendation.

### 🔐 Transparent Environment Diagnostics
A sidebar panel checks — without making live network calls — whether Hugging Face, Groq, and voice-transcription credentials are actually present, so a demo or judge can immediately see what's configured.

---

## 🛠️ Tech Stack

**Frontend**
- Streamlit (multi-tab layout, chat UI, native charting)

**Backend**
- Python 3.11+

**AI & Reasoning**
- **Gemma 4** (`google/gemma-4-31B-it`) via Hugging Face `HuggingFaceEndpoint` + `ChatHuggingFace` — primary reasoning engine
- **Groq** (`openai/gpt-oss-20b` via `langchain-groq`) — automatic fallback LLM
- LangChain (`create_retrieval_chain`, `create_stuff_documents_chain`, `ChatPromptTemplate`, `MessagesPlaceholder`) for RAG orchestration
- Local, rules-based fallback reasoning when no model is reachable

**Retrieval / Vector Store**
- ChromaDB (`langchain_community.vectorstores.Chroma`)
- `sentence-transformers/all-MiniLM-L6-v2` embeddings via `HuggingFaceEmbeddings` (runs locally — no API token required)

**Document Processing**
- `PyPDFLoader` (PDF)
- `pandas` (CSV, Excel)
- `python-docx` (Word)
- `RecursiveCharacterTextSplitter` (900-character chunks, 150-character overlap)

**Data & Visualization**
- `pandas` for financial aggregation
- Streamlit-native `line_chart` / `bar_chart` for revenue, expense, and profit trends *(Matplotlib/Plotly are on the roadmap for richer, exportable visuals)*

**Speech Processing**
- xAI Speech-to-Text API (`grok-stt`) — default provider, called directly via `requests` against `https://api.x.ai/v1/stt`
- `faster-whisper` — optional local/offline transcription provider
- `audio-recorder-streamlit` — in-browser voice capture, with graceful degradation if unavailable

**News Intelligence**
- Live RSS parsing (Reuters Business, BBC Business, Google News) via `requests` + `xml.etree.ElementTree`

**Environment & Tooling**
- `python-dotenv` for configuration
- Git / GitHub for version control

---

## ✅ Prerequisites

Before running the project, make sure you have:

- **Python 3.11 or later**
- **Git**
- **Conda** or a virtual environment tool (recommended)
- A **Hugging Face Access Token** (for the Gemma 4 endpoint and, optionally, embeddings)
- Optionally, a **Groq API key** (LLM fallback) and an **xAI API key** (voice transcription)

> Mshauri AI is designed to run usefully even if some of these are missing — see [Offline Mode](#-resilient-by-design-offline-mode) above.

---

## 📦 Installation

Clone the repository:
```bash
git clone https://github.com/your-username/MshauriAI.git
```

Navigate to the project folder:
```bash
cd MshauriAI
```

Create and activate a virtual environment:
```bash
conda create -n mshauri python=3.12
conda activate mshauri
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root with the environment variables your setup needs:
```bash
# Reasoning engine (Gemma 4 via Hugging Face)
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
# HF_TOKEN also works as an alias

# Fallback reasoning engine (optional)
GROQ_API_KEY=your_groq_api_key

# Voice transcription (optional)
XAI_API_KEY=your_xai_api_key
STT_PROVIDER=xai        # or "local" to use faster-whisper instead
```

> 💡 The Hugging Face and Groq keys can also be entered live from the app's sidebar (**🔐 AI access**) for a quick demo — no `.env` edit required, though those values only persist for the current session.

Launch the application:
```bash
streamlit run app.py
```

---

## 🚀 Usage

**1. Start the application**
```bash
streamlit run app.py
```

**2. Set up your business profile**
In the sidebar, fill in the business name, industry, location, employee count, and years operating — this context personalizes every recommendation Mshauri AI gives.

**3. Upload business documents**
From the sidebar (**📂 Documents**), upload one or more of:
- Financial reports / bank statements (PDF)
- Receipts and invoices (PDF)
- Sales or expense ledgers (CSV, Excel)
- Business reports (Word, plain text)

Click **Process documents** to index them.

**4. Ask business questions**
In the **💬 AI Strategist** or **📱 WhatsApp Assistant** tab, type — or record a voice note for — a question such as:
```
Why are my profits decreasing?
```
```
Summarize my uploaded financial report.
```
```
Which expenses have increased the most?
```
```
Give me recommendations to improve cash flow.
```

**5. Review your Dashboard and Documents tabs**
- **🏠 Dashboard** — business health score, risk signal, daily priorities, and the agent's activity log
- **📁 Documents** — revenue, expenses, profit, health score, trend charts, smart alerts, forecast, and an AI-written narrative (once a CSV/Excel file with revenue and expense columns has been uploaded)
- **📰 Business News** — live headlines relevant to your industry and location

---

## 🗂️ Project Architecture

```
MshauriAI/
│
├── app.py                 # Streamlit UI, tabs, RAG pipeline, dashboard & analytics logic
├── requirements.txt
├── .env                    # Local secrets (not committed)
├── core/
│   ├── __init__.py
│   └── speech.py           # xAI / faster-whisper speech-to-text backend
├── audio_storage/          # Voice notes saved at runtime (auto-created)
└── README.md
```

> Uploaded business documents are processed **in memory** for the current session (via Streamlit's file uploader) rather than written to a persistent `uploads/` folder — only recorded voice notes are saved to disk, under `audio_storage/`.

---

## 🔭 Future Roadmap

- [ ] Dynamic, auto-generated financial dashboards straight from any uploaded ledger
- [ ] Forecasting and predictive analytics beyond the current single-period estimate
- [ ] AI-scored Business Health Score with historical trending
- [ ] "AI CFO" mode with proactive, unprompted recommendations
- [ ] Richer, exportable charts via Matplotlib / Plotly
- [ ] OCR support for scanned receipts and invoices
- [ ] Deeper Swahili and Sheng support beyond prompt-level instruction
- [ ] Multi-business workspace management
- [ ] Exportable reports (PDF / Excel)
- [ ] Expanded offline capabilities

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature
   ```
3. Commit your changes:
   ```bash
   git commit -m "Add your feature"
   ```
4. Push the branch:
   ```bash
   git push origin feature/your-feature
   ```
5. Open a Pull Request describing your changes.

Please ensure new features are documented and, where practical, tested before submission.

---

## 📄 License

Licensed under the **Apache License, Version 2.0**. See the `LICENSE` file for the full text, or visit <https://www.apache.org/licenses/LICENSE-2.0> for details.
