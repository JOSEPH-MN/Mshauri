import utils.transport
import utils.session
import inspect
import os
import tempfile
from io import BytesIO
from typing import List
from uuid import uuid4
import re
import xml.etree.ElementTree as ET

import requests

import pandas as pd
import streamlit as st
from dotenv import dotenv_values, load_dotenv
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

try:
    from langchain_community.document_loaders import PyPDFLoader
except Exception:  # pragma: no cover
    PyPDFLoader = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:  # pragma: no cover
    RecursiveCharacterTextSplitter = None

try:
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
except Exception:  # pragma: no cover
    ChatHuggingFace = None
    HuggingFaceEmbeddings = None
    HuggingFaceEndpoint = None

try:
    from langchain_community.vectorstores import Chroma
except Exception:  # pragma: no cover
    Chroma = None

try:
    import docx  # type: ignore
except Exception:  # pragma: no cover
    docx = None

try:
    from audio_recorder_streamlit import audio_recorder
except Exception:  # pragma: no cover
    audio_recorder = None

from core.speech import transcribe_audio, get_last_transcription_error


load_dotenv()

st.set_page_config(page_title="Mshauri AI", page_icon="🌍", layout="wide")


def read_dotenv_setting(*keys: str) -> str:
    base_dir = os.path.dirname(__file__)
    candidate_paths = [
        os.path.join(base_dir, ".env"),
        os.path.join(base_dir, ".env.local"),
    ]
    for candidate_path in candidate_paths:
        if not os.path.exists(candidate_path):
            continue
        values = dotenv_values(candidate_path)
        for key in keys:
            value = values.get(key)
            if value is not None and str(value).strip():
                value = str(value).strip()
                if value.startswith("="):
                    value = value[1:]
                return value
    return ""


def init_session_state() -> None:
    defaults = {
        "chat_history": [],
        "whatsapp_history": [],
        "vector_store": None,
        "documents": [],
        "business_profile": {
            "business_name": "",
            "industry": "",
            "location": "",
            "employees": 1,
            "years_operating": 1,
        },
        "huggingface_token": read_dotenv_setting("HUGGINGFACEHUB_API_TOKEN", "HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN") or "",
        "nvidia_api_key": read_dotenv_setting("NVIDIA_API_KEY", "NVAPI_KEY") or os.getenv("NVIDIA_API_KEY") or os.getenv("NVAPI_KEY") or "",
        "offline_mode": False,
        "strategist_voice_text": "",
        "whatsapp_voice_text": "",
        "last_strategist_voice": "",
        "last_whatsapp_voice": "",
        "voice_status_strategist": "Ready",
        "voice_status_whatsapp": "Ready",
        "voice_error_strategist": "",
        "voice_error_whatsapp": "",
        "voice_preview_strategist": "",
        "voice_preview_whatsapp": "",
        "voice_notes": [],
        "financial_summary": None,
        "news_headlines": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_session_state() -> None:
    st.session_state.clear()
    init_session_state()


init_session_state()


def apply_page_styling() -> None:
    st.markdown(
        """
        <style>
        .app-shell { padding-bottom: 2rem; }
        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #155e75 100%);
            border-radius: 20px;
            padding: 1.3rem 1.4rem;
            color: white;
            margin-bottom: 1rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.15);
        }
        .hero-card h1 { margin-bottom: 0.2rem; }
        .hero-card p { margin-bottom: 0.25rem; color: rgba(255,255,255,0.92); }
        .status-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
        }
        .status-card strong { display: block; margin-bottom: 0.2rem; }
        .empty-state {
            background: #f8fafc;
            border: 1px dashed #cbd5e1;
            border-radius: 14px;
            padding: 1rem 1rem 1.1rem;
            margin-bottom: 0.9rem;
            color: #334155;
        }
        [data-testid="stSidebar"] { background-color: #f8fafc; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_status_summary() -> None:
    profile_ready = bool(
        st.session_state.business_profile.get("business_name")
        or st.session_state.business_profile.get("industry")
    )
    docs_ready = bool(st.session_state.documents)
    llm_ready = bool(resolve_hf_token() or os.getenv("NVIDIA_API_KEY") or os.getenv("NVAPI_KEY"))
    offline = st.session_state.get("offline_mode", False)

    status_items = [
        ("Business context", "Ready" if profile_ready else "Needs setup"),
        ("Documents", f"{len(st.session_state.documents)} indexed" if docs_ready else "No documents"),
        ("AI access", "Configured" if llm_ready else "Needs key"),
        ("Operating mode", "Offline" if offline else "Online"),
    ]

    cols = st.columns(4)
    for col, (label, value) in zip(cols, status_items):
        with col:
            st.markdown(
                f"<div class='status-card'><strong>{label}</strong>{value}</div>",
                unsafe_allow_html=True,
            )


def render_empty_state(title: str, description: str, hint: str) -> None:
    st.markdown(
        f"<div class='empty-state'><strong>{title}</strong><br>{description}<br><em>{hint}</em></div>",
        unsafe_allow_html=True,
    )


def resolve_hf_token() -> str:
    token = st.session_state.get("huggingface_token") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN") or ""
    if token:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = token
        os.environ["HF_TOKEN"] = token
    return token


def build_embeddings():
    # sentence-transformers/all-MiniLM-L6-v2 is a public model that runs
    # locally via the sentence-transformers package — it does NOT need a
    # Hugging Face token. Gating this on a token (as before) meant the vector
    # store was silently never built without one, so generate_answer() always
    # fell through to fallback_answer() regardless of whether an LLM was
    # configured correctly.
    if HuggingFaceEmbeddings is None:
        return None
    try:
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:  # pragma: no cover
        st.warning(f"Embeddings could not be initialized: {exc}")
        return None


def build_llm():
    """Prefer Gemma via Hugging Face and fall back to NVIDIA when available."""
    token = resolve_hf_token()
    if ChatHuggingFace is not None and HuggingFaceEndpoint is not None and token:
        try:
            hf_llm = HuggingFaceEndpoint(
                repo_id="google/gemma-4-31B-it",
                task="text-generation",
                huggingfacehub_api_token=token,
                temperature=0.2,
                max_new_tokens=512,
                provider="auto",
            )
            return ChatHuggingFace(llm=hf_llm)
        except Exception as exc:  # pragma: no cover
            st.warning(f"Hugging Face chat model could not be initialized: {exc}")

    if os.getenv("NVIDIA_API_KEY") or os.getenv("NVAPI_KEY"):
        return "nvidia"

    return None


def call_nvidia_gemma(user_query: str, profile: dict, documents: List[Document], chat_history=None) -> str:
    api_key = (os.getenv("NVIDIA_API_KEY") or os.getenv("NVAPI_KEY") or "").strip()
    if not api_key:
        return ""

    business_context = profile.get("business_name") or "your business"
    context_text = "\n".join(doc.page_content for doc in documents[:5])
    if len(context_text) > 1200:
        context_text = context_text[:1200]

    messages = [{"role": "system", "content": (
        "You are Mshauri AI, an expert AI business strategist for African SMEs. "
        "Use the user's business context and uploaded documents as the source of truth. "
        "Answer in a practical, business-focused way in the user's preferred language."
    )}]

    if chat_history:
        for entry in normalize_chat_history(chat_history):
            if isinstance(entry, HumanMessage):
                messages.append({"role": "user", "content": str(entry.content)})
            elif isinstance(entry, AIMessage):
                messages.append({"role": "assistant", "content": str(entry.content)})

    messages.append({
        "role": "user",
        "content": (
            f"Business context: {business_context}\n"
            f"Uploaded document context: {context_text}\n\n"
            f"Question: {user_query}"
        ),
    })

    payload = {
        "messages": messages,
        "model": "google/gemma-4-31b-it",
        "chat_template_kwargs": {"enable_thinking": True},
        "max_tokens": 16384,
        "stream": False,
        "temperature": 1,
        "top_p": 0.95,
    }
    response = requests.post(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        },
        json=payload,
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"NVIDIA API error {response.status_code}: {response.text[:300]}")
    data = response.json()
    return str(data["choices"][0]["message"]["content"]).strip()


def check_environment() -> List[dict]:
    """Report which external integrations are actually configured.

    This only checks that credentials are *present* and reasonably well-formed
    (no stray quotes/whitespace from a copy-paste) — it does not make a network
    call to verify a key is valid. Use it as a first pass before digging into
    error banners.
    """
    def clean(value: str) -> str:
        return (value or "").strip().strip("'\"")

    hf_token = clean(
        st.session_state.get("huggingface_token")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or os.getenv("HF_TOKEN")
        or ""
    )
    nvidia_key = clean(os.getenv("NVIDIA_API_KEY", "") or os.getenv("NVAPI_KEY", ""))
    stt_provider = clean(os.getenv("STT_PROVIDER", "local")).lower() or "local"

    return [
        {
            "name": "Hugging Face (AI Strategist + document embeddings)",
            "ok": bool(hf_token) and ChatHuggingFace is not None and HuggingFaceEndpoint is not None,
            "detail": "Token found" if hf_token else "HUGGINGFACEHUB_API_TOKEN / HF_TOKEN not set",
        },
        {
            "name": "NVIDIA (Gemma fallback)",
            "ok": bool(nvidia_key),
            "detail": "Key found" if nvidia_key else "NVIDIA_API_KEY / NVAPI_KEY not set",
        },
        {
            "name": f"Voice transcription ({stt_provider})",
            "ok": stt_provider == "local" or bool(nvidia_key),
            "detail": "Local transcription is available" if stt_provider == "local" else "NVIDIA key found for fallback",
        },
    ]


def load_business_documents(uploaded_files: List[object]) -> List[Document]:
    docs: List[Document] = []
    for uploaded_file in uploaded_files:
        name = uploaded_file.name.lower()
        try:
            if name.endswith(".pdf"):
                if PyPDFLoader is None:
                    raise RuntimeError("PyPDF support is unavailable")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name
                try:
                    loader = PyPDFLoader(temp_path)
                    loaded_docs = loader.load()
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                text = "\n\n".join(doc.page_content for doc in loaded_docs if getattr(doc, "page_content", ""))
            elif name.endswith(".csv"):
                frame = pd.read_csv(uploaded_file)
                text = frame.to_string(index=False)
            elif name.endswith((".xlsx", ".xls")):
                frame = pd.read_excel(uploaded_file)
                text = frame.to_string(index=False)
            elif name.endswith(".txt"):
                text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            elif name.endswith(".docx"):
                if docx is None:
                    raise RuntimeError("python-docx is not installed")
                document = docx.Document(uploaded_file)
                text = "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())
            else:
                text = f"Unsupported file type: {uploaded_file.name}"
            if text and text.strip():
                docs.append(Document(page_content=text, metadata={"source": uploaded_file.name}))
        except Exception as exc:  # pragma: no cover
            docs.append(Document(page_content=f"Unable to read {uploaded_file.name}: {exc}", metadata={"source": uploaded_file.name}))
    return docs


def build_vector_store(documents: List[Document], embeddings):
    if not documents or RecursiveCharacterTextSplitter is None or Chroma is None or embeddings is None:
        return None
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    splits = splitter.split_documents(documents)
    try:
        return Chroma.from_documents(documents=splits, embedding=embeddings)
    except Exception as exc:  # pragma: no cover
        st.warning(f"Vector store creation failed: {exc}")
        return None


def build_agent_workflow(profile: dict, documents: List[Document]) -> List[dict]:
    steps = [
        {
            "title": "Capture business context",
            "detail": "Business profile details are used to personalize recommendations.",
            "done": bool(profile.get("business_name") or profile.get("industry") or profile.get("location")),
        },
        {
            "title": "Index uploaded documents",
            "detail": "Documents are parsed and stored so the assistant can ground responses in your records.",
            "done": bool(documents),
        },
        {
            "title": "Extract priorities",
            "detail": "The app identifies likely growth, risk, and cash-flow areas from your records.",
            "done": bool(documents),
        },
        {
            "title": "Draft an action plan",
            "detail": "The assistant turns findings into practical next steps for the business owner.",
            "done": bool(documents),
        },
    ]
    return steps


def build_agent_prompt_suggestions(profile: dict, documents: List[Document]) -> List[str]:
    prompts = [
        "Summarize the most important issues in my business right now.",
        "What should I focus on this week to improve cash flow?",
    ]
    if documents:
        prompts.insert(0, "Based on my documents, what are the top three actions I should take?")
    if profile.get("business_name"):
        prompts.append(f"Give me a tailored plan for {profile.get('business_name')}.")
    return prompts[:4]


def build_local_snapshot(profile: dict, documents: List[Document]) -> dict:
    score = 74
    if profile.get("business_name"):
        score += 5
    if profile.get("industry"):
        score += 4
    if profile.get("location"):
        score += 3
    if profile.get("employees", 0) > 0:
        score += 3
    if documents:
        score += min(8, len(documents) * 2)
    score = min(98, score)

    plain_text = "\n".join(doc.page_content for doc in documents).lower()
    priorities = []
    if "expense" in plain_text or "cost" in plain_text:
        priorities.append("Review rising operating costs and supplier price changes.")
    if "inventory" in plain_text or "stock" in plain_text:
        priorities.append("Tighten inventory planning for fast-moving products.")
    if "sale" in plain_text or "revenue" in plain_text:
        priorities.append("Focus on your strongest revenue drivers and margin quality.")
    if not priorities:
        priorities.append("Upload sales, expenses, or supplier documents to unlock sharper recommendations.")

    return {
        "score": score,
        "documents": len(documents),
        "risk": max(12, 100 - score),
        "priorities": priorities,
    }


def _read_uploaded_frames(uploaded_files: List[object]) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for uploaded_file in uploaded_files:
        name = (getattr(uploaded_file, "name", "") or "").lower()
        payload = None
        if hasattr(uploaded_file, "getvalue"):
            payload = uploaded_file.getvalue()
        if not payload and hasattr(uploaded_file, "read"):
            payload = uploaded_file.read()
        if not payload:
            continue
        try:
            if name.endswith(".csv"):
                frame = pd.read_csv(BytesIO(payload))
            elif name.endswith((".xlsx", ".xls")):
                frame = pd.read_excel(BytesIO(payload))
            else:
                continue
            if not frame.empty:
                frames.append(frame)
        except Exception:
            continue
    return frames


def build_financial_summary(uploaded_files: List[object]) -> dict | None:
    frames = _read_uploaded_frames(uploaded_files)
    if not frames:
        return None

    frame = frames[0]
    columns = {c.lower(): c for c in frame.columns}
    revenue_col = None
    expense_col = None
    for candidate in ["revenue", "sales", "income", "amount"]:
        if candidate in columns:
            revenue_col = columns[candidate]
            break
    for candidate in ["expense", "expenses", "cost", "costs"]:
        if candidate in columns:
            expense_col = columns[candidate]
            break

    if revenue_col is None or expense_col is None:
        return None

    try:
        revenue_series = pd.to_numeric(frame[revenue_col], errors="coerce").fillna(0)
        expense_series = pd.to_numeric(frame[expense_col], errors="coerce").fillna(0)
    except Exception:
        return None

    revenue_total = float(revenue_series.sum())
    expense_total = float(expense_series.sum())
    profit_total = revenue_total - expense_total
    profit_margin = (profit_total / revenue_total * 100) if revenue_total else 0.0

    monthly_revenue = revenue_series.tolist()
    monthly_expenses = expense_series.tolist()
    monthly_profit = [r - e for r, e in zip(monthly_revenue, monthly_expenses)]

    alerts = []
    if profit_margin < 10:
        alerts.append("Profit margin is thin; watch costs closely.")
    if expense_total > revenue_total * 0.6:
        alerts.append("Expenses are taking a large share of revenue.")
    if len(monthly_profit) >= 3 and monthly_profit[-1] < monthly_profit[-2]:
        alerts.append("Profit dipped in the latest period.")

    forecast_revenue = revenue_total + (revenue_total * 0.08)
    forecast_expense = expense_total + (expense_total * 0.05)
    forecast_profit = forecast_revenue - forecast_expense

    return {
        "revenue_total": revenue_total,
        "expense_total": expense_total,
        "profit_total": profit_total,
        "profit_margin": profit_margin,
        "monthly_revenue": monthly_revenue,
        "monthly_expenses": monthly_expenses,
        "monthly_profit": monthly_profit,
        "alerts": alerts,
        "forecast_revenue": forecast_revenue,
        "forecast_expense": forecast_expense,
        "forecast_profit": forecast_profit,
        "health_score": max(0, min(100, int(70 + (profit_margin * 0.3) + min(10, len(alerts) * -2))))
    }


def build_financial_narrative(summary: dict | None, profile: dict) -> str:
    if not summary:
        return "Upload CSV or Excel data with revenue and expense columns to unlock the finance dashboard."

    business_name = profile.get("business_name") or "your business"
    profit_margin = summary.get("profit_margin", 0)
    profit_total = summary.get("profit_total", 0)
    revenue_total = summary.get("revenue_total", 0)
    expense_total = summary.get("expense_total", 0)
    alerts = summary.get("alerts", [])
    if profit_margin > 15:
        direction = "healthy"
    elif profit_margin > 5:
        direction = "stable"
    else:
        direction = "tight"

    alert_text = " " + " ".join(alerts) if alerts else ""
    return (
        f"{business_name} shows a {direction} margin with revenue of KSh {revenue_total:,.0f} and expenses of KSh {expense_total:,.0f}. "
        f"Net profit is KSh {profit_total:,.0f}, so the current trend suggests the business is operating with {direction} financial discipline.{alert_text}"
    )


def _clean_text(value: str) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", text).strip()


def _parse_feed_items(feed_url: str) -> List[dict]:
    try:
        response = requests.get(feed_url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except Exception:
        return []

    entries: List[dict] = []
    for item in root.findall(".//item") + root.findall(".//entry"):
        title = ""
        title_element = item.find("title")
        if title_element is not None:
            title = _clean_text(title_element.text or "") or _clean_text("".join(title_element.itertext()))
        if not title:
            title = _clean_text("".join(item.itertext())[:120])
        link = ""
        for candidate in ["./link", "./id", "./guid"]:
            element = item.find(candidate)
            if element is not None:
                link = _clean_text(element.text or "") or _clean_text("".join(element.itertext()))
                if link:
                    break
        description = ""
        for candidate in ["./description", "./summary", "./content"]:
            element = item.find(candidate)
            if element is not None:
                description = _clean_text("".join(element.itertext()))
                if description:
                    break
        published = ""
        for candidate in ["./pubDate", "./published", "./updated"]:
            element = item.find(candidate)
            if element is not None:
                published = _clean_text(element.text or "")
                if published:
                    break
        source = "Reuters"
        if "bbc" in feed_url.lower():
            source = "BBC"
        elif "google" in feed_url.lower():
            source = "Google News"
        if title and link:
            entries.append({
                "title": title,
                "link": link,
                "summary": description[:220],
                "source": source,
                "published": published,
            })
    return entries[:6]


def fetch_business_headlines() -> List[dict]:
    feed_urls = [
        "https://feeds.feedburner.com/Reuters/BusinessNews",
        "https://feeds.bbci.co.uk/news/business/rss.xml",
        "https://news.google.com/rss/search?q=Kenya+business&hl=en-US&gl=US&ceid=US:en",
    ]

    seen_titles = set()
    headlines: List[dict] = []
    for feed_url in feed_urls:
        for entry in _parse_feed_items(feed_url):
            if entry["title"] in seen_titles:
                continue
            seen_titles.add(entry["title"])
            headlines.append(entry)
            if len(headlines) >= 8:
                return headlines

    if headlines:
        return headlines

    return [
        {
            "title": "Kenyan retail activity remains mixed as households manage costs",
            "summary": "Consumers are balancing spending carefully, which can affect retail, transport, and supplier demand.",
            "source": "Market Brief",
            "link": "#",
            "published": "Today",
        },
        {
            "title": "Global suppliers are adjusting logistics and pricing",
            "summary": "Supply chains remain sensitive to fuel, transport, and import costs.",
            "source": "Market Brief",
            "link": "#",
            "published": "Today",
        },
    ]


def build_news_note(profile: dict, documents: List[Document], headlines: List[dict]) -> str:
    business_name = profile.get("business_name") or "your business"
    industry = profile.get("industry") or "business"
    if headlines:
        first_headline = headlines[0]["title"]
        return (
            f"{business_name} should watch {first_headline.lower()} because it may affect {industry.lower()} operations, pricing, and customer demand. "
            f"Use the headline as a prompt to review suppliers, stock levels, and cash flow this week."
        )
    return f"{business_name} can use this news feed to stay alert to market shifts that may affect {industry.lower()} operations."


def fallback_answer(user_query: str, profile: dict, documents: List[Document], offline_mode: bool = False) -> str:
    profile_name = profile.get("business_name") or "your business"
    plain_text = "\n".join(doc.page_content for doc in documents).lower()
    if "supplier" in plain_text or "quotation" in plain_text:
        recommendation = "Compare supplier quotations carefully, especially delivery and lead time, before committing."
    elif "inventory" in plain_text or "stock" in plain_text:
        recommendation = "Use your inventory history to prioritize high-turn items and reduce dead stock."
    elif "expense" in plain_text or "cost" in plain_text:
        recommendation = "Look for expenses that rose faster than revenue and target those first."
    else:
        recommendation = "Use your uploaded records to identify the highest-value lever for this decision."

    mode_prefix = "Offline mode is active" if offline_mode else "Mshauri is answering from general business reasoning"
    return (
        f"{mode_prefix} for {profile_name}. {recommendation}\n\n"
        f"Your question was: {user_query}. If you upload more documents or add a Hugging Face token, I can ground this advice in your own data."
    )


def build_rag_prompt():
    system_prompt = (
        "You are Mshauri AI, an expert AI business strategist for African SMEs. "
        "Use the user's own documents as the primary source of truth. "
        "For questions in English, Swahili, Sheng, or mixed language, answer naturally in a helpful, business-focused way. "
        "Reason through the business problem, explain the likely cause, and give concrete recommendations. "
        "Use the following business context:\n{context}\n\n"
        "If the answer cannot be grounded in the provided context, say so clearly."
    )
    return ChatPromptTemplate(
        messages=[
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ],
        input_variables=["context", "chat_history", "input"],
    )


def normalize_chat_history(chat_history) -> List[object]:
    if not chat_history:
        return []

    normalized: List[object] = []
    for entry in chat_history:
        if isinstance(entry, (HumanMessage, AIMessage)):
            normalized.append(entry)
            continue

        role = str(entry.get("role", "")).lower() if isinstance(entry, dict) else ""
        content = entry.get("content", "") if isinstance(entry, dict) else str(entry)
        if role == "assistant":
            normalized.append(AIMessage(content=content))
        else:
            normalized.append(HumanMessage(content=content))

    return normalized


def generate_answer(user_query: str, profile: dict, documents: List[Document], llm, vector_store, chat_history=None) -> str:
    if llm == "nvidia":
        try:
            answer = call_nvidia_gemma(user_query, profile, documents, chat_history=chat_history)
            if answer:
                return answer
        except Exception as exc:  # pragma: no cover
            st.warning(f"NVIDIA Gemma request failed, using local fallback: {exc}")

    if llm is not None and vector_store is not None and not st.session_state.get("offline_mode", False):
        try:
            retriever = vector_store.as_retriever(search_kwargs={"k": 4})
            prompt = build_rag_prompt()
            question_answer_chain = create_stuff_documents_chain(llm, prompt)
            rag_chain = create_retrieval_chain(retriever, question_answer_chain)
            history = chat_history if chat_history is not None else st.session_state.chat_history
            normalized_history = normalize_chat_history(history)
            result = rag_chain.invoke({
                "input": user_query,
                "chat_history": normalized_history,
            })
            answer = str(result.get("answer", "") or "").strip()
            if answer:
                return answer
        except Exception as exc:  # pragma: no cover
            st.warning(f"AI reasoning failed, using local fallback: {exc}")

    return fallback_answer(user_query, profile, documents, offline_mode=st.session_state.get("offline_mode", False))


def save_audio_bytes(audio_bytes: bytes, label: str = "voice_note") -> str:
    suffix = ".wav"
    if audio_bytes.startswith(b"ID3") or b"mp3" in audio_bytes[:16]:
        suffix = ".mp3"

    storage_dir = os.path.join(os.path.dirname(__file__), "audio_storage")
    os.makedirs(storage_dir, exist_ok=True)
    file_path = os.path.join(storage_dir, f"{label}_{uuid4().hex}{suffix}")
    with open(file_path, "wb") as handle:
        handle.write(audio_bytes)
    return file_path


def render_audio_recorder(label: str, key: str):
    if audio_recorder is None:
        return None

    try:
        signature = inspect.signature(audio_recorder)
        kwargs = {
            "text": label,
            "key": key,
        }
        if "neutral_color" in signature.parameters:
            kwargs["neutral_color"] = "#0f766e"
        if "recording_color" in signature.parameters:
            kwargs["recording_color"] = "#de1212"
        if "icon_name" in signature.parameters:
            kwargs["icon_name"] = "microphone"
        if "icon_size" in signature.parameters:
            kwargs["icon_size"] = "2x"
        if "sample_rate" in signature.parameters:
            kwargs["sample_rate"] = 16000
        return audio_recorder(**kwargs)
    except Exception:
        return audio_recorder(text=label, key=key)


def submit_message(text: str, mode: str) -> bool:
    message_text = (text or "").strip()
    if not message_text:
        return False

    if mode == "strategist":
        st.session_state.chat_history.append(HumanMessage(content=message_text))
        llm = build_llm()
        reply = generate_answer(
            user_query=message_text,
            profile=st.session_state.business_profile,
            documents=st.session_state.documents,
            llm=llm,
            vector_store=st.session_state.vector_store,
            chat_history=st.session_state.chat_history,
        )
        st.session_state.chat_history.append(AIMessage(content=reply))
        st.session_state.strategist_voice_text = ""
        st.session_state.voice_preview_strategist = ""
        st.session_state.voice_error_strategist = ""
    else:
        st.session_state.whatsapp_history.append({"role": "user", "content": message_text})
        llm = build_llm()
        reply = generate_answer(
            user_query=message_text,
            profile=st.session_state.business_profile,
            documents=st.session_state.documents,
            llm=llm,
            vector_store=st.session_state.vector_store,
            chat_history=st.session_state.whatsapp_history,
        )
        st.session_state.whatsapp_history.append({"role": "assistant", "content": reply})
        st.session_state.whatsapp_voice_text = ""
        st.session_state.voice_preview_whatsapp = ""
        st.session_state.voice_error_whatsapp = ""

    st.rerun()
    return True


def process_voice_note(audio_bytes: bytes, mode: str) -> None:
    if not audio_bytes:
        st.session_state[f"voice_error_{mode}"] = "No audio was captured. Try recording again."
        st.session_state[f"voice_status_{mode}"] = "Failed"
        return

    temp_path = None
    status_key = f"voice_status_{mode}"
    error_key = f"voice_error_{mode}"
    preview_key = f"voice_preview_{mode}"
    st.session_state[error_key] = ""
    st.session_state[status_key] = "Transcribing..."

    try:
        temp_path = save_audio_bytes(audio_bytes, label=mode)
        with st.spinner("Transcribing your voice note..."):
            transcript = transcribe_audio(temp_path)
        if transcript.strip():
            st.session_state[preview_key] = transcript
            st.session_state[status_key] = "Ready"
            st.session_state.voice_notes.append({
                "mode": mode,
                "path": temp_path,
                "transcript": transcript,
            })
            submit_message(transcript, mode)
        else:
            reason = get_last_transcription_error() or "Speech transcription returned no text."
            st.session_state[preview_key] = ""
            st.session_state[status_key] = "Failed"
            st.session_state[error_key] = f"{reason} Please try again or type your message manually."
            st.error(st.session_state[error_key])
    except Exception as exc:  # pragma: no cover
        st.session_state[preview_key] = ""
        st.session_state[status_key] = "Failed"
        st.session_state[error_key] = f"Voice transcription failed: {exc}"
        st.error(st.session_state[error_key])
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


apply_page_styling()

st.markdown(
    """
    <div class='hero-card'>
        <h1>🌍 Mshauri AI</h1>
        <p>Your AI operating system for African SMEs — dashboard first, consultant second, WhatsApp-style when it matters.</p>
        <p>Use your business context, uploaded records, and local guidance to get practical next steps without the clutter of a demo dashboard.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_status_summary()

with st.sidebar:
    st.header("🧠 Business profile")
    with st.form("profile_form"):
        business_name = st.text_input("Business name", value=st.session_state.business_profile.get("business_name", ""))
        industry = st.text_input("Industry", value=st.session_state.business_profile.get("industry", ""))
        location = st.text_input("Location", value=st.session_state.business_profile.get("location", ""))
        employees = st.number_input("Employees", min_value=1, max_value=500, value=int(st.session_state.business_profile.get("employees", 1)))
        years_operating = st.number_input("Years operating", min_value=1, max_value=100, value=int(st.session_state.business_profile.get("years_operating", 1)))
        if st.form_submit_button("Save profile"):
            st.session_state.business_profile = {
                "business_name": business_name,
                "industry": industry,
                "location": location,
                "employees": int(employees),
                "years_operating": int(years_operating),
            }
            st.success("Business profile saved.")

    st.divider()
    st.header("🔐 AI access")
    st.toggle("Offline mode", key="offline_mode", help="Use local analysis and cached insights when no model or internet is available.")
    hf_initial_value = st.session_state.get("huggingface_token") or read_dotenv_setting("HUGGINGFACEHUB_API_TOKEN", "HF_TOKEN") or ""
    nvidia_initial_value = st.session_state.get("nvidia_api_key") or read_dotenv_setting("NVIDIA_API_KEY", "NVAPI_KEY") or ""
    st.session_state.setdefault("huggingface_token_input", hf_initial_value)
    st.session_state.setdefault("nvidia_api_key_input", nvidia_initial_value)
    huggingface_token = st.text_input("Hugging Face token", key="huggingface_token_input", type="password")
    nvidia_key = st.text_input("NVIDIA API key", key="nvidia_api_key_input", type="password")
    if st.button("Save settings"):
        st.session_state.huggingface_token = huggingface_token
        st.session_state.nvidia_api_key = nvidia_key
        if nvidia_key:
            os.environ["NVIDIA_API_KEY"] = nvidia_key
            os.environ.pop("NVAPI_KEY", None)
        else:
            os.environ.pop("NVIDIA_API_KEY", None)
            os.environ.pop("NVAPI_KEY", None)
        resolve_hf_token()
        st.success("Settings saved for this session.")

    with st.expander("🔎 Environment status", expanded=False):
        for check in check_environment():
            st.write(f"{'✅' if check['ok'] else '⚠️'} **{check['name']}** — {check['detail']}")
        st.caption("This checks that credentials are present, not that they're valid — an invalid key still shows ✅ here but will fail at request time.")

    st.divider()
    st.header("📂 Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs, CSVs, Excel files, Word files, or text files",
        accept_multiple_files=True,
        type=["pdf", "csv", "xlsx", "xls", "docx", "txt"],
    )
    if st.button("Process documents"):
        if uploaded_files:
            with st.spinner("Mshauri is indexing your documents..."):
                documents = load_business_documents(uploaded_files)
                st.session_state.documents = documents
                st.session_state.financial_summary = build_financial_summary(uploaded_files)
                st.session_state.news_headlines = fetch_business_headlines()
                embeddings = build_embeddings()
                st.session_state.vector_store = build_vector_store(documents, embeddings)
                st.success(f"Processed {len(documents)} document(s).")
        else:
            st.warning("Please upload at least one document.")

    st.divider()
    if st.button("Reset session"):
        reset_session_state()
        st.rerun()


tabs = st.tabs(["🏠 Dashboard", "💬 AI Strategist", "📱 WhatsApp Assistant", "📁 Documents", "📰 Business News", "⚙ Settings"])

with tabs[0]:
    health = build_local_snapshot(st.session_state.business_profile, st.session_state.documents)
    profile_name = st.session_state.business_profile.get("business_name") or "business owner"
    st.markdown(f"## Good morning {profile_name} 👋")
    st.markdown("Mshauri has already started reviewing your business context for the day.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Business Score", f"{health['score']}/100", "Healthy")
    k2.metric("Documents Indexed", str(health["documents"]), "Ready")
    k3.metric("Risk Signal", f"{health['risk']}/100", "Monitor")
    k4.metric("Offline Ready", "Yes" if st.session_state.get("offline_mode", False) else "Partial", "Local insights")

    st.info(
        "**Today's priorities:**\n"
        + "\n".join(f"• {item}" for item in health["priorities"])
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Daily Strategic Brief")
        st.write("• Review supplier prices and transport costs.")
        st.write("• Increase stock for fast-moving items if your inventory data supports it.")
        st.write("• Follow up on overdue invoices and outstanding payments.")
    with col_b:
        st.subheader("Opportunity Radar")
        st.write("• Schools reopening soon could lift demand for school-related goods.")
        st.write("• Weather changes can affect food, umbrella, and beverage demand.")
        st.write("• Use your uploaded documents to identify where profitability is slipping.")

    st.divider()
    st.subheader("Agent workflow")
    workflow_steps = build_agent_workflow(st.session_state.business_profile, st.session_state.documents)
    for step in workflow_steps:
        status = "✅" if step["done"] else "⏳"
        st.write(f"{status} **{step['title']}** — {step['detail']}")

    st.divider()
    st.subheader("Recommended next actions")
    action_items = []
    if st.session_state.documents:
        action_items.append("Review the strongest revenue or cost signals from your uploaded records.")
        action_items.append("Use the AI strategist for a targeted decision or next-step recommendation.")
    else:
        action_items.append("Upload a few documents so the assistant can ground its guidance in your data.")
    action_items.append("Use the quick prompts below to turn the assistant into an action planner.")
    for item in action_items:
        st.info(item)

with tabs[1]:
    st.subheader("💬 AI Strategist")
    st.write("Speak naturally, in English, Swahili, or Sheng, and Mshauri will reason over your documents and business context.")

    if not st.session_state.chat_history:
        render_empty_state(
            "Start the conversation",
            "Ask about cash flow, suppliers, inventory, or growth priorities and Mshauri will respond with grounded guidance.",
            "Try: 'Why are my profits falling?' or 'What should I focus on this week?'",
        )

    st.caption("🎙️ Hold the microphone button to record a WhatsApp-style voice note. The transcript is inserted into the same chat workflow.")
    status_key = "voice_status_strategist"
    error_key = "voice_error_strategist"
    preview_key = "voice_preview_strategist"
    st.caption(f"Status: {st.session_state.get(status_key, 'Ready')}")

    if st.session_state.get(error_key):
        st.error(st.session_state[error_key])

    if audio_recorder is not None:
        audio_bytes = render_audio_recorder("Record your voice note", "strategist_voice")
        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")
            if st.button("Send voice note", key="strategist_voice_send"):
                process_voice_note(audio_bytes, "strategist")
    else:
        st.warning("The microphone recorder is unavailable in this environment. Please type your message instead.")

    if st.session_state.get(preview_key):
        st.text_area("Transcript preview", st.session_state[preview_key], key="strategist_preview", disabled=True)

    prompt_suggestions = build_agent_prompt_suggestions(st.session_state.business_profile, st.session_state.documents)
    st.caption("Suggested prompts")
    prompt_cols = st.columns(min(3, len(prompt_suggestions)))
    for col, prompt in zip(prompt_cols, prompt_suggestions):
        if col.button(prompt, key=f"prompt_{prompt[:10]}"):
            st.session_state["strategist_voice_text"] = prompt
            st.session_state["strategist_text"] = prompt
            st.rerun()

    strategist_input = st.text_input("Ask your strategist", value=st.session_state.get("strategist_voice_text", ""), key="strategist_text")
    if st.button("Send to strategist") and strategist_input.strip():
        submit_message(strategist_input, "strategist")

    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        else:
            with st.chat_message("assistant", avatar="🌍"):
                st.write(message.content)

with tabs[2]:
    st.subheader("📱 WhatsApp Assistant")
    st.write("This mode is designed for quick, familiar business conversations that feel like chatting with a trusted advisor.")

    if not st.session_state.whatsapp_history:
        render_empty_state(
            "Keep it conversational",
            "Use this space for quick, high-signal questions that feel natural and immediate.",
            "Try: 'How do I fix cash flow?' or 'Summarize the latest business risk.'",
        )

    st.caption("🎙️ Record a quick voice note and it will be transcribed into the chat automatically.")
    status_key = "voice_status_whatsapp"
    error_key = "voice_error_whatsapp"
    preview_key = "voice_preview_whatsapp"
    st.caption(f"Status: {st.session_state.get(status_key, 'Ready')}")

    if st.session_state.get(error_key):
        st.error(st.session_state[error_key])

    if audio_recorder is not None:
        audio_bytes = render_audio_recorder("Record your voice note", "whatsapp_voice")
        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")
            if st.button("Send voice note", key="whatsapp_voice_send"):
                process_voice_note(audio_bytes, "whatsapp")
    else:
        st.warning("The microphone recorder is unavailable in this environment. Please type your message instead.")

    if st.session_state.get(preview_key):
        st.text_area("Transcript preview", st.session_state[preview_key], key="whatsapp_preview", disabled=True)

    whatsapp_input = st.text_input("Send a quick message", value=st.session_state.get("whatsapp_voice_text", ""), key="whatsapp_text")
    if st.button("Send WhatsApp-style message") and whatsapp_input.strip():
        submit_message(whatsapp_input, "whatsapp")

    for entry in st.session_state.whatsapp_history:
        if entry["role"] == "user":
            st.markdown(f"**You:** {entry['content']}")
        else:
            st.markdown(f"**Mshauri:** {entry['content']}")
            st.caption("Business advice ready for your next step.")

with tabs[3]:
    st.subheader("📁 Document intelligence")
    financial_summary = st.session_state.get("financial_summary")
    if not st.session_state.documents:
        render_empty_state(
            "Upload your business records",
            "Add PDFs, CSVs, Excel files, or Word documents to unlock grounded analysis and a finance dashboard.",
            "A few clean records are enough to start getting useful insights.",
        )
    if st.session_state.documents:
        if financial_summary is None:
            financial_summary = build_financial_summary([type("DocWrapper", (), {"name": doc.metadata.get("source", ""), "getvalue": lambda self: doc.page_content.encode("utf-8")})() for doc in st.session_state.documents])

        if financial_summary is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Revenue", f"KSh {financial_summary['revenue_total']:,.0f}")
            c2.metric("Expenses", f"KSh {financial_summary['expense_total']:,.0f}")
            c3.metric("Profit", f"KSh {financial_summary['profit_total']:,.0f}")
            c4.metric("Health", f"{financial_summary['health_score']}/100")

            st.divider()
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.subheader("Revenue vs Expenses")
                chart_df = pd.DataFrame({
                    "Period": list(range(1, len(financial_summary['monthly_revenue']) + 1)),
                    "Revenue": financial_summary['monthly_revenue'],
                    "Expenses": financial_summary['monthly_expenses'],
                })
                st.line_chart(chart_df.set_index("Period"))
            with chart_col2:
                st.subheader("Profit trend")
                profit_df = pd.DataFrame({
                    "Period": list(range(1, len(financial_summary['monthly_profit']) + 1)),
                    "Profit": financial_summary['monthly_profit'],
                })
                st.bar_chart(profit_df.set_index("Period"))

            st.subheader("Smart alerts")
            for alert in financial_summary['alerts']:
                st.warning(alert)

            st.subheader("Forecast")
            forecast_df = pd.DataFrame({
                "Item": ["Revenue", "Expenses", "Profit"],
                "Next month": [financial_summary['forecast_revenue'], financial_summary['forecast_expense'], financial_summary['forecast_profit']],
            })
            st.bar_chart(forecast_df.set_index("Item"))

            st.subheader("AI narrative")
            st.info(build_financial_narrative(financial_summary, st.session_state.business_profile))
        else:
            st.info("Upload CSV or Excel files with revenue and expense columns to unlock the finance dashboard.")

        st.divider()
        st.subheader("Uploaded documents")
        for doc in st.session_state.documents:
            with st.expander(doc.metadata.get("source", "Uploaded document")):
                preview = doc.page_content[:500]
                st.write(preview + ("..." if len(doc.page_content) > 500 else ""))
    else:
        st.info("Upload documents to let Mshauri ground its guidance in your records.")

with tabs[4]:
    st.subheader("📰 Business News")
    headlines = st.session_state.get("news_headlines") or fetch_business_headlines()
    if not headlines:
        render_empty_state(
            "Live updates are loading",
            "Business headlines will appear here once the feed is available.",
            "You can still use the app while the news feed refreshes.",
        )
    st.info(build_news_note(st.session_state.business_profile, st.session_state.documents, headlines))
    st.caption("Live briefings are fetched from public RSS feeds such as Reuters, BBC Business, and Google News.")
    for headline in headlines:
        with st.expander(f"{headline['title']} ({headline['source']})"):
            if headline.get("published"):
                st.caption(headline["published"])
            if headline.get("summary"):
                st.write(headline["summary"])
            if headline.get("link") and headline["link"] != "#":
                st.link_button("Open source", headline["link"])

with tabs[5]:
    st.subheader("⚙ Settings")
    st.write("Voice input uses your browser's speech recognition when supported. Chrome and Edge work best.")
    st.write(f"Hugging Face token configured: {'Yes' if resolve_hf_token() else 'No'}")
    st.write(f"Offline mode: {'Enabled' if st.session_state.get('offline_mode', False) else 'Disabled'}")
    st.write("The app can still provide local business guidance and document-based insights without cloud reasoning.")