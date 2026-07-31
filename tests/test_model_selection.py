import app


def test_build_llm_prefers_huggingface_when_token_present(monkeypatch):
    created = []

    class DummyHF:
        def __init__(self, **kwargs):
            created.append(("hf", kwargs))

    class DummyGroq:
        def __init__(self, **kwargs):
            created.append(("groq", kwargs))

    monkeypatch.setattr(app, "ChatHuggingFace", DummyHF)
    monkeypatch.setattr(app, "ChatGroq", DummyGroq)
    monkeypatch.setattr(app, "resolve_hf_token", lambda: "hf-token")
    monkeypatch.setenv("GROQ_API_KEY", "bad-key")

    llm = app.build_llm()

    assert isinstance(llm, DummyHF)
    assert created[0][0] == "hf"


def test_generate_answer_falls_back_when_chain_fails(monkeypatch):
    class RaisingChain:
        def invoke(self, payload):
            raise RuntimeError("auth failed")

    class DummyRetriever:
        def as_retriever(self, **kwargs):
            return object()

    monkeypatch.setattr(app, "create_retrieval_chain", lambda retriever, question_answer_chain: RaisingChain())
    monkeypatch.setattr(app, "create_stuff_documents_chain", lambda llm, prompt: object())
    monkeypatch.setattr(app.st.session_state, "offline_mode", False)

    result = app.generate_answer(
        "help me",
        profile={},
        documents=[],
        llm=object(),
        vector_store=DummyRetriever(),
        chat_history=[],
    )

    assert "Mshauri is answering from general business reasoning" in result
