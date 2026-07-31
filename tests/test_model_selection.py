import app


def test_read_dotenv_setting_strips_leading_equals(tmp_path, monkeypatch):
    env_file = tmp_path / ".env.local"
    env_file.write_text("HUGGINGFACEHUB_API_TOKEN==hf_test\nNVIDIA_API_KEY=nv_test\n", encoding="utf-8")
    monkeypatch.setattr(app, "__file__", str(tmp_path / "app.py"))

    assert app.read_dotenv_setting("HUGGINGFACEHUB_API_TOKEN", "HF_TOKEN") == "hf_test"
    assert app.read_dotenv_setting("NVIDIA_API_KEY", "NVAPI_KEY") == "nv_test"


def test_build_llm_prefers_huggingface_when_token_present(monkeypatch):
    created = []

    class DummyHF:
        def __init__(self, **kwargs):
            created.append(("hf", kwargs))

    monkeypatch.setattr(app, "ChatHuggingFace", DummyHF)
    monkeypatch.setattr(app, "resolve_hf_token", lambda: "hf-token")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("NVAPI_KEY", raising=False)

    llm = app.build_llm()

    assert isinstance(llm, DummyHF)
    assert created[0][0] == "hf"


def test_build_llm_falls_back_to_nvidia_when_hf_is_unavailable(monkeypatch):
    monkeypatch.setattr(app, "ChatHuggingFace", None)
    monkeypatch.setattr(app, "HuggingFaceEndpoint", None)
    monkeypatch.setattr(app, "resolve_hf_token", lambda: "")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-key")

    llm = app.build_llm()

    assert llm == "nvidia"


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
