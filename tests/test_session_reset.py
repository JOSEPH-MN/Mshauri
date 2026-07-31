import app


def test_reset_session_state_restores_defaults(monkeypatch):
    app.st.session_state.clear()
    app.st.session_state["chat_history"] = ["old"]
    app.reset_session_state()
    assert app.st.session_state["chat_history"] == []
    assert app.st.session_state["whatsapp_history"] == []
    assert app.st.session_state["voice_status_strategist"] == "Ready"


def test_normalize_chat_history_converts_whatsapp_entries():
    entries = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    normalized = app.normalize_chat_history(entries)
    assert len(normalized) == 2
    assert normalized[0].content == "hello"
    assert normalized[1].content == "hi"
