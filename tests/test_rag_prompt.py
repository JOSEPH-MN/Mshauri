from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.language_models.fake import FakeListLLM

from app import build_rag_prompt


def test_rag_prompt_has_required_inputs():
    prompt = build_rag_prompt()
    assert "context" in prompt.input_variables
    assert "chat_history" in prompt.input_variables
    assert "input" in prompt.input_variables

    create_stuff_documents_chain(FakeListLLM(responses=["ok"]), prompt)
