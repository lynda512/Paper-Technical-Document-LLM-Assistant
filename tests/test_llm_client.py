from unittest.mock import MagicMock, patch

from src.llm.client import LLMClient


def test_reads_config_from_env_vars(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://example-host:9999/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL_NAME", "my-model")

    with patch("src.llm.client.openai.OpenAI") as mock_openai:
        client = LLMClient()

    assert client.api_base == "http://example-host:9999/v1"
    assert client.api_key == "test-key"
    assert client.model_name == "my-model"
    mock_openai.assert_called_once_with(
        base_url="http://example-host:9999/v1", api_key="test-key", timeout=120.0
    )


def test_explicit_args_override_env_vars(monkeypatch):
    # RAGPipeline passes the validated settings explicitly; they must win over the env.
    monkeypatch.setenv("LLM_MODEL_NAME", "env-model")
    monkeypatch.setenv("LLM_BASE_URL", "http://env-host/v1")

    with patch("src.llm.client.openai.OpenAI"):
        client = LLMClient("cfg-model", base_url="http://cfg-host/v1", api_key="cfg-key")

    assert (client.model_name, client.api_base, client.api_key) == ("cfg-model", "http://cfg-host/v1", "cfg-key")


def test_chat_returns_success_dict_on_valid_response(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    with patch("src.llm.client.openai.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "hello"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        client = LLMClient()
        result = client.chat(system="sys", messages=[{"role": "user", "content": "hi"}])

    assert result == {"answer": "hello", "status": "success"}


def test_chat_returns_error_dict_on_exception():
    with patch("src.llm.client.openai.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("boom")
        mock_openai_cls.return_value = mock_client

        client = LLMClient()
        result = client.chat(system="sys", messages=[])

    assert result["status"] == "error"
    assert "boom" in result["answer"]
