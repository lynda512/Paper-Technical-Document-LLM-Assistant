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
        base_url="http://example-host:9999/v1", api_key="test-key", timeout=300.0, max_retries=0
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


# --- LM Studio's broken-model state (issue #22) ---------------------------------------
import httpx  # noqa: E402
import openai  # noqa: E402
import pytest  # noqa: E402

from src.llm import client as client_module  # noqa: E402

URL = "http://127.0.0.1:1234/v1/chat/completions"


def _bad_request(text=""):
    response = httpx.Response(400, request=httpx.Request("POST", URL))
    return openai.BadRequestError(f"Error code: 400 - {text}", response=response, body={"error": text})


def _ok(content="hello"):
    resp = MagicMock()
    resp.choices[0].message.content = content
    return resp


def _client_with(side_effects, **kwargs):
    """LLMClient whose completions.create returns/raises side_effects in order."""
    with patch("src.llm.client.openai.OpenAI") as mock_openai_cls:
        mock = MagicMock()
        mock.chat.completions.create.side_effect = side_effects
        mock_openai_cls.return_value = mock
        llm = LLMClient("llama", base_url="http://127.0.0.1:1234/v1", api_key="k", **kwargs)
    return llm, mock.chat.completions.create


def test_bad_request_that_a_ping_passes_is_a_plain_error():
    # e.g. a prompt over the context length: the model itself is fine
    llm, create = _client_with([_bad_request("context length exceeded"), _ok("p")])
    result = llm.chat(system="sys", messages=[])

    assert result["status"] == "error"
    assert "context length exceeded" in result["answer"]
    assert create.call_count == 2


def test_model_failing_even_a_ping_is_a_model_error_with_reload_advice():
    llm, _ = _client_with([_bad_request(""), _bad_request("")])
    with patch.object(LLMClient, "reload_model") as reload_model:
        result = llm.chat(system="sys", messages=[])

    assert result["status"] == "model_error"
    assert "lms unload llama" in result["answer"] and "lms load llama" in result["answer"]
    assert "Connection Error" not in result["answer"]  # the server is reachable
    reload_model.assert_not_called()  # auto_reload is off by default


def test_auto_reload_recovers_and_retries_once():
    llm, create = _client_with([_bad_request(""), _bad_request(""), _ok("recovered")], auto_reload=True)
    with patch.object(LLMClient, "reload_model", return_value=True) as reload_model:
        result = llm.chat(system="sys", messages=[])

    assert result == {"answer": "recovered", "status": "success"}
    reload_model.assert_called_once()
    assert create.call_count == 3


def test_auto_reload_that_fails_still_reports_model_error():
    llm, _ = _client_with([_bad_request("ErrorDeviceLost"), _bad_request("")], auto_reload=True)
    with patch.object(LLMClient, "reload_model", return_value=False):
        result = llm.chat(system="sys", messages=[])

    assert result["status"] == "model_error"
    assert "ErrorDeviceLost" in result["answer"]


def test_connection_failure_keeps_the_reachability_hint():
    error = openai.APIConnectionError(request=httpx.Request("POST", URL))
    llm, _ = _client_with([error])
    result = llm.chat(system="sys", messages=[])

    assert result["status"] == "error"
    assert "reachable at http://127.0.0.1:1234/v1" in result["answer"]


def test_reload_model_unloads_then_loads_with_lms(monkeypatch):
    monkeypatch.setattr(client_module, "find_lms", lambda: "lms")
    llm, _ = _client_with([])
    with patch("src.llm.client.subprocess.run") as run:
        assert llm.reload_model() is True

    commands = [c.args[0] for c in run.call_args_list]
    assert commands == [["lms", "unload", "llama"], ["lms", "load", "llama", "--identifier", "llama", "-y"]]


@pytest.mark.parametrize("base_url, lms", [("http://gpu-box:1234/v1", "lms"), ("http://127.0.0.1:1234/v1", None)])
def test_reload_model_needs_local_server_and_lms(monkeypatch, base_url, lms):
    monkeypatch.setattr(client_module, "find_lms", lambda: lms)
    with patch("src.llm.client.openai.OpenAI"):
        llm = LLMClient("llama", base_url=base_url, api_key="k")
    with patch("src.llm.client.subprocess.run") as run:
        assert llm.reload_model() is False
    run.assert_not_called()


def test_chat_sends_no_system_message_when_system_is_empty():
    # Some chat templates (Mistral 7B Instruct) reject the system role outright.
    with patch("src.llm.client.openai.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value.choices[0].message.content = "ok"
        mock_openai_cls.return_value = mock_client

        LLMClient().chat(system="", messages=[{"role": "user", "content": "hi"}])

    sent = mock_client.chat.completions.create.call_args.kwargs["messages"]
    assert sent == [{"role": "user", "content": "hi"}]
