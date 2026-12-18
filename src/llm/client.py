import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import openai

logger = logging.getLogger(__name__)

# chat() statuses. MODEL_ERROR: the server answers, but the loaded model fails every
# request (LM Studio after a broken KV-cache or a lost GPU device) until it is reloaded.
SUCCESS, ERROR, MODEL_ERROR = "success", "error", "model_error"

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def find_lms() -> Optional[str]:
    """Path of LM Studio's `lms` CLI: on PATH, or in its default install folder."""
    found = shutil.which("lms")
    if found:
        return found
    for name in ("lms.exe", "lms"):
        candidate = Path.home() / ".lmstudio" / "bin" / name
        if candidate.is_file():
            return str(candidate)
    return None


class LLMClient:
    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        auto_reload: bool = False,
        timeout: float = 300.0,
    ):
        # Explicit arguments (from src.config.Settings via RAGConfig) win; otherwise fall
        # back to the env vars. LLM_BASE_URL lets this reach a host-machine LM Studio
        # server from inside a container (e.g. http://host.docker.internal:1234/v1).
        self.api_base = base_url or os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "lm-studio")
        self.model_name = model_name or os.getenv("LLM_MODEL_NAME", "meta-llama-3-8b-instruct")
        # Reload a broken model with `lms` and retry once. Only possible when LM Studio
        # runs on this machine, so it is ignored for remote servers.
        self.auto_reload = auto_reload

        # No automatic retries: a local server keeps generating a request the client gave
        # up on, so a resent request queues behind it and doubles the load.
        self.client = openai.OpenAI(
            base_url=self.api_base,
            api_key=self.api_key,
            timeout=timeout,
            max_retries=0,
        )

    def _complete(self, messages: List[Dict], max_tokens: int = 900) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.1,  # Critical for 'Trustworthy AI' faithfulness
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def chat(self, system: str, messages: List[Dict]) -> Dict:
        """
        Sends RAG context to the LLM.
        Always returns {"answer", "status"} (status: success | error | model_error), so the
        UI and API can show a failure instead of crashing. An empty `system` sends no system
        message, for models whose chat template rejects that role (e.g. Mistral 7B Instruct).
        """
        formatted_messages = ([{"role": "system", "content": system}] if system else []) + messages

        try:
            return {"answer": self._complete(formatted_messages), "status": SUCCESS}
        except openai.APIConnectionError as e:  # includes timeouts
            return {
                "answer": f"❌ Connection Error: Ensure your LLM server is reachable at {self.api_base}. Detail: {e}",
                "status": ERROR,
            }
        except openai.BadRequestError as e:
            if not self.model_is_broken():
                return {"answer": f"❌ The LLM server rejected the request: {_detail(e)}", "status": ERROR}
            if self.auto_reload and self.reload_model():
                try:
                    return {"answer": self._complete(formatted_messages), "status": SUCCESS}
                except openai.APIError as retry_error:
                    logger.warning("Request still failing after reloading the model: %s", retry_error)
            return {"answer": self.model_error_message(_detail(e)), "status": MODEL_ERROR}
        except Exception as e:
            return {"answer": f"❌ LLM request failed: {e}", "status": ERROR}

    def model_is_broken(self) -> bool:
        """
        True if the server rejects even a one-token "ping". A 400 on a real request can be
        the request's fault (e.g. a prompt over the context length); a 400 on a trivial
        one means the loaded model itself is failing. LM Studio's error text for this state
        varies ("inconsistent sequence positions", "vk::Queue::submit: ErrorDeviceLost",
        or empty), so the probe does not rely on it.
        """
        try:
            self._complete([{"role": "user", "content": "ping"}], max_tokens=1)
            return False
        except openai.BadRequestError:
            return True
        except openai.APIError:
            return False  # some other failure (connection, server error): not this state

    def reload_model(self) -> bool:
        """Unload and reload the model with LM Studio's `lms` CLI. True if both succeed."""
        lms = find_lms()
        if urlparse(self.api_base).hostname not in LOCAL_HOSTS or lms is None:
            logger.warning("Cannot reload %s: LM Studio's lms CLI is not available locally.", self.model_name)
            return False
        logger.warning("Model %s is failing every request; reloading it with lms.", self.model_name)
        try:
            for args in (["unload", self.model_name],
                         ["load", self.model_name, "--identifier", self.model_name, "-y"]):
                subprocess.run([lms, *args], check=True, capture_output=True, timeout=300)
        except (subprocess.SubprocessError, OSError) as e:
            logger.warning("Reloading %s failed: %s", self.model_name, e)
            return False
        return True

    def model_error_message(self, detail: str) -> str:
        return (
            f"❌ The LLM server at {self.api_base} is running, but the model '{self.model_name}' "
            f"fails every request (LM Studio's broken KV-cache or GPU state). Reload the model: "
            f"unload and load it again in LM Studio, or run `lms unload {self.model_name}` and "
            f"`lms load {self.model_name}`. Server said: {detail or '(empty error)'}"
        )


def _detail(error: openai.APIError) -> str:
    """The server's error text, e.g. LM Studio's {"error": "..."} body."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body.get("error")
        if isinstance(inner, dict):
            return str(inner.get("message", ""))
        if inner is not None:
            return str(inner)
    return str(getattr(error, "message", "") or error)
