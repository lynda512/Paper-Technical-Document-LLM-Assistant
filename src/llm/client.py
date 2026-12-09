import os
import openai
from typing import Dict, List, Optional

class LLMClient:
    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        # Explicit arguments (from src.config.Settings via RAGConfig) win; otherwise fall
        # back to the env vars. LLM_BASE_URL lets this reach a host-machine LM Studio
        # server from inside a container (e.g. http://host.docker.internal:1234/v1).
        self.api_base = base_url or os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "lm-studio")
        self.model_name = model_name or os.getenv("LLM_MODEL_NAME", "meta-llama-3-8b-instruct")

        self.client = openai.OpenAI(
            base_url=self.api_base,
            api_key=self.api_key,
            timeout=120.0
        )

    def chat(self, system: str, messages: List[Dict]) -> Dict:
        """
        Sends RAG context to the LLM.
        Always returns a dictionary to prevent 'NoneType' errors in UI.
        """
        formatted_messages = [{"role": "system", "content": system}] + messages

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=formatted_messages,
                temperature=0.1, # Critical for 'Trustworthy AI' faithfulness
                max_tokens=900
            )
            return {"answer": response.choices[0].message.content, "status": "success"}
        except Exception as e:
            # Return a dict instead of a raw string to keep UI subscriptable
            return {
                "answer": f"❌ Connection Error: Ensure your LLM server is reachable at {self.api_base}. Detail: {str(e)}",
                "status": "error"
            }