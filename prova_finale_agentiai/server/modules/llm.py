#IMPORT
import os
import modules.costanti as costanti
import modules.tools as tools
from functools import cache
from pydantic import BaseModel
from typing import Type, TypeVar, Optional
from langchain_openai import ChatOpenAI

T = TypeVar("T", bound=BaseModel)

#LLM
class ApiLLM:
    """Modello chat remoto tramite endpoint compatibile OpenAI."""

    def __init__(self, api_key: str):
        self._chat = ChatOpenAI(
            model= costanti.MODEL_NAME,
            base_url= costanti.LLM_API_BASE_URL,
            api_key=api_key,
            temperature=0,
            max_tokens=2048,
            max_retries=6,
            reasoning_effort="low"
        )
        self._chat_with_tools = self._chat.bind_tools(tools.TOOL_SCHEMAS, tool_choice="auto")

    @property
    def chat_model(self) -> ChatOpenAI:
        """Il modello LangChain sottostante (servirà all'agente della fase online)."""
        return self._chat

    def invoke(self, prompt: str | list, schema: Optional[Type[T]] = None, use_tools: bool = False):
        if schema is not None and use_tools:
            raise ValueError("schema e use_tools non possono essere usati insieme")

        if schema is not None:
            return self._chat.with_structured_output(schema, method="json_schema").invoke(prompt)
        if use_tools:
            return self._chat_with_tools.invoke(prompt)

        return self._chat.invoke(prompt).content

@cache
def get_llm() -> ApiLLM:
    """Restituisce (una sola volta) il modello, controllando che API_KEY sia impostata nel file .env"""
    api_key = os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError("Chiave API mancante: imposta la variabile d'ambiente API_KEY.")
    return ApiLLM(api_key)