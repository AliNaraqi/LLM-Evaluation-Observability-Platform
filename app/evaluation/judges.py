from __future__ import annotations

from typing import Any


class EvaluationJudge:
    def __init__(self, provider: str = "openai", model: str | None = None, api_key: str | None = None):
        self.provider = (provider or "openai").lower()
        self.model = model
        self.api_key = api_key
        self.llm = self._build_llm()

    def _build_llm(self) -> Any:
        if self.provider == "openai":
            try:
                from langchain_openai import ChatOpenAI

                return ChatOpenAI(model=self.model or "gpt-4o-mini", api_key=self.api_key)
            except Exception:
                return None

        if self.provider in {"anthropic", "claude"}:
            try:
                from langchain_anthropic import ChatAnthropic

                return ChatAnthropic(model=self.model or "claude-3-5-sonnet-latest", api_key=self.api_key)
            except Exception:
                return None

        if self.provider in {"google", "gemini"}:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                return ChatGoogleGenerativeAI(model=self.model or "gemini-1.5-pro", google_api_key=self.api_key)
            except Exception:
                return None

        if self.provider in {"azure", "azure_openai"}:
            try:
                from langchain_openai import AzureChatOpenAI

                return AzureChatOpenAI(model=self.model or "gpt-4o-mini", api_key=self.api_key)
            except Exception:
                return None

        return None

    @property
    def available(self) -> bool:
        return self.llm is not None


def build_evaluation_judge(
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
) -> EvaluationJudge:
    return EvaluationJudge(provider=provider, model=model, api_key=api_key)
