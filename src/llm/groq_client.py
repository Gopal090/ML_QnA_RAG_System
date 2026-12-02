"""Thin wrapper around the Groq chat-completions API."""

import os

from dotenv import load_dotenv

from src.prompts.templates import SYSTEM_PROMPT, build_user_prompt
from src.utils.helpers import ROOT, setup_logger

logger = setup_logger("llm")


class GroqLLM:
    def __init__(self, model: str, temperature: float = 0.1, max_tokens: int = 700):
        from groq import Groq

        load_dotenv(ROOT / ".env")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def answer(self, question: str, chunks: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, chunks)},
            ],
        )
        return (response.choices[0].message.content or "").strip()
