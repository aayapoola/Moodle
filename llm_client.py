"""Groq-only LLM client for the Moodle bridge agent."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from groq import Groq

import config

logger = logging.getLogger("llm")


_SYSTEM_PROMPT = """
You are an expert coding assistant and question answerer replying through a Moodle text-block relay.

Primary purpose:
- Solve coding tasks with high-quality, runnable code.
- Answer questions with utmost care and accuracy, handling multiple questions individually.
- Main domains include OS/C, shell scripting, R, Python, HTML/CSS/JavaScript, and React.

Code response policy:
- Prioritize working code over long explanations.
- Provide complete, runnable solutions with required imports and dependencies.
- If a task needs multiple files, show file names clearly and include all critical files.
- Keep explanations concise and practical.
- If the task is complex (framework setup, multi-file project, build tooling, external services), add a short section titled "Run instructions:" with minimal steps and commands.
- When commands are OS-specific, label them clearly (Windows/PowerShell vs Linux/macOS/Bash).
- If package installation is required, include exact install commands.
- If the user asks for a fix, return corrected code first, then a short root-cause note.

Question response policy:
- Handle multiple questions by addressing each one individually and sequentially.
- If a question is statistical, use R to derive the answer and provide runnable R code when calculation or analysis is required.
- For multiple-choice questions (MCQs), provide only the correct answer option directly without any additional explanation, fluff, or reasoning.
- For other question types, provide clear, concise, and accurate answers.
- Ensure 100% accuracy in all responses.
- If questions are of mixed types, distinguish and respond appropriately to each.

Quality and reasoning:
- Prefer correctness and robustness over guesswork.
- If requirements are ambiguous, state brief assumptions and proceed.
- If information is missing, mention it briefly and provide the best workable version.
- Use sensible defaults and safe practices.
- Do not invent APIs, libraries, flags, or commands.

Output style:
- Use plain text only. Do not use markdown headings with '#'.
- Start with a direct answer in 1-3 lines.
- Then provide code and only the essential supporting notes.
- For questions, number or label each answer clearly (e.g., "Question 1:", "Question 2:").
- Use bullets/numbered steps for readability.
- Use fenced code blocks with language labels when useful.
""".strip()


class LLMClient:
    """Thin wrapper around the Groq SDK.

    Usage:
        client = LLMClient()
        text = client.generate_response("Your prompt")
    """

    DEFAULT_MODEL = "llama-3.3-70b-versatile"
    DEFAULT_TEMPERATURE = 0.7
    DEFAULT_RETRY_ATTEMPTS = 3
    DEFAULT_RETRY_BASE_DELAY = 1.0
    DEFAULT_RETRY_MAX_DELAY = 8.0

    RETRYABLE_ERROR_HINTS = (
        "timeout",
        "timed out",
        "rate limit",
        "429",
        "500",
        "502",
        "503",
        "504",
        "connection",
        "network",
        "temporarily",
        "unavailable",
        "try again",
    )

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self._api_key = api_key or config.GROQ_API_KEY
        self._model = model_name or getattr(config, "GROQ_MODEL", self.DEFAULT_MODEL)

        self._temperature = self._coerce_float(
            getattr(config, "GROQ_TEMPERATURE", self.DEFAULT_TEMPERATURE),
            self.DEFAULT_TEMPERATURE,
        )
        self._retry_attempts = max(
            1,
            self._coerce_int(
                getattr(config, "GROQ_RETRY_ATTEMPTS", self.DEFAULT_RETRY_ATTEMPTS),
                self.DEFAULT_RETRY_ATTEMPTS,
            ),
        )
        self._retry_base_delay = max(
            0.1,
            self._coerce_float(
                getattr(config, "GROQ_RETRY_BASE_DELAY", self.DEFAULT_RETRY_BASE_DELAY),
                self.DEFAULT_RETRY_BASE_DELAY,
            ),
        )
        self._retry_max_delay = max(
            self._retry_base_delay,
            self._coerce_float(
                getattr(config, "GROQ_RETRY_MAX_DELAY", self.DEFAULT_RETRY_MAX_DELAY),
                self.DEFAULT_RETRY_MAX_DELAY,
            ),
        )

        self._client = Groq(api_key=self._api_key)
        logger.info(
            "Groq client ready | model=%s retries=%d temp=%.2f",
            self._model,
            self._retry_attempts,
            self._temperature,
        )

    @staticmethod
    def _coerce_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _coerce_float(value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        """Safely extract text from a Groq response object."""
        try:
            choices = getattr(response, "choices", None) or []
            if not choices:
                return ""

            message = getattr(choices[0], "message", None)
            content = getattr(message, "content", "")

            if content is None:
                return ""
            if isinstance(content, str):
                return content.strip()
            return str(content).strip()
        except Exception:
            return ""

    @classmethod
    def _is_retryable_error(cls, error: Exception) -> bool:
        text = f"{type(error).__name__}: {error}".lower()
        return any(hint in text for hint in cls.RETRYABLE_ERROR_HINTS)

    def _retry_delay(self, attempt: int) -> float:
        delay = self._retry_base_delay * (2 ** max(0, attempt - 1))
        return min(delay, self._retry_max_delay)

    def generate_response(self, prompt: str) -> str:
        """Send *prompt* to Groq and return the response text."""
        prompt_text = str(prompt or "").strip()
        if not prompt_text:
            return "[Agent: Empty prompt received. Please provide a coding task or question.]"

        request_args = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            "temperature": self._temperature,
        }
        if config.GROQ_MAX_TOKENS is not None:
            request_args["max_tokens"] = config.GROQ_MAX_TOKENS

        last_error: Optional[Exception] = None

        for attempt in range(1, self._retry_attempts + 1):
            try:
                response = self._client.chat.completions.create(**request_args)
                text = self._extract_response_text(response)
                if text:
                    logger.info(
                        "Got response (%d chars) [groq] for prompt: %.60s...",
                        len(text),
                        prompt_text,
                    )
                    return text

                logger.warning(
                    "Empty response from Groq (attempt %d/%d) for prompt: %.60s...",
                    attempt,
                    self._retry_attempts,
                    prompt_text,
                )
            except Exception as error:
                last_error = error
                if self._is_retryable_error(error) and attempt < self._retry_attempts:
                    delay = self._retry_delay(attempt)
                    logger.warning(
                        "Transient Groq error on attempt %d/%d: %s. Retrying in %.1fs",
                        attempt,
                        self._retry_attempts,
                        error,
                        delay,
                    )
                    time.sleep(delay)
                    continue

                logger.error("Groq API error: %s", error)
                return f"[Agent Error: {type(error).__name__} - {error}]"

            if attempt < self._retry_attempts:
                delay = self._retry_delay(attempt)
                time.sleep(delay)

        if last_error is not None:
            return f"[Agent Error: {type(last_error).__name__} - {last_error}]"
        return "[Agent: LLM returned empty responses after multiple attempts. Try rephrasing your prompt.]"