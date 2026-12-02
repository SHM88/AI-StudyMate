"""LM Studio OpenAI-compatible client with friendly offline errors."""

from __future__ import annotations

from dataclasses import dataclass

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

import config


class LLMUnavailableError(RuntimeError):
    """Raised when LM Studio server or model is not available."""


@dataclass
class LLMResponse:
    content: str
    model: str


def get_client(
    base_url: str | None = None,
    api_key: str | None = None,
) -> OpenAI:
    return OpenAI(
        base_url=base_url or config.LM_STUDIO_BASE_URL,
        api_key=api_key or config.LM_STUDIO_API_KEY,
        timeout=60.0,
    )


def friendly_connection_message(exc: Exception | None = None) -> str:
    base = config.LM_STUDIO_BASE_URL
    model = config.MODEL_ID
    return (
        "LM Studio does not appear to be running or reachable.\n\n"
        f"Expected API: `{base}`\n"
        f"Configured model ID: `{model}`\n\n"
        "To fix this:\n"
        "1. Install and open [LM Studio](https://lmstudio.ai).\n"
        "2. Download a small Qwen Instruct model (e.g. ~3B–4B quantized).\n"
        "3. Load the model, then start the local server (Developer tab).\n"
        "4. Copy the exact model ID into `config.py` → `MODEL_ID`.\n"
        "5. Keep the server running and try again.\n\n"
        "You can still upload PDFs and browse the UI without the model."
        + (f"\n\nTechnical detail: {exc}" if exc else "")
    )


def check_server(client: OpenAI | None = None) -> tuple[bool, str]:
    """Return (ok, message). Does not raise."""
    client = client or get_client()
    try:
        models = client.models.list()
        ids = [m.id for m in getattr(models, "data", []) or []]
        if not ids:
            return (
                False,
                "LM Studio is reachable, but no models are loaded. "
                "Load a Qwen Instruct model in LM Studio, then start the server.",
            )
        if config.MODEL_ID not in ids:
            listed = ", ".join(ids[:8])
            return (
                False,
                f"Server is up, but model `{config.MODEL_ID}` is not loaded. "
                f"Available: {listed}. Update `MODEL_ID` in config.py to match.",
            )
        return True, f"Connected to LM Studio. Model ready: `{config.MODEL_ID}`."
    except (APIConnectionError, APITimeoutError) as exc:
        return False, friendly_connection_message(exc)
    except APIStatusError as exc:
        return False, f"LM Studio returned an error ({exc.status_code}): {exc.message}"
    except Exception as exc:  # noqa: BLE001 — surface any client failure cleanly
        return False, friendly_connection_message(exc)


def chat(
    messages: list[dict[str, str]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
    client: OpenAI | None = None,
) -> LLMResponse:
    """Call the local chat completions endpoint.

    Raises LLMUnavailableError with a student-friendly message on failure.
    """
    client = client or get_client()
    try:
        response = client.chat.completions.create(
            model=model or config.MODEL_ID,
            messages=messages,
            temperature=temperature if temperature is not None else config.TEMPERATURE,
            max_tokens=max_tokens or config.MAX_TOKENS,
        )
    except (APIConnectionError, APITimeoutError) as exc:
        raise LLMUnavailableError(friendly_connection_message(exc)) from exc
    except APIStatusError as exc:
        if exc.status_code in {404, 400}:
            raise LLMUnavailableError(
                f"Model `{model or config.MODEL_ID}` was rejected by LM Studio "
                f"({exc.status_code}). Load the model and set MODEL_ID in config.py.\n"
                f"Detail: {exc.message}"
            ) from exc
        raise LLMUnavailableError(
            f"LM Studio API error ({exc.status_code}): {exc.message}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise LLMUnavailableError(friendly_connection_message(exc)) from exc

    choice = response.choices[0].message
    content = (choice.content or "").strip()
    if not content:
        raise LLMUnavailableError(
            "The model returned an empty response. Try again or reload the model in LM Studio."
        )
    return LLMResponse(content=content, model=response.model or (model or config.MODEL_ID))
