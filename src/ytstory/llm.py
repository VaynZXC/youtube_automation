import os
import json
import time
import requests
from typing import Generator, Iterable, List, Dict, Optional, Tuple

"""
Local LLM client for Ollama.

Provides a simple `chat` function that calls Ollama's /api/chat endpoint
with configurable generation options.
"""

# Allow overriding Ollama endpoint via environment variable
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


def _messages_to_prompt(messages: List[Dict[str, str]]) -> str:
    """Fallback prompt composer for /api/generate when /api/chat is unavailable.

    Formats messages with simple role prefixes.
    """
    lines: list[str] = []
    role_map = {"system": "System", "user": "User", "assistant": "Assistant"}
    for msg in messages:
        role = role_map.get(msg.get("role", "user"), "User")
        content = msg.get("content", "")
        if not content:
            continue
        lines.append(f"{role}: {content}")
    lines.append("Assistant:")
    return "\n\n".join(lines)


def chat(
    messages: List[Dict[str, str]],
    model: str = "llama3.1:8b",
    temperature: float = 0.7,
    num_predict: int = 800,
    timeout: int = 900,
    options: dict | None = None,
):
    """Send a chat request to the local Ollama server and return the assistant content.

    Parameters
    ----------
    messages: list
        List of {"role": "system"|"user"|"assistant", "content": str} messages.
    model: str
        Model name available in Ollama (e.g., "llama3.1:8b").
    temperature: float
        Sampling temperature.
    num_predict: int
        Maximum number of tokens to generate.
    timeout: int
        HTTP timeout in seconds.
    options: dict | None
        Extra generation options to pass to Ollama (e.g., num_ctx, mirostat, etc.).
    """

    generation_options = {
        "temperature": temperature,
        "num_predict": num_predict,
    }
    if options:
        generation_options.update(options)

    chat_url = f"{OLLAMA_URL}/api/chat"
    generate_url = f"{OLLAMA_URL}/api/generate"

    # Try /api/chat first
    resp = requests.post(
        chat_url,
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": generation_options,
        },
        timeout=timeout,
    )

    if resp.status_code == 404:
        # Fallback to /api/generate (older Ollama servers)
        prompt = _messages_to_prompt(messages)
        gen_resp = requests.post(
            generate_url,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": generation_options,
            },
            timeout=timeout,
        )
        gen_resp.raise_for_status()
        gen_data = gen_resp.json()
        return gen_data.get("response", "")

    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"]


def chat_stream(
    messages: List[Dict[str, str]],
    model: str = "llama3.2:3b",
    temperature: float = 0.7,
    num_predict: int = 1200,
    timeout: int = 900,
    keep_alive: str = "30m",
    options: Optional[dict] = None,
) -> Generator[Tuple[str, Optional[dict]], None, None]:
    """Stream assistant content chunks from Ollama /api/chat.

    Yields tuples (text_chunk, stats_or_none). During generation, yields text chunks
    with stats None. On final object, yields ("", stats_dict) containing timing and
    token counts. Consumers can stop early by breaking the loop.
    """
    generation_options = {
        "temperature": temperature,
        "num_predict": num_predict,
        # Performance-oriented sane defaults
        # num_thread helps CPU inference; if GPU present, it is ignored safely
        "num_thread": max(1, os.cpu_count() or 1),
        # modest context to reduce KV memory cost
        "num_ctx": 1024,
    }
    if options:
        generation_options.update(options)

    chat_url = f"{OLLAMA_URL}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "options": generation_options,
    }

    with requests.post(chat_url, json=payload, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            # Each line is a JSON object
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # best-effort: skip garbage
                continue

            # Streaming content
            msg = obj.get("message") or {}
            content = msg.get("content", "")
            done = bool(obj.get("done"))
            if content:
                yield (content, None)
            if done:
                stats = {
                    "total_duration_ns": obj.get("total_duration"),
                    "load_duration_ns": obj.get("load_duration"),
                    "prompt_eval_count": obj.get("prompt_eval_count"),
                    "prompt_eval_duration_ns": obj.get("prompt_eval_duration"),
                    "eval_count": obj.get("eval_count"),
                    "eval_duration_ns": obj.get("eval_duration"),
                    "done_reason": obj.get("done_reason"),
                }
                yield ("", stats)
                break

