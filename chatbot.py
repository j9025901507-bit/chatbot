"""Terminal AI Chatbot powered by the Google Gemini API."""

from __future__ import annotations

import json
import os
import re
import textwrap
import urllib.error
import urllib.request
from pathlib import Path

BANNER_WIDTH = 50
DEFAULT_MODEL = "gemini-flash-lite-latest"
FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-flash-lite-latest")
EXIT_COMMANDS = {"exit", "quit"}
PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "paste_your_gemini_api_key_here"}
SYSTEM_INSTRUCTION = (
    "You are a helpful AI assistant running inside a terminal chatbot. "
    "Keep answers clear, accurate, and concise. "
    "Use plain text only (no markdown formatting like ** or ###). "
    "For lists, use simple numbered lines like '1. Item'."
)
ENV_FILE_PATH = Path(__file__).resolve().parent / ".env"


def load_env_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    target = env_path or ENV_FILE_PATH
    if not target.is_file():
        return

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key, or empty string if unset/placeholder."""
    key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if key.lower() in PLACEHOLDER_KEYS:
        return ""
    return key


def format_reply(text: str, width: int = 58) -> str:
    """Wrap paragraph lines cleanly for terminal display while preserving lists."""
    formatted_lines: list[str] = []
    for line in text.strip().splitlines():
        stripped = line.strip()
        if not stripped:
            formatted_lines.append("")
        elif re.match(r"^(\d+\.|\-|\*)\s+", stripped):
            formatted_lines.append(stripped)
        else:
            formatted_lines.extend(textwrap.wrap(stripped, width=width))
    return "\n".join(formatted_lines)


def ask_gemini(
    history: list[dict[str, object]],
    api_key: str,
    model: str = DEFAULT_MODEL,
    timeout: int = 30,
) -> str:
    """Send conversation history to the Gemini REST API and return the reply text."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": history,
        "generationConfig": {"temperature": 0.7},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))

    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("No response candidates returned by Gemini API.")

    parts = candidates[0].get("content", {}).get("parts", [])
    reply = "".join(part.get("text", "") for part in parts).strip()
    if not reply:
        raise ValueError("Empty response text returned by Gemini API.")
    return reply


class TerminalChatbot:
    """Manages multi-turn conversation state using the Gemini API."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = get_gemini_api_key() if api_key is None else api_key
        if not self.api_key:
            raise RuntimeError(
                f"Gemini API key not found. Add GEMINI_API_KEY in {ENV_FILE_PATH}"
            )
        self.model = (
            model
            or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip()
            or DEFAULT_MODEL
        )
        self.history: list[dict[str, object]] = []

    def respond(self, user_input: str) -> str:
        """Send user input to Gemini, falling back on 503 high-demand errors."""
        turn = {"role": "user", "parts": [{"text": user_input}]}
        pending_history = [*self.history, turn]
        models_to_try = [self.model, *(m for m in FALLBACK_MODELS if m != self.model)]

        reply: str | None = None
        last_error_message = ""
        for idx, model_name in enumerate(models_to_try):
            try:
                reply = ask_gemini(
                    pending_history, api_key=self.api_key, model=model_name
                )
                break
            except urllib.error.HTTPError as exc:
                detail = _extract_http_error(exc)
                last_error_message = f"Gemini API error ({exc.code}): {detail}"
                if exc.code == 503 and idx < len(models_to_try) - 1:
                    continue
                return format_reply(last_error_message)
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                return format_reply(f"Could not reach Gemini API: {exc}")

        if reply is None:
            return format_reply(last_error_message or "Could not get a reply from Gemini.")

        self.history = [
            *pending_history,
            {"role": "model", "parts": [{"text": reply}]},
        ]
        return format_reply(reply)


def _extract_http_error(exc: urllib.error.HTTPError) -> str:
    """Extract a readable error message from a Gemini HTTPError response."""
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        payload = json.loads(raw)
        message = payload.get("error", {}).get("message")
        if message:
            return str(message)
    except (ValueError, OSError):
        pass
    return exc.reason or "Request failed."


def print_banner() -> None:
    """Print the terminal chatbot header banner."""
    border = "=" * BANNER_WIDTH
    print(border)
    print("   PYTHON AI CHATBOT")
    print(border)


def run_chat() -> None:
    """Run the interactive terminal chatbot loop."""
    load_env_file()
    print_banner()
    print()

    try:
        bot = TerminalChatbot()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return

    try:
        raw_name = input("Enter your name: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\nThank you for using the chatbot!")
        return

    user_name = raw_name or "User"
    print()
    print(f"Welcome {user_name}!")
    print("Ask me anything. Type 'exit' to quit.")

    while True:
        print()
        try:
            user_input = input(f"{user_name}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nThank you for using the chatbot!")
            break

        if not user_input:
            continue

        if user_input.lower() in EXIT_COMMANDS:
            print()
            print("Thank you for using the chatbot!")
            break

        reply = bot.respond(user_input)
        print()
        print("AI:")
        print(reply)


if __name__ == "__main__":
    run_chat()
