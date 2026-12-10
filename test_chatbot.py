"""Unit tests for the Gemini-powered terminal AI chatbot."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import chatbot


def _mock_gemini_response(text: str) -> MagicMock:
    body = json.dumps(
        {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    ).encode("utf-8")
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class ChatbotTests(unittest.TestCase):
    def test_missing_or_placeholder_api_key_prints_clear_error(self) -> None:
        stdout = io.StringIO()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "PASTE_YOUR_GEMINI_API_KEY_HERE"}, clear=True),
            patch("chatbot.load_env_file"),
            patch("sys.stdout", stdout),
        ):
            chatbot.run_chat()

        output = stdout.getvalue()
        self.assertIn("PYTHON AI CHATBOT", output)
        self.assertIn("Error: Gemini API key not found.", output)

    def test_gemini_conversation_flow_matches_screenshot(self) -> None:
        inputs = iter(
            [
                "Sakthi",
                "What is Generative AI?",
                "Give me three real-world applications.",
                "exit",
            ]
        )
        stdout = io.StringIO()
        responses = [
            _mock_gemini_response(
                "Generative AI is a type of artificial intelligence that creates new content such as text, images, audio and code."
            ),
            _mock_gemini_response(
                "1. AI chatbots\n2. Image generation\n3. Code generation"
            ),
        ]

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("chatbot.load_env_file"),
            patch("urllib.request.urlopen", side_effect=responses),
            patch("builtins.input", side_effect=lambda prompt="": next(inputs)),
            patch("sys.stdout", stdout),
        ):
            chatbot.run_chat()

        output = stdout.getvalue()
        self.assertIn("PYTHON AI CHATBOT", output)
        self.assertIn("Welcome Sakthi!", output)
        self.assertIn("Ask me anything. Type 'exit' to quit.", output)
        self.assertIn("Generative AI is a type of artificial intelligence", output)
        self.assertIn("1. AI chatbots\n2. Image generation\n3. Code generation", output)
        self.assertIn("Thank you for using the chatbot!", output)

    def test_empty_name_defaults_to_user_and_skips_blank_prompt(self) -> None:
        inputs = iter(["", "   ", "quit"])
        prompts_seen: list[str] = []
        stdout = io.StringIO()

        def fake_input(prompt: str = "") -> str:
            prompts_seen.append(prompt)
            return next(inputs)

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("chatbot.load_env_file"),
            patch("builtins.input", side_effect=fake_input),
            patch("sys.stdout", stdout),
        ):
            chatbot.run_chat()

        self.assertEqual(prompts_seen, ["Enter your name: ", "User: ", "User: "])
        self.assertIn("Welcome User!", stdout.getvalue())
        self.assertIn("Thank you for using the chatbot!", stdout.getvalue())

    def test_load_env_file_parses_values_without_overwriting_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                '# comment\nGEMINI_API_KEY="secret-from-file"\nEXISTING_VAR=from_file\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EXISTING_VAR": "already_set"}, clear=True):
                chatbot.load_env_file(env_path)
                self.assertEqual(os.environ["GEMINI_API_KEY"], "secret-from-file")
                self.assertEqual(os.environ["EXISTING_VAR"], "already_set")

    def test_gemini_multi_turn_request_and_history(self) -> None:
        mock_resp = _mock_gemini_response(
            "Generative AI creates new text, images, and code."
        )
        bot = chatbot.TerminalChatbot(
            api_key="test-key", model="gemini-flash-lite-latest"
        )

        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
            reply = bot.respond("What is Generative AI?")

        self.assertIn("Generative AI creates new text", reply)
        req = mock_open.call_args.args[0]
        self.assertEqual(req.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(len(bot.history), 2)
        self.assertEqual(bot.history[0]["role"], "user")
        self.assertEqual(bot.history[1]["role"], "model")

    def test_gemini_http_error_returns_readable_message(self) -> None:
        err_body = io.BytesIO(
            json.dumps({"error": {"message": "API key not valid."}}).encode("utf-8")
        )
        http_err = urllib.error.HTTPError(
            url="https://example.com",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=err_body,
        )
        bot = chatbot.TerminalChatbot(api_key="bad-key")

        try:
            with patch("urllib.request.urlopen", side_effect=http_err):
                reply = bot.respond("What is Generative AI?")
        finally:
            http_err.close()

        self.assertIn("Gemini API error (400): API key not valid.", reply)
        self.assertEqual(bot.history, [])

    def test_gemini_503_falls_back_to_available_model(self) -> None:
        err_body = io.BytesIO(
            json.dumps({"error": {"message": "High demand."}}).encode("utf-8")
        )
        http_503 = urllib.error.HTTPError(
            url="https://example.com",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=err_body,
        )
        ok_resp = _mock_gemini_response("Hello from fallback model!")
        bot = chatbot.TerminalChatbot(api_key="test-key", model="gemini-2.5-flash")

        try:
            with patch(
                "urllib.request.urlopen", side_effect=[http_503, ok_resp]
            ) as mock_open:
                reply = bot.respond("Hi")
        finally:
            http_503.close()

        self.assertEqual(reply, "Hello from fallback model!")
        self.assertEqual(mock_open.call_count, 2)
        self.assertEqual(len(bot.history), 2)

    def test_format_reply_preserves_numbered_lists(self) -> None:
        text = "1. AI chatbots\n2. Image generation\n3. Code generation"
        self.assertEqual(chatbot.format_reply(text), text)


if __name__ == "__main__":
    unittest.main()
