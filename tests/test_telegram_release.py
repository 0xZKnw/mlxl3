import html
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "telegram_release", Path(__file__).parents[1] / "scripts/telegram_release.py"
)
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)

TOKEN = "123456789:" + "A" * 35
CHAT = "@mlxl3"
CHAT_INFO = {"ok": True, "result": {"id": -1001234567890, "type": "channel", "username": "mlxl3"}}
SENT = {"ok": True, "result": {"message_id": 42}}
RELEASE = {
    "id": 123456,
    "draft": False,
    "prerelease": False,
    "tag_name": "v2.4.1",
    "name": "MLXL3 Desktop 2.4.1 — new fonts",
    "html_url": "https://github.com/0xZKnw/trellis/releases/tag/v2.4.1",
    "body": "# MLXL3 Desktop 2.4.1\n\nNew interface font.\n\n## Changes\n- More",
}


def visible(text):
    """Text as Telegram shows it: tags removed, entities decoded."""
    return html.unescape(re.sub(r"<[^>]+>", "", text))


class Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit):
        return self.payload[:limit]


class FakeOpener:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return Response(result)


class TelegramReleaseTests(unittest.TestCase):
    def test_message_is_short_title_summary_link(self):
        message = bot.release_message(RELEASE, CHAT)
        self.assertEqual(
            message["text"],
            "🚀 New release · <b>MLXL3 Desktop 2.4.1 — new fonts</b>\n"
            "New interface font.\n"
            '<a href="https://github.com/0xZKnw/trellis/releases/tag/v2.4.1">Release notes</a>',
        )
        self.assertEqual(message["chat_id"], CHAT)
        self.assertEqual(message["parse_mode"], "HTML")
        self.assertEqual(message["link_preview_options"], {"is_disabled": True})
        prerelease = bot.release_message({**RELEASE, "prerelease": True, "body": ""}, CHAT)
        self.assertTrue(prerelease["text"].startswith("🧪 Prerelease · "))
        self.assertEqual(prerelease["text"].count("\n"), 1)

    def test_release_text_is_escaped_and_bounded(self):
        hostile = "Fix <b>x</b> & <a href='javascript:alert(1)'>y</a>"
        for title, body in (
            (hostile, hostile),
            ("🚀" * 500, "🌍" * 5000),
            ("a" * 10_000, "b" * 10_000),
            ("   ", "\n\n# only\n| a |\n```\n"),
        ):
            with self.subTest(title=title[:10], body=body[:10]):
                text = bot.release_message({**RELEASE, "name": title, "body": body}, CHAT)["text"]
                # Only the tags the bot writes itself.
                self.assertEqual(sorted(set(re.findall(r"</?([a-z]+)", text))), ["a", "b"])
                self.assertEqual(text.count("<b>"), 1)
                self.assertEqual(text.count("<a "), 1)
                self.assertNotIn("javascript:", text.split("<a ", 1)[1].split(">", 1)[0])
                shown = visible(text)
                self.assertLessEqual(bot.utf16_len(shown), 400)
                self.assertLessEqual(shown.count("\n"), 2)
                if body.strip().startswith("Fix"):
                    self.assertIn(html.escape(bot.summary_line(body)), text)
        empty_title = bot.release_message({**RELEASE, "name": "   "}, CHAT)["text"]
        self.assertIn("<b>v2.4.1</b>", empty_title)

    def test_summary_line_skips_markup_and_clips(self):
        self.assertEqual(bot.summary_line(""), "")
        self.assertEqual(bot.summary_line("# H\n\n| t |\n---\n<img>\n```\n"), "")
        self.assertEqual(
            bot.summary_line("## H\n- **Bold** [link](https://x) `code`\nnext"), "Bold link code"
        )
        self.assertEqual(bot.summary_line("1. First item"), "First item")
        for length in (199, 200, 201, 1000):
            with self.subTest(length=length):
                line = bot.summary_line("🌍" * length)
                self.assertLessEqual(bot.utf16_len(line), bot.SUMMARY_BUDGET)
                self.assertEqual(line.endswith("…"), 2 * length > bot.SUMMARY_BUDGET)
        self.assertEqual(bot.summary_line("x" * 200), "x" * 200)
        self.assertEqual(bot.utf16_prefix("a🌍b", 2), "a")
        self.assertEqual(bot.utf16_prefix("a🌍b", 3), "a🌍")

    def test_rejects_unpublished_invalid_and_spoofed_release(self):
        for update in (
            {"draft": True},
            {"draft": None},
            {"tag_name": "../escape"},
            {"id": True},
            {"id": 0},
            {"html_url": "https://example.com/"},
            {"body": []},
            {"name": 42},
        ):
            with self.subTest(update=update), self.assertRaises((TypeError, ValueError)):
                bot.release_message({**RELEASE, **update}, CHAT)
        for chat in ("mlxl3", "@ab", "@1abcde", "-123", "@mlxl3\n", ""):
            with self.subTest(chat=chat), self.assertRaises(ValueError):
                bot.release_message(RELEASE, chat)
        self.assertEqual(bot.chat_id("-1001234567890"), "-1001234567890")

    def test_token_validation(self):
        for token in ("", "abc", "123:short", TOKEN + "\n", "12345678:" + "A" * 35 + "/x"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                bot.bot_token(token)
        self.assertEqual(bot.bot_token(TOKEN), TOKEN)

    def test_release_flow_checks_channel_then_posts(self):
        opener = FakeOpener([CHAT_INFO, SENT])
        result = bot.publish(
            {"action": "published", "release": RELEASE}, "release", TOKEN, "", CHAT, opener=opener
        )
        self.assertEqual(result, 42)
        get, post = [call[0] for call in opener.requests]
        self.assertEqual(get.full_url, f"{bot.TELEGRAM_API}/bot{TOKEN}/getChat?chat_id=%40mlxl3")
        self.assertEqual(get.get_method(), "GET")
        self.assertEqual(post.full_url, f"{bot.TELEGRAM_API}/bot{TOKEN}/sendMessage")
        self.assertEqual(post.get_method(), "POST")
        self.assertEqual(json.loads(post.data), bot.release_message(RELEASE, CHAT))
        self.assertEqual([call[1] for call in opener.requests], [20, 20])

    def test_manual_dispatch_fetches_release_from_github(self):
        opener = FakeOpener([RELEASE, CHAT_INFO, SENT])
        result = bot.publish(
            {"inputs": {"tag": "v2.4.1"}},
            "workflow_dispatch",
            TOKEN,
            "github-token",
            CHAT,
            opener=opener,
        )
        self.assertEqual(result, 42)
        self.assertEqual(
            opener.requests[0][0].full_url,
            "https://api.github.com/repos/0xZKnw/trellis/releases/tags/v2.4.1",
        )
        self.assertEqual(opener.requests[0][0].get_header("Authorization"), "Bearer github-token")

    def test_fail_closed_before_posting(self):
        published = {"action": "published", "release": RELEASE}
        cases = [
            ({"action": "edited", "release": RELEASE}, "release", TOKEN, CHAT, []),
            (
                {"action": "published", "release": {**RELEASE, "draft": True}},
                "release",
                TOKEN,
                CHAT,
                [],
            ),
            (published, "release", "", CHAT, []),
            (published, "release", TOKEN, "../bad", []),
            ({"inputs": {"tag": "v1"}}, "workflow_dispatch", TOKEN, CHAT, []),
            (published, "release", TOKEN, CHAT, [{"ok": False}]),
            (
                published,
                "release",
                TOKEN,
                CHAT,
                [{"ok": True, "result": {"type": "group", "username": "mlxl3"}}],
            ),
            (
                published,
                "release",
                TOKEN,
                CHAT,
                [{"ok": True, "result": {"type": "channel", "username": "other"}}],
            ),
        ]
        for event, event_name, token, chat, responses in cases:
            with self.subTest(event=event, token=token, responses=responses):
                opener = FakeOpener(responses)
                with self.assertRaises(ValueError):
                    bot.publish(event, event_name, token, "", chat, opener=opener)
                self.assertTrue(all(req.get_method() != "POST" for req, _ in opener.requests))

    def test_network_failure_and_unconfirmed_response_fail(self):
        for result in (
            OSError("connection failure"),
            {},
            {"ok": False, "result": {"message_id": 42}},
            {"ok": True},
            {"ok": True, "result": {"message_id": "42"}},
        ):
            with self.subTest(result=result):
                opener = FakeOpener([CHAT_INFO, result])
                with self.assertRaises((OSError, ValueError)):
                    bot.publish(
                        {"action": "published", "release": RELEASE},
                        "release",
                        TOKEN,
                        "",
                        CHAT,
                        opener=opener,
                    )

    def test_malformed_event_rejected(self):
        for event, kind in (([], "release"), ({"inputs": None}, "workflow_dispatch")):
            with self.subTest(event=event), self.assertRaises(TypeError):
                bot.publish(event, kind, TOKEN, "", CHAT, opener=FakeOpener([]))

    def test_main_defaults_to_channel_and_hides_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            event = Path(directory) / "event.json"
            event.write_text(json.dumps({"action": "published", "release": RELEASE}))
            env = {
                "GITHUB_EVENT_PATH": str(event),
                "GITHUB_EVENT_NAME": "release",
                "TELEGRAM_BOT_TOKEN": TOKEN,
                "TELEGRAM_CHAT_ID": "",
            }
            output = io.StringIO()
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(bot, "publish", side_effect=OSError(f"url bot{TOKEN}")) as publish,
                redirect_stderr(output),
            ):
                self.assertEqual(bot.main(), 1)
            self.assertEqual(publish.call_args.args[4], "@mlxl3")
            self.assertNotIn(TOKEN, output.getvalue())

    def test_redirects_are_refused(self):
        handler = bot.NoRedirect()
        self.assertIsNone(
            handler.redirect_request(
                None, io.BytesIO(), 302, "redirect", {}, "https://evil.example"
            )
        )


if __name__ == "__main__":
    unittest.main()
