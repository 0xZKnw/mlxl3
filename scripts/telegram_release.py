"""Post a GitHub release to the Trellis Telegram channel (t.me/mlxl3) as a bot."""

import html
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPOSITORY = "0xZKnw/trellis"
DEFAULT_CHAT = "@mlxl3"
TELEGRAM_API = "https://api.telegram.org"
# Posts stay short so the channel's own messages are not buried:
# title, one summary line and the link (Telegram's hard limit is 4096 units).
TITLE_BUDGET = 150
SUMMARY_BUDGET = 200
TAG_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_json(url, headers=None, *, data=None, opener=None):
    headers = {"Accept": "application/json", "User-Agent": "Trellis-release-bot", **(headers or {})}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(
        url, headers=headers, data=None if data is None else json.dumps(data).encode()
    )
    with (opener or build_opener(NoRedirect())).open(request, timeout=20) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("API response too large")
    return json.loads(raw)


def bot_token(value):
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[0-9]{5,16}:[A-Za-z0-9_-]{30,64}", value) is None
    ):
        raise ValueError("missing or invalid bot token")
    return value


def chat_id(value):
    if not isinstance(value, str) or (
        re.fullmatch(r"@[A-Za-z][A-Za-z0-9_]{4,31}", value) is None
        and re.fullmatch(r"-100[0-9]{6,16}", value) is None
    ):
        raise ValueError("invalid Telegram chat identifier")
    return value


def utf16_prefix(text, units):
    """Longest prefix of text whose UTF-16 length is at most units."""
    total = 0
    for index, char in enumerate(text):
        total += 2 if ord(char) > 0xFFFF else 1
        if total > units:
            return text[:index]
    return text


def utf16_len(text):
    return len(text.encode("utf-16-le")) // 2


def summary_line(body):
    """First prose line of the release notes, without Markdown markers, clipped."""
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "|", "```", "<", "---")):
            continue
        line = re.sub(r"^(?:[-*+]|[0-9]+\.)\s+", "", line)
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = " ".join(line.replace("**", "").replace("`", "").split())
        if not line:
            continue
        if utf16_len(line) > SUMMARY_BUDGET:
            line = utf16_prefix(line, SUMMARY_BUDGET - 1).rstrip() + "…"
        return line
    return ""


def release_message(release, chat):
    chat = chat_id(chat)
    if not isinstance(release, dict) or release.get("draft") is not False:
        raise ValueError("release must be published")
    tag = release.get("tag_name")
    if not isinstance(tag, str) or re.fullmatch(TAG_PATTERN, tag) is None:
        raise ValueError("invalid release tag")
    url = f"https://github.com/{REPOSITORY}/releases/tag/{tag}"
    if release.get("html_url") != url:
        raise ValueError("unexpected release URL")
    release_id = release.get("id")
    if type(release_id) is not int or release_id <= 0:
        raise ValueError("invalid release identifier")
    title = release.get("name")
    body = release.get("body")
    if title is None:
        title = tag
    if body is None:
        body = ""
    if not isinstance(title, str) or not isinstance(body, str):
        raise TypeError("invalid release text")
    title = utf16_prefix(" ".join(title.split()), TITLE_BUDGET) or tag
    kind = "🧪 Prerelease" if release.get("prerelease") is True else "🚀 New release"
    summary = summary_line(body)
    text = f"{html.escape(kind)} · <b>{html.escape(title)}</b>"
    if summary:
        text += "\n" + html.escape(summary)
    text += f'\n<a href="{html.escape(url)}">Release notes</a>'
    return {
        "chat_id": chat,
        "text": text,
        "parse_mode": "HTML",
        "link_preview_options": {"is_disabled": True},
    }


def publish(event, event_name, token, github_token, chat, *, opener=None):
    chat = chat_id(chat)
    if not isinstance(event, dict):
        raise TypeError("invalid event")
    token = bot_token(token)
    if event_name == "release" and event.get("action") == "published":
        release = event.get("release")
    elif event_name == "workflow_dispatch":
        inputs = event.get("inputs")
        if not isinstance(inputs, dict):
            raise TypeError("invalid workflow inputs")
        tag = inputs.get("tag")
        if not isinstance(tag, str) or re.fullmatch(TAG_PATTERN, tag) is None:
            raise ValueError("invalid release tag")
        if not github_token:
            raise ValueError("missing GitHub token")
        release = request_json(
            f"https://api.github.com/repos/{REPOSITORY}/releases/tags/{quote(tag)}",
            {"Authorization": f"Bearer {github_token}"},
            opener=opener,
        )
    else:
        raise ValueError("unsupported event")
    # Validate before any Telegram request or message.
    payload = release_message(release, chat)
    target = request_json(f"{TELEGRAM_API}/bot{token}/getChat?chat_id={quote(chat)}", opener=opener)
    if not isinstance(target, dict) or target.get("ok") is not True:
        raise ValueError("Telegram did not return the configured chat")
    info = target.get("result")
    if not isinstance(info, dict) or info.get("type") != "channel":
        raise ValueError("configured Telegram chat is not a channel")
    if chat.startswith("@") and str(info.get("username", "")).lower() != chat[1:].lower():
        raise ValueError("configured Telegram channel username does not match")
    response = request_json(f"{TELEGRAM_API}/bot{token}/sendMessage", data=payload, opener=opener)
    if not isinstance(response, dict) or response.get("ok") is not True:
        raise ValueError("Telegram did not confirm message creation")
    result = response.get("result")
    if not isinstance(result, dict) or type(result.get("message_id")) is not int:
        raise ValueError("Telegram did not confirm message creation")
    return result["message_id"]


def main():
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        publish(
            event,
            os.environ["GITHUB_EVENT_NAME"],
            os.environ.get("TELEGRAM_BOT_TOKEN", ""),
            os.environ.get("GITHUB_TOKEN", ""),
            os.environ.get("TELEGRAM_CHAT_ID") or DEFAULT_CHAT,
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        # Never print the error text: urllib errors can carry the bot URL and token.
        print(
            f"Telegram release announcement failed ({type(error).__name__}); check configuration and permissions.",
            file=sys.stderr,
        )
        return 1
    print("Telegram release announcement accepted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
