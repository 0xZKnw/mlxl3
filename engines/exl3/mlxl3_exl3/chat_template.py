"""Hugging Face chat templates rendered without ``transformers``.

ExLlamaV3's ``Tokenizer.hf_chat_template`` needs ``transformers``. The worker
renders the checkpoint's own Jinja template with the same sandboxed Jinja
settings ``transformers`` uses, then tokenizes the text with special tokens
enabled and no implicit BOS (templates insert their own BOS when they need it).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path


class TemplateError(RuntimeError):
    pass


def _token_text(value) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


def _select(template) -> str | None:
    if isinstance(template, str):
        return template
    if isinstance(template, list):
        named = {t.get("name"): t.get("template") for t in template if isinstance(t, dict)}
        chosen = named.get("default") or next(iter(named.values()), None)
        return chosen if isinstance(chosen, str) else None
    return None


def load(model_dir: str | Path) -> tuple[str, dict]:
    """Return (template source, special tokens) from a checkpoint folder."""
    root = Path(model_dir)
    tokenizer_config = {}
    path = root / "tokenizer_config.json"
    if path.is_file():
        try:
            tokenizer_config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise TemplateError(f"unreadable tokenizer_config.json: {error}") from None
    special = {
        "bos_token": _token_text(tokenizer_config.get("bos_token")) or "",
        "eos_token": _token_text(tokenizer_config.get("eos_token")) or "",
    }
    jinja_file = root / "chat_template.jinja"
    if jinja_file.is_file():
        return jinja_file.read_text(encoding="utf-8"), special
    json_file = root / "chat_template.json"
    if json_file.is_file():
        try:
            source = _select(json.loads(json_file.read_text(encoding="utf-8")).get("chat_template"))
        except (OSError, json.JSONDecodeError, AttributeError) as error:
            raise TemplateError(f"unreadable chat_template.json: {error}") from None
        if source:
            return source, special
    source = _select(tokenizer_config.get("chat_template"))
    if source:
        return source, special
    raise TemplateError("the checkpoint has no chat template (chat_template.jinja, "
                        "chat_template.json or tokenizer_config.json)")


# SEC-2026-12-01-MARKERS: the tokenizer splits its added tokens out of any text it encodes, so a
# chat marker typed in a message, a document or a tool result would become the control token itself
# and open a turn of its own. Text that does not come from the template is rendered with every such
# marker broken by a zero-width space after its first character, which keeps it ordinary text.
_SEPARATOR = "\u200b"
_TAGS = frozenset(("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
                   "</tool_response>", "<tools>", "</tools>", "<start_of_turn>", "<end_of_turn>"))
# ExLlamaV3's text alias of an image embedding: only the worker may write one into a prompt.
_IMAGE_ALIAS = r"<\$EMB_\d+\$>"


def protocol_marker(content: str, special: bool) -> bool:
    """Added tokens with a role in the chat protocol; plain added vocabulary is left alone."""
    if len(content) < 2 or not content.strip():
        return False
    return (special or (content.startswith("<|") and content.endswith(">"))
            or (content.startswith("<") and content.endswith("|>")) or content in _TAGS)


def load_markers(model_dir: str | Path) -> re.Pattern:
    """The pattern of every chat marker the checkpoint's tokenizer declares."""
    root = Path(model_dir)
    found = set()

    def add(entries):
        for entry in entries:
            if (isinstance(entry, dict) and isinstance(entry.get("content"), str)
                    and protocol_marker(entry["content"], entry.get("special") is True)):
                found.add(entry["content"])

    for name, key in (("tokenizer.json", "added_tokens"), ("tokenizer_config.json", "added_tokens_decoder")):
        path = root / name
        if not path.is_file():
            continue
        try:
            entries = json.loads(path.read_text(encoding="utf-8")).get(key)
        except (OSError, ValueError, AttributeError) as error:
            raise TemplateError(f"unreadable {name}: {error}") from None
        if isinstance(entries, dict):
            entries = list(entries.values())
        if isinstance(entries, list):
            add(entries)
    # leftmost-first alternation: the longest marker has to come first
    ordered = sorted(found, key=lambda marker: (-len(marker), marker))
    return re.compile("|".join([re.escape(marker) for marker in ordered] + [_IMAGE_ALIAS]))


def literal(text: str, markers: re.Pattern) -> str:
    """`text` with every marker broken; breaking one can leave another that started inside it."""
    for _ in range(64):
        text, count = markers.subn(lambda found: found[0][0] + _SEPARATOR + found[0][1:], text)
        if not count:
            return text
    raise TemplateError("a chat marker in the message text could not be made literal")


def literal_messages(messages: list, tools: list | None, markers: re.Pattern) -> tuple[list, list | None]:
    """System, user and tool text and every string of the tool definitions, made literal.

    Assistant messages are the model's own output and keep their markers (thinking, calls).
    Call it before the image aliases are written into the text.
    """
    def walk(value):
        if isinstance(value, str):
            return literal(value, markers)
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        return value

    out = []
    for message in messages:
        if message.get("role") != "assistant" and isinstance(message.get("content"), str):
            message = {**message, "content": literal(message["content"], markers)}
        out.append(message)
    return out, (walk(tools) if tools else tools)


def _raise(message):
    raise TemplateError(str(message))


def _generation_extension(Extension, nodes):
    """`{% generation %}…{% endgeneration %}` as transformers renders it for inference.

    transformers' AssistantTracker uses the tag to mark assistant tokens for training masks;
    the rendered text is the block body unchanged. LFM2/LFM3 and other templates use it.
    """

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    return Generation


def render(source: str, special: dict, messages: list, enable_thinking: bool | None = None,
           tools: list | None = None) -> str:
    try:
        from jinja2 import nodes
        from jinja2.ext import Extension, loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        raise TemplateError("jinja2 is required to render chat templates") from None

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                          separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True,
        extensions=[loopcontrols, _generation_extension(Extension, nodes)])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    try:
        template = env.from_string(source)
        context = {"messages": messages, "add_generation_prompt": True, **special}
        if enable_thinking is not None:
            context["enable_thinking"] = enable_thinking
        if tools:
            context["tools"] = tools
        return template.render(**context)
    except TemplateError:
        raise
    except Exception as error:  # Jinja syntax/runtime errors come in many classes
        raise TemplateError(f"chat template failed: {error}") from None
