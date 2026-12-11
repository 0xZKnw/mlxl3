#!/usr/bin/env python3
"""Write one deterministic conversations.json (WorkspaceSnapshot v2) that both apps read.

usage: seed.py OUT {home,empty,chat,long}
  home: nothing selected (the welcome screen); chat: a 6-message conversation; long: 200 messages.
  empty: no conversation at all (the welcome screen in both apps without a key press: the SwiftUI
  app reopens the latest conversation otherwise; UI-RUNE-CMP-2 background runs).
"""
import json, pathlib, sys, uuid

HERE = pathlib.Path(__file__).resolve().parent
ANSWER = (HERE / "answer.md").read_text()
TITLES = ["Prefill sub-blocks", "EXL3 4bpw on the M5", "Windows installer", "MTP draft tuning", "LoRA adapters at runtime",
          "Release notes 2.5.20", "Qwen3.6 vision", "KV cache budget", "Sidebar density", "Bridge smoke test",
          "Speculative decoding", "Chat template tags", "Kani harness for router"]

def uid(n):
    return str(uuid.UUID(int=0x5EED0000_0000_4000_8000_000000000000 + n)).upper()

def message(n, role, content, thinking=""):
    return {"id": uid(10_000 + n), "role": role, "content": content, "thinking": thinking, "wasStreaming": False}

def conversation(n, title, pairs, day):
    msgs = []
    for i in range(pairs):
        msgs.append(message(n * 1000 + 2 * i, "user", f"Question {i + 1}: how does {title.lower()} behave on this machine?"))
        msgs.append(message(n * 1000 + 2 * i + 1, "assistant", ANSWER, "Check the numbers first, then answer briefly."))
    return {"id": uid(n), "title": title, "messages": msgs, "createdAt": f"2026-12-{day:02d}T09:00:00Z",
            "updatedAt": f"2026-12-{day:02d}T10:00:00Z"}

def main():
    out, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
    convs = [conversation(1, "Rune for MLXL3 Desktop", 3, 8), conversation(2, "Long design review", 100, 7)]
    convs += [conversation(10 + i, t, 1, 1 + i % 6) for i, t in enumerate(TITLES)]
    selected = {"home": None, "empty": None, "chat": uid(1), "long": uid(2)}[mode]
    if mode == "empty":
        convs = []
    ws = {"version": 2, "selectedConversationID": selected, "selectedModelName": "Qwen3.6-35B-A3B-EXL3-4bpw",
          "conversations": convs, "temperature": 0.2, "topK": 80, "repetitionPenalty": 1.05, "systemPrompt": ""}
    out.write_text(json.dumps(ws, indent=1))
    assert mode == "empty" or len(convs[1]["messages"]) == 200

if __name__ == "__main__":
    main()
