import json
import shutil
from pathlib import Path

import pytest

from collector.borrowers import BorrowerStore
from collector.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def tc(name, **args):
    """A tool call in the shape Ollama returns."""
    return {"function": {"name": name, "arguments": args}}


class FakeSTT:
    def __init__(self, texts=None):
        self.texts = list(texts or [])

    def transcribe(self, pcm, hint_lang=None, cancel=None):
        return (self.texts.pop(0) if self.texts else ""), (hint_lang or "hi")


class FakeTTS:
    def synthesize(self, text):
        return b"\x00\x00" * 240   # 10 ms, so tests never wait on playback

    def missing_voices(self):
        return []

    def load(self):
        pass


class FakeLLM:
    """rounds: list of (text, [tool calls]). Each stream_chat call plays the next round."""

    def __init__(self, rounds=None):
        self.rounds = list(rounds or [])
        self.calls = 0
        self.seen = []

    async def stream_chat(self, messages, tools=None):
        self.calls += 1
        self.seen.append([dict(m) for m in messages])
        if not self.rounds:
            raise AssertionError("The model was called but the test did not expect it")
        text, calls = self.rounds.pop(0)
        if text:
            yield "text", text
        if calls:
            yield "tool_calls", calls

    async def health(self):
        return {"ok": True, "error": None}

    async def aclose(self):
        pass


class FakeAudio:
    """Stands in for the laptop's mic and speakers."""

    def __init__(self):
        self.played = bytearray()
        self.ringing = False
        self.ring_history = []
        self.mic_level = 0.0
        self.out_level = 0.0
        self.closed = False

    def open_output(self, device=None):
        pass

    def open_input(self, on_block, device=None):
        self.on_block = on_block

    def play(self, pcm):
        self.played.extend(pcm)

    def clear(self):
        self.played.clear()

    def set_ringing(self, on):
        self.ringing = on
        self.ring_history.append(on)

    def close(self):
        self.closed = True


@pytest.fixture
def config():
    return load_config(ROOT / "config.yaml")


@pytest.fixture
def store(tmp_path):
    # The sample customers that ship with the app (the real customer file is never committed), with the languages the
    # tests were written for.
    records = json.loads((ROOT / "data" / "borrowers.example.json").read_text(encoding="utf-8"))
    for record in records:
        if record.get("language") == "auto":
            record["language"] = "hinglish"
    (tmp_path / "borrowers.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return BorrowerStore(tmp_path / "borrowers.json", tmp_path / "state.json")
