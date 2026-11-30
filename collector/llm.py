"""Qwen running directly inside this app (llama.cpp, GGUF file), streaming, with tool calling.

No server and no Ollama: the model file is loaded in-process and generation runs on a worker thread.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Optional

from collector.config import LLMConfig
from collector.paths import app_path

logger = logging.getLogger("collector.llm")

_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_STOP = ["<|im_end|>", "<|endoftext|>"]
_SENTENCE_END = re.compile(r"[.!?।]")
_MAX_SPOKEN_SENTENCES = 2       # people on the phone say one or two sentences, then let the other person talk
_THINK_OPEN = "<think>\n"
_THINK_EMPTY = "<think>\n\n</think>\n\n"   # an already-closed thinking block: the model just answers


def parse_text_tool_calls(text: str) -> list[dict[str, Any]]:
    """Qwen prints <tool_call>{json}</tool_call>; turn those into structured tool calls."""
    calls = []
    for match in _TOOL_TAG.finditer(text):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        name = data.get("name")
        if name:
            args = data.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"function": {"name": name, "arguments": args}})
    return calls


class _TextFilter:
    """Withholds <think> blocks and <tool_call> tags from the spoken text stream."""

    def __init__(self, tool_names: Iterable[str] = ()) -> None:
        self.raw = ""
        self._emitted = 0
        self._tool_names = tuple(tool_names)

    def push(self, delta: str) -> str:
        self.raw += delta
        visible = re.sub(r"<think>.*?</think>", "", self.raw, flags=re.DOTALL)
        visible = visible.replace("</think>", "")
        # Spoken replies have no stage directions: drop "(...)" asides, and hold back one still being written.
        visible = re.sub(r"\([^)]*\)", "", visible)
        open_paren = visible.find("(")
        if open_paren != -1:
            visible = visible[:open_paren]
        for marker in ("<think>", "<tool_call>"):
            idx = visible.find(marker)
            if idx != -1:
                visible = visible[:idx]
        # Hold back a partial tag at the very end, e.g. "<tool_"
        lt = visible.rfind("<")
        if lt != -1 and lt >= len(visible) - 11 and ">" not in visible[lt:]:
            visible = visible[:lt]
        visible = self._drop_leading_tool_name(visible)
        new = visible[self._emitted:]
        self._emitted = len(visible)
        return new

    def _drop_leading_tool_name(self, visible: str) -> str:
        """The model sometimes writes a tool's name as plain text before calling it. Never speak it."""
        head = visible.lstrip()
        for name in self._tool_names:
            if head and name.startswith(head):
                return ""   # might still turn into a tool name: wait for more text
            if head.startswith(name) and not (head[len(name):len(name) + 1].isalnum() or head[len(name):len(name) + 1] == "_"):
                return head[len(name):].lstrip()
        return visible


def _add_cuda_dll_dirs() -> None:
    """Make the CUDA runtime DLLs (pip packages nvidia-cuda-runtime-cu12 / nvidia-cublas-cu12) findable."""
    if not hasattr(os, "add_dll_directory"):
        return
    roots = [Path(p) / "nvidia" for p in sys.path if p]
    roots.append(Path(getattr(sys, "_MEIPASS", ".")) / "nvidia")
    for root in roots:
        for bin_dir in root.glob("*/bin") if root.is_dir() else []:
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _jinja_env():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message: str):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


class LocalLLM:
    """Same interface the call session expects: stream_chat / health / aclose, plus load()."""

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self._llama: Any = None
        self._template: Any = None
        self._lock = threading.RLock()      # one generation at a time; the model is not thread-safe
        self._env = _jinja_env()
        self.last_raw = ""                  # what the model wrote in its latest reply, before any filtering
        self.last_finish: Optional[str] = None   # "stop" = finished on its own, "length" = ran out of tokens
        # Words the next reply must start with (set by the session, used once). Starting a reply in Bengali script
        # makes the model carry on in Bengali; telling it to was not enough when the call so far was in Hindi.
        self.reply_prefix = ""
        # The session may ask this model to say a line the code decided on in its own words (session._phrase).
        self.can_phrase = True
        self._for_video = False             # True while the video-call model (cfg.video_gguf_path) is loaded

    # -- model file --------------------------------------------------------------------

    @property
    def model_path(self) -> Path:
        return app_path(self._video_path if self._for_video and self._video_path else self.cfg.gguf_path)

    @property
    def _video_path(self) -> str:
        return getattr(self.cfg, "video_gguf_path", "") or ""

    @property
    def _n_ctx(self) -> int:
        video_ctx = getattr(self.cfg, "video_num_ctx", 0) or 0
        return video_ctx if self._for_video and self._video_path and video_ctx else self.cfg.num_ctx

    def use(self, video: bool) -> None:
        """Pick the model for the next call: the smaller one when the talking face shares the graphics card. Swapping
        takes a few seconds and happens while the phone rings."""
        with self._lock:
            wanted = bool(video and self._video_path and app_path(self._video_path).exists())
            if wanted == self._for_video and self._llama is not None:
                return
            if self._llama is not None:
                logger.info("Switching model for a %s call", "video" if wanted else "voice")
                if hasattr(self._llama, "close"):
                    self._llama.close()
                self._llama = None
                import gc

                gc.collect()
            self._for_video = wanted
            self.load()

    def load(self) -> None:
        """Load the model into memory (a few seconds). Safe to call more than once."""
        with self._lock:
            if self._llama is not None:
                return
            path = self.model_path
            if not path.exists():
                raise FileNotFoundError(f"Qwen model file not found: {path}. Use 'Set up models' to download it.")
            _add_cuda_dll_dirs()
            from llama_cpp import Llama

            self._llama = Llama(
                model_path=str(path),
                n_ctx=self._n_ctx,
                # With the whole model on the GPU the CPU threads barely matter, so leave the cores to speech recognition.
                n_threads=self.cfg.n_threads or (4 if self.cfg.n_gpu_layers else max(4, (os.cpu_count() or 8) // 2)),
                n_gpu_layers=self.cfg.n_gpu_layers,
                verbose=False,
            )
            template = self._llama.metadata.get("tokenizer.chat_template")
            if not template:
                raise RuntimeError("The model file has no chat template, so it cannot be used for the call.")
            self._template = self._env.from_string(template)
            try:
                from llama_cpp import llama_supports_gpu_offload

                gpu = bool(llama_supports_gpu_offload())
            except Exception:
                gpu = False
            logger.info("Loaded %s (GPU offload %s, n_gpu_layers=%s)", path.name,
                        "available" if gpu else "NOT available - running on CPU", self.cfg.n_gpu_layers)

    def warm_up(self) -> None:
        """Load the model and generate one token, so the GPU has its kernels ready before the first call."""
        self.load()
        with self._lock:
            self._llama.create_completion("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", max_tokens=1)

    def prefill(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None) -> None:
        """Read the prompt into the model's cache without answering. The next reply only has to read what is new,
        which cut the first reply of a call from about 3.5 s to well under a second."""
        try:
            with self._lock:
                self.load()
                self._llama.create_completion(self._fit(messages, tools), max_tokens=1, temperature=0.0)
        except Exception:
            logger.exception("Prefill failed (the first reply will just be a little slower)")

    def transliterate_name(self, name: str) -> dict[str, str]:
        """'Rahul Sharma' -> {'hi': 'राहुल शर्मा', 'bn': 'রাহুল শর্মা'}, so the Hindi and Bengali voices say the name
        properly while the form stays English only. Anything that does not come back in the right script is dropped."""
        out: dict[str, str] = {}
        checks = {"hi": ("Hindi (Devanagari script)", re.compile(r"^[ऀ-ॿ\s.]+$")),
                  "bn": ("Bengali (Bengali script)", re.compile(r"^[ঀ-৿\s.]+$"))}
        with self._lock:
            self.load()
            for key, (script, valid) in checks.items():
                prompt = (f"<|im_start|>system\nYou transliterate Indian person names. Reply with the name only."
                          f"<|im_end|>\n<|im_start|>user\nWrite this name in {script}, the way it is pronounced: "
                          f"{name}<|im_end|>\n<|im_start|>assistant\n")
                text = self._llama.create_completion(prompt, max_tokens=24, temperature=0.0,
                                                     stop=_STOP + ["\n"])["choices"][0]["text"].strip()
                if text and valid.match(text):
                    out[key] = text
        return out

    # -- prompt ------------------------------------------------------------------------

    def _render(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]]) -> str:
        prompt = self._template.render(messages=messages, tools=tools or None, add_generation_prompt=True,
                                       enable_thinking=False)
        # Thinking-style Qwen builds open a <think> block themselves. Close it at once: a spoken
        # reply can't wait for a few hundred tokens of reasoning.
        if prompt.endswith(_THINK_OPEN):
            prompt = prompt[: -len(_THINK_OPEN)] + _THINK_EMPTY
        return prompt

    def _fit(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]]) -> str:
        """Render the prompt; if it is too long for the context window drop the oldest turns."""
        budget = self._n_ctx - self.cfg.max_tokens
        msgs = list(messages)
        while True:
            prompt = self._render(msgs, tools)
            if len(self._llama.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)) <= budget or len(msgs) <= 2:
                return prompt
            del msgs[1]   # keep the system prompt (index 0), drop the oldest turn
            while len(msgs) > 2 and msgs[1].get("role") == "tool":
                del msgs[1]

    # -- generation --------------------------------------------------------------------

    async def stream_chat(
        self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None
    ) -> AsyncIterator[tuple[str, Any]]:
        """Yield ("text", delta) as it streams, then ("tool_calls", [...]) if the model called tools."""
        prefix, self.reply_prefix = self.reply_prefix, ""
        loop = asyncio.get_running_loop()
        out: "asyncio.Queue[tuple[str, Any]]" = asyncio.Queue()
        stop = threading.Event()

        def put(item: tuple[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(out.put_nowait, item)
            except RuntimeError:   # the event loop is already closed (app shutting down)
                pass

        def worker() -> None:
            try:
                with self._lock:
                    if stop.is_set():
                        return
                    self.load()
                    prompt = self._fit(messages, tools) + prefix
                    for chunk in self._llama.create_completion(
                        prompt, stream=True, max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature,
                        top_p=0.9, repeat_penalty=1.1, stop=_STOP,
                    ):
                        if stop.is_set():
                            break
                        text = chunk["choices"][0].get("text") or ""
                        if text:
                            put(("text", text))
                        if chunk["choices"][0].get("finish_reason"):
                            put(("finish", chunk["choices"][0]["finish_reason"]))
            except Exception as exc:
                logger.exception("Generation failed")
                put(("error", exc))
            finally:
                put(("done", None))

        threading.Thread(target=worker, name="llm-generate", daemon=True).start()

        names = [t.get("function", {}).get("name", "") for t in (tools or [])]
        text_filter = _TextFilter([n for n in names if n])
        spoken = ""        # already handed to the caller: whole sentences only
        pending = text_filter.push(prefix) if prefix else ""   # a sentence that is still being written
        finish = None
        capped = False
        try:
            while True:
                kind, value = await out.get()
                if kind == "done":
                    break
                if kind == "error":
                    raise RuntimeError(f"The language model failed: {value}")
                if kind == "finish":
                    finish = value
                    continue
                pending += text_filter.push(value)
                ends = [m.end() for m in _SENTENCE_END.finditer(pending)]
                if not ends:
                    continue
                complete, pending = pending[:ends[-1]], pending[ends[-1]:]
                # A phone turn is one or two sentences. A small model that keeps going is rambling: cut it
                # off cleanly after the last whole sentence we allow.
                all_ends = [m.end() for m in _SENTENCE_END.finditer(spoken + complete)]
                if len(all_ends) >= _MAX_SPOKEN_SENTENCES:
                    complete = (spoken + complete)[len(spoken):all_ends[_MAX_SPOKEN_SENTENCES - 1]]
                    capped = True
                yield "text", complete
                spoken += complete
                if capped:
                    break
            # Text after the last full stop is only spoken if the model finished on its own. If it ran out of
            # room mid-sentence, a half sentence ("...बिना किसी द") must never reach the customer.
            if not capped and pending.strip() and finish == "stop":
                yield "text", pending
        finally:
            stop.set()   # barge-in or hang-up: stop generating at the next token

        self.last_raw, self.last_finish = text_filter.raw, finish
        tool_calls = parse_text_tool_calls(text_filter.raw)
        if tool_calls:
            yield "tool_calls", tool_calls

    async def aclose(self) -> None:
        pass   # nothing to close; the process owns the model memory

    async def health(self) -> dict[str, Any]:
        """Is the model file there and the llama.cpp library usable?"""
        if not self.model_path.exists():
            return {"ok": False, "error": f"Qwen model file not found: {self.model_path}. "
                                          "Press 'Set up models' to download it."}
        try:
            _add_cuda_dll_dirs()
            import llama_cpp  # noqa: F401
        except Exception as exc:
            return {"ok": False, "error": f"llama-cpp-python is not installed ({exc.__class__.__name__})."}
        return {"ok": True, "error": None}
