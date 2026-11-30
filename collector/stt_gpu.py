"""Speech recognition on the graphics card: whisper.cpp with Vulkan, large-v3-turbo. About 0.3 s per reply instead of 2 s,
and much better Hindi. Built from pywhispercpp 1.5.1 (MIT), see native\\README.txt.

Measured on real calls, and why it is guarded the way it is:
  * On noise and grunts it invents words, so Silero VAD must find speech first (it finds none in those clips).
  * It must not get a word list: that made it loop and turned a goodbye into "बाकी".
  * Its own language detection is unreliable (real Bengali scored 0.01), so the small CPU model's detector is used, in the
    background, on clips long enough to tell. Bengali is decoded as Hindi, which writes it phonetically and is understood.
  * The same clip does not always give exactly the same text, even alone. Amounts and dates are read back anyway.
"""

from __future__ import annotations

import difflib
import importlib.util
import logging
import re
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Optional

import numpy as np

from collector.audio import pcm16_to_float
from collector.config import STTConfig
from collector import phonetic
from collector.dates import find_amounts, find_dates
from collector.negotiation import ODD_AMOUNT
from collector.paths import APP_DIR, RESOURCE_DIR
from collector.stt import (_LANG_GROUP, _SWITCH_MIN_PROB, _SWITCH_MIN_S, WhisperSTT, is_unreliable, looks_like_garbage,
                           normalize_level, trim_repetition)

logger = logging.getLogger("collector.stt")

MODEL = "models/whisper_gpu/ggml-large-v3-turbo.bin"
_MIN_SPEECH_S = 0.10
_LOGPROB_MIN = -1.3
_UNCLEAR = -0.55                    # on a WhatsApp call this engine was wrong below here, and sure of "Nei" for "नहीं"
_HOPELESS = -0.65
_FRESH_S = 20.0                      # a language check older than this says nothing about what is said now


def native_module_path() -> Optional[Path]:
    for base in (RESOURCE_DIR / "native", APP_DIR / "native"):
        found = sorted(base.glob("_pywhispercpp*.pyd"))
        if found:
            return found[0]
    return None


def _load_native() -> Any:
    if "_pywhispercpp" in sys.modules:
        return sys.modules["_pywhispercpp"]
    path = native_module_path()
    if path is None:
        raise FileNotFoundError("native\\_pywhispercpp*.pyd is not there")
    spec = importlib.util.spec_from_file_location("_pywhispercpp", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["_pywhispercpp"] = module
    return module


def speech_seconds(audio: np.ndarray) -> float:
    """How much of this is a person talking, by Silero VAD (a few milliseconds)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(audio, VadOptions(min_speech_duration_ms=100))
    return sum(s["end"] - s["start"] for s in spans) / 16000


def mostly_latin(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", text)
    latin = [w for w in words if w.isascii()]
    return len(latin) >= 4 and len(latin) >= 0.7 * len(words)


def as_hindi(text: str, language: str) -> tuple[str, bool]:
    """(text, does it look like a language nobody here speaks). "Nei" is how it writes "नहीं" on a bad line."""
    if language == "en":
        return text, bool(re.search(r"[À-ɏ]", text))
    fixed = re.sub(r"\b(?:nei|nej|nein|nehi|nahin?)\b", "नहीं", text, flags=re.IGNORECASE)
    return fixed, bool(re.search(r"[À-ɏ]", fixed))


def says_something(text: str) -> bool:
    """A yes, a no, a goodbye, an amount, a date or a question: short, but it means something."""
    return bool(phonetic.is_no(text) or any(phonetic.is_ack(w) for w in phonetic.words(text)) or phonetic.is_farewell(text)
                or find_amounts(text) or find_dates(text, date.today()) or phonetic.is_question(text))


def settle(first: str, other: str, language: str, trust_first: bool) -> str:
    """Two engines heard something different on an unclear clip. "" = nobody can be sure, ask the customer."""
    if as_hindi(other, language)[1]:
        other = ""
    if as_hindi(first, language)[1]:
        first = ""
    if other and (says_something(other) or len(other.split()) >= 3):
        return other
    if first and (says_something(first) or trust_first):
        return first
    same = difflib.SequenceMatcher(None, phonetic.skeleton(first), phonetic.skeleton(other)).ratio() if first and other else 0.0
    return first if same >= 0.6 else ""


class GpuWhisper:
    """The bare engine. One recognition at a time."""

    def __init__(self, model: Path, threads: int = 4):
        pw = self.pw = _load_native()
        params = pw.whisper_context_default_params()
        params.use_gpu = True
        self._ctx = pw.whisper_init_from_file_with_params(str(model), params)
        if not self._ctx:
            raise RuntimeError("whisper.cpp could not load the model")
        self._threads = threads

    def run(self, audio: np.ndarray, language: str) -> tuple[str, float]:
        pw = self.pw
        p = pw.whisper_full_default_params(pw.whisper_sampling_strategy.WHISPER_SAMPLING_BEAM_SEARCH)
        p.language, p.n_threads = language, self._threads
        p.no_context = p.no_timestamps = p.single_segment = p.suppress_nst = True
        p.print_progress = p.print_realtime = p.print_timestamps = p.print_special = False
        p.temperature = p.temperature_inc = 0.0
        p.beam_search = {"beam_size": 3, "patience": -1.0}
        padded = np.concatenate([np.zeros(3200, np.float32), audio.astype(np.float32),
                                 np.zeros(3200 + max(0, 17600 - audio.size), np.float32)])
        if pw.whisper_full(self._ctx, p, padded, padded.size) != 0:
            raise RuntimeError("whisper.cpp failed on this clip")
        text, probs = "", []
        for i in range(pw.whisper_full_n_segments(self._ctx)):
            part = pw.whisper_full_get_segment_text(self._ctx, i)
            text += part.decode("utf-8", "replace") if isinstance(part, bytes) else part
            probs += [pw.whisper_full_get_token_p(self._ctx, i, j) for j in range(pw.whisper_full_n_tokens(self._ctx, i))]
        return text.strip(), float(np.mean(np.log(np.clip(probs, 1e-6, 1.0)))) if probs else -9.0


class GpuSTT:
    """Same interface as WhisperSTT, with that engine behind it as the fallback and as the language detector."""

    def __init__(self, cfg: STTConfig, model: Path, cpu: WhisperSTT, engine: Any = None):
        self.cfg, self.model, self.cpu = cfg, model, cpu
        self._engine = engine
        self._lock = threading.Lock()
        self._detector = ThreadPoolExecutor(1, thread_name_prefix="language")
        self._pending: Optional[Future] = None
        self._checked_at = self._done_at = 0.0
        self._next_lang: Optional[str] = None      # what the background check found, for the next turn
        self.failed = ""

    @property
    def expect_money_words(self) -> bool:
        return self.cpu.expect_money_words

    @expect_money_words.setter
    def expect_money_words(self, value: bool) -> None:
        self.cpu.expect_money_words = value
        if not value:                               # a new call: forget the last customer's language
            self._next_lang, self._pending = None, None

    def load(self) -> None:
        if self._engine is None and not self.failed:
            try:
                started = time.monotonic()
                self._engine = GpuWhisper(self.model)
                logger.info("Loaded %s on the graphics card in %.1fs", self.model.name, time.monotonic() - started)
            except Exception as exc:
                self.failed = str(exc) or type(exc).__name__
                logger.warning("GPU speech recognition is off, using the processor instead: %s", self.failed)

    def warm_up(self) -> None:
        self.load()
        self.cpu.warm_up()                          # the language detector and the fallback
        if self._engine is not None:
            noise = (np.random.default_rng(0).standard_normal(32000) * 0.01).astype(np.float32)
            started = time.monotonic()
            try:
                with self._lock:
                    for _ in range(2):              # the first run compiles the GPU programs (2.5 s)
                        self._engine.run(noise, "hi")
                logger.info("GPU speech recognition warmed up in %.1fs", time.monotonic() - started)
            except Exception as exc:
                self._give_up(exc)

    def _give_up(self, exc: Exception) -> None:
        self.failed = str(exc) or type(exc).__name__
        self._engine = None
        logger.warning("GPU speech recognition failed, carrying on with the processor: %s", self.failed)

    def _note_time(self, _future: Future) -> None:
        self._done_at = time.monotonic()

    def _detect(self, audio: np.ndarray) -> Optional[str]:
        """The language the small model clearly hears, if it is sure."""
        model = self.cpu._model
        if model is None:
            return None
        _l, _p, ranked = model.detect_language(audio)
        scores = {"en": 0.0, "hi": 0.0, "bn": 0.0}
        for code, prob in ranked or []:
            if code in _LANG_GROUP:
                scores[_LANG_GROUP[code]] += prob
        best = max(scores, key=lambda k: scores[k])
        return best if scores[best] >= _SWITCH_MIN_PROB else None

    def transcribe(self, pcm16_16k: bytes, hint_lang: Optional[str] = None,
                   cancel: Optional[threading.Event] = None) -> tuple[str, str]:
        self.load()
        if self._engine is None:
            return self.cpu.transcribe(pcm16_16k, hint_lang, cancel)
        language = hint_lang if hint_lang in ("en", "hi", "bn") else "hi"
        audio = normalize_level(pcm16_to_float(pcm16_16k))
        if audio.size == 0 or float(np.max(np.abs(audio))) < 0.005:
            return "", language
        started = time.monotonic()
        if speech_seconds(audio) < _MIN_SPEECH_S:
            logger.info("Nobody spoke in %.1fs of audio", audio.size / 16000)
            return "", language
        with self._lock:
            if cancel is not None and cancel.is_set():
                return "", language
            try:
                # A Bengali call is decoded as Bengali. Decoding it as Hindi wrote Bengali speech as Hindi-letter guesses
                # (or nothing at all: a real Bengali call heard only "" and ended), and the agent could not follow.
                raw, logprob = self._engine.run(audio, {"en": "en", "bn": "bn"}.get(language, "hi"))
            except Exception as exc:
                self._give_up(exc)
        if self._engine is None:
            return self.cpu.transcribe(pcm16_16k, hint_lang, cancel)
        text = re.sub(r"\s+", " ", trim_repetition(raw)).strip()
        text, foreign = as_hindi(text, language)
        if logprob < _UNCLEAR or foreign:
            # On a bad line this engine writes Icelandic ("Hvað vilja?", "Nei, nei"). Let the other one listen too.
            other = self._listen_again(pcm16_16k, language, cancel)
            logger.info("Unclear (%.2f): %r, second opinion %r", logprob, raw[:50], other[:50])
            return settle(text, other, language, trust_first=not foreign and logprob >= _HOPELESS), language
        if language != "en" and len(text.split()) <= 2 and not says_something(text):
            # "झाल", "नदाई": a mumble. Only if both engines hear the same is it taken as words.
            other = self._listen_again(pcm16_16k, language, cancel)
            logger.info("Short and meaningless: %r, second opinion %r", text, other[:50])
            return settle(text, other, language, trust_first=False), language
        if logprob < _LOGPROB_MIN or is_unreliable(raw, text) or looks_like_garbage(text):
            logger.info("Dropped unreliable speech (logprob %.2f): %r", logprob, raw[:60])
            return "", language
        text = self._second_opinion(text, pcm16_16k, language, cancel)
        found = self._language_now(audio, language, text)
        logger.info("Heard %.1fs of audio in %.2fs on the GPU [%s, %.2f]: %r", audio.size / 16000,
                    time.monotonic() - started, found, logprob, text[:80])
        return text, found

    def _listen_again(self, pcm: bytes, language: str, cancel: Optional[threading.Event]) -> str:
        """The other engine, without its word list: on a mumble it answered with words from the list ("तारीख")."""
        expect, self.cpu.expect_money_words = self.cpu.expect_money_words, False
        try:
            return as_hindi(self.cpu.transcribe(pcm, language, cancel)[0], language)[0]
        finally:
            self.cpu.expect_money_words = expect

    def _second_opinion(self, text: str, pcm: bytes, language: str, cancel: Optional[threading.Event]) -> str:
        """This engine sometimes writes "पाँच हज़ार" as "50". A payment of fifty rupees makes no sense, so the other engine
        listens to that one sentence too (about 2 s), and wins only if it hears a real amount."""
        if language == "en" or not ODD_AMOUNT.search(text) or max(find_amounts(text), default=0) >= 1000:
            return text
        other, _lang = self.cpu.transcribe(pcm, "hi", cancel)
        if max(find_amounts(other), default=0) >= 1000:
            logger.info("Second opinion on an odd amount: %r -> %r", text[:60], other[:60])
            return other
        return text

    def _language_now(self, audio: np.ndarray, current: str, text: str) -> str:
        """The language of this turn: the call's own, unless the last check clearly heard another one. A check of this
        clip starts in the background and counts from the next turn, so it never delays a reply."""
        if self._pending is not None and self._pending.done():
            self._checked_at = self._done_at
            try:
                self._next_lang = self._pending.result()
            except Exception:
                self._next_lang = None
            self._pending = None
        # Used once and only while fresh: an old result once flipped a Hindi sentence back to Bengali two turns later.
        found, self._next_lang = self._next_lang, None
        if time.monotonic() - self._checked_at > _FRESH_S:
            found = None
        if audio.size / 16000 >= _SWITCH_MIN_S and self._pending is None:
            self._pending = self._detector.submit(self._detect, audio)
            self._pending.add_done_callback(self._note_time)
        if found is None or found == current:
            return current
        if found == "en" and not mostly_latin(text):
            return current                          # "ठीक है, thank you thank you" scored as English
        return found
