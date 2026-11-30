"""Local speech-to-text with faster-whisper (CPU, no network once the model is cached)."""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Optional

from datetime import date

import numpy as np

from collector.audio import pcm16_to_float
from collector.config import STTConfig
from collector.dates import HI_MONTHS

logger = logging.getLogger("collector.stt")

# Whisper hallucinates these on near-silence. Dropping them avoids phantom turns.
_JUNK = {
    "thank you", "thanks for watching", "thank you for watching", "bye", "you",
    "धन्यवाद", "शुक्रिया", ".", "..", "...", "thank you.", "subtitles by the amara.org community",
}
_ALLOWED_LANGS = ("en", "hi")
# No initial prompt: on short or unclear audio Whisper repeats its prompt ("ॐ ॐ ॐ ...", "Yes, I will pay the EMI").
_EN_MIN_PROB = 0.5           # a piece of speech is English only if English is at least this likely, and beats Hindi
_MIN_PIECE_S = 0.5           # shorter pieces are too short to identify a language; they join the piece before them
_PAD = 3200                  # 0.2 s of silence around each piece; Whisper is unreliable on tightly clipped audio
_COMPRESSION_MAX = 2.2       # text that compresses this well is repetition ("ॐॐॐॐ...")
_LOGPROB_MIN = -1.15         # segments Whisper itself is unsure about are guesses, not words
_LOGPROB_FLOOR = -1.7        # this unsure is a guess even when it does not look like silence
_NOSPEECH_MAX = 0.6
_TARGET_PEAK = 0.7


def normalize_level(audio: np.ndarray) -> np.ndarray:
    """Laptop microphones are often quiet, and Whisper does much worse on quiet audio. Bring the peak up."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 0.005:          # silence: do not amplify the noise floor
        return audio
    gain = min(_TARGET_PEAK / peak, 20.0)
    return audio * gain if gain > 1.0 else audio


def trim_repetition(text: str) -> str:
    """Whisper often ends a good sentence with a stutter loop ("...जनवरी में भरवगगग", "आँँँँँँ", "आप आप आप आप").
    Cut the loop and keep the real words. Dropping the whole sentence for it lost what the customer said."""
    text = text.replace("�", "")                                          # broken characters at a cut-off
    # Never digits: this once turned every "5000" into "50".
    text = re.sub(r"([^\s\d]{2,6}?)\1{3,}\S*", r"\1", text)                          # पाँवावावावा -> पाँवा
    text = re.sub(r"([^\d])\1{2,}", r"\1", text)                                   # गगगग -> ग, ँँँँ -> ँ
    words = text.split()
    out: list[str] = []
    for word in words:                                                         # आप आप आप आप -> आप
        key = word.strip(".,!?।")
        if len(out) >= 2 and out[-1].strip(".,!?।") == key and out[-2].strip(".,!?।") == key:
            continue
        out.append(word)
    return " ".join(out).strip()


def is_unreliable(raw: str, trimmed: str) -> bool:
    """Garbage after trimming, or a loop with almost nothing real left in it."""
    said = {w.strip(".,!?।") for w in trimmed.split()}
    if said and said <= {"नहीं", "ना", "no"} and len(raw.split()) >= 2:
        return False                 # "नहीं, नहीं, नहीं ..." is a person saying no, not a recognition loop
    if looks_like_garbage(trimmed):
        return True
    return looks_like_garbage(raw) and len({w.strip(".,!?।") for w in trimmed.split()}) < 4


def looks_like_garbage(text: str) -> bool:
    """Repetition loops and echoes of the prompt, which are what Whisper produces when it cannot hear words."""
    stripped = text.strip(" .!?,।")
    if len(stripped) < 2 or stripped.lower() in _JUNK:
        return True
    if re.search(r"(.)\1{5,}", stripped):                       # ॐॐॐॐॐॐ, aaaaaa
        return True
    words = stripped.split()
    if len(words) >= 4 and len(set(w.strip(".,!?।").lower() for w in words)) <= max(1, len(words) // 3):
        return True                                             # the same word or phrase over and over
    return False


# Whisper knows ~100 languages. A customer here speaks English, Hindi or Bengali, so close relatives count as those
# (Hindi is often scored as Urdu, Bengali as Assamese) and everything else is ignored.
_LANG_GROUP = {"en": "en", "hi": "hi", "ur": "hi", "bn": "bn", "as": "bn"}
_SWITCH_MIN_PROB = 0.6       # another language must be at least this likely to switch to it
_SWITCH_MIN_S = 2.8          # and the utterance at least this long: "हाँ हाँ, ठीक है, ओके" (1.8 s) was decoded as
                             # English, "Uh-huh. Take it. Okay.", and switched the whole call to English
# Words to expect once money is being discussed. On real calls this turned "दिसमपर" into "दिसंबर" and recovered
# sentences that were lost. Deliberately no amounts, no "बाय" (it turned "भाई" into a goodbye) and no past months,
# and never on short clips, where a grunt came out as whatever was on the list.
_MONEY_WORDS = "तारीख, {months}, हज़ार रुपये, बाकी, सैलरी, ठीक है, ओके"
_MONEY_WORDS_MIN_S = 2.0


class _LanguageGate:
    """Wraps Whisper's own language detection, which it runs anyway on the audio it is about to decode, so knowing
    the language costs nothing extra. Only English, Hindi and Bengali are allowed, and the call's current language
    wins unless another one is clearly more likely."""

    def __init__(self, model: Any):
        self._model = model
        self.current = "hi"
        self.allow_switch = True
        self.chosen = "hi"
        self.scores: dict[str, float] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def decide(self, scores: dict[str, float]) -> str:
        best = max(scores, key=lambda k: scores[k])
        if best != self.current and (not self.allow_switch or scores[best] < _SWITCH_MIN_PROB):
            return self.current
        return best

    def detect_language(self, encoder_output: Any, *args: Any, **kwargs: Any) -> list[list[tuple[str, float]]]:
        out = []
        for result in self._model.detect_language(encoder_output, *args, **kwargs):
            scores = {"en": 0.0, "hi": 0.0, "bn": 0.0}
            for token, prob in result:
                group = _LANG_GROUP.get(token[2:-2])
                if group:
                    scores[group] += prob
            self.scores, self.chosen = scores, self.decide(scores)
            ranked = [self.chosen] + [k for k in scores if k != self.chosen]
            out.append([(f"<|{k}|>", scores[k]) for k in ranked])
        return out


class WhisperSTT:
    def __init__(self, cfg: STTConfig, download_root: Optional[str] = None):
        self.cfg = cfg
        self.download_root = download_root
        self._model = None
        self._gate: Optional[_LanguageGate] = None
        self._bn_model: Any = None             # the bigger Whisper for Bengali (cfg.bengali_model), when downloaded
        self._bn_gate: Optional[_LanguageGate] = None
        self._lock = threading.Lock()
        self.expect_money_words = False      # set by the session once the loan is being discussed
        self._run_lock = threading.Lock()    # one recognition at a time: two at once just share (and slow) the CPU

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel

            logger.info("Loading Whisper '%s' on %s (%s)", self.cfg.model, self.cfg.device, self.cfg.compute_type)
            kwargs = dict(
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
                download_root=self.download_root,
                cpu_threads=self.cfg.cpu_threads or 4,   # measured: more threads did not help here and slow the rest
            )
            try:
                # Offline: use the copy in models/whisper without asking huggingface.co for updates.
                self._model = WhisperModel(self.cfg.model, local_files_only=True, **kwargs)
            except Exception:
                logger.info("Whisper '%s' is not downloaded yet; fetching it", self.cfg.model)
                self._model = WhisperModel(self.cfg.model, **kwargs)
            self._gate = _LanguageGate(self._model.model)
            self._model.model = self._gate

    def load_bengali(self) -> bool:
        """Load the bigger Whisper used for Bengali, if it has been downloaded. Never downloads anything by itself."""
        name = self.cfg.bengali_model
        if not name or name == self.cfg.model:
            return False
        with self._lock:
            if self._bn_model is not None:
                return True
            from faster_whisper import WhisperModel

            try:
                self._bn_model = WhisperModel(name, device=self.cfg.device, compute_type=self.cfg.compute_type,
                                              download_root=self.download_root, local_files_only=True,
                                              cpu_threads=self.cfg.cpu_threads or 4)
            except Exception:
                logger.info("Whisper '%s' for Bengali is not downloaded; Bengali uses '%s'", name, self.cfg.model)
                return False
            self._bn_gate = _LanguageGate(self._bn_model.model)
            self._bn_model.model = self._bn_gate
            logger.info("Loaded Whisper '%s' for Bengali", name)
            return True

    def _hotwords(self, seconds: float, language: str) -> Optional[str]:
        if not self.expect_money_words or language != "hi" or seconds < _MONEY_WORDS_MIN_S:
            return None
        today = date.today()
        coming = [(today.month - 1 + k) % 12 for k in (0, 1, 2)]
        if today.day > 25:
            coming = coming[1:]              # this month is as good as over
        return _MONEY_WORDS.format(months=", ".join(HI_MONTHS[m] for m in coming))

    def warm_up(self) -> None:
        """Load the model and run it once on a second of near-silence. The first real run otherwise pays for
        setting everything up (the speech detector, memory, threads) and took 20 s in one call."""
        self.load()
        noise = (np.random.default_rng(0).standard_normal(16000) * 0.01).astype(np.float32)
        started = time.monotonic()
        with self._run_lock:
            self._run(noise, "hi", vad_filter=True)                # loads the speech detector (removes the noise)
            self._run(noise, "hi", vad_filter=False, detect=True)  # runs the model itself; the output is thrown away
        logger.info("Whisper warmed up in %.1fs", time.monotonic() - started)
        if self.load_bengali():
            started = time.monotonic()
            with self._run_lock:
                self._run(noise, "bn", vad_filter=False, model=self._bn_model)
            logger.info("Whisper for Bengali warmed up in %.1fs", time.monotonic() - started)

    # -- splitting one utterance into pieces that are each in one language ------------------------------

    @staticmethod
    def split_pieces(audio: np.ndarray) -> list[np.ndarray]:
        """Cut at natural pauses. People switch language between phrases ("हाँ बोलिए ... I will pay tomorrow")."""
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            spans = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=350, speech_pad_ms=150,
                                                            min_speech_duration_ms=120))
        except Exception:
            spans = []
        if not spans:
            return [audio] if audio.size and float(np.max(np.abs(audio))) > 0.02 else []
        merged: list[list[int]] = []
        for span in spans:
            start, end = int(span["start"]), int(span["end"])
            if merged and (end - start) < _MIN_PIECE_S * 16000:
                merged[-1][1] = end                       # too short to identify a language: keep with the previous
            else:
                merged.append([start, end])
        if len(merged) > 1 and (merged[0][1] - merged[0][0]) < _MIN_PIECE_S * 16000:
            merged[1][0] = merged[0][0]                   # a short first piece joins the next one
            merged.pop(0)
        return [audio[a:b] for a, b in merged]

    def _language_of(self, piece: np.ndarray, previous: Optional[str]) -> str:
        """English or Hindi for this piece. Too short to tell: same as the piece before, else Hindi."""
        if piece.size < _MIN_PIECE_S * 16000:
            return previous or "hi"
        try:
            lang, prob, all_probs = self._model.detect_language(piece)  # type: ignore[union-attr]
            scores = dict(all_probs) if all_probs else {lang: prob}
            en, hi = scores.get("en", 0.0), scores.get("hi", 0.0)
            return "en" if en >= _EN_MIN_PROB and en > hi else "hi"
        except Exception:
            return previous or "hi"

    def _run(self, piece: np.ndarray, language: str, cancel: Optional[threading.Event] = None,
             vad_filter: bool = False, detect: bool = False, model: Any = None) -> str:
        padded = np.concatenate([np.zeros(_PAD, np.float32), piece, np.zeros(_PAD, np.float32)])
        seconds = piece.size / 16000
        segments, _info = (model or self._model).transcribe(  # type: ignore[union-attr]
            padded,
            language=language,
            beam_size=3,
            temperature=0.0,                         # no warm retries: they turn a stray word into a 20 s stall
            condition_on_previous_text=False,
            no_speech_threshold=_NOSPEECH_MAX,
            compression_ratio_threshold=_COMPRESSION_MAX,
            log_prob_threshold=None,
            vad_filter=vad_filter,                   # False for a piece that is already speech
            hotwords=self._hotwords(seconds, language),
            multilingual=detect,                     # re-check the language on the audio it decodes (no extra cost)
            # Whisper allows 448 tokens for prompt and answer together; past that it raises and the sentence is lost
            # (every Bengali sentence over 8 s was).
            max_new_tokens=min(340, int(seconds * (50 if language == "bn" else 18)) + 24),   # Bengali script needs ~3x the tokens
        )
        words = []
        for seg in segments:
            if cancel is not None and cancel.is_set():
                break                                # the customer kept talking: this run is stale, stop early
            raw = seg.text.strip()
            text = trim_repetition(raw)
            no_speech = getattr(seg, "no_speech_prob", 0.0)
            logprob = getattr(seg, "avg_logprob", 0.0)
            # Silence that Whisper "heard" words in: it says no speech AND is unsure. A stutter at the end of a real
            # sentence also lowers the score and raises compression, so those alone no longer throw a sentence away.
            silence = no_speech > _NOSPEECH_MAX and logprob < _LOGPROB_MIN
            if silence or logprob < _LOGPROB_FLOOR or is_unreliable(raw, text):
                logger.info("Dropped unreliable speech segment (no_speech %.2f, logprob %.2f): %r",
                            no_speech, logprob, raw[:60])
                continue
            if text != raw:
                logger.info("Trimmed a stutter: %r -> %r", raw[-40:], text[-40:])
            words.append(text)
        return " ".join(words)

    def transcribe(self, pcm16_16k: bytes, hint_lang: Optional[str] = None,
                   cancel: Optional[threading.Event] = None) -> tuple[str, str]:
        """Return (text, language). Empty text means nothing intelligible.

        An English customer is always transcribed as English. A Hindi or Hinglish customer is transcribed in one pass
        as Hindi: Whisper reads the whole utterance once (about 1.5 s on this CPU) and English words come out in
        Devanagari, which the agent understands. With ``stt.per_piece_language: true`` every pause-separated piece is
        identified as Hindi or English on its own instead; that keeps "I will pay tomorrow" in English but costs
        about 3.5 s per piece, so a long reply took 20 s or more.
        """
        self.load()
        audio = normalize_level(pcm16_to_float(pcm16_16k))
        with self._run_lock:
            if cancel is not None and cancel.is_set():
                return "", hint_lang or "hi"
            return self._transcribe(audio, hint_lang, cancel)

    def _transcribe(self, audio: np.ndarray, hint_lang: Optional[str],
                    cancel: Optional[threading.Event]) -> tuple[str, str]:
        started = time.monotonic()
        if not self.cfg.per_piece_language:
            language = hint_lang if hint_lang in ("en", "hi", "bn") else "hi"
            if audio.size == 0 or float(np.max(np.abs(audio))) < 0.005:
                return "", language
            # Bengali calls use the bigger model (small writes Bengali in Hindi letters); so does an utterance that
            # the small model recognises as Bengali in a Hindi/English call.
            use_bn = language == "bn" and self._bn_model is not None
            model, gate = (self._bn_model, self._bn_gate) if use_bn else (None, self._gate)
            if gate is not None:
                gate.current, gate.chosen = language, language
                gate.allow_switch = audio.size / 16000 >= _SWITCH_MIN_S
            text = self._run(audio, language, cancel, vad_filter=True, detect=gate is not None, model=model)
            if gate is not None:
                language = gate.chosen
            if language == "bn" and not use_bn and self._bn_model is not None:
                text = self._run(audio, "bn", cancel, vad_filter=True, model=self._bn_model)
                logger.info("Switched to Whisper '%s' for Bengali", self.cfg.bengali_model)
            elif use_bn and language != "bn":
                text = self._run(audio, language, cancel, vad_filter=True)   # they went back to Hindi/English
            text = re.sub(r"\s+", " ", text).strip()
            logger.info("Heard %.1fs of audio in %.1fs [%s %s]: %r", audio.size / 16000, time.monotonic() - started,
                        language, {k: round(v, 2) for k, v in (gate.scores if gate else {}).items()}, text[:80])
            return ("" if looks_like_garbage(text) else text), language
        pieces: list[str] = []
        languages: list[str] = []
        previous: Optional[str] = None
        for piece in self.split_pieces(audio):
            if cancel is not None and cancel.is_set():
                return "", "hi"
            language = self._language_of(piece, previous)
            previous = language
            text = self._run(piece, language, cancel)
            if text:
                pieces.append(text)
                languages.append(language)
        text = re.sub(r"\s+", " ", " ".join(pieces)).strip()
        logger.info("Heard %.1fs of audio in %.1fs: %r", audio.size / 16000, time.monotonic() - started, text[:80])
        if looks_like_garbage(text):
            return "", "hi"
        return text, ("hi" if "hi" in languages else "en")
