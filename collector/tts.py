"""Local text-to-speech with Piper.

Hinglish replies mix scripts: Hindi in Devanagari, English in Roman letters. The
text is split into runs by script and each run is spoken by the matching voice,
so code-switching sounds natural instead of one voice mangling the other language.
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import date
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from collector.audio import SPEAKER_RATE, float_to_pcm16, pcm16_to_float, resample
from collector.config import TTSConfig
from collector.bengali_speech import to_bengali_speech
from collector.hindi_speech import (bengali_to_devanagari, devanagari_to_bengali, roman_to_devanagari,
                                    to_hindi_speech)
from collector.tools import number_to_words, say_date

logger = logging.getLogger("collector.tts")

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_BENGALI = re.compile(r"[ঀ-৿]")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
_DIGITS = re.compile(r"\d[\d,]*")


_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")


def _iso_date_to_words(match: "re.Match[str]") -> str:
    try:
        return say_date(date(int(match.group(1)), int(match.group(2)), int(match.group(3))))
    except ValueError:
        return match.group(0)


def clean_for_speech(text: str) -> str:
    """Strip markup and turn digits into words so voices never read them wrongly."""
    text = _ISO_DATE.sub(_iso_date_to_words, text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"[*_`#>\[\]{}|~^]", " ", text)
    text = text.replace("₹", " rupees ").replace("Rs.", " rupees ")
    text = _DIGITS.sub(lambda m: number_to_words(int(m.group().replace(",", ""))), text)
    return re.sub(r"\s+", " ", text).strip()


_ROMAN_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")


def one_voice(text: str) -> str:
    """A Hindi or Bengali sentence is spoken by ONE voice from start to end. Any English word still in Roman letters
    ("WhatsApp") is spelled out in that sentence's script, so a second, English voice never cuts in mid-sentence
    (it sounded like another person joining the call). Only all-English sentences use the English voice."""
    bengali, hindi = len(_BENGALI.findall(text)), len(_DEVANAGARI.findall(text))
    if bengali and bengali >= hindi:          # a Bengali sentence: Hindi-spelled words become Bengali letters too
        return devanagari_to_bengali(_ROMAN_WORD.sub(lambda m: roman_to_devanagari(m.group()), text))
    if hindi:
        return _ROMAN_WORD.sub(lambda m: roman_to_devanagari(m.group()), text)
    return text


def split_by_script(text: str) -> list[tuple[str, str]]:
    """Split into [("hi"|"bn"|"en", run)]. Neutral characters join the run before them."""
    runs: list[tuple[str, str]] = []
    current_lang = None
    current = ""
    for ch in text:
        if _DEVANAGARI.match(ch):
            lang = "hi"
        elif _BENGALI.match(ch):
            lang = "bn"
        elif ch.isalpha():
            lang = "en"
        else:
            lang = None
        if lang is None or lang == current_lang:
            current += ch
        else:
            if current.strip() and current_lang:
                runs.append((current_lang, current.strip()))
            elif current.strip() and not current_lang:
                runs.append(("en", current.strip()))
            current_lang, current = lang, ch
    if current.strip():
        runs.append((current_lang or "en", current.strip()))
    return [(lang, run) for lang, run in runs if re.search(r"\w", run)]


# How a person's voice changes with what they are saying. Piper has no emotion control, but pace (length_scale),
# liveliness of pitch and timing (noise_scale, noise_w_scale) and loudness carry a lot of it. Piper's own defaults
# (0.667 / 0.8) sound flat, like reading; a bit more variation sounds like talking.
_MOODS: tuple[tuple[str, re.Pattern, dict], ...] = (
    # Irritated / stern: a little faster, flatter and louder, the way people sound when they are losing patience.
    ("stern", re.compile(r"साफ़ बात|साफ बात|तीसरी बार|दूसरी बार|टाल रहे|आगे नहीं बढ़ेगी|अच्छा नहीं लगा|नहीं चलेगा|हर बात पर ना|no to everything|चुप रहने से|Staying quiet|not going to work|চলবে না|serious|be honest|"
                         r"third time|second time|keep avoiding|putting this off|getting nowhere|disappointed|নিয়ে সিরিয়াস|তৃতীয়বার|এড়িয়ে যাচ্ছেন",
                         re.IGNORECASE),
     {"length_scale": 0.94, "noise_scale": 0.55, "noise_w_scale": 0.7, "volume": 1.0}),
    ("firm", re.compile(r"गाली|रोकनी पड़ेगी|ऐसा नहीं है|can'?t continue|abusive|that'?s not (?:right|fair)|গালাগালি|"
                        r"শেষ করতে হবে|এমন নয়", re.IGNORECASE),
     {"length_scale": 1.06, "noise_scale": 0.6, "noise_w_scale": 0.75, "volume": 0.95}),
    ("sad", re.compile(r"अफ़सोस|अफसोस|दुख हुआ|दुःख|बुरा लगा सुनकर|ईश्वर|हिम्मत रखिए|so sorry to hear|that's really sad|my condolences|"
                       r"খারাপ লাগল শুনে|দুঃখ", re.IGNORECASE),
     {"length_scale": 1.18, "noise_scale": 0.62, "noise_w_scale": 0.85, "volume": 0.74}),
    ("amused", re.compile(r"हाहा|हा हा|मज़ाक|मजाक|हँस|हंस(?:ी|ा)|मज़ेदार|\bhaha\b|good one|funny|you got me|হাহা|মজা", re.IGNORECASE),
     {"length_scale": 0.95, "noise_scale": 0.86, "noise_w_scale": 0.95, "volume": 0.92}),
    ("relieved", re.compile(r"चलिए अच्छा हुआ|राहत|तसल्ली|अच्छा लगा सुनकर|glad to hear|that's a relief|good to hear|স্বস্তি|শুনে ভালো লাগল", re.IGNORECASE),
     {"length_scale": 1.03, "noise_scale": 0.78, "noise_w_scale": 0.9, "volume": 0.88}),
    ("surprised", re.compile(r"अरे|सच में|अच्छा\?|क्या बात कर रहे|\boh\b|really\?|is that so|wait,|আরে|সত্যি", re.IGNORECASE),
     {"length_scale": 0.97, "noise_scale": 0.82, "noise_w_scale": 0.92, "volume": 0.95}),
    ("worried", re.compile(r"परेशानी चल रही|क्या हुआ|सब ठीक|ठीक तो है|are you (?:ok|alright)|everything all right|making it (?:hard|difficult)|"
                           r"সমস্যা চলছে|সব ঠিক", re.IGNORECASE),
     {"length_scale": 1.08, "noise_scale": 0.72, "noise_w_scale": 0.9, "volume": 0.82}),
    ("empathy", re.compile(r"समझ (?:सकता|सकती|गया|गई|रहा|रही)|माफ़|माफ|क्षमा|चिंता मत|कोई बात नहीं|परेशानी|मुश्किल|"
                           r"\bsorry\b|understand|no worries|that'?s tough|বুঝতে পারছি|দুঃখিত|চিন্তা করবেন না|কোনো সমস্যা নেই",
                           re.IGNORECASE),
     {"length_scale": 1.12, "noise_scale": 0.72, "noise_w_scale": 0.9, "volume": 0.8}),
    ("warm", re.compile(r"धन्यवाद|शुक्रिया|बढ़िया|बहुत अच्छा|thank|great|wonderful|perfect|ধন্যবাদ|খুব ভালো", re.IGNORECASE),
     {"length_scale": 0.98, "noise_scale": 0.8, "noise_w_scale": 0.9, "volume": 0.92}),
)
_QUESTION_STYLE = {"length_scale": 0.97, "noise_scale": 0.76, "noise_w_scale": 0.88, "volume": 0.9}
_TALK_STYLE = {"length_scale": 1.0, "noise_scale": 0.74, "noise_w_scale": 0.86, "volume": 0.9}


def _breath(rng: np.random.Generator, rate: int) -> np.ndarray:
    """A soft in-breath: filtered noise with a rise-and-fall envelope, about a third of a second."""
    n = int(rate * rng.uniform(0.22, 0.38))
    noise = rng.standard_normal(n).astype(np.float32)
    # Breath is mostly mid/high "air": remove the rumble (difference) and the hiss above it (moving average).
    noise = np.diff(noise, prepend=0.0).astype(np.float32)
    noise = np.convolve(noise, np.ones(6, dtype=np.float32) / 6, mode="same")
    envelope = np.clip(np.sin(np.linspace(0, np.pi, n, dtype=np.float32)), 0.0, 1.0) ** 1.6   # sin(pi) < 0 in float32
    return noise * envelope * rng.uniform(0.018, 0.03)


def add_phone_feel(speech: np.ndarray, mood: str, rate: int, rng: Optional[np.random.Generator] = None,
                   breath_chance: float = 0.35) -> np.ndarray:
    """Make a clean synthetic sentence sound like a person on a phone: sometimes a breath before it (never when stern,
    people clip their breath when annoyed), and a faint line hiss under everything, so the line never goes dead-silent
    between words."""
    rng = rng or np.random.default_rng()
    pieces = [np.zeros(int(rate * 0.03), dtype=np.float32)]
    long_sentence = speech.size > rate * 1.6
    if mood != "stern" and long_sentence and rng.random() < breath_chance:
        pieces += [_breath(rng, rate), np.zeros(int(rate * rng.uniform(0.04, 0.09)), dtype=np.float32)]
    pieces.append(speech)
    out = np.concatenate(pieces)
    hiss = rng.standard_normal(out.size).astype(np.float32)
    hiss = np.convolve(hiss, np.ones(3, dtype=np.float32) / 3, mode="same") * 0.0025
    return out + hiss


def speech_style(text: str) -> tuple[str, dict]:
    """(mood, Piper settings) for one sentence."""
    for mood, pattern, style in _MOODS:
        if pattern.search(text):
            return mood, style
    if text.rstrip().endswith("?"):
        return "question", _QUESTION_STYLE
    return "talk", _TALK_STYLE


# If the Indian-English voice is missing, English is spoken by the voice that came with the app before it.
_ENGLISH_FALLBACK = {"hi_IN-pratham-medium": "en_US-ryan-medium", "hi_IN-priyamvada-medium": "en_US-amy-medium"}


def _calmer(style: dict) -> dict:
    """The many-speaker voice was trained to be used at lower settings: above them it starts to slur."""
    return {"noise_scale": style["noise_scale"] * 0.6, "noise_w_scale": style["noise_w_scale"] * 0.65}


# Piper's own defaults. Above them the single-speaker Hindi voices turn raspy and "crack" on stressed syllables, so the
# moods only ever make the voice calmer than this; pace (length_scale) and loudness still carry the feeling.
_MAX_NOISE, _MAX_NOISE_W = 0.667, 0.8
# Every voice is brought to the same loudness, so a switch from the English to the Hindi or Bengali voice does not also
# jump in volume (measured RMS was 0.12 to 0.25 between voices), and Piper's peaks at exactly full scale (1.0) are
# softly limited instead of clipping on the way to the speaker.
_TARGET_RMS = 0.085
_LIMIT_KNEE, _LIMIT_MAX = 0.6, 0.92
_FADE_S = 0.008


def level(samples: np.ndarray, volume: float = 0.9, rate: int = SPEAKER_RATE) -> np.ndarray:
    """Same loudness for every voice and run, soft peak limiting, and short fades so runs join without a click."""
    if samples.size == 0:
        return samples
    voiced = samples[np.abs(samples) > 0.02]
    rms = float(np.sqrt(np.mean(voiced * voiced))) if voiced.size else 0.0
    gain = min(4.0, _TARGET_RMS * (volume / 0.9) / rms) if rms > 1e-4 else 1.0
    out = samples.astype(np.float32) * gain
    over = np.abs(out) > _LIMIT_KNEE
    if over.any():                                   # soft knee: untouched below, smoothly squeezed above
        room = _LIMIT_MAX - _LIMIT_KNEE
        out[over] = np.sign(out[over]) * (_LIMIT_KNEE + room * np.tanh((np.abs(out[over]) - _LIMIT_KNEE) / room))
    n = min(int(rate * _FADE_S), out.size // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out


class PiperTTS:
    def __init__(self, cfg: TTSConfig):
        self.cfg = cfg
        self._voices: dict[str, object] = {}
        self._speaker: dict[str, Optional[int]] = {}
        self.pronunciations: dict[str, str] = {}      # Roman name -> Devanagari, set per call
        self.pronunciations_bn: dict[str, str] = {}   # Roman name -> Bengali script, set per call
        # Raised for the rest of a call when the customer says they cannot hear ("आवाज़ नहीं आ रही"); 1.0 at each call.
        self.loudness = 1.0
        self._lock = threading.Lock()

    def voice_path(self, voice_name: str) -> Path:
        return Path(self.cfg.models_dir) / f"{voice_name.split('#')[0]}.onnx"     # "name#26" is speaker 26 of that voice

    def missing_voices(self) -> list[str]:
        return [v for v in (self.cfg.voice_en, self.cfg.voice_hi) if not self.voice_path(v).exists()]

    def has_voice(self, lang: str) -> bool:
        """Is the voice for this language installed? (Bengali is optional: it is a separate download.)"""
        if lang == "bn" and self.cfg.bengali_voice == "agent":
            return self.has_voice("hi")       # Bengali is said by the agent's own Hindi voice
        name = {"hi": self.cfg.voice_hi, "bn": self.cfg.voice_bn}.get(lang, self.cfg.voice_en)
        return bool(name) and self.voice_path(name).exists()

    def _voice(self, lang: str):
        name = {"hi": self.cfg.voice_hi, "bn": self.cfg.voice_bn}.get(lang, self.cfg.voice_en)
        if lang == "en" and not self.voice_path(name).exists():
            name = _ENGLISH_FALLBACK.get(self.cfg.voice_hi, name)        # the Indian voice is not installed: the old one
        self._speaker[lang] = int(name.split("#")[1]) if "#" in name else None
        name = name.split("#")[0]
        with self._lock:
            if name not in self._voices:
                from piper import PiperVoice

                path = self.voice_path(name)
                if not path.exists():
                    raise FileNotFoundError(f"Piper voice missing: {path}. Run: python -m collector.setup_models")
                logger.info("Loading Piper voice %s", name)
                self._voices[name] = PiperVoice.load(str(path))
            return self._voices[name]

    def load(self) -> None:
        self._voice("en")
        self._voice("hi")
        if self.cfg.bengali_voice != "agent" and self.has_voice("bn"):   # only for the native Bengali voice
            self._voice("bn")

    @staticmethod
    def _run_voice(voice, text: str, style: Optional[dict] = None) -> tuple[np.ndarray, int]:
        """Synthesize with whichever Piper API generation is installed. Returns (float samples, rate)."""
        if hasattr(voice, "synthesize_stream_raw"):      # piper-tts 1.2
            rate = int(getattr(getattr(voice, "config", None), "sample_rate", 22050))
            return pcm16_to_float(b"".join(voice.synthesize_stream_raw(text))), rate
        pieces: list[np.ndarray] = []                     # piper-tts 1.3+: one float chunk per sentence
        rate = 22050
        syn = None
        if style:
            try:
                from piper import SynthesisConfig

                syn = SynthesisConfig(**style)
            except Exception:
                syn = None
        for chunk in (voice.synthesize(text, syn_config=syn) if syn else voice.synthesize(text)):
            pieces.append(np.asarray(chunk.audio_float_array, dtype=np.float32))
            rate = int(chunk.sample_rate)
        return (np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)), rate

    def synthesize(self, text: str) -> bytes:
        """Return PCM16 mono at 24 kHz, ready for the browser."""
        # One voice per sentence: English words, amounts and dates inside a Hindi sentence are written in
        # Devanagari so the Hindi voice says them, instead of a second voice cutting in.
        cleaned = clean_for_speech(to_hindi_speech(to_bengali_speech(text, self.pronunciations_bn),
                                                   self.pronunciations))
        if not cleaned:
            return b""
        cleaned = one_voice(cleaned)
        if self.cfg.bengali_voice == "agent" and _BENGALI.search(cleaned):
            # Same person all call: the agent's Hindi voice reads the Bengali, written in Hindi letters.
            cleaned = bengali_to_devanagari(cleaned)
        mood, style = speech_style(text)
        gap = np.zeros(int(SPEAKER_RATE * (0.18 if mood == "empathy" else 0.08)), dtype=np.float32)
        parts: list[np.ndarray] = []
        for lang, run in split_by_script(cleaned):
            if lang == "bn" and not self.has_voice("bn"):
                lang = "hi" if self.has_voice("hi") else "en"   # no Bengali voice yet: never fail a whole call
            voice = self._voice(lang)
            speaker = self._speaker.get(lang)
            how = {**style, "noise_scale": min(style["noise_scale"], _MAX_NOISE),
                   "noise_w_scale": min(style["noise_w_scale"], _MAX_NOISE_W), "volume": 1.0,
                   "length_scale": style["length_scale"] * self.cfg.pace.get(lang, 1.0)}
            if speaker is not None:
                how = {**how, **_calmer(how), "speaker_id": speaker}
            samples, rate = self._run_voice(voice, run, how)
            parts.append(level(resample(samples, rate, SPEAKER_RATE), style.get("volume", 0.9) * self.loudness))
            parts.append(gap)
        if not parts:
            return b""
        audio = np.concatenate(parts)
        if self.cfg.phone_feel:
            audio = add_phone_feel(audio, mood, SPEAKER_RATE, breath_chance=self.cfg.breath_chance)
        return float_to_pcm16(np.clip(audio, -_LIMIT_MAX, _LIMIT_MAX))
