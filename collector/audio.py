"""Audio helpers: PCM conversion, resampling, and a speech endpointer.

All audio on the wire is 16-bit mono little-endian PCM.
Microphone: 16 kHz. Speaker: 24 kHz.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

MIC_RATE = 16000
SPEAKER_RATE = 24000
FRAME_MS = 30
FRAME_SAMPLES = MIC_RATE * FRAME_MS // 1000          # 480 samples
FRAME_BYTES = FRAME_SAMPLES * 2


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resampler. Fine for speech."""
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    new_len = int(round(len(samples) * dst_rate / src_rate))
    src_idx = np.linspace(0, len(samples) - 1, num=new_len)
    return np.interp(src_idx, np.arange(len(samples)), samples).astype(np.float32)


def rms(pcm: bytes) -> float:
    if not pcm:
        return 0.0
    samples = pcm16_to_float(pcm)
    return float(np.sqrt(np.mean(samples * samples)))


def make_frame_vad(aggressiveness: int = 2) -> Callable[[bytes], bool]:
    """Return a function that says whether one 30 ms frame holds speech.

    Uses WebRTC VAD when installed, otherwise a simple energy gate.
    """
    try:
        import webrtcvad  # type: ignore

        vad = webrtcvad.Vad(aggressiveness)
        return lambda frame: vad.is_speech(frame, MIC_RATE)
    except Exception:  # pragma: no cover - fallback path
        threshold = 0.012 * (1 + aggressiveness * 0.4)
        return lambda frame: rms(frame) > threshold


@dataclass
class Endpointer:
    """Turns a stream of mic chunks into whole utterances, and flags barge-in.

    feed() returns events:
      ("speech_start", None)     speech has just begun (after a short run of voiced frames)
      ("utterance", bytes)       the speaker stopped; here is their audio
    ``sustained_speech_ms`` tells you how long the current speech has run, which the
    caller uses to decide whether to interrupt the bot.
    """

    silence_ms: int = 700
    pause_ms: int = 240                  # a short pause: speech recognition may start early (0 = never)
    aggressiveness: int = 2
    start_frames: int = 3                # voiced frames needed to call it speech
    preroll_frames: int = 10             # keep 300 ms before speech starts
    min_utterance_ms: int = 300
    max_utterance_ms: int = 20000
    is_speech: Optional[Callable[[bytes], bool]] = None

    _buffer: bytearray = field(default_factory=bytearray, init=False)
    _utterance: bytearray = field(default_factory=bytearray, init=False)
    _preroll: collections.deque = field(default_factory=collections.deque, init=False)
    _in_speech: bool = field(default=False, init=False)
    _voiced_run: int = field(default=0, init=False)
    _silence_frames: int = field(default=0, init=False)
    _speech_frames: int = field(default=0, init=False)
    _pause_sent: bool = field(default=False, init=False)        # a "pause" went out and no speech has come since
    # True when the utterance just returned is exactly the audio of the last "pause" event plus silence, so a
    # recognition started at that pause can be used as it is.
    last_utterance_matches_pause: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.is_speech is None:
            self.is_speech = make_frame_vad(self.aggressiveness)

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def sustained_speech_ms(self) -> int:
        return self._speech_frames * FRAME_MS if self._in_speech else 0

    def reset(self) -> None:
        self._buffer.clear()
        self._utterance.clear()
        self._preroll.clear()
        self._in_speech = False
        self._voiced_run = 0
        self._silence_frames = 0
        self._speech_frames = 0
        self._pause_sent = False

    def feed(self, chunk: bytes) -> list[tuple[str, Optional[bytes]]]:
        events: list[tuple[str, Optional[bytes]]] = []
        self._buffer.extend(chunk)
        while len(self._buffer) >= FRAME_BYTES:
            frame = bytes(self._buffer[:FRAME_BYTES])
            del self._buffer[:FRAME_BYTES]
            voiced = bool(self.is_speech(frame))  # type: ignore[misc]

            if not self._in_speech:
                self._preroll.append(frame)
                while len(self._preroll) > self.preroll_frames:
                    self._preroll.popleft()
                self._voiced_run = self._voiced_run + 1 if voiced else 0
                if self._voiced_run >= self.start_frames:
                    self._in_speech = True
                    self._silence_frames = 0
                    self._speech_frames = self._voiced_run
                    self._utterance = bytearray(b"".join(self._preroll))
                    self._preroll.clear()
                    events.append(("speech_start", None))
            else:
                self._utterance.extend(frame)
                if voiced:
                    self._silence_frames = 0
                    self._speech_frames += 1
                    self._pause_sent = False
                else:
                    self._silence_frames += 1
                    if (self.pause_ms and not self._pause_sent and self._silence_frames * FRAME_MS >= self.pause_ms
                            and self._speech_frames * FRAME_MS >= self.min_utterance_ms):
                        self._pause_sent = True
                        events.append(("pause", bytes(self._utterance)))
                too_long = len(self._utterance) >= self.max_utterance_ms * 32
                if self._silence_frames * FRAME_MS >= self.silence_ms or too_long:
                    audio = bytes(self._utterance)
                    voiced_ms = self._speech_frames * FRAME_MS
                    self.last_utterance_matches_pause = self._pause_sent and not too_long
                    self._utterance.clear()
                    self._in_speech = False
                    self._voiced_run = 0
                    self._speech_frames = 0
                    self._silence_frames = 0
                    self._pause_sent = False
                    if voiced_ms >= self.min_utterance_ms:
                        events.append(("utterance", audio))
        return events
